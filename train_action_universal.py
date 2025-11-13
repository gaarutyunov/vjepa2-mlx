#!/usr/bin/env python3
"""
Universal action-conditioned training script supporting multiple robotics datasets.

Supports:
- DROID dataset (original format)
- LeRobot datasets (HuggingFace Hub format)
"""

import argparse
import json
import logging
import numpy as np
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent / "src"
sys.path.insert(0, str(PROJECT_ROOT))

from vjepa2_mlx.models.vision_transformer import VisionTransformer
from vjepa2_mlx.models.ac_predictor import VisionTransformerPredictorAC

# Try to import dataset adapters
try:
    from vjepa2_mlx.datasets import (
        DROIDVideoDataset,
        create_droid_dataloaders,
        LeRobotVideoDataset,
        create_lerobot_dataloaders,
    )
    LEROBOT_AVAILABLE = True
except ImportError as e:
    LEROBOT_AVAILABLE = False
    print(f"Warning: Some dataset adapters not available: {e}")


def setup_logging(output_dir: Path, verbose: bool = False) -> logging.Logger:
    """Setup logging configuration."""
    log_level = logging.DEBUG if verbose else logging.INFO
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging to {log_file}")
    return logger


def build_action_block_causal_attention_mask(T: int, H: int, W: int, add_tokens: int = 2):
    """Build causal attention mask for action-conditioned blocks."""
    N_T = add_tokens + (H * W)
    N = T * N_T
    mask_np = np.zeros((N, N), dtype=bool)
    mask_block_np = np.ones((N_T, N_T), dtype=bool)
    local_window_time = T
    
    for t1 in range(T):
        for t2 in range(max(0, t1 - local_window_time + 1), t1 + 1):
            mask_np[t1 * N_T : (t1 + 1) * N_T, t2 * N_T : (t2 + 1) * N_T] = mask_block_np
    
    return mx.array(mask_np)


def mse_loss(predictions: mx.array, targets: mx.array) -> mx.array:
    """Compute mean squared error loss."""
    diff = predictions - targets
    return mx.mean(diff * diff)


class CosineSchedule:
    """Cosine learning rate schedule with warmup."""
    
    def __init__(self, base_lr: float, final_lr: float, total_steps: int, warmup_steps: int):
        self.base_lr = base_lr
        self.final_lr = final_lr
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
    
    def __call__(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.base_lr * (step / self.warmup_steps)
        
        progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return self.final_lr + (self.base_lr - self.final_lr) * cosine


def forward_target(
    target_encoder: nn.Module,
    video: mx.array,
    batch_size: int,
    num_frames: int,
    normalize_reps: bool = True,
) -> mx.array:
    """Forward pass through frozen target encoder to get target features."""
    # Rearrange video: [B, T, H, W, C] -> [B, C, T, H, W] for encoder
    video = mx.transpose(video, (0, 4, 1, 2, 3))
    
    # Permute and flatten: [B, C, T, H, W] -> [B, T, C, H, W] -> [B*T, C, H, W]
    video = mx.transpose(video, (0, 2, 1, 3, 4))
    video = mx.reshape(video, (-1, video.shape[2], video.shape[3], video.shape[4]))
    
    # Add temporal dimension back: [B*T, C, H, W] -> [B*T, C, 1, H, W]
    video = mx.expand_dims(video, axis=2)
    
    # Repeat for tubelet: [B*T, C, 1, H, W] -> [B*T, C, 2, H, W]
    video = mx.repeat(video, 2, axis=2)
    
    # Encode (frozen, no gradients)
    target_encoder.eval()
    h = mx.stop_gradient(target_encoder(video))
    
    # Reshape back: [B*T, N, D] -> [B, T, N, D] -> [B, T*N, D]
    h = mx.reshape(h, (batch_size, num_frames, -1, h.shape[-1]))
    h = mx.reshape(h, (batch_size, -1, h.shape[-1]))
    
    # Normalize if needed
    if normalize_reps:
        # Layer norm without learnable parameters
        mean = mx.mean(h, axis=-1, keepdims=True)
        variance = mx.var(h, axis=-1, keepdims=True)
        h = (h - mean) / mx.sqrt(variance + 1e-5)
    
    return h


def forward_predictions(
    predictor: nn.Module,
    z: mx.array,
    actions: mx.array,
    states: mx.array,
    extrinsics: Optional[mx.array],
    tokens_per_frame: int,
    auto_steps: int,
    attn_mask: Optional[mx.array] = None,
    normalize_reps: bool = True,
) -> Tuple[mx.array, mx.array]:
    """
    Forward predictions with teacher forcing and autoregressive rollout.
    
    Args:
        z: Target features [B, T*N, D]
        actions: Actions [B, T-1, 7]
        states: States [B, T, 7]
        extrinsics: Extrinsics [B, T, 7] or None
        tokens_per_frame: Number of tokens per frame
        auto_steps: Number of autoregressive steps
        attn_mask: Attention mask
        normalize_reps: Whether to normalize representations
        
    Returns:
        z_tf: Teacher-forced predictions
        z_ar: Autoregressive predictions
    """
    def _step_predictor(_z, _a, _s, _e):
        """Single predictor step."""
        _z = predictor(_z, actions=_a, states=_s, extrinsics=_e, attn_mask=attn_mask)
        if normalize_reps:
            # Layer norm without learnable parameters
            mean = mx.mean(_z, axis=-1, keepdims=True)
            variance = mx.var(_z, axis=-1, keepdims=True)
            _z = (_z - mean) / mx.sqrt(variance + 1e-5)
        return _z
    
    # Teacher forcing: predict all frames at once
    _z = z[:, :-tokens_per_frame]  # Remove last frame
    _a = actions  # [B, T-1, 7]
    _s = states[:, :-1]  # Remove last state
    _e = extrinsics[:, :-1] if extrinsics is not None else None
    z_tf = _step_predictor(_z, _a, _s, _e)
    
    # Autoregressive rollout
    # Start with first frame from target + first frame from teacher forcing prediction
    _z = mx.concatenate([z[:, :tokens_per_frame], z_tf[:, :tokens_per_frame]], axis=1)
    
    for n in range(1, auto_steps):
        _a = actions[:, :n+1]  # Actions up to step n
        _s = states[:, :n+1]  # States up to step n
        _e = extrinsics[:, :n+1] if extrinsics is not None else None
        
        # Predict and get next frame tokens
        _z_nxt = _step_predictor(_z, _a, _s, _e)[:, -tokens_per_frame:]
        _z = mx.concatenate([_z, _z_nxt], axis=1)
    
    z_ar = _z[:, tokens_per_frame:]  # Remove first frame
    
    return z_tf, z_ar


def loss_fn(
    target_encoder: nn.Module,
    predictor: nn.Module,
    video: mx.array,
    actions: mx.array,
    states: mx.array,
    extrinsics: Optional[mx.array],
    batch_size: int,
    num_frames: int,
    tokens_per_frame: int,
    auto_steps: int,
    loss_exp: float = 2.0,
    attn_mask: Optional[mx.array] = None,
    normalize_reps: bool = True,
) -> Tuple[mx.array, mx.array, mx.array]:
    """
    Compute loss for a batch with teacher forcing and autoregressive rollout.
    
    Returns:
        total_loss: Combined loss
        jloss: Teacher forcing loss
        sloss: Autoregressive loss
    """
    # Get target features (frozen)
    h = forward_target(target_encoder, video, batch_size, num_frames, normalize_reps)
    
    # Get predictions (teacher forcing + autoregressive)
    z_tf, z_ar = forward_predictions(
        predictor, h, actions, states, extrinsics,
        tokens_per_frame, auto_steps, attn_mask, normalize_reps
    )
    
    # Compute losses
    def _loss_fn(z, h, tokens_per_frame):
        """Compute loss between predictions and targets."""
        _h = h[:, tokens_per_frame : z.shape[1] + tokens_per_frame]
        diff = mx.abs(z - _h)
        return mx.mean(mx.power(diff, loss_exp)) / loss_exp
    
    jloss = _loss_fn(z_tf, h, tokens_per_frame)
    sloss = _loss_fn(z_ar, h, tokens_per_frame)
    loss = jloss + sloss
    
    return loss, jloss, sloss


def train_step(
    target_encoder: nn.Module,
    predictor: nn.Module,
    optimizer: optim.Optimizer,
    video: mx.array,
    actions: mx.array,
    states: mx.array,
    extrinsics: Optional[mx.array],
    loss_and_grad_fn,
    batch_size: int,
    num_frames: int,
    tokens_per_frame: int,
    auto_steps: int,
    loss_exp: float,
    attn_mask: Optional[mx.array] = None,
    normalize_reps: bool = True,
) -> Tuple[float, float, float]:
    """Single training step with teacher forcing + autoregressive rollout."""
    (loss, jloss, sloss), grads = loss_and_grad_fn(
        target_encoder,
        predictor,
        video,
        actions,
        states,
        extrinsics,
        batch_size,
        num_frames,
        tokens_per_frame,
        auto_steps,
        loss_exp,
        attn_mask,
        normalize_reps,
    )
    optimizer.update(predictor, grads)
    return float(loss), float(jloss), float(sloss)


def eval_step(
    target_encoder: nn.Module,
    predictor: nn.Module,
    video: mx.array,
    actions: mx.array,
    states: mx.array,
    extrinsics: Optional[mx.array],
    batch_size: int,
    num_frames: int,
    tokens_per_frame: int,
    auto_steps: int,
    loss_exp: float,
    attn_mask: Optional[mx.array] = None,
    normalize_reps: bool = True,
) -> Tuple[float, float, float]:
    """Single evaluation step."""
    loss, jloss, sloss = loss_fn(
        target_encoder,
        predictor,
        video,
        actions,
        states,
        extrinsics,
        batch_size,
        num_frames,
        tokens_per_frame,
        auto_steps,
        loss_exp,
        attn_mask,
        normalize_reps,
    )
    return float(loss), float(jloss), float(sloss)


def save_checkpoint(
    predictor: nn.Module,
    checkpoint_path: Path,
    logger: logging.Logger,
    epoch: Optional[int] = None,
    global_step: Optional[int] = None,
):
    """Save predictor checkpoint with training state metadata."""
    try:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create metadata
        metadata = {}
        if epoch is not None:
            metadata['epoch'] = str(epoch)
        if global_step is not None:
            metadata['global_step'] = str(global_step)
        
        # Flatten parameters to dict
        flat_params = tree_flatten(predictor.parameters(), destination={})  # type: ignore
        
        # Save with safetensors format
        mx.save_safetensors(str(checkpoint_path), flat_params, metadata=metadata)  # type: ignore
        
        logger.info(f"Saved checkpoint to {checkpoint_path}")
        if metadata:
            logger.info(f"  Metadata: {metadata}")
            
    except Exception as e:
        logger.error(f"Error saving checkpoint: {e}")


def load_checkpoint(
    predictor: nn.Module,
    checkpoint_path: Path,
    logger: logging.Logger,
) -> Dict:
    """Load predictor checkpoint and return training state."""
    try:
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        weights = mx.load(str(checkpoint_path), return_metadata=True)
        
        # Handle return value which can be (dict, dict) or just dict
        if isinstance(weights, tuple):
            weights_dict, metadata = weights
            predictor.load_weights(list(weights_dict.items()))  # type: ignore
            
            # Convert metadata values to proper types
            training_state = {
                "epoch": int(metadata.get('epoch', '0')),  # type: ignore
                "global_step": int(metadata.get('global_step', '0')),  # type: ignore
            }
        else:
            # Old format without metadata
            predictor.load_weights(list(weights.items()))  # type: ignore
            training_state = {"epoch": 0, "global_step": 0}
        
        logger.info(f"Checkpoint loaded successfully")
        return training_state
        
    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}")
        return {"epoch": 0, "global_step": 0}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train action-conditioned V-JEPA 2 on robotics datasets"
    )
    
    # Dataset selection
    parser.add_argument(
        "--dataset-type",
        type=str,
        choices=["droid", "lerobot"],
        required=True,
        help="Type of dataset to use"
    )
    
    # DROID-specific arguments
    parser.add_argument("--train-file", type=str, help="Path to training trajectories file (DROID)")
    parser.add_argument("--val-file", type=str, help="Path to validation trajectories file (DROID)")
    parser.add_argument("--data-dir", type=str, help="Root directory containing DROID data")
    
    # LeRobot-specific arguments
    parser.add_argument("--repo-id", type=str, help="HuggingFace Hub repo ID or local path to dataset folder (LeRobot)")
    parser.add_argument("--train-episodes", type=int, nargs="+", help="Training episode indices (LeRobot)")
    parser.add_argument("--val-episodes", type=int, nargs="+", help="Validation episode indices (LeRobot)")
    parser.add_argument("--state-key", type=str, default="observation.state", help="State key in LeRobot dataset")
    parser.add_argument("--action-key", type=str, default="action", help="Action key in LeRobot dataset")
    parser.add_argument("--use-delta-actions", action="store_true", help="Compute actions as state deltas")
    
    # Common arguments
    parser.add_argument("--camera-views", type=str, nargs="+", default=["left_mp4_path"])
    parser.add_argument("--camera-frame", action="store_true", help="Transform to camera frame")
    
    # Model arguments
    parser.add_argument("--model-name", type=str, default="vit_base")
    parser.add_argument("--encoder-checkpoint", type=str)
    parser.add_argument("--predictor-checkpoint", type=str)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--tubelet-size", type=int, default=2)
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--frameskip", type=int, default=2)
    parser.add_argument("--pred-depth", type=int, default=6)
    parser.add_argument("--pred-embed-dim", type=int, default=384)
    parser.add_argument("--use-extrinsics", action="store_true")
    
    # Training arguments
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--final-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--save-every-steps", type=int, default=1000)
    
    # Output arguments
    parser.add_argument("--output-dir", type=str, default="output_action_training")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="vjepa2-mlx-action")
    parser.add_argument("--wandb-run-name", type=str)
    parser.add_argument("--verbose", action="store_true")
    
    return parser.parse_args()


def create_datasets(args, logger):
    """Create train and validation datasets based on dataset type."""
    if args.dataset_type == "droid":
        if not args.train_file or not args.data_dir:
            raise ValueError("--train-file and --data-dir required for DROID dataset")
        
        train_dataset, val_dataset = create_droid_dataloaders(
            train_file=args.train_file,
            val_file=args.val_file,
            batch_size=args.batch_size,
            frames_per_clip=args.num_frames,
            fps=5,
            frameskip=args.frameskip,
            camera_views=args.camera_views,
            camera_frame=args.camera_frame,
        )
        
        return train_dataset, val_dataset
    
    elif args.dataset_type == "lerobot":
        if not LEROBOT_AVAILABLE:
            raise ImportError(
                "LeRobot is required but not installed. Install with: pip install lerobot"
            )
        
        if not args.repo_id:
            raise ValueError("--repo-id required for LeRobot dataset")
        
        train_dataset, val_dataset = create_lerobot_dataloaders(
            repo_id=args.repo_id,
            batch_size=args.batch_size,
            num_frames=args.num_frames,
            train_episodes=args.train_episodes,
            val_episodes=args.val_episodes,
            camera_keys=args.camera_views,
            fps=None,
            frameskip=args.frameskip,
            state_key=args.state_key,
            action_key=args.action_key,
            use_delta_actions=args.use_delta_actions,
        )
        
        return train_dataset, val_dataset
    
    else:
        raise ValueError(f"Unknown dataset type: {args.dataset_type}")


def train_epoch(
    target_encoder: nn.Module,
    predictor: nn.Module,
    optimizer: optim.Optimizer,
    train_dataset,
    batch_size: int,
    num_frames: int,
    tokens_per_frame: int,
    auto_steps: int,
    loss_exp: float,
    lr_schedule: CosineSchedule,
    loss_and_grad_fn,
    global_step: int,
    logger: logging.Logger,
    use_wandb: bool = False,
    save_every_steps: int = 1000,
    output_dir: Optional[Path] = None,
    use_extrinsics: bool = False,
    attn_mask: Optional[mx.array] = None,
    normalize_reps: bool = True,
) -> Tuple[float, float, float, int]:
    """Train for one epoch."""
    predictor.train()
    train_losses = []
    train_jlosses = []
    train_slosses = []
    
    indices = np.random.permutation(len(train_dataset))
    
    for batch_idx in tqdm(range(0, len(train_dataset), batch_size), desc="Training"):
        batch_end = min(batch_idx + batch_size, len(train_dataset))
        batch_indices = indices[batch_idx:batch_end]
        
        batch_videos = []
        batch_actions = []
        batch_states = []
        batch_extrinsics = []
        
        for idx in batch_indices:
            sample = train_dataset[int(idx)]
            if sample is None:
                continue
            
            if len(sample) == 3:
                video, actions, states = sample
                extrinsics = None
            else:
                video, actions, states, extrinsics = sample
            
            batch_videos.append(video)
            batch_actions.append(actions)
            batch_states.append(states)
            if extrinsics is not None:
                batch_extrinsics.append(extrinsics)
        
        if len(batch_videos) == 0:
            continue
        
        video = mx.stack(batch_videos)
        actions = mx.stack(batch_actions)
        states = mx.stack(batch_states)
        extrinsics_batch = mx.stack(batch_extrinsics) if len(batch_extrinsics) > 0 and use_extrinsics else None
        
        current_batch_size = video.shape[0]
        
        lr = lr_schedule(global_step)
        optimizer.learning_rate = lr
        
        loss, jloss, sloss = train_step(
            target_encoder,
            predictor,
            optimizer,
            video,
            actions,
            states,
            extrinsics_batch,
            loss_and_grad_fn,
            current_batch_size,
            num_frames,
            tokens_per_frame,
            auto_steps,
            loss_exp,
            attn_mask,
            normalize_reps,
        )
        
        train_losses.append(loss)
        train_jlosses.append(jloss)
        train_slosses.append(sloss)
        global_step += 1
        
        if global_step % 10 == 0:
            logger.info(f"Step {global_step}: loss={loss:.6f} [jloss={jloss:.6f}, sloss={sloss:.6f}], lr={lr:.6f}")
            if use_wandb:
                try:
                    import wandb
                    wandb.log({
                        "train/loss": loss,
                        "train/jloss": jloss,
                        "train/sloss": sloss,
                        "train/lr": lr,
                        "step": global_step
                    })
                except ImportError:
                    pass
        
        if save_every_steps > 0 and global_step % save_every_steps == 0:
            if output_dir:
                current_epoch = getattr(train_epoch, '_current_epoch', 0)
                save_checkpoint(
                    predictor,
                    output_dir / f"checkpoint_step_{global_step}.safetensors",
                    logger,
                    epoch=current_epoch,
                    global_step=global_step,
                )
    
    epoch_loss = float(np.mean(train_losses)) if train_losses else 0.0
    epoch_jloss = float(np.mean(train_jlosses)) if train_jlosses else 0.0
    epoch_sloss = float(np.mean(train_slosses)) if train_slosses else 0.0
    return epoch_loss, epoch_jloss, epoch_sloss, global_step


def validate(
    target_encoder: nn.Module,
    predictor: nn.Module,
    val_dataset,
    batch_size: int,
    num_frames: int,
    tokens_per_frame: int,
    auto_steps: int,
    loss_exp: float,
    logger: logging.Logger,
    use_extrinsics: bool = False,
    attn_mask: Optional[mx.array] = None,
    normalize_reps: bool = True,
) -> Tuple[float, float, float]:
    """Validate the model."""
    predictor.eval()
    val_losses = []
    val_jlosses = []
    val_slosses = []
    
    for batch_idx in tqdm(range(0, len(val_dataset), batch_size), desc="Validation"):
        batch_end = min(batch_idx + batch_size, len(val_dataset))
        
        batch_videos = []
        batch_actions = []
        batch_states = []
        batch_extrinsics = []
        
        for idx in range(batch_idx, batch_end):
            sample = val_dataset[idx]
            if sample is None:
                continue
            
            if len(sample) == 3:
                video, actions, states = sample
                extrinsics = None
            else:
                video, actions, states, extrinsics = sample
            
            batch_videos.append(video)
            batch_actions.append(actions)
            batch_states.append(states)
            if extrinsics is not None:
                batch_extrinsics.append(extrinsics)
        
        if len(batch_videos) == 0:
            continue
        
        video = mx.stack(batch_videos)
        actions = mx.stack(batch_actions)
        states = mx.stack(batch_states)
        extrinsics_batch = mx.stack(batch_extrinsics) if len(batch_extrinsics) > 0 and use_extrinsics else None
        
        current_batch_size = video.shape[0]
        
        loss, jloss, sloss = eval_step(
            target_encoder,
            predictor,
            video,
            actions,
            states,
            extrinsics_batch,
            current_batch_size,
            num_frames,
            tokens_per_frame,
            auto_steps,
            loss_exp,
            attn_mask,
            normalize_reps,
        )
        
        val_losses.append(loss)
        val_jlosses.append(jloss)
        val_slosses.append(sloss)
    
    epoch_val_loss = float(np.mean(val_losses)) if val_losses else 0.0
    epoch_val_jloss = float(np.mean(val_jlosses)) if val_jlosses else 0.0
    epoch_val_sloss = float(np.mean(val_slosses)) if val_slosses else 0.0
    return epoch_val_loss, epoch_val_jloss, epoch_val_sloss


def main():
    args = parse_args()
    
    output_dir = Path(args.output_dir)
    logger = setup_logging(output_dir, verbose=args.verbose)
    
    logger.info("=" * 80)
    logger.info(f"Action-Conditioned V-JEPA 2 Training - {args.dataset_type.upper()} Dataset")
    logger.info("=" * 80)
    logger.info(f"Arguments:\n{json.dumps(vars(args), indent=2)}")
    
    # Initialize wandb
    if args.use_wandb:
        try:
            import wandb
            wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                config=vars(args),
            )
        except ImportError:
            logger.warning("wandb not available, skipping")
            args.use_wandb = False
    
    # Load datasets
    logger.info("Loading datasets...")
    train_dataset, val_dataset = create_datasets(args, logger)
    
    logger.info(f"Training samples: {len(train_dataset)}")
    if val_dataset:
        logger.info(f"Validation samples: {len(val_dataset)}")
    
    # Initialize models
    logger.info("Initializing models...")
    
    # Initialize target encoder (frozen, for generating target features)
    target_encoder = VisionTransformer(
        img_size=(args.resolution, args.resolution),
        patch_size=args.patch_size,
        num_frames=args.num_frames,
        tubelet_size=args.tubelet_size,
        in_chans=3,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        qkv_bias=True,
        use_silu=False,
        wide_silu=False,
        use_rope=True,
    )
    
    # Load pretrained encoder weights (only once)
    if args.encoder_checkpoint:
        encoder_path = Path(args.encoder_checkpoint)
        if encoder_path.exists():
            logger.info(f"Loading pretrained encoder weights from {encoder_path}")
            weights = mx.load(str(encoder_path))
            target_encoder.load_weights(list(weights.items()))  # type: ignore
            logger.info("Encoder weights loaded successfully")
        else:
            logger.warning(f"Encoder weights not found at {encoder_path}")
            logger.warning("Training will start with random encoder initialization")
    else:
        logger.warning("No encoder checkpoint provided, using random initialization")
    
    # Freeze target encoder (no gradients)
    target_encoder.eval()
    logger.info("Target encoder is frozen (no gradients)")
    
    # Initialize predictor (trainable)
    predictor = VisionTransformerPredictorAC(
        img_size=(args.resolution, args.resolution),
        patch_size=args.patch_size,
        num_frames=args.num_frames,
        tubelet_size=args.tubelet_size,
        embed_dim=target_encoder.embed_dim,
        predictor_embed_dim=args.pred_embed_dim,
        depth=args.pred_depth,
        use_extrinsics=args.use_extrinsics,
        action_embed_dim=7,
    )
    
    # Resume predictor from checkpoint if specified
    start_epoch = 0
    global_step = 0
    
    if args.predictor_checkpoint:
        predictor_path = Path(args.predictor_checkpoint)
        if predictor_path.exists():
            logger.info(f"Resuming predictor from checkpoint: {predictor_path}")
            metadata = load_checkpoint(predictor, predictor_path, logger)
            start_epoch = metadata.get("epoch", 0)
            global_step = metadata.get("global_step", 0)
            logger.info(f"Resuming from epoch {start_epoch}, step {global_step}")
        else:
            logger.warning(f"Predictor checkpoint not found: {predictor_path}")
            logger.warning("Starting training from scratch")
    
    # Calculate training parameters
    grid_depth = args.num_frames // args.tubelet_size
    grid_height = args.resolution // args.patch_size
    grid_width = args.resolution // args.patch_size
    tokens_per_frame = grid_height * grid_width
    auto_steps = min(args.num_frames, args.num_frames)  # Can be configured
    loss_exp = 2.0  # L2 loss
    normalize_reps = True
    
    # Build attention mask
    add_tokens = 3 if args.use_extrinsics else 2
    attn_mask = build_action_block_causal_attention_mask(
        grid_depth, grid_height, grid_width, add_tokens=add_tokens
    )
    
    logger.info(f"Training parameters:")
    logger.info(f"  Tokens per frame: {tokens_per_frame}")
    logger.info(f"  Auto steps: {auto_steps}")
    logger.info(f"  Loss exponent: {loss_exp}")
    logger.info(f"  Normalize reps: {normalize_reps}")
    
    # Setup optimizer
    optimizer = optim.AdamW(
        learning_rate=args.lr,
        betas=[0.9, 0.999],
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    
    # Setup learning rate schedule
    steps_per_epoch = len(train_dataset) // args.batch_size
    total_steps = steps_per_epoch * args.num_epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs
    lr_schedule = CosineSchedule(args.lr, args.final_lr, total_steps, warmup_steps)
    
    # Create loss and grad function
    loss_and_grad_fn = nn.value_and_grad(predictor, loss_fn)
    
    # Training loop
    logger.info("Starting training...")
    best_val_loss = float('inf')
    
    for epoch in range(start_epoch, args.num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{args.num_epochs}")
        
        # Store current epoch for checkpoint saving
        train_epoch._current_epoch = epoch
        train_loss, train_jloss, train_sloss, global_step = train_epoch(
            target_encoder,
            predictor,
            optimizer,
            train_dataset,
            args.batch_size,
            args.num_frames,
            tokens_per_frame,
            auto_steps,
            loss_exp,
            lr_schedule,
            loss_and_grad_fn,
            global_step,
            logger,
            use_wandb=args.use_wandb,
            save_every_steps=args.save_every_steps,
            output_dir=output_dir,
            use_extrinsics=args.use_extrinsics,
            attn_mask=attn_mask,
            normalize_reps=normalize_reps,
        )
        
        logger.info(f"Epoch {epoch + 1} - Train Loss: {train_loss:.6f} [jloss={train_jloss:.6f}, sloss={train_sloss:.6f}]")
        
        if val_dataset:
            val_loss, val_jloss, val_sloss = validate(
                target_encoder,
                predictor,
                val_dataset,
                args.batch_size,
                args.num_frames,
                tokens_per_frame,
                auto_steps,
                loss_exp,
                logger,
                use_extrinsics=args.use_extrinsics,
                attn_mask=attn_mask,
                normalize_reps=normalize_reps,
            )
            logger.info(f"Epoch {epoch + 1} - Val Loss: {val_loss:.6f} [jloss={val_jloss:.6f}, sloss={val_sloss:.6f}]")
            
            if args.use_wandb:
                try:
                    import wandb
                    wandb.log({
                        "epoch": epoch + 1,
                        "train/epoch_loss": train_loss,
                        "train/epoch_jloss": train_jloss,
                        "train/epoch_sloss": train_sloss,
                        "val/epoch_loss": val_loss,
                        "val/epoch_jloss": val_jloss,
                        "val/epoch_sloss": val_sloss,
                    })
                except ImportError:
                    pass
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    predictor,
                    output_dir / "best_predictor.safetensors",
                    logger,
                    epoch=epoch + 1,
                    global_step=global_step,
                )
                logger.info(f"✓ New best model! Val loss: {best_val_loss:.6f}")
        
        save_checkpoint(
            predictor,
            output_dir / f"predictor_epoch_{epoch + 1}.safetensors",
            logger,
            epoch=epoch + 1,
            global_step=global_step,
        )
    
    logger.info("\nTraining completed!")
    if args.use_wandb:
        try:
            import wandb
            wandb.finish()
        except ImportError:
            pass


if __name__ == "__main__":
    main()
