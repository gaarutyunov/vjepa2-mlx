#!/usr/bin/env python3
"""
Multiprocessing evaluation script for SSv2 video classifier.

Each worker process loads its own copy of the model to process videos in parallel.
Optimized for M-series Macs with multiple CPU cores.
"""
import sys
import os
from pathlib import Path
import json
import argparse
import numpy as np
import cv2
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Manager
from tqdm import tqdm
from typing import List, Dict, Tuple, Optional
import multiprocessing
import logging
from datetime import datetime
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    confusion_matrix, classification_report
)

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vjepa2_mlx.models.vision_transformer import VisionTransformer
from vjepa2_mlx.models.attentive_pooler import AttentiveClassifier

# Constants
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def setup_logger(output_dir: Path, log_level: str = 'INFO') -> logging.Logger:
    """Setup logging configuration."""
    # Create logger
    logger = logging.getLogger('ssv2_evaluation')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Clear existing handlers
    logger.handlers = []
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    simple_formatter = logging.Formatter('%(levelname)s: %(message)s')
    
    # File handler (detailed logs)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / f'evaluation_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(detailed_formatter)
    logger.addHandler(file_handler)
    
    # Console handler (simpler logs)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)
    logger.addHandler(console_handler)
    
    return logger


class ModelWorker:
    """Worker that maintains its own copy of the model."""
    
    def __init__(self, encoder_weights_path: Path, classifier_weights_path: Path,
                 num_frames: int, resolution: int, tubelet_size: int, 
                 num_classes: int, worker_id: int):
        self.worker_id = worker_id
        self.num_frames = num_frames
        self.resolution = resolution
        self.num_classes = num_classes
        
        # Setup worker-specific logger
        self.logger = logging.getLogger(f'worker_{worker_id}')
        self.logger.setLevel(logging.DEBUG)
        
        self.logger.info(f"Initializing worker {worker_id}...")
        
        # Initialize encoder
        self.logger.debug(f"Worker {worker_id}: Loading encoder...")
        self.encoder = VisionTransformer(
            img_size=(resolution, resolution),
            patch_size=16,
            num_frames=num_frames,
            tubelet_size=tubelet_size,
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
        
        # Load encoder weights
        encoder_weights = mx.load(str(encoder_weights_path))
        self.encoder.load_weights(list(encoder_weights.items()))
        self.encoder.eval()
        self.logger.debug(f"Worker {worker_id}: Encoder loaded")
        
        # Initialize classifier
        self.logger.debug(f"Worker {worker_id}: Loading classifier...")
        self.classifier = AttentiveClassifier(
            embed_dim=self.encoder.embed_dim,
            num_heads=16,
            mlp_ratio=4.0,
            depth=1,
            num_classes=num_classes,
            qkv_bias=True,
            complete_block=True,
        )
        
        # Load classifier weights
        classifier_weights = mx.load(str(classifier_weights_path))
        self.classifier.load_weights(list(classifier_weights.items()))
        self.classifier.eval()
        self.logger.info(f"Worker {worker_id}: Models loaded successfully")
    
    def load_video(self, video_path: Path) -> Optional[np.ndarray]:
        """Load video and extract frames uniformly."""
        try:
            cap = cv2.VideoCapture(str(video_path))
            frames = []
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                # Convert BGR to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            
            cap.release()
            
            if len(frames) == 0:
                self.logger.warning(f"Worker {self.worker_id}: No frames loaded from {video_path.name}")
                return None
            
            # Sample frames uniformly
            if len(frames) >= self.num_frames:
                indices = np.linspace(0, len(frames) - 1, self.num_frames, dtype=int)
                frames = [frames[i] for i in indices]
            else:
                # Repeat last frame if not enough frames
                self.logger.debug(f"Worker {self.worker_id}: Video {video_path.name} has only {len(frames)} frames, padding to {self.num_frames}")
                frames = frames + [frames[-1]] * (self.num_frames - len(frames))
            
            # Resize frames
            frames = [cv2.resize(f, (self.resolution, self.resolution)) for f in frames]
            
            return np.stack(frames)  # (T, H, W, C)
        except Exception as e:
            self.logger.error(f"Worker {self.worker_id}: Error loading video {video_path.name}: {e}")
            return None
    
    def preprocess_video(self, frames: np.ndarray) -> mx.array:
        """Preprocess video frames for model input."""
        # Normalize to [0, 1]
        frames = frames.astype(np.float32) / 255.0
        
        # Apply ImageNet normalization
        frames = (frames - IMAGENET_MEAN) / IMAGENET_STD
        
        # Convert to MLX array
        return mx.array(frames)
    
    def predict(self, video_path: Path) -> Optional[int]:
        """Predict class for a video."""
        # Load and preprocess video
        frames = self.load_video(video_path)
        if frames is None:
            return None
        
        frames = self.preprocess_video(frames)
        frames = mx.expand_dims(frames, 0)  # Add batch dimension
        
        # Forward pass (stop gradients for inference)
        features = self.encoder(frames)
        features = mx.stop_gradient(features)
        logits = self.classifier(features)
        logits = mx.stop_gradient(logits)
        
        # Get prediction
        pred_idx = int(mx.argmax(logits[0]))
        
        return pred_idx
    
    def process_batch(self, samples: List[Dict], videos_dir: Path) -> List[Tuple[int, Optional[int]]]:
        """Process a batch of samples."""
        results = []
        successful = 0
        failed = 0
        
        self.logger.info(f"Worker {self.worker_id}: Processing {len(samples)} samples...")
        start_time = time.time()
        
        for idx, sample in enumerate(samples):
            video_id = sample['video_id']
            true_idx = sample['label_idx']
            video_path = videos_dir / f"{video_id}.webm"
            
            if not video_path.exists():
                self.logger.warning(f"Worker {self.worker_id}: Video not found: {video_id}")
                pred_idx = None
                failed += 1
            else:
                pred_idx = self.predict(video_path)
                if pred_idx is not None:
                    successful += 1
                else:
                    failed += 1
            
            results.append((true_idx, pred_idx))
            
            # Log progress every 10 samples
            if (idx + 1) % 10 == 0:
                elapsed = time.time() - start_time
                rate = (idx + 1) / elapsed
                self.logger.debug(f"Worker {self.worker_id}: Processed {idx + 1}/{len(samples)} samples ({rate:.2f} videos/sec)")
        
        elapsed = time.time() - start_time
        avg_rate = len(samples) / elapsed
        self.logger.info(f"Worker {self.worker_id}: Completed {len(samples)} samples in {elapsed:.1f}s ({avg_rate:.2f} videos/sec) - Success: {successful}, Failed: {failed}")
        
        return results


def worker_process(worker_id: int, batch: List[Dict], encoder_weights: Path,
                   classifier_weights: Path, videos_dir: Path, num_frames: int,
                   resolution: int, tubelet_size: int, num_classes: int,
                   output_dir: Path, log_level: str) -> List[Tuple[int, Optional[int]]]:
    """Worker function that processes a batch of videos."""
    # Setup logging for this worker process
    logger = logging.getLogger(f'worker_{worker_id}')
    logger.setLevel(getattr(logging, log_level.upper()))
    logger.handlers = []  # Clear any inherited handlers
    
    # Create worker-specific log file
    log_file = output_dir / f'worker_{worker_id}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Create worker with its own model
    logger.info(f"Worker {worker_id} starting up...")
    worker = ModelWorker(
        encoder_weights, classifier_weights, num_frames, 
        resolution, tubelet_size, num_classes, worker_id
    )
    
    # Process batch
    result = worker.process_batch(batch, videos_dir)
    
    # Close handler
    file_handler.close()
    logger.removeHandler(file_handler)
    
    return result


def split_into_batches(data: List[Dict], num_workers: int) -> List[List[Dict]]:
    """Split data into roughly equal batches for workers."""
    batch_size = len(data) // num_workers
    remainder = len(data) % num_workers
    
    batches = []
    start = 0
    
    for i in range(num_workers):
        # Distribute remainder across first few batches
        size = batch_size + (1 if i < remainder else 0)
        batches.append(data[start:start + size])
        start += size
    
    return batches


def main():
    parser = argparse.ArgumentParser(
        description="Multithreaded evaluation of SSv2 video classifier"
    )
    
    # Dataset arguments
    parser.add_argument(
        "--videos-dir", type=Path, required=True,
        help="Path to videos directory"
    )
    parser.add_argument(
        "--test-csv", type=Path, required=True,
        help="Path to test answers CSV"
    )
    parser.add_argument(
        "--labels-json", type=Path, required=True,
        help="Path to labels JSON"
    )
    
    # Model arguments
    parser.add_argument(
        "--encoder-weights", type=Path, required=True,
        help="Path to pretrained encoder weights"
    )
    parser.add_argument(
        "--classifier-weights", type=Path, required=True,
        help="Path to trained classifier weights"
    )
    
    # Model parameters
    parser.add_argument("--num-frames", type=int, default=16, help="Frames per clip")
    parser.add_argument("--resolution", type=int, default=224, help="Video resolution")
    parser.add_argument("--tubelet-size", type=int, default=2, help="Tubelet size")
    parser.add_argument("--num-classes", type=int, default=174, help="Number of classes")
    
    # Threading arguments
    parser.add_argument(
        "--num-workers", type=int, default=None,
        help="Number of worker threads (default: CPU count)"
    )
    
    # Output arguments
    parser.add_argument(
        "--output-dir", type=Path, default=Path("evaluation_results"),
        help="Output directory for results"
    )
    parser.add_argument(
        "--subset-size", type=int, default=None,
        help="Evaluate only a subset of samples (for testing)"
    )
    
    # Logging arguments
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logger(args.output_dir, args.log_level)
    logger.info("="*80)
    logger.info("SSv2 Video Classifier - Multiprocessing Evaluation")
    logger.info("="*80)
    
    # Set default number of workers
    if args.num_workers is None:
        args.num_workers = multiprocessing.cpu_count()
    
    logger.info(f"Configuration:")
    logger.info(f"  Workers: {args.num_workers}")
    logger.info(f"  MLX device: {mx.default_device()}")
    logger.info(f"  Expected memory per worker: ~2 GB")
    logger.info(f"  Total expected memory: ~{args.num_workers * 2} GB")
    logger.info(f"  Output directory: {args.output_dir}")
    logger.info(f"  Log level: {args.log_level}")
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"  Output directory created: {args.output_dir}")
    
    # Load labels
    logger.info("Loading labels...")
    with open(args.labels_json, 'r') as f:
        label_to_idx = json.load(f)
    idx_to_label = {int(v): k for k, v in label_to_idx.items()}
    logger.info(f"  Loaded {len(label_to_idx)} classes")
    
    # Load test data
    logger.info("Loading test data...")
    test_data = []
    with open(args.test_csv, 'r') as f:
        for line in f:
            video_id, label = line.strip().split(';')
            test_data.append({
                'video_id': video_id,
                'label': label,
                'label_idx': int(label_to_idx[label])
            })
    
    # Apply subset if specified
    if args.subset_size is not None:
        logger.info(f"  Using subset of {args.subset_size} samples")
        test_data = test_data[:args.subset_size]
    
    logger.info(f"  Loaded {len(test_data)} test samples")
    
    # Split data into batches for workers
    batches = split_into_batches(test_data, args.num_workers)
    logger.info(f"Data distribution across {len(batches)} workers:")
    for i, batch in enumerate(batches):
        logger.info(f"  Worker {i}: {len(batch)} samples")
    
    # Process batches in parallel
    logger.info("")
    logger.info("="*80)
    logger.info("Starting parallel evaluation...")
    logger.info("="*80)
    eval_start_time = time.time()
    all_results = []
    
    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        # Submit all worker tasks
        futures = []
        for worker_id, batch in enumerate(batches):
            logger.debug(f"Submitting worker {worker_id} with {len(batch)} samples")
            future = executor.submit(
                worker_process,
                worker_id, batch, args.encoder_weights, args.classifier_weights,
                args.videos_dir, args.num_frames, args.resolution, 
                args.tubelet_size, args.num_classes, args.output_dir, args.log_level
            )
            futures.append(future)
        
        logger.info(f"Submitted {len(futures)} worker tasks")
        
        # Wait for completion with progress bar
        completed_workers = 0
        with tqdm(total=len(test_data), desc="Evaluating") as pbar:
            for future in as_completed(futures):
                results = future.result()
                all_results.extend(results)
                pbar.update(len(results))
                completed_workers += 1
                logger.debug(f"Worker completed ({completed_workers}/{len(futures)})")
    
    eval_elapsed = time.time() - eval_start_time
    logger.info("")
    logger.info("="*80)
    logger.info(f"Evaluation completed in {eval_elapsed:.1f}s ({len(test_data)/eval_elapsed:.2f} videos/sec)")
    logger.info("="*80)
    
    # Process results
    logger.info("Processing results...")
    all_true_labels = []
    all_predictions = []
    failed_count = 0
    
    for true_idx, pred_idx in all_results:
        if pred_idx is not None:
            all_true_labels.append(true_idx)
            all_predictions.append(pred_idx)
        else:
            failed_count += 1
    
    logger.info(f"  Successfully evaluated: {len(all_predictions)} samples")
    logger.info(f"  Failed: {failed_count} samples")
    
    # Compute metrics
    logger.info("")
    logger.info("="*80)
    logger.info("EVALUATION RESULTS")
    logger.info("="*80)
    
    overall_accuracy = accuracy_score(all_true_labels, all_predictions)
    correct_count = sum(np.array(all_predictions) == np.array(all_true_labels))
    logger.info(f"Test Set Accuracy: {overall_accuracy:.4f} ({overall_accuracy*100:.2f}%)")
    logger.info(f"Correct Predictions: {correct_count} / {len(all_predictions)}")
    
    # Compute per-class metrics
    logger.info("Computing per-class metrics...")
    precision, recall, f1, support = precision_recall_fscore_support(
        all_true_labels, all_predictions, average=None, zero_division=0
    )
    
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        all_true_labels, all_predictions, average='macro', zero_division=0
    )
    
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        all_true_labels, all_predictions, average='weighted', zero_division=0
    )
    
    logger.info(f"Macro Average:")
    logger.info(f"  Precision: {precision_macro:.4f}")
    logger.info(f"  Recall:    {recall_macro:.4f}")
    logger.info(f"  F1-Score:  {f1_macro:.4f}")
    
    logger.info(f"Weighted Average:")
    logger.info(f"  Precision: {precision_weighted:.4f}")
    logger.info(f"  Recall:    {recall_weighted:.4f}")
    logger.info(f"  F1-Score:  {f1_weighted:.4f}")
    
    # Save summary
    logger.info("")
    logger.info("Saving results...")
    summary = {
        'total_samples': len(test_data),
        'evaluated_samples': len(all_predictions),
        'failed_samples': failed_count,
        'num_classes': args.num_classes,
        'num_workers': args.num_workers,
        'evaluation_time_seconds': eval_elapsed,
        'videos_per_second': len(test_data) / eval_elapsed,
        'overall_accuracy': float(overall_accuracy),
        'precision_macro': float(precision_macro),
        'recall_macro': float(recall_macro),
        'f1_macro': float(f1_macro),
        'precision_weighted': float(precision_weighted),
        'recall_weighted': float(recall_weighted),
        'f1_weighted': float(f1_weighted),
    }
    
    summary_path = args.output_dir / 'evaluation_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"✓ Summary saved to {summary_path}")
    
    # Save full classification report (only for classes present in test set)
    logger.info("Generating classification report...")
    unique_labels = sorted(set(all_true_labels + all_predictions))
    target_names = [idx_to_label[i] for i in unique_labels]
    report = classification_report(
        all_true_labels, all_predictions,
        labels=unique_labels,
        target_names=target_names,
        zero_division=0
    )
    
    report_path = args.output_dir / 'classification_report.txt'
    with open(report_path, 'w') as f:
        f.write(report)
    logger.info(f"✓ Full report saved to {report_path}")
    
    # Save confusion matrix
    logger.info("Computing confusion matrix...")
    cm = confusion_matrix(all_true_labels, all_predictions)
    cm_path = args.output_dir / 'confusion_matrix.npy'
    np.save(cm_path, cm)
    logger.info(f"✓ Confusion matrix saved to {cm_path}")
    
    logger.info("")
    logger.info("="*80)
    logger.info("Evaluation completed successfully!")
    logger.info("="*80)
    logger.info(f"Results saved to: {args.output_dir}")
    logger.info(f"Total time: {eval_elapsed:.1f}s")
    logger.info(f"Throughput: {len(test_data)/eval_elapsed:.2f} videos/sec")


if __name__ == "__main__":
    main()
