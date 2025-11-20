#!/usr/bin/env python3
"""
Example script demonstrating the LeRobot dataset adapter.

This shows how to:
1. Load a LeRobot dataset
2. Access samples
3. Create train/val splits
4. Use with V-JEPA 2 training
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(PROJECT_ROOT))

from vjepa2_mlx.adapters import (
    LeRobotVideoDataset,
    MultiCameraLeRobotVideoDataset,
    create_lerobot_dataloaders,
    LEROBOT_AVAILABLE,
)


def example_basic_usage():
    """Example 1: Basic LeRobot dataset usage."""
    print("=" * 80)
    print("Example 1: Basic LeRobot Dataset Usage")
    print("=" * 80)
    
    if not LEROBOT_AVAILABLE:
        print("LeRobot not installed. Install with: pip install lerobot")
        return
    
    # Load dataset
    dataset = LeRobotVideoDataset(
        repo_id="lerobot/pusht",
        camera_keys=["observation.images.top"],
        num_frames=8,  # Use fewer frames for demo
        frameskip=2,
        training=True,
    )
    
    print(f"Dataset loaded: {len(dataset)} sequences")
    print(f"Dataset FPS: {dataset.dataset.fps}")
    print(f"Camera keys: {dataset.camera_keys}")
    
    # Get a sample
    sample = dataset[0]
    if sample is not None:
        frames, actions, states = sample
        print(f"\nSample shapes:")
        print(f"  Frames: {frames.shape}")   # (T, H, W, C)
        print(f"  Actions: {actions.shape}") # (T-1, action_dim)
        print(f"  States: {states.shape}")   # (T, state_dim)
    
    print("\n✓ Basic usage example complete\n")


def example_multi_camera():
    """Example 2: Multi-camera dataset with extrinsics."""
    print("=" * 80)
    print("Example 2: Multi-Camera Dataset")
    print("=" * 80)
    
    if not LEROBOT_AVAILABLE:
        print("LeRobot not installed. Install with: pip install lerobot")
        return
    
    try:
        # Try to load a multi-camera dataset
        dataset = MultiCameraLeRobotVideoDataset(
            repo_id="lerobot/aloha_sim_insertion_human",
            camera_keys=["observation.images.top"],
            num_frames=8,
            use_extrinsics=False,  # ALOHA sim may not have extrinsics
            training=True,
        )
        
        print(f"Dataset loaded: {len(dataset)} sequences")
        print(f"Cameras: {dataset.camera_keys}")
        
        # Get a sample
        sample = dataset[0]
        if sample is not None:
            frames, actions, states, extrinsics = sample
            print(f"\nSample shapes:")
            print(f"  Frames: {frames.shape}")
            print(f"  Actions: {actions.shape}")
            print(f"  States: {states.shape}")
            print(f"  Extrinsics: {extrinsics.shape if extrinsics is not None else 'None'}")
        
        print("\n✓ Multi-camera example complete\n")
    except Exception as e:
        print(f"Note: {e}")
        print("This example requires specific dataset features.\n")


def example_train_val_split():
    """Example 3: Creating train/val splits."""
    print("=" * 80)
    print("Example 3: Train/Val Split")
    print("=" * 80)
    
    if not LEROBOT_AVAILABLE:
        print("LeRobot not installed. Install with: pip install lerobot")
        return
    
    # Create datasets with episode splits
    train_dataset, val_dataset = create_lerobot_dataloaders(
        repo_id="lerobot/pusht",
        batch_size=4,
        num_frames=8,
        train_episodes=list(range(0, 80)),  # First 80 episodes for training
        val_episodes=list(range(80, 100)),  # Last 20 for validation
        camera_keys=["observation.images.top"],
    )
    
    print(f"Train dataset: {len(train_dataset)} sequences")
    if val_dataset:
        print(f"Val dataset: {len(val_dataset)} sequences")
    
    # Get train sample
    train_sample = train_dataset[0]
    if train_sample is not None:
        frames, actions, states = train_sample
        print(f"\nTrain sample shapes:")
        print(f"  Frames: {frames.shape}")
        print(f"  Actions: {actions.shape}")
        print(f"  States: {states.shape}")
    
    # Get val sample
    if val_dataset:
        val_sample = val_dataset[0]
        if val_sample is not None:
            frames, actions, states = val_sample
            print(f"\nVal sample shapes:")
            print(f"  Frames: {frames.shape}")
            print(f"  Actions: {actions.shape}")
            print(f"  States: {states.shape}")
    
    print("\n✓ Train/val split example complete\n")


def example_inspect_dataset():
    """Example 4: Inspecting dataset features."""
    print("=" * 80)
    print("Example 4: Inspecting Dataset Features")
    print("=" * 80)
    
    if not LEROBOT_AVAILABLE:
        print("LeRobot not installed. Install with: pip install lerobot")
        return
    
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    
    # Load raw LeRobot dataset
    dataset = LeRobotDataset("lerobot/pusht")
    
    print(f"Repository ID: {dataset.repo_id}")
    print(f"Robot type: {dataset.meta.robot_type}")
    print(f"FPS: {dataset.fps}")
    print(f"Total episodes: {dataset.num_episodes}")
    print(f"Total frames: {dataset.num_frames}")
    
    print(f"\nAvailable features:")
    for key, feature in dataset.features.items():
        print(f"  {key}: {feature}")
    
    print(f"\nCamera keys: {dataset.meta.camera_keys}")
    print(f"Video keys: {dataset.meta.video_keys}")
    
    # Get a sample to see data format
    sample = dataset[0]
    print(f"\nSample keys: {list(sample.keys())}")
    print(f"State shape: {sample['observation.state'].shape}")
    print(f"Action shape: {sample['action'].shape}")
    
    print("\n✓ Dataset inspection complete\n")


def main():
    """Run all examples."""
    print("\n" + "=" * 80)
    print("LeRobot Dataset Adapter Examples")
    print("=" * 80 + "\n")
    
    if not LEROBOT_AVAILABLE:
        print("ERROR: LeRobot is not installed.")
        print("Please install it with: pip install lerobot")
        print("\nFor recording datasets, install with: pip install lerobot[record]")
        return
    
    try:
        # Run examples
        example_basic_usage()
        example_multi_camera()
        example_train_val_split()
        example_inspect_dataset()
        
        print("=" * 80)
        print("All examples completed successfully!")
        print("=" * 80)
        print("\nNext steps:")
        print("1. Browse datasets: https://huggingface.co/datasets?other=LeRobot")
        print("2. Record your own: lerobot-record --help")
        print("3. Train V-JEPA 2: python train_droid_action.py --dataset-type lerobot --repo-id lerobot/pusht")
        print("\nSee docs/LEROBOT_ADAPTER.md for more information.")
        
    except Exception as e:
        print(f"\nError running examples: {e}")
        print("Make sure you have internet connection to download datasets.")


if __name__ == "__main__":
    main()
