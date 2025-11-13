# Dataset Adapters for V-JEPA 2 Action-Conditioned Training

This guide explains how to use robotics datasets with the action-conditioned V-JEPA 2 training pipeline.

## Overview

V-JEPA 2 MLX provides dataset adapters for multiple robotics dataset formats:

### LeRobot Dataset Adapter
Bridges HuggingFace's LeRobot dataset format (v3.0) with V-JEPA 2. This allows you to:
- Train on any LeRobot dataset from the Hub
- Use local dataset folders recorded with LeRobot
- Leverage LeRobot's standardized format and tools
- Stream datasets from Hub or load from disk

### DROID Dataset Adapter
Supports the DROID robotics dataset format with:
- Multiple camera views (wrist, left, right)
- H5PY trajectory files with robot states
- MP4 video recordings
- Automatic action delta computation
- Optional camera frame transformation

## Installation

### Prerequisites

```bash
# Install MLX and vjepa2-mlx base package
pip install -e .
```

### Dataset-Specific Dependencies

Choose the adapters you need:

```bash
# For LeRobot datasets (HuggingFace Hub)
pip install -e ".[lerobot]"
# OR: pip install -r requirements-lerobot.txt

# For DROID datasets
pip install -e ".[droid]"
# OR: pip install -r requirements-droid.txt

# For all dataset formats
pip install -e ".[datasets]"

# Optional: For recording your own LeRobot datasets
pip install lerobot[record]
```

## Quick Start

### LeRobot Datasets

#### 1. Using Existing LeRobot Datasets from Hub

Browse available datasets on the Hub: https://huggingface.co/datasets?other=LeRobot

```bash
python train_action_universal.py \
    --dataset-type lerobot \
    --repo-id lerobot/pusht \
    --camera-views observation.images.top \
    --num-frames 16 \
    --batch-size 4 \
    --output-dir output_lerobot_pusht
```

#### 2. Recording and Using Local Datasets

Record a dataset using LeRobot CLI (saves to local folder):

```bash
lerobot-record \
    --robot.type=so101_follower \
    --robot.port=/dev/tty.usbmodem585A0076841 \
    --robot.cameras="{ front: {type: opencv, index: 0, width: 1920, height: 1080, fps: 30}}" \
    --dataset.repo_id=my-robot-dataset \
    --dataset.root=./data \
    --dataset.num_episodes=100 \
    --dataset.single_task="Pick and place"
```

Then train on your local dataset folder:

```bash
python train_action_universal.py \
    --dataset-type lerobot \
    --repo-id ./data/my-robot-dataset \
    --camera-views observation.images.front \
    --num-frames 16 \
    --batch-size 4
```

**Note**: The adapter automatically detects whether `--repo-id` is a HuggingFace Hub repository or a local folder path.

### DROID Datasets

The DROID dataset uses H5PY trajectory files with MP4 videos.

```bash
python train_action_universal.py \
    --dataset-type droid \
    --train-file data/droid/train_trajectories.txt \
    --data-dir data/droid \
    --camera-views left_mp4_path right_mp4_path \
    --num-frames 16 \
    --batch-size 4 \
    --camera-frame \
    --output-dir output_droid
```

**Dataset Structure**:
```
data/droid/
├── train_trajectories.txt  # List of trajectory paths
├── val_trajectories.txt    # Optional validation set
└── trajectories/
    ├── traj_001/
    │   ├── trajectory.h5   # Robot states, extrinsics
    │   ├── metadata.json   # Camera view mappings
    │   └── recordings/MP4/
    │       ├── left_camera.mp4
    │       └── right_camera.mp4
    └── traj_002/
        └── ...
```

## Detailed Documentation

### LeRobot Dataset Adapter

### Basic Usage

```python
from vjepa2_mlx.adapters import LeRobotVideoDataset

# Load from HuggingFace Hub
dataset = LeRobotVideoDataset(
    repo_id="lerobot/pusht",
    camera_keys=["observation.images.top"],
    num_frames=16,
    frameskip=2,
    training=True,
)

# OR load from local folder
dataset = LeRobotVideoDataset(
    repo_id="./data/my-robot-dataset",  # Local path
    camera_keys=["observation.images.front"],
    num_frames=16,
    frameskip=2,
    training=True,
)

# Get a sample
frames, actions, states = dataset[0]
print(f"Frames: {frames.shape}")   # (T, H, W, C)
print(f"Actions: {actions.shape}") # (T-1, action_dim)
print(f"States: {states.shape}")   # (T, state_dim)
```

### Advanced Usage with Multiple Cameras

```python
from vjepa2_mlx.adapters import MultiCameraLeRobotVideoDataset

# Support multiple cameras and extrinsics
dataset = MultiCameraLeRobotVideoDataset(
    repo_id="your-user/your-dataset",
    camera_keys=[
        "observation.images.front",
        "observation.images.wrist"
    ],
    use_extrinsics=True,
    extrinsics_keys={
        "observation.images.front": "observation.camera_extrinsics.front"
    },
    num_frames=16,
    training=True,
)

frames, actions, states, extrinsics = dataset[0]
```

### Creating Train/Val Splits

```python
from vjepa2_mlx.adapters import create_lerobot_dataloaders

# Automatic train/val split by episode
train_dataset, val_dataset = create_lerobot_dataloaders(
    repo_id="lerobot/pusht",
    batch_size=8,
    num_frames=16,
    train_episodes=list(range(0, 80)),  # Episodes 0-79 for training
    val_episodes=list(range(80, 100)),  # Episodes 80-99 for validation
    camera_keys=["observation.images.top"],
)
```

## Dataset Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `repo_id` | HuggingFace Hub repository ID | Required |
| `camera_keys` | List of camera observation keys | Auto-detect |
| `num_frames` | Frames per sequence | 16 |
| `frameskip` | Skip between frames (temporal subsampling) | 1 |
| `state_key` | Key for robot state | "observation.state" |
| `action_key` | Key for actions | "action" |
| `use_delta_actions` | Compute actions as state differences | False |
| `episodes` | List of episode indices to use | None (all) |
| `training` | Enable data augmentation | True |

### Understanding Camera Keys

LeRobot datasets use a hierarchical naming scheme:

```python
# Common camera key patterns
"observation.images.top"          # Top-down camera
"observation.images.front"        # Front camera
"observation.images.wrist"        # Wrist/gripper camera
"observation.images.exterior_1"   # External camera 1
```

To find available cameras in a dataset:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("lerobot/pusht")
print(dataset.meta.camera_keys)
```

### State and Action Keys

LeRobot datasets typically provide:

```python
# State observations
"observation.state"              # Joint positions + gripper
"observation.state.joint_position"
"observation.state.cartesian_position"
"observation.state.gripper_position"

# Actions
"action"                         # Default action
"action.joint_position"
"action.cartesian_position"
"action.gripper_position"
```

## Training Examples

### Example 1: PushT Dataset (2D Pushing Task)

```bash
python train_droid_action.py \
    --dataset-type lerobot \
    --repo-id lerobot/pusht \
    --camera-views observation.images.top \
    --num-frames 16 \
    --resolution 96 \
    --batch-size 8 \
    --num-epochs 100 \
    --lr 1e-4 \
    --output-dir output_pusht
```

### Example 2: ALOHA Dataset (Bimanual Manipulation)

```bash
python train_droid_action.py \
    --dataset-type lerobot \
    --repo-id lerobot/aloha_sim_insertion_human \
    --camera-views observation.images.top observation.images.wrist \
    --num-frames 20 \
    --resolution 224 \
    --batch-size 4 \
    --use-delta-actions \
    --output-dir output_aloha
```

### Example 3: Custom Recorded Dataset

```bash
# After recording with lerobot-record
python train_droid_action.py \
    --dataset-type lerobot \
    --repo-id ${HF_USER}/my-robot-tasks \
    --camera-views observation.images.front \
    --train-episodes 0 10 20 30 40 \
    --val-episodes 5 15 25 35 45 \
    --num-frames 16 \
    --batch-size 4 \
    --use-wandb \
    --wandb-project my-robot-project
```

## Converting DROID to LeRobot Format

If you have DROID dataset, you can convert it to LeRobot format:

```bash
# Use LeRobot's DROID conversion script
python examples/port_datasets/port_droid.py \
    --raw-dir /path/to/droid/1.0.1 \
    --repo-id ${HF_USER}/droid-lerobot \
    --push-to-hub
```

Then train on the converted dataset:

```bash
python train_droid_action.py \
    --dataset-type lerobot \
    --repo-id ${HF_USER}/droid-lerobot \
    --camera-views observation.images.exterior_1_left \
    --num-frames 16 \
    --use-extrinsics
```

## Adapter Features

### Automatic Frame Extraction

The adapter automatically:
- Extracts frames from LeRobot's parquet + video format
- Handles different frame storage methods (images vs videos)
- Resamples to target FPS if needed
- Manages episode boundaries

### Action Computation

Two modes for actions:

1. **Use Provided Actions** (default):
```python
dataset = LeRobotVideoDataset(
    repo_id="...",
    action_key="action",
    use_delta_actions=False,
)
```

2. **Compute from State Differences**:
```python
dataset = LeRobotVideoDataset(
    repo_id="...",
    use_delta_actions=True,  # Compute as state[t+1] - state[t]
)
```

### Data Augmentation

When `training=True`, applies:
- Random horizontal flips
- Random crops with resize
- Color jittering (if transforms provided)

### Episode Filtering

Automatically filters episodes that are too short:

```python
# Only uses episodes with enough frames
dataset = LeRobotVideoDataset(
    repo_id="...",
    num_frames=16,
    frameskip=2,
    # Episodes must have at least (16-1)*2+1 = 31 frames
)
```

## Streaming Datasets

For large datasets, use LeRobot's streaming mode:

```python
from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset

# Stream without downloading
streaming_dataset = StreamingLeRobotDataset("lerobot/large-dataset")

# Wrap with adapter
# Note: Streaming mode has some limitations with random access
```

## Troubleshooting

### Import Error: LeRobot Not Found

```bash
pip install lerobot
```

### Camera Key Not Found

```python
# List available cameras
from lerobot.datasets.lerobot_dataset import LeRobotDataset
dataset = LeRobotDataset("repo-id")
print(dataset.meta.camera_keys)
```

### Episodes Too Short

Reduce `num_frames` or `frameskip`:

```python
dataset = LeRobotVideoDataset(
    repo_id="...",
    num_frames=8,      # Reduced from 16
    frameskip=1,       # Reduced from 2
)
```

### Memory Issues

- Reduce `batch_size`
- Use fewer `num_frames`
- Lower `resolution`
- Stream data instead of caching

### Action/State Dimension Mismatch

Check your state and action keys:

```python
sample = dataset.dataset[0]
print(f"State shape: {sample['observation.state'].shape}")
print(f"Action shape: {sample['action'].shape}")
```

## Best Practices

1. **Start Small**: Test with a subset of episodes first
2. **Validate Keys**: Check camera, state, and action keys before full training
3. **Monitor FPS**: Ensure dataset FPS matches your requirements
4. **Episode Selection**: Use specific episodes for reproducible splits
5. **Augmentation**: Enable for training, disable for validation
6. **Documentation**: Each LeRobot dataset has a README with key information

## DROID Dataset Adapter

### Basic Usage

```python
from vjepa2_mlx.datasets import DROIDVideoDataset

dataset = DROIDVideoDataset(
    data_path="data/droid/train_trajectories.txt",
    camera_views=["left_mp4_path", "right_mp4_path"],
    frames_per_clip=16,
    fps=5,
    frameskip=2,
    camera_frame=False,
)

# Get a sample
frames, actions, states, extrinsics, indices = dataset[0]
print(f"Frames: {frames.shape}")      # (T, H, W, C)
print(f"Actions: {actions.shape}")    # (T-1, 7) - delta actions
print(f"States: {states.shape}")      # (T, 7) - cartesian + gripper
print(f"Extrinsics: {extrinsics.shape}")  # (T, 7)
```

### Camera Frame Transformation

Transform robot states from world frame to camera frame:

```python
dataset = DROIDVideoDataset(
    data_path="data/droid/train_trajectories.txt",
    camera_frame=True,  # Transform to camera frame
)
```

This is useful when the predictor should learn actions relative to the camera's viewpoint.

### Creating Dataloaders

```python
from vjepa2_mlx.datasets import create_droid_dataloaders

# With validation split
train_dataset, val_dataset = create_droid_dataloaders(
    train_file="data/droid/train_trajectories.txt",
    val_file="data/droid/val_trajectories.txt",
    batch_size=4,
    frames_per_clip=16,
    fps=5,
    frameskip=2,
    camera_views=["left_mp4_path", "right_mp4_path"],
    camera_frame=False,
)

# Training only (no validation)
train_dataset = create_droid_dataloaders(
    train_file="data/droid/train_trajectories.txt",
    batch_size=4,
)
```

### Action Computation

DROID adapter automatically computes action deltas from absolute robot states:

- **Position delta**: `xyz[t+1] - xyz[t]`
- **Rotation delta**: Euler angle difference between consecutive frames
- **Gripper delta**: Change in gripper openness

Actions are 7-dimensional: `[dx, dy, dz, droll, dpitch, dyaw, dgripper]`

## Resources

### LeRobot
- [LeRobot Documentation](https://huggingface.co/docs/lerobot)
- [LeRobot Dataset v3.0 Guide](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3)
- [Recording Datasets](https://huggingface.co/docs/lerobot/en/il_robots#record-a-dataset)
- [LeRobot Datasets on Hub](https://huggingface.co/datasets?other=LeRobot)
- [Porting Datasets](https://huggingface.co/docs/lerobot/en/porting_datasets_v3)

### DROID
- [DROID Dataset](https://droid-dataset.github.io/)
- [DROID Paper](https://arxiv.org/abs/2403.12945)

## Citation

```bibtex
@software{lerobot,
  title = {LeRobot: State-of-the-art AI for Real-World Robotics},
  author = {HuggingFace},
  year = {2024},
  url = {https://github.com/huggingface/lerobot}
}
```
