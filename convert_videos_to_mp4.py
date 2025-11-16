#!/usr/bin/env python3
"""Convert example WebM videos to MP4 for better browser compatibility."""
import subprocess
from pathlib import Path
import json

examples_dir = Path('notebooks/examples')

# Load selected samples
with open(examples_dir / 'selected_samples.json', 'r') as f:
    selected_samples = json.load(f)

print("Converting WebM videos to MP4...")

for sample in selected_samples:
    video_id = sample['video_id']
    webm_path = examples_dir / f'{video_id}.webm'
    mp4_path = examples_dir / f'{video_id}.mp4'
    
    if webm_path.exists():
        print(f"Converting {video_id}.webm to MP4...")
        try:
            # Use ffmpeg to convert (handle videos without audio and odd dimensions)
            subprocess.run([
                'ffmpeg', '-i', str(webm_path),
                '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',  # Ensure dimensions are divisible by 2
                '-c:v', 'libx264',  # H.264 codec
                '-preset', 'fast',
                '-crf', '23',
                '-an',  # Remove audio track (some videos don't have audio)
                '-y',  # Overwrite output file
                str(mp4_path)
            ], check=True, capture_output=True)
            print(f"✓ Created {video_id}.mp4")
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to convert {video_id}.webm")
            if e.stderr:
                print(f"   Error: {e.stderr.decode()}")
    else:
        print(f"✗ {video_id}.webm not found")

print("\nConversion complete!")
