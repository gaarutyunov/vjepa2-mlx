#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from setuptools import setup, find_packages

NAME = "vjepa2-mlx"
VERSION = "0.0.1"
DESCRIPTION = "MLX implementation of V-JEPA 2 for Apple Silicon"
URL = "https://github.com/facebookresearch/vjepa2-mlx"


def get_requirements(filename="requirements.txt"):
    """Read requirements from a requirements file"""
    with open(filename) as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


if __name__ == "__main__":
    setup(
        name=NAME,
        version=VERSION,
        description=DESCRIPTION,
        url=URL,
        python_requires=">=3.11",
        packages=find_packages(where="src"),
        package_dir={"": "src"},
        install_requires=get_requirements(),
        extras_require={
            "dev": [
                "pytest>=7.4.0",
                "pytest-cov>=4.1.0",
                "black>=23.7.0",
                "isort>=5.12.0",
                "flake8>=6.1.0",
            ],
            "notebook": [
                "jupyter>=1.0.0",
                "matplotlib>=3.7.0",
                "ipywidgets>=8.1.0",
            ],
            "lerobot": get_requirements("requirements-lerobot.txt"),
            "droid": get_requirements("requirements-droid.txt"),
            "datasets": get_requirements("requirements-lerobot.txt") + get_requirements("requirements-droid.txt"),
        },
        entry_points={
            "console_scripts": [
                "vjepa2-mlx-train=vjepa2_mlx.train:main",
            ],
        },
    )
