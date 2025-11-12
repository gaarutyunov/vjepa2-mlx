# Dockerfile for local testing of vjepa2-mlx
# Matches the GitHub Actions Ubuntu environment

FROM ubuntu:22.04

# Set non-interactive mode for apt
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies and Python 3.11
RUN apt-get update && apt-get install -y \
    git \
    cmake \
    ninja-build \
    build-essential \
    libblas-dev \
    liblapack-dev \
    liblapacke-dev \
    libopenblas-dev \
    gfortran \
    python3.11 \
    python3.11-dev \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.11 as default python3
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Upgrade pip
RUN python3 -m pip install --upgrade pip setuptools wheel

# Set working directory
WORKDIR /workspace

# Clone and build MLX from source
RUN git clone https://github.com/ml-explore/mlx.git /tmp/mlx && \
    cd /tmp/mlx && \
    pip install . && \
    cd / && \
    rm -rf /tmp/mlx

# Copy requirements files
COPY requirements.txt requirements-test.txt ./

# Install Python dependencies
RUN pip install -r requirements.txt && \
    pip install -r requirements-test.txt

# Clone and install vjepa2 repository
RUN git clone https://github.com/facebookresearch/vjepa2.git /tmp/vjepa2 && \
    cd /tmp/vjepa2 && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    sed -i 's/decord/decord2/' requirements.txt && \
    pip install -e . && \
    cd /

# Copy the entire project
COPY . .

# Install vjepa2-mlx in editable mode
RUN pip install -e .

# Create directory for model weights (shared with training)
RUN mkdir -p weights

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTEST_ADDOPTS="-v --tb=short"

# Default command: run tests
CMD ["pytest", "tests/test_model_comparison.py", "-v", "-s"]
