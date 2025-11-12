# Docker Testing Guide

This directory contains Docker configuration for local testing that matches the GitHub Actions CI environment.

## Quick Start

### Build and Run Tests

```bash
# Build the Docker image
./scripts/docker_test.sh build

# Run all tests
./scripts/docker_test.sh test

# Or use docker-compose directly
docker-compose run --rm vjepa2-mlx-test
```

### Interactive Development

```bash
# Open a shell in the container
./scripts/docker_test.sh shell

# Inside the container, you can:
pytest tests/test_model_comparison.py -v
python -c "import mlx.core as mx; print(mx.__version__)"
```

## Available Commands

The `docker_test.sh` script provides several commands:

### `build`
Build the Docker image with all dependencies.

```bash
./scripts/docker_test.sh build
```

### `test`
Run all tests in the container.

```bash
./scripts/docker_test.sh test
```

### `test-specific`
Run a specific test file or test function.

```bash
# Run a specific test file
./scripts/docker_test.sh test-specific tests/test_model_comparison.py

# Run a specific test function
./scripts/docker_test.sh test-specific tests/test_model_comparison.py::test_model_output_similarity
```

### `shell`
Open an interactive bash shell in the container for debugging.

```bash
./scripts/docker_test.sh shell
```

### `clean`
Remove Docker containers and images.

```bash
./scripts/docker_test.sh clean
```

### `rebuild`
Rebuild the Docker image from scratch (no cache).

```bash
./scripts/docker_test.sh rebuild
```

## Docker Files

### `Dockerfile`
Main Dockerfile that:
- Uses Ubuntu 22.04 (matching GitHub Actions)
- Installs Python 3.11
- Builds MLX from source
- Installs PyTorch CPU version
- Clones and installs vjepa2 repository
- Installs all test dependencies

### `docker-compose.yml`
Docker Compose configuration that:
- Builds the container
- Mounts source code for development
- Caches pip packages
- Persists test weights between runs

### `.dockerignore`
Excludes unnecessary files from the Docker build context to speed up builds.

## Environment Matching

The Docker environment matches the GitHub Actions CI:

| Component | GitHub Actions | Docker |
|-----------|---------------|---------|
| OS | ubuntu-latest (22.04) | ubuntu:22.04 |
| Python | 3.11, 3.12 | 3.11 |
| MLX | Built from source | Built from source |
| PyTorch | CPU version | CPU version |
| Dependencies | From requirements.txt | From requirements.txt |

## Volumes and Caching

### Pip Cache
Pip packages are cached in a Docker volume to speed up subsequent builds:
```yaml
volumes:
  - pip-cache:/root/.cache/pip
```

### Model Weights
Model weights are persisted in the project root `weights/` directory and mounted into the container:
```yaml
volumes:
  - ./weights:/workspace/weights
```

This directory is shared with training scripts and avoids re-downloading large model files on every test run.

### Source Code
Your local source code is mounted into the container for development:
```yaml
volumes:
  - .:/workspace
```

This means changes to your code are immediately reflected in the container.

## Development Workflow

### Typical workflow:

1. **Build the image once:**
   ```bash
   ./scripts/docker_test.sh build
   ```

2. **Make changes to your code locally**

3. **Run tests to verify:**
   ```bash
   ./scripts/docker_test.sh test
   ```

4. **Debug if needed:**
   ```bash
   ./scripts/docker_test.sh shell
   # Inside container:
   pytest tests/test_model_comparison.py -v -s
   ```

5. **Clean up when done:**
   ```bash
   ./scripts/docker_test.sh clean
   ```

## Troubleshooting

### Build Failures

If the build fails, try rebuilding from scratch:
```bash
./scripts/docker_test.sh rebuild
```

### MLX Build Issues

MLX requires several system dependencies. If MLX fails to build, check that cmake and ninja-build are installed in the Dockerfile.

### Test Failures

To debug test failures, open a shell and run tests with verbose output:
```bash
./scripts/docker_test.sh shell
pytest tests/test_model_comparison.py -v -s --tb=long
```

### Disk Space

Docker images and containers can take significant disk space. To clean up:
```bash
# Clean up this project's containers
./scripts/docker_test.sh clean

# Clean up all Docker resources
docker system prune -a
```

## CI/CD Integration

The Docker setup exactly matches the GitHub Actions workflow defined in `.github/workflows/test.yml`. This means:

- If tests pass locally in Docker, they should pass in CI
- You can reproduce CI failures locally
- Development and CI environments are consistent

## Manual Docker Commands

If you prefer to use Docker commands directly:

### Build
```bash
docker build -t vjepa2-mlx:test .
```

### Run Tests
```bash
docker run --rm -v $(pwd):/workspace vjepa2-mlx:test pytest tests/test_model_comparison.py -v
```

### Interactive Shell
```bash
docker run --rm -it -v $(pwd):/workspace vjepa2-mlx:test /bin/bash
```

### With Docker Compose
```bash
# Build
docker-compose build

# Run tests
docker-compose run --rm vjepa2-mlx-test

# Shell
docker-compose run --rm vjepa2-mlx-test /bin/bash
```
