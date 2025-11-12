#!/bin/bash
# Docker test runner for vjepa2-mlx
# This script helps run tests in a Docker container that matches the CI environment

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    print_error "Docker is not installed. Please install Docker first."
    exit 1
fi

# Check if docker-compose is installed
if ! command -v docker-compose &> /dev/null; then
    print_warn "docker-compose is not installed. Using 'docker compose' instead."
    DOCKER_COMPOSE="docker compose"
else
    DOCKER_COMPOSE="docker-compose"
fi

# Parse command line arguments
COMMAND=${1:-test}

case $COMMAND in
    build)
        print_info "Building Docker image..."
        $DOCKER_COMPOSE build
        print_info "✓ Build complete!"
        ;;
    
    test)
        print_info "Running tests in Docker container..."
        $DOCKER_COMPOSE run --rm vjepa2-mlx-test
        ;;
    
    test-specific)
        if [ -z "$2" ]; then
            print_error "Please specify a test file or test function"
            echo "Usage: $0 test-specific tests/test_model_comparison.py::test_model_output_similarity"
            exit 1
        fi
        print_info "Running specific test: $2"
        $DOCKER_COMPOSE run --rm vjepa2-mlx-test pytest "$2" -v -s
        ;;
    
    shell)
        print_info "Opening shell in Docker container..."
        $DOCKER_COMPOSE run --rm vjepa2-mlx-test /bin/bash
        ;;
    
    clean)
        print_info "Cleaning up Docker containers and images..."
        $DOCKER_COMPOSE down
        docker rmi vjepa2-mlx:test 2>/dev/null || true
        print_info "✓ Cleanup complete!"
        ;;
    
    rebuild)
        print_info "Rebuilding Docker image from scratch..."
        $DOCKER_COMPOSE down
        docker rmi vjepa2-mlx:test 2>/dev/null || true
        $DOCKER_COMPOSE build --no-cache
        print_info "✓ Rebuild complete!"
        ;;
    
    logs)
        print_info "Showing container logs..."
        $DOCKER_COMPOSE logs -f
        ;;
    
    help|--help|-h)
        echo "Docker Test Runner for vjepa2-mlx"
        echo ""
        echo "Usage: $0 [COMMAND]"
        echo ""
        echo "Commands:"
        echo "  build           Build the Docker image"
        echo "  test            Run all tests (default)"
        echo "  test-specific   Run a specific test file or function"
        echo "                  Example: $0 test-specific tests/test_model_comparison.py::test_model_output_similarity"
        echo "  shell           Open a bash shell in the container"
        echo "  clean           Remove Docker containers and images"
        echo "  rebuild         Rebuild the Docker image from scratch"
        echo "  logs            Show container logs"
        echo "  help            Show this help message"
        echo ""
        echo "Examples:"
        echo "  $0 build                    # Build the image"
        echo "  $0 test                     # Run all tests"
        echo "  $0 shell                    # Get a shell for debugging"
        echo "  $0 test-specific tests/test_model_comparison.py"
        ;;
    
    *)
        print_error "Unknown command: $COMMAND"
        echo "Run '$0 help' for usage information"
        exit 1
        ;;
esac
