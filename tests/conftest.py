"""
Pytest configuration and shared fixtures.
"""

import pytest
import logging
import sys
from pathlib import Path

# Configure logging for tests
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def pytest_configure(config):
    """Pytest configuration hook."""
    # Add project root to path
    project_root = Path(__file__).parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))


def pytest_collection_modifyitems(config, items):
    """Mark tests that require model weights."""
    for item in items:
        if "model_weights" in item.fixturenames or "torch_model" in item.fixturenames:
            item.add_marker(pytest.mark.requires_weights)
        if "torch_model" in item.fixturenames:
            item.add_marker(pytest.mark.requires_torch)


@pytest.fixture(scope="session")
def project_root():
    """Get project root directory."""
    return Path(__file__).parent.parent
