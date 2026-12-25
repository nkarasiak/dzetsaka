"""Unit tests for results explorer dock."""

import pytest

# Check if real QGIS environment is available (not just the stub package)
try:
    from qgis.core import QgsApplication  # noqa: F401
    from qgis.PyQt.QtCore import QSettings  # noqa: F401

    QGIS_AVAILABLE = True
except (ImportError, AttributeError):
    QGIS_AVAILABLE = False

pytestmark = [
    pytest.mark.skipif(not QGIS_AVAILABLE, reason="Full QGIS environment not available"),
    pytest.mark.usefixtures("qgis_app"),
]


@pytest.mark.qgis
def test_results_explorer_import():
    """Test that ResultsExplorerDock can be imported."""
    from dzetsaka.ui.results_explorer_dock import ResultsExplorerDock, open_results_explorer

    assert ResultsExplorerDock is not None
    assert open_results_explorer is not None


@pytest.mark.qgis
def test_results_explorer_dock_creation():
    """Test creating results explorer dock with minimal data."""

    from dzetsaka.ui.results_explorer_dock import ResultsExplorerDock

    result_data = {
        "algorithm": "Random Forest",
        "runtime_seconds": 42.5,
        "output_path": "/path/to/output.tif",
        "input_path": "/path/to/input.tif",
        "timestamp": "2024-01-01 12:00:00",
        "class_counts": {},
    }

    dock = ResultsExplorerDock(result_data, parent=None, iface=None)
    assert dock.windowTitle() == "Classification Results"
    assert dock.result == result_data
