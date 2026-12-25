"""Unit tests for UI integration enhancements.

Tests for:
- Training Data Quality Checker integration
- Batch Classification menu integration
- Theme support application
- Keyboard shortcuts

Author:
    Nicolas Karasiak
"""

import sys
from unittest.mock import MagicMock, Mock, patch

import pytest

pytest.importorskip("qgis")
qgis_mod = sys.modules.get("qgis")
qgis_core = pytest.importorskip("qgis.core")
qtcore = pytest.importorskip("qgis.PyQt.QtCore")
qtwidgets = pytest.importorskip("qgis.PyQt.QtWidgets")
if not getattr(qgis_mod, "__file__", None):
    pytest.skip("Real QGIS package is unavailable", allow_module_level=True)
if not getattr(qgis_core, "QgsApplication", None):
    pytest.skip("Real QGIS core API is unavailable", allow_module_level=True)
if not getattr(qtcore, "QSettings", None) or not getattr(qtwidgets, "QApplication", None):
    pytest.skip("Real QGIS Qt bindings are unavailable", allow_module_level=True)


# Test fixtures
@pytest.fixture
def mock_qgis_interface():
    """Mock QGIS interface for testing."""
    iface = MagicMock()
    iface.mainWindow.return_value = MagicMock()
    iface.messageBar.return_value = MagicMock()
    return iface


@pytest.fixture
def mock_plugin():
    """Mock plugin instance for testing."""
    plugin = MagicMock()
    plugin.iface = MagicMock()
    plugin.tr = lambda text: text
    plugin.get_icon_path = Mock(return_value="test_icon.png")
    return plugin


class TestQualityCheckerIntegration:
    """Test Training Data Quality Checker integration."""

    def test_quality_checker_button_exists_in_quick_panel(self):
        """Test that quality checker button exists in QuickClassificationPanel."""
        pytest.importorskip("qgis.PyQt.QtWidgets")
        from dzetsaka.ui.classification_workflow_ui import QuickClassificationPanel

        panel = QuickClassificationPanel()
        assert hasattr(panel, "checkQualityBtn"), "QuickClassificationPanel should have checkQualityBtn"
        assert "Check training data" in panel.checkQualityBtn.text()

    def test_quality_checker_handler_method_exists(self):
        """Test that quality checker handler methods exist."""
        pytest.importorskip("qgis.PyQt.QtWidgets")
        from dzetsaka.ui.classification_workflow_ui import QuickClassificationPanel

        quick_panel = QuickClassificationPanel()
        assert hasattr(quick_panel, "_check_data_quality"), (
            "QuickClassificationPanel should have _check_data_quality method"
        )

    @patch("dzetsaka.ui.classification_workflow_ui.TrainingDataQualityChecker")
    def test_quality_checker_opens_with_correct_params(self, mock_checker_class):
        """Test that quality checker is opened with correct parameters."""
        pytest.importorskip("qgis.PyQt.QtWidgets")
        from dzetsaka.ui.classification_workflow_ui import QuickClassificationPanel

        panel = QuickClassificationPanel()
        panel._vector_combo = Mock()
        panel._get_vector_path = Mock(return_value="/path/to/vector.shp")
        panel.classFieldCombo.currentText = Mock(return_value="class")

        # Simulate button click
        panel._check_data_quality()

        # Verify dialog was created with correct parameters
        mock_checker_class.assert_called_once()
        call_kwargs = mock_checker_class.call_args[1]
        assert call_kwargs["vector_path"] == "/path/to/vector.shp"
        assert call_kwargs["class_field"] == "class"


class TestBatchClassificationIntegration:
    """Test Batch Classification menu integration."""

    def test_batch_classification_menu_item_added(self, mock_plugin):
        """Test that batch classification menu item is added."""
        pytest.importorskip("qgis.PyQt.QtWidgets")
        from dzetsaka.qgis.ui_init import init_gui

        # Mock the add_action method to track calls
        mock_plugin.add_action = Mock()

        with patch("dzetsaka.qgis.ui_init.QgsApplication"), patch("dzetsaka.qgis.ui_init.QAction"):
            init_gui(mock_plugin)

        # Verify add_action was called for batch classification
        calls = mock_plugin.add_action.call_args_list
        batch_call = [c for c in calls if "Batch Classification" in str(c)]
        assert len(batch_call) > 0, "Batch Classification menu item should be added"

    def test_open_batch_classification_method_exists(self, mock_plugin):
        """Test that open_batch_classification method exists in plugin."""
        pytest.importorskip("qgis.PyQt.QtWidgets")
        from dzetsaka.qgis.plugin_runtime import DzetsakaGUI

        # Check method exists
        assert hasattr(DzetsakaGUI, "open_batch_classification"), "Plugin should have open_batch_classification method"

    @patch("dzetsaka.ui.batch_classification_dialog.BatchClassificationDialog")
    def test_batch_classification_dialog_opens(self, mock_dialog_class, mock_plugin):
        """Test that batch classification dialog opens correctly."""
        pytest.importorskip("qgis.PyQt.QtWidgets")

        # Import after qgis is available
        from dzetsaka.qgis.plugin_runtime import DzetsakaGUI

        plugin = DzetsakaGUI(mock_plugin.iface)
        plugin.iface.mainWindow.return_value = None
        plugin.open_batch_classification()

        # Opening it again shows the same window, so a batch in progress is not lost
        plugin.open_batch_classification()
        mock_dialog_class.assert_called_once()
        assert mock_dialog_class.return_value.show.call_count == 2


class TestThemeSupportIntegration:
    """Test theme support application to dialogs."""

    def test_quality_checker_inherits_theme_aware(self):
        """Test that TrainingDataQualityChecker inherits from ThemeAwareWidget."""
        pytest.importorskip("qgis.PyQt.QtWidgets")
        from dzetsaka.ui.theme_support import ThemeAwareWidget
        from dzetsaka.ui.training_data_quality_checker import TrainingDataQualityChecker

        assert issubclass(TrainingDataQualityChecker, ThemeAwareWidget), (
            "TrainingDataQualityChecker should inherit from ThemeAwareWidget"
        )


class TestKeyboardShortcuts:
    """Test keyboard shortcuts integration."""

    def test_quick_panel_shortcuts_setup_method_exists(self):
        """Test that QuickClassificationPanel has shortcuts setup method."""
        pytest.importorskip("qgis.PyQt.QtWidgets")
        from dzetsaka.ui.classification_workflow_ui import QuickClassificationPanel

        panel = QuickClassificationPanel()
        assert hasattr(panel, "_setup_shortcuts"), "QuickClassificationPanel should have _setup_shortcuts method"

    def test_quality_check_shortcut_tooltip_updated(self):
        """Test that quality check button tooltip mentions keyboard shortcut."""
        pytest.importorskip("qgis.PyQt.QtWidgets")
        from dzetsaka.ui.classification_workflow_ui import QuickClassificationPanel

        panel = QuickClassificationPanel()

        if hasattr(panel, "checkQualityBtn"):
            tooltip = panel.checkQualityBtn.toolTip()
            assert "Ctrl+Shift+Q" in tooltip or "shortcut" in tooltip.lower(), (
                "Quality check button tooltip should mention keyboard shortcut"
            )

    def test_run_button_shortcut_tooltip_updated(self):
        """Test that run button tooltip mentions keyboard shortcut."""
        pytest.importorskip("qgis.PyQt.QtWidgets")
        from dzetsaka.ui.classification_workflow_ui import QuickClassificationPanel

        panel = QuickClassificationPanel()

        if hasattr(panel, "runButton"):
            tooltip = panel.runButton.toolTip()
            assert "Ctrl+Return" in tooltip or "shortcut" in tooltip.lower(), (
                "Run button tooltip should mention keyboard shortcut"
            )


# Widgets need a running application
pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("qgis_app")]
