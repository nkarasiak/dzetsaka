"""Tests for the helpers of the dashboard module that need no window."""

import sys
from unittest.mock import patch

import pytest

qtwidgets = pytest.importorskip("qgis.PyQt.QtWidgets")
if not getattr(qtwidgets, "__file__", None):  # other test files install a fake one
    pytest.skip("Real QGIS is unavailable", allow_module_level=True)

from dzetsaka.ui.classification_workflow_ui import _CLASSIFIER_META, check_dependency_availability  # noqa: E402


class TestCheckDependencyAvailability:
    """Tests for check_dependency_availability()."""

    def test_returns_dict(self):
        """Return value is a dict."""
        result = check_dependency_availability()
        assert isinstance(result, dict)

    def test_has_all_expected_keys(self):
        """All dependency keys are present."""
        result = check_dependency_availability()
        expected_keys = {"sklearn", "xgboost", "catboost", "optuna", "shap", "seaborn", "imblearn"}
        assert set(result.keys()) == expected_keys

    def test_values_are_bool(self):
        """Every value is a bool."""
        result = check_dependency_availability()
        for key, val in result.items():
            assert isinstance(val, bool), f"Key {key} has non-bool value {val!r}"

    def test_mock_all_available(self):
        """When all imports succeed the dict is all-True."""
        mods = {
            k: type(sys)("fake_" + k)
            for k in ("sklearn", "xgboost", "catboost", "optuna", "shap", "seaborn", "imblearn")
        }
        with patch.dict("sys.modules", mods):
            result = check_dependency_availability()
        for key in result:
            assert result[key] is True, f"Expected {key} to be True"

    def test_mock_all_missing(self):
        """When every import raises ImportError the dict is all-False."""
        original_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

        def _fail_import(name, *args, **kwargs):
            if name in ("sklearn", "xgboost", "catboost", "optuna", "shap", "seaborn", "imblearn"):
                raise ImportError(f"mocked missing {name}")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=_fail_import):
            result = check_dependency_availability()
        for key in result:
            assert result[key] is False, f"Expected {key} to be False"


class TestClassifierMeta:
    """Verify classifier code and dependency mapping for all classifiers."""

    def test_eleven_classifiers_defined(self):
        """Exactly 11 classifiers are in _CLASSIFIER_META."""
        assert len(_CLASSIFIER_META) == 11

    def test_all_codes_are_strings(self):
        """Every code is a non-empty string."""
        for code, _name, _sk, _xgb, _cb in _CLASSIFIER_META:
            assert isinstance(code, str)
            assert len(code) > 0

    def test_gmm_needs_no_deps(self):
        """GMM requires no external packages."""
        for code, _name, needs_sk, needs_xgb, needs_cb in _CLASSIFIER_META:
            if code == "GMM":
                assert needs_sk is False
                assert needs_xgb is False
                assert needs_cb is False

    def test_xgb_needs_xgboost(self):
        """XGB requires xgboost, and scikit-learn to tune and check it."""
        for code, _name, needs_sk, needs_xgb, needs_cb in _CLASSIFIER_META:
            if code == "XGB":
                assert needs_sk is True
                assert needs_xgb is True
                assert needs_cb is False

    def test_cb_needs_catboost(self):
        """CB requires catboost, and scikit-learn to tune and check it."""
        for code, _name, needs_sk, needs_xgb, needs_cb in _CLASSIFIER_META:
            if code == "CB":
                assert needs_sk is True
                assert needs_xgb is False
                assert needs_cb is True

    def test_sklearn_classifiers_need_sklearn(self):
        """RF, SVM, KNN, ET, GBC, LR, NB, MLP all require sklearn."""
        sklearn_codes = {"RF", "SVM", "KNN", "ET", "GBC", "LR", "NB", "MLP"}
        for code, _name, needs_sk, _xgb, _cb in _CLASSIFIER_META:
            if code in sklearn_codes:
                assert needs_sk is True, f"{code} should require sklearn"
