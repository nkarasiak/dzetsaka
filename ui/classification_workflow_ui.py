"""Dashboard panel, recipe windows and recipe helpers of dzetsaka.

Pure-Python layout, no .ui file required.

Author:
    Nicolas Karasiak
"""

import json
import os
import re
from pathlib import Path
from collections import Counter

from qgis.PyQt.QtCore import QPoint, QSettings, QSize, Qt, pyqtSignal
from qgis.PyQt.QtGui import QKeySequence, QPainter, QPixmap
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDockWidget,
    QFileDialog,
    QFrame,
    QGroupBox,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSizePolicy,
    QSpinBox,
    QStackedLayout,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

# PyQt5/6 enum compatibility: PyQt6 (QGIS 4+) uses scoped enums
try:
    _Qt_UserRole = Qt.ItemDataRole.UserRole
    _Qt_ToolTipRole = Qt.ItemDataRole.ToolTipRole
except AttributeError:
    _Qt_UserRole = Qt.UserRole
    _Qt_ToolTipRole = Qt.ToolTipRole

try:
    _Qt_ScrollBarAsNeeded = Qt.ScrollBarPolicy.ScrollBarAsNeeded
    _Qt_ScrollBarAlwaysOff = Qt.ScrollBarPolicy.ScrollBarAlwaysOff
except AttributeError:
    _Qt_ScrollBarAsNeeded = Qt.ScrollBarAsNeeded
    _Qt_ScrollBarAlwaysOff = Qt.ScrollBarAlwaysOff

try:
    _QSizePolicy_Expanding = QSizePolicy.Policy.Expanding
    _QSizePolicy_Fixed = QSizePolicy.Policy.Fixed
except AttributeError:
    _QSizePolicy_Expanding = QSizePolicy.Expanding
    _QSizePolicy_Fixed = QSizePolicy.Fixed

from .class_list_dialog import ClassListDialog
from ..constants import (
    OPTUNA_N_TRIALS_DEFAULT,
    SHAP_SAMPLE_SIZE_DEFAULT,
    SMOTE_K_NEIGHBORS_DEFAULT,
)

# Import training data quality checker
try:
    from .training_data_quality_checker import TrainingDataQualityChecker
    _QUALITY_CHECKER_AVAILABLE = True
except ImportError:
    _QUALITY_CHECKER_AVAILABLE = False

try:
    from dzetsaka.domain.value_objects.recipe_schema_v2 import upgrade_recipe_to_v2 as _upgrade_recipe_to_v2
except Exception:
    # Test/import fallback when module is loaded outside the plugin package context.
    def _upgrade_recipe_to_v2(recipe):  # type: ignore[no-redef]
        # type: (Dict[str, object]) -> Dict[str, object]
        upgraded = dict(recipe or {})
        upgraded.setdefault("version", 1)
        upgraded.setdefault("schema_version", 2)
        upgraded.setdefault("provenance", {"source": "local", "author": "", "created_at": "", "updated_at": ""})
        upgraded.setdefault("constraints", {"offline_compatible": True, "requires_gpu": False})
        upgraded.setdefault("compat", {"min_plugin_version": "", "max_plugin_version": ""})
        upgraded.setdefault("expected_runtime_class", "medium")
        upgraded.setdefault("expected_accuracy_class", "high")
        upgraded.setdefault("dataset_fingerprint", "")
        upgraded.setdefault("signature", "")
        upgraded["schema_version"] = 2
        return upgraded

# ---------------------------------------------------------------------------
# Global recipe update notification system
# ---------------------------------------------------------------------------

try:
    from qgis.PyQt.QtCore import QObject
except ImportError:
    from PyQt5.QtCore import QObject  # type: ignore


class _RecipeNotifier(QObject):
    """Global notifier for recipe updates across components."""
    recipesUpdated = pyqtSignal()


# Global instance
_recipe_notifier = _RecipeNotifier()


def notify_recipes_updated():
    # type: () -> None
    """Emit signal to notify all components that recipes were updated."""
    _recipe_notifier.recipesUpdated.emit()


# ---------------------------------------------------------------------------
# Dependency availability helpers (importable without Qt for unit tests)
# ---------------------------------------------------------------------------


def _full_dependency_bundle():
    # type: () -> List[str]
    try:
        from dzetsaka.qgis.dependency_catalog import FULL_DEPENDENCY_BUNDLE

        return list(FULL_DEPENDENCY_BUNDLE)
    except Exception:
        # Test/import fallback when running module outside plugin package context.
        return [
            "scikit-learn",
            "xgboost",
            "catboost",
            "optuna",
            "shap",
            "seaborn",
            "imbalanced-learn",
        ]


def _full_bundle_label():
    # type: () -> str
    return ", ".join(_full_dependency_bundle())


def _run_async_install(installer, to_install, on_complete=None):
    # type: (object, List[str], Optional[object]) -> None
    """Run dependency installation via async QgsTask (macOS-safe).

    Prefers ``_try_install_dependencies_async`` (non-blocking, no QEventLoop).
    Falls back to the legacy synchronous installer for older plugin versions.

    Parameters
    ----------
    installer : plugin instance
        The plugin object exposing installer methods.
    to_install : list[str]
        Packages to install.
    on_complete : callable(bool) | None
        Optional callback invoked with *True* on success, *False* on failure.
    """
    if hasattr(installer, "_try_install_dependencies_async"):
        installer._try_install_dependencies_async(to_install, on_complete=on_complete)
    elif hasattr(installer, "_try_install_dependencies"):
        # Legacy fallback — synchronous, may crash on macOS ARM64.
        result = installer._try_install_dependencies(to_install)
        if on_complete:
            on_complete(result)
    else:
        if on_complete:
            on_complete(False)


def check_dependency_availability():
    # type: () -> Dict[str, bool]
    """Check which optional packages are importable at runtime.

    Returns
    -------
    dict[str, bool]
        Keys: ``sklearn``, ``xgboost``, ``catboost``,
        ``optuna``, ``shap``, ``seaborn``, ``imblearn``.  Values: True when the package can be
        imported successfully.
    """
    deps = {
        "sklearn": False,
        "xgboost": False,
        "catboost": False,
        "optuna": False,
        "shap": False,
        "seaborn": False,
        "imblearn": False,
    }  # type: Dict[str, bool]
    for key in deps:
        try:
            __import__(key)
            deps[key] = True
        except ImportError:
            pass
    return deps


def installed_packages():
    # type: () -> Dict[str, bool]
    """Tell which optional packages are installed, without importing them.

    Importing them all takes seconds and would freeze QGIS while the panel opens.
    """
    import importlib
    import importlib.util

    importlib.invalidate_caches()  # see packages installed during this session
    found = {}  # type: Dict[str, bool]
    for name in ("sklearn", "xgboost", "catboost", "optuna", "shap", "seaborn", "imblearn"):
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        found[name] = spec is not None and spec.origin is not None  # no origin: leftover empty folder
    return found


def _show_issue_popup(owner, installer, title, error_type, error_message, context):
    # type: (QWidget, object, str, str, str, str) -> None
    """Show the standard issue-report popup from whichever integration is available."""
    if installer and hasattr(installer, "_show_github_issue_popup"):
        installer._show_github_issue_popup(title, error_type, error_message, context)
        return

    try:
        from dzetsaka.logging import show_error_dialog

        show_error_dialog(
            title,
            f"{error_type}: {error_message}\n\nContext: {context}",
            parent=owner,
        )
    except Exception:
        QMessageBox.warning(
            owner,
            title,
            f"{error_type}: {error_message}\n\nPlease report at https://github.com/nkarasiak/dzetsaka/issues",
        )


# ---------------------------------------------------------------------------
# Recipe helpers
# ---------------------------------------------------------------------------

_RECIPE_VERSION = 1


def _recipe_template():
    # type: () -> Dict[str, object]
    return {
        "version": _RECIPE_VERSION,
        "schema_version": 2,
        "name": "Unnamed Recipe",
        "description": "",
        "provenance": {"source": "local", "author": "", "created_at": "", "updated_at": ""},
        "constraints": {"offline_compatible": True, "requires_gpu": False},
        "compat": {"min_plugin_version": "", "max_plugin_version": ""},
        "expected_runtime_class": "medium",
        "expected_accuracy_class": "high",
        "dataset_fingerprint": "",
        "signature": "",
        "preprocessing": {},
        "features": {"bands": "all"},
        "classifier": {"code": "GMM"},
        "postprocess": {"confidence_map": False, "save_model": False, "confusion_matrix": False},
        "validation": {
            "split_percent": 100,
            "nested_cv": False,
            "nested_inner_cv": 3,
            "nested_outer_cv": 5,
            "cv_mode": "POLYGON_GROUP",
        },
        "extraParam": {
            "USE_OPTUNA": False,
            "OPTUNA_TRIALS": OPTUNA_N_TRIALS_DEFAULT,
            "COMPUTE_SHAP": False,
            "SHAP_OUTPUT": "",
            "SHAP_SAMPLE_SIZE": SHAP_SAMPLE_SIZE_DEFAULT,
            "USE_SMOTE": False,
            "SMOTE_K_NEIGHBORS": SMOTE_K_NEIGHBORS_DEFAULT,
            "USE_CLASS_WEIGHTS": False,
            "CLASS_WEIGHT_STRATEGY": "balanced",
            "CUSTOM_CLASS_WEIGHTS": {},
            "USE_NESTED_CV": False,
            "NESTED_INNER_CV": 3,
            "NESTED_OUTER_CV": 5,
            "CV_MODE": "POLYGON_GROUP",
            "GENERATE_REPORT_BUNDLE": True,
            "OPEN_REPORT_IN_BROWSER": True,
        },
    }  # type: Dict[str, object]


def build_fast_recipe():
    # type: () -> Dict[str, object]
    recipe = _recipe_template()
    recipe.update(
        {
            "name": "GMM Baseline Express",
            "description": "Probabilistic baseline that delivers the fastest response without extra dependencies.",
            "is_template": True,
            "category": "Beginner",
            "expected_runtime": "< 1 min",
            "typical_accuracy": "70-80%",
            "best_for": "Quick baseline testing and prototyping",
        }
    )
    return recipe


def build_best_accuracy_recipe():
    # type: () -> Dict[str, object]
    recipe = _recipe_template()
    recipe.update(
        {
            "name": "CatBoost SOTA (Optuna + Polygon CV)",
            "description": "CatBoost + Optuna with polygon grouping to maximize accuracy and fairness.",
            "is_template": True,
            "category": "Advanced",
            "expected_runtime": "20-40 min",
            "typical_accuracy": "92-96%",
            "best_for": "Maximum accuracy on production workflows",
            "classifier": {"code": "CB"},
            "extraParam": dict(
                _recipe_template()["extraParam"],
                USE_OPTUNA=True,
                OPTUNA_TRIALS=300,
                USE_CLASS_WEIGHTS=True,
                CLASS_WEIGHT_STRATEGY="balanced",
                CV_MODE="POLYGON_GROUP",
            ),
            "validation": dict(
                _recipe_template()["validation"],
                split_percent=75,
                cv_mode="POLYGON_GROUP",
                nested_cv=False,
            ),
            "postprocess": {"confidence_map": True, "save_model": True, "confusion_matrix": True},
        }
    )
    return recipe


def build_explainability_recipe():
    # type: () -> Dict[str, object]
    recipe = _recipe_template()
    recipe.update(
        {
            "name": "CatBoost SHAP Explainability",
            "description": "CatBoost + SHAP feature importance with confidence outputs for QA.",
            "is_template": True,
            "category": "Intermediate",
            "expected_runtime": "5-15 min",
            "typical_accuracy": "88-94%",
            "best_for": "Interpretable models and feature importance analysis",
            "classifier": {"code": "CB"},
            "extraParam": dict(
                _recipe_template()["extraParam"],
                USE_OPTUNA=False,
                COMPUTE_SHAP=True,
                SHAP_SAMPLE_SIZE=2000,
                USE_CLASS_WEIGHTS=True,
                CLASS_WEIGHT_STRATEGY="balanced",
            ),
            "validation": dict(_recipe_template()["validation"], split_percent=70),
            "postprocess": {"confidence_map": True, "save_model": True, "confusion_matrix": True},
        }
    )
    return recipe


def build_imbalanced_fast_recipe():
    # type: () -> Dict[str, object]
    recipe = _recipe_template()
    recipe.update(
        {
            "name": "RF Imbalanced Guard (SMOTE + Weights)",
            "description": "Fast Random Forest with SMOTE and class weights to tame imbalance.",
            "is_template": True,
            "category": "Beginner",
            "expected_runtime": "2-5 min",
            "typical_accuracy": "82-88%",
            "best_for": "Imbalanced datasets with rare classes",
            "classifier": {"code": "RF"},
            "extraParam": dict(
                _recipe_template()["extraParam"],
                USE_SMOTE=True,
                SMOTE_K_NEIGHBORS=5,
                USE_CLASS_WEIGHTS=True,
                CLASS_WEIGHT_STRATEGY="balanced",
            ),
            "validation": dict(_recipe_template()["validation"], split_percent=70),
            "postprocess": {"confidence_map": False, "save_model": True, "confusion_matrix": True},
        }
    )
    return recipe


def normalize_recipe(recipe):
    # type: (Dict[str, object]) -> Dict[str, object]
    """Ensure a recipe contains all required keys."""
    recipe = _upgrade_recipe_to_v2(dict(recipe or {}))
    base = _recipe_template()
    for key, value in base.items():
        if key not in recipe:
            recipe[key] = value
    # Defensive: ensure nested keys exist
    recipe.setdefault("classifier", {"code": "GMM"})
    recipe.setdefault("preprocessing", {})
    recipe.setdefault("features", {"bands": "all"})
    recipe.setdefault("postprocess", {})
    recipe.setdefault("validation", {})
    recipe.setdefault("extraParam", {})
    recipe["validation"].setdefault("split_percent", 100)
    recipe["validation"].setdefault("nested_cv", False)
    recipe["validation"].setdefault("nested_inner_cv", 3)
    recipe["validation"].setdefault("nested_outer_cv", 5)
    recipe["validation"].setdefault("cv_mode", "POLYGON_GROUP")
    recipe["extraParam"].setdefault("USE_OPTUNA", False)
    recipe["extraParam"].setdefault("OPTUNA_TRIALS", OPTUNA_N_TRIALS_DEFAULT)
    recipe["extraParam"].setdefault("COMPUTE_SHAP", False)
    recipe["extraParam"].setdefault("SHAP_OUTPUT", "")
    recipe["extraParam"].setdefault("SHAP_SAMPLE_SIZE", SHAP_SAMPLE_SIZE_DEFAULT)
    recipe["extraParam"].setdefault("USE_SMOTE", False)
    recipe["extraParam"].setdefault("SMOTE_K_NEIGHBORS", SMOTE_K_NEIGHBORS_DEFAULT)
    recipe["extraParam"].setdefault("USE_CLASS_WEIGHTS", False)
    recipe["extraParam"].setdefault("CLASS_WEIGHT_STRATEGY", "balanced")
    recipe["extraParam"].setdefault("CUSTOM_CLASS_WEIGHTS", {})
    recipe["extraParam"].setdefault("USE_NESTED_CV", False)
    recipe["extraParam"].setdefault("NESTED_INNER_CV", 3)
    recipe["extraParam"].setdefault("NESTED_OUTER_CV", 5)
    recipe["extraParam"].setdefault("CV_MODE", recipe["validation"]["cv_mode"])
    recipe["extraParam"].setdefault("GENERATE_REPORT_BUNDLE", True)
    recipe["extraParam"].setdefault("REPORT_OUTPUT_DIR", "")
    recipe["extraParam"].setdefault("REPORT_LABEL_COLUMN", "")
    recipe["extraParam"].setdefault("REPORT_LABEL_MAP", "")
    return recipe


def format_recipe_summary(recipe):
    # type: (Dict[str, object]) -> str
    """Return a readable multi-line summary for a recipe."""
    recipe = normalize_recipe(dict(recipe))
    classifier = recipe.get("classifier", {})
    classifier_code = classifier.get("code", "GMM")
    validation = recipe.get("validation", {})
    extra = recipe.get("extraParam", {})
    lines = []
    lines.append(f"Name: {recipe.get('name', '')}")
    description = recipe.get("description", "")
    if description:
        lines.append(f"Description: {description}")
    lines.append(f"Classifier: {classifier_code}")
    lines.append(f"Optuna: {extra.get('USE_OPTUNA', False)}")
    lines.append(f"SMOTE: {extra.get('USE_SMOTE', False)}")
    lines.append(f"Class Weights: {extra.get('USE_CLASS_WEIGHTS', False)}")
    lines.append(f"SHAP: {extra.get('COMPUTE_SHAP', False)}")
    lines.append(f"Nested CV: {validation.get('nested_cv', extra.get('USE_NESTED_CV', False))}")
    lines.append(f"CV mode: {validation.get('cv_mode', extra.get('CV_MODE', 'POLYGON_GROUP'))}")
    lines.append(f"Validation split %: {validation.get('split_percent', 100)}")
    return "\n".join(lines)



def load_builtin_recipes():
    # type: () -> List[Dict[str, object]]
    """Load built-in template recipes from builtin_recipes.json."""
    builtin_path = os.path.join(os.path.dirname(__file__), "builtin_recipes.json")
    builtin_recipes = []  # type: List[Dict[str, object]]

    if os.path.exists(builtin_path):
        try:
            with open(builtin_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    builtin_recipes = data.get("recipes", [])
                elif isinstance(data, list):
                    builtin_recipes = data
        except (IOError, json.JSONDecodeError, TypeError, ValueError):
            pass  # Silently fail if built-in recipes can't be loaded

    # Normalize and mark as templates
    normalized = []
    for recipe in builtin_recipes:
        if isinstance(recipe, dict):
            normalized_recipe = normalize_recipe(recipe)
            # Ensure metadata exists and is_template is set
            if "metadata" not in normalized_recipe:
                normalized_recipe["metadata"] = {}
            normalized_recipe["metadata"]["is_template"] = True
            normalized.append(normalized_recipe)

    return normalized


def is_builtin_recipe(recipe):
    # type: (Dict[str, object]) -> bool
    """Check if a recipe is a built-in template (read-only)."""
    metadata = recipe.get("metadata", {})
    if isinstance(metadata, dict):
        return bool(metadata.get("is_template", False))
    return False


def load_recipes(settings):
    # type: (QSettings) -> List[Dict[str, object]]
    """Load recipes from QSettings merged with built-in templates."""
    # Load user recipes from settings
    raw = settings.value("/dzetsaka/recipes", "", str)
    user_recipes = []  # type: List[Dict[str, object]]
    if raw:
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                user_recipes = data.get("recipes", [])
            elif isinstance(data, list):
                user_recipes = data
        except (TypeError, ValueError):
            user_recipes = []

    # Load legacy default recipes (kept for backward compatibility)
    default_recipes = [
        build_fast_recipe(),
        build_best_accuracy_recipe(),
        build_explainability_recipe(),
        build_imbalanced_fast_recipe(),
    ]

    # Load built-in template recipes
    builtin_recipes = load_builtin_recipes()

    # Remove old built-in names that have been replaced
    removed_builtin_names = {
        "CatBoost Strong Baseline (2026)",
        "SOTA 2026 (CatBoost + Optuna + Polygon CV)",
        "Polygon Group CV (No Pixel Leakage)",
        "Nested CV Benchmark (XGBoost)",
        "Gaussian Mixture Model (Fastest)",
        "LightGBM Large-Scale",
        "CatBoost SOTA (Optuna + Polygon CV)",
        "Explainability (CatBoost + SHAP)",
        "Imbalanced Fast (RF + SMOTE + Weights)",
        "Satellite Enterprise · CatBoost · Optuna, SHAP, Class weights, Nested CV · 65% Polygon Group",
        "Explain & Report · CatBoost · SHAP · 70% Polygon Group",
        # Visual recipe shop names replaced by the new 10-profile naming system
        "Quick Test",
        "Forest Mapping",
        "Crop Classification",
        "Urban/Rural Land Use",
        "Water Detection",
        "Hyperspectral Analysis",
        "Large Dataset Fast",
        "Publication Quality",
    }
    # Earlier versions stored a copy of the default recipes with the user's own ones at each save
    removed_builtin_names.update(str(r["name"]) for r in default_recipes)
    user_recipes = [r for r in user_recipes if str(r.get("name", "")) not in removed_builtin_names]

    # Start with built-in templates
    recipes = list(builtin_recipes)

    # Add legacy defaults if not already present
    builtin_names = {r.get("name") for r in recipes}
    for default_recipe in default_recipes:
        if default_recipe.get("name") not in builtin_names:
            default_recipe.setdefault("metadata", {})["is_template"] = True
            recipes.append(default_recipe)

    # Add user recipes (normalized)
    if user_recipes:
        user_recipes = [normalize_recipe(r) for r in user_recipes if isinstance(r, dict)]
        # User recipes come after built-ins so they appear at the bottom
        recipes.extend(user_recipes)

    return recipes


def save_recipes(settings, recipes):
    # type: (QSettings, List[Dict[str, object]]) -> None
    """Persist recipes to QSettings (only user recipes, not built-in templates)."""
    # Filter out built-in templates - they should not be saved to user settings
    user_recipes = [r for r in recipes if not is_builtin_recipe(r)]
    settings.setValue("/dzetsaka/recipes", json.dumps(user_recipes))


# ---------------------------------------------------------------------------
# Classifier metadata (mirrors classifier_config)
# ---------------------------------------------------------------------------

# (code, full name, requires_sklearn, requires_xgboost, requires_catboost)
_CLASSIFIER_META = [
    ("GMM", "Gaussian Mixture Model", False, False, False),
    ("RF", "Random Forest", True, False, False),
    ("SVM", "Support Vector Machine", True, False, False),
    ("KNN", "K-Nearest Neighbors", True, False, False),
    ("XGB", "XGBoost", True, True, False),
    ("CB", "CatBoost", True, False, True),
    ("ET", "Extra Trees", True, False, False),
    ("GBC", "Gradient Boosting Classifier", True, False, False),
    ("LR", "Logistic Regression", True, False, False),
    ("NB", "Gaussian Naive Bayes", True, False, False),
    ("MLP", "Multi-layer Perceptron", True, False, False),
]


def _qt_align_hcenter():
    # type: () -> object
    """Return a Qt horizontal-center alignment flag compatible with Qt5 and Qt6 APIs."""
    if hasattr(Qt, "AlignmentFlag"):
        return Qt.AlignmentFlag.AlignHCenter
    return Qt.AlignHCenter


def _qt_align_right():
    # type: () -> object
    """Return a Qt right-alignment flag compatible with Qt5 and Qt6 APIs."""
    if hasattr(Qt, "AlignmentFlag"):
        return Qt.AlignmentFlag.AlignRight
    return Qt.AlignRight


class _InWindowPopupComboBox(QComboBox):
    """QComboBox whose popup list stays inside its top-level window.

    Under XWayland with display scaling, Qt can report the screen larger than it is
    and open the list below the visible screen. The window geometry is reliable, so
    flip the list above the combo when it would overflow the window bottom.
    """

    def showPopup(self):
        super().showPopup()
        popup = self.view().window()
        if popup.geometry().bottom() > self.window().frameGeometry().bottom():
            popup.move(popup.x(), self.mapToGlobal(QPoint(0, 0)).y() - popup.height())


class _CoverPixmapLabel(QLabel):
    """QLabel that draws a pixmap using cover behavior (center-cropped)."""

    def __init__(self, parent=None):
        super(_CoverPixmapLabel, self).__init__(parent)
        self._source_pixmap = QPixmap()
        self.setScaledContents(False)

    def set_cover_pixmap(self, pixmap):
        # type: (QPixmap) -> None
        self._source_pixmap = pixmap or QPixmap()
        self.update()

    def paintEvent(self, event):
        # type: (object) -> None
        if self._source_pixmap.isNull():
            return super(_CoverPixmapLabel, self).paintEvent(event)

        painter = QPainter(self)
        target = self.rect()
        src = self._source_pixmap

        if hasattr(Qt, "AspectRatioMode"):
            aspect_mode = Qt.AspectRatioMode.KeepAspectRatioByExpanding
            transform_mode = Qt.TransformationMode.SmoothTransformation
        else:
            aspect_mode = Qt.KeepAspectRatioByExpanding
            transform_mode = Qt.SmoothTransformation
        scaled = src.scaled(target.size(), aspect_mode, transform_mode)
        x = (scaled.width() - target.width()) // 2
        y = (scaled.height() - target.height()) // 2
        painter.drawPixmap(target, scaled, scaled.rect().adjusted(x, y, -x, -y))


class RecipeShopDialog(QDialog):
    """Interactive dialog to compose a new recipe from the current dashboard context."""

    _PRESETS = [
        {
            "name": "Gaussian Mixture Model (Fastest)",
            "description": "Built-in probabilistic baseline that runs instantly with no extra dependencies.",
            "classifier": "GMM",
            "optuna": False,
            "shap": False,
            "smote": False,
            "class_weights": False,
            "nested_cv": False,
            "split": 100,
            "cv_mode": "RANDOM_SPLIT",
            "report_bundle": True,
            "open_report": True,
        },
        {
            "name": "CatBoost SOTA (Optuna + Polygon CV)",
            "description": "CatBoost + Optuna with community best-practice polygon CV for accuracy.",
            "classifier": "CB",
            "optuna": True,
            "optuna_trials": 250,
            "shap": True,
            "shap_sample": 2000,
            "smote": False,
            "class_weights": True,
            "nested_cv": True,
            "nested_inner": 4,
            "nested_outer": 6,
            "split": 65,
            "cv_mode": "POLYGON_GROUP",
            "report_bundle": True,
            "open_report": True,
        },
        {
            "name": "CatBoost SHAP Explainability",
            "description": "CatBoost with SHAP-focused output for explainability and reporting.",
            "classifier": "CB",
            "optuna": False,
            "shap": True,
            "shap_sample": 2500,
            "smote": False,
            "class_weights": True,
            "nested_cv": False,
            "split": 70,
            "cv_mode": "POLYGON_GROUP",
            "report_bundle": True,
            "open_report": True,
        },
    ]

    def __init__(self, parent=None, deps=None, installer=None, seed_recipe=None, context_text=""):
        # type: (Optional[QWidget], Optional[Dict[str, bool]], Optional[object], Optional[Dict[str, object]], str) -> None
        super(RecipeShopDialog, self).__init__(parent)
        self.setWindowTitle("Create Custom Recipe")
        self.setMinimumSize(620, 520)
        self._deps = deps or check_dependency_availability()
        self._installer = installer
        self._recipe = normalize_recipe(dict(seed_recipe or _recipe_template()))
        self._context_text = context_text.strip()
        self._previous_classifier_index = 0
        self._run_requested = False
        self._user_edited_name = False
        self._last_auto_name = ""
        self._active_preset = None
        self._active_preset_label = "Custom"
        self._build_ui()
        self._load_seed_recipe()
        self._update_summary()

    def _build_ui(self):
        # type: () -> None
        root = QVBoxLayout()
        root.setSpacing(8)

        title = QLabel("Shop your methods and build a reusable recipe.")
        title.setStyleSheet("font-weight: 600;")
        root.addWidget(title)

        if self._context_text:
            context = QLabel(self._context_text)
            context.setWordWrap(True)
            context.setStyleSheet("color: #4d4d4d;")
            root.addWidget(context)

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Name:"))
        self.nameEdit = QLineEdit()
        self.nameEdit.setPlaceholderText("Example: Fast + Explainable RF")
        self.nameEdit.textChanged.connect(self._update_summary)
        self.nameEdit.textEdited.connect(self._on_name_edited)
        name_row.addWidget(self.nameEdit)
        root.addLayout(name_row)

        preset_row = QHBoxLayout()
        header = QLabel("Preset:")
        header.setStyleSheet("font-weight: 600;")
        preset_row.addWidget(header)

        self.presetCombo = QComboBox()
        self.presetCombo.setSizePolicy(_QSizePolicy_Expanding, _QSizePolicy_Fixed)
        self.presetCombo.addItem("Custom recipe", None)
        for preset in self._PRESETS:
            self.presetCombo.addItem(preset.get("name", "Preset"), preset)
        self.presetCombo.currentIndexChanged.connect(self._on_preset_combo_changed)
        preset_row.addWidget(self.presetCombo)
        root.addLayout(preset_row)

        self.presetDescription = QLabel("")
        self.presetDescription.setWordWrap(True)
        self.presetDescription.setStyleSheet("color: #555;")
        root.addWidget(self.presetDescription)

        self.presetMethodsLabel = QLabel("")
        self.presetMethodsLabel.setWordWrap(True)
        self.presetMethodsLabel.setStyleSheet("color: #777; font-size: 11px;")
        root.addWidget(self.presetMethodsLabel)
        self._update_preset_info(None)

        classifier_row = QHBoxLayout()
        classifier_row.addWidget(QLabel("Core model:"))
        self.classifierCombo = QComboBox()
        for code, name, _sk, _xgb, _cb in _CLASSIFIER_META:
            label = f"{name} ({code})"
            self.classifierCombo.addItem(label, code)
        self.classifierCombo.currentIndexChanged.connect(self._handle_classifier_changed)
        classifier_row.addWidget(self.classifierCombo)
        root.addLayout(classifier_row)

        method_group = QGroupBox("Method shop")
        method_layout = QGridLayout()
        method_layout.setHorizontalSpacing(12)
        method_layout.setVerticalSpacing(6)

        self.optunaCheck = QCheckBox("Hyperparameter search (Optuna)")
        self.optunaTrialsSpin = QSpinBox()
        self.optunaTrialsSpin.setRange(10, 2000)
        self.optunaTrialsSpin.setSingleStep(10)
        method_layout.addWidget(self.optunaCheck, 0, 0)
        method_layout.addWidget(QLabel("Trials"), 0, 1)
        method_layout.addWidget(self.optunaTrialsSpin, 0, 2)
        method_layout.addWidget(self._method_info_button("Run an Optuna tuning loop (requires optuna)."), 0, 3)

        self.shapCheck = QCheckBox("Explainability (SHAP)")
        self.shapSampleSpin = QSpinBox()
        self.shapSampleSpin.setRange(100, 50000)
        self.shapSampleSpin.setSingleStep(100)
        method_layout.addWidget(self.shapCheck, 1, 0)
        method_layout.addWidget(QLabel("Sample size"), 1, 1)
        method_layout.addWidget(self.shapSampleSpin, 1, 2)
        method_layout.addWidget(self._method_info_button("Compute SHAP explainability (requires shap)."), 1, 3)

        self.smoteCheck = QCheckBox("Class balancing (SMOTE)")
        self.smoteKSpin = QSpinBox()
        self.smoteKSpin.setRange(2, 30)
        method_layout.addWidget(self.smoteCheck, 2, 0)
        method_layout.addWidget(QLabel("k-neighbors"), 2, 1)
        method_layout.addWidget(self.smoteKSpin, 2, 2)
        method_layout.addWidget(
            self._method_info_button("Apply SMOTE oversampling before training (requires imbalanced-learn)."), 2, 3
        )

        self.classWeightsCheck = QCheckBox("Class weights")
        self.classWeightStrategyCombo = QComboBox()
        self.classWeightStrategyCombo.addItem("balanced")
        self.classWeightStrategyCombo.addItem("uniform")
        method_layout.addWidget(self.classWeightsCheck, 3, 0)
        method_layout.addWidget(QLabel("Strategy"), 3, 1)
        method_layout.addWidget(self.classWeightStrategyCombo, 3, 2)
        method_layout.addWidget(self._method_info_button("Use class weights when training (needs scikit-learn)."), 3, 3)

        self.nestedCvCheck = QCheckBox("Nested cross-validation")
        self.nestedInnerSpin = QSpinBox()
        self.nestedInnerSpin.setRange(2, 20)
        self.nestedOuterSpin = QSpinBox()
        self.nestedOuterSpin.setRange(2, 20)
        method_layout.addWidget(self.nestedCvCheck, 4, 0)
        method_layout.addWidget(QLabel("Inner folds"), 4, 1)
        method_layout.addWidget(self.nestedInnerSpin, 4, 2)
        method_layout.addWidget(QLabel("Outer folds"), 4, 3)
        method_layout.addWidget(self.nestedOuterSpin, 4, 4)
        method_layout.addWidget(self._method_info_button("Run nested cross-validation to avoid leakage."), 4, 5)

        self.reportBundleCheck = QCheckBox("Generate report bundle")
        self.reportBundleCheck.setChecked(True)
        self.openReportCheck = QCheckBox("Open report automatically")
        self.openReportCheck.setChecked(True)
        method_layout.addWidget(self.reportBundleCheck, 5, 0)
        method_layout.addWidget(self.openReportCheck, 5, 1, 1, 2)
        method_layout.addWidget(
            self._method_info_button("Generate the full report bundle and optionally open it immediately."), 5, 3
        )

        method_group.setLayout(method_layout)
        root.addWidget(method_group)

        self.optunaCheck.stateChanged.connect(
            lambda state: self._on_feature_toggle(self.optunaCheck, "optuna", "Optuna hyperparameter search", state)
        )
        self.shapCheck.stateChanged.connect(
            lambda state: self._on_feature_toggle(self.shapCheck, "shap", "SHAP explainability", state)
        )
        self.smoteCheck.stateChanged.connect(
            lambda state: self._on_feature_toggle(self.smoteCheck, "imbalanced-learn", "SMOTE oversampling", state)
        )
        self.classWeightsCheck.stateChanged.connect(
            lambda state: self._on_feature_toggle(
                self.classWeightsCheck, "scikit-learn", "Class weight rebalancing", state
            )
        )

        validation_group = QGroupBox("Validation recipe")
        validation_layout = QHBoxLayout()
        validation_layout.addWidget(QLabel("Train split %"))
        self.splitSpin = QSpinBox()
        self.splitSpin.setRange(10, 100)
        validation_layout.addWidget(self.splitSpin)
        validation_layout.addWidget(QLabel("CV mode"))
        self.cvModeCombo = QComboBox()
        self.cvModeCombo.addItem("RANDOM_SPLIT")
        self.cvModeCombo.addItem("POLYGON_GROUP")
        validation_layout.addWidget(self.cvModeCombo)
        idx = self.cvModeCombo.findText("POLYGON_GROUP")
        if idx >= 0:
            self.cvModeCombo.setCurrentIndex(idx)
        validation_group.setLayout(validation_layout)
        root.addWidget(validation_group)

        root.addWidget(QLabel("Live summary:"))
        self.summaryEdit = QTextEdit()
        self.summaryEdit.setReadOnly(True)
        self.summaryEdit.setMinimumHeight(130)
        root.addWidget(self.summaryEdit)

        button_row = QHBoxLayout()
        button_row.addStretch()
        self.cancelBtn = QPushButton("Cancel")
        self.cancelBtn.clicked.connect(self.reject)
        self.runBtn = QPushButton("Run")
        self.runBtn.setToolTip("Save this recipe and kick off a classification run")
        self.runBtn.clicked.connect(self._run_recipe)
        self.createBtn = QPushButton("Create recipe")
        self.createBtn.clicked.connect(self._accept_if_valid)
        button_row.addWidget(self.cancelBtn)
        button_row.addWidget(self.runBtn)
        button_row.addWidget(self.createBtn)
        root.addLayout(button_row)

        for widget in (
            self.optunaCheck,
            self.optunaTrialsSpin,
            self.shapCheck,
            self.shapSampleSpin,
            self.smoteCheck,
            self.smoteKSpin,
            self.classWeightsCheck,
            self.classWeightStrategyCombo,
            self.nestedCvCheck,
            self.nestedInnerSpin,
            self.nestedOuterSpin,
            self.reportBundleCheck,
            self.openReportCheck,
            self.splitSpin,
            self.cvModeCombo,
        ):
            if hasattr(widget, "toggled"):
                widget.toggled.connect(self._update_dynamic_state)
            if hasattr(widget, "valueChanged"):
                widget.valueChanged.connect(self._update_summary)
            if hasattr(widget, "currentIndexChanged"):
                widget.currentIndexChanged.connect(self._update_summary)

        self.setLayout(root)

    def _method_info_button(self, tooltip):
        # type: (str) -> QToolButton
        btn = QToolButton()
        btn.setText("i")
        btn.setToolTip(tooltip)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setAutoRaise(True)
        btn.setFixedSize(18, 18)
        return btn

    def _load_seed_recipe(self):
        # type: () -> None
        self.nameEdit.setText(str(self._recipe.get("name", "")))
        classifier = self._recipe.get("classifier", {})
        code = str(classifier.get("code", "GMM"))
        idx = self.classifierCombo.findData(code)
        if idx < 0:
            idx = 0
        self.classifierCombo.blockSignals(True)
        self.classifierCombo.setCurrentIndex(idx)
        self.classifierCombo.blockSignals(False)
        self._previous_classifier_index = idx

        extra = self._recipe.get("extraParam", {})
        validation = self._recipe.get("validation", {})
        post = self._recipe.get("postprocess", {})

        self.optunaCheck.setChecked(bool(extra.get("USE_OPTUNA", False)))
        self.optunaTrialsSpin.setValue(int(extra.get("OPTUNA_TRIALS", OPTUNA_N_TRIALS_DEFAULT)))
        self.shapCheck.setChecked(bool(extra.get("COMPUTE_SHAP", False)))
        self.shapSampleSpin.setValue(int(extra.get("SHAP_SAMPLE_SIZE", SHAP_SAMPLE_SIZE_DEFAULT)))
        self.smoteCheck.setChecked(bool(extra.get("USE_SMOTE", False)))
        self.smoteKSpin.setValue(int(extra.get("SMOTE_K_NEIGHBORS", SMOTE_K_NEIGHBORS_DEFAULT)))
        self.classWeightsCheck.setChecked(bool(extra.get("USE_CLASS_WEIGHTS", False)))
        strategy = str(extra.get("CLASS_WEIGHT_STRATEGY", "balanced"))
        strategy_idx = self.classWeightStrategyCombo.findText(strategy)
        self.classWeightStrategyCombo.setCurrentIndex(max(0, strategy_idx))
        nested = bool(validation.get("nested_cv", extra.get("USE_NESTED_CV", False)))
        self.nestedCvCheck.setChecked(nested)
        self.nestedInnerSpin.setValue(int(validation.get("nested_inner_cv", extra.get("NESTED_INNER_CV", 3))))
        self.nestedOuterSpin.setValue(int(validation.get("nested_outer_cv", extra.get("NESTED_OUTER_CV", 5))))
        self.reportBundleCheck.setChecked(
            bool(extra.get("GENERATE_REPORT_BUNDLE", False) or post.get("confusion_matrix", False))
        )
        self.openReportCheck.setChecked(bool(extra.get("OPEN_REPORT_IN_BROWSER", True)))
        self.splitSpin.setValue(int(validation.get("split_percent", 75)))
        cv_mode = str(validation.get("cv_mode", extra.get("CV_MODE", "POLYGON_GROUP")))
        cv_idx = self.cvModeCombo.findText(cv_mode)
        self.cvModeCombo.setCurrentIndex(max(0, cv_idx))
        self._update_dynamic_state()
        self._run_requested = False

    def _update_dynamic_state(self):
        # type: () -> None
        self.optunaTrialsSpin.setEnabled(self.optunaCheck.isChecked() and self.optunaCheck.isEnabled())
        self.shapSampleSpin.setEnabled(self.shapCheck.isChecked() and self.shapCheck.isEnabled())
        self.smoteKSpin.setEnabled(self.smoteCheck.isChecked() and self.smoteCheck.isEnabled())
        self.classWeightStrategyCombo.setEnabled(
            self.classWeightsCheck.isChecked() and self.classWeightsCheck.isEnabled()
        )
        nested_enabled = self.nestedCvCheck.isChecked()
        self.nestedInnerSpin.setEnabled(nested_enabled)
        self.nestedOuterSpin.setEnabled(nested_enabled)
        self.openReportCheck.setEnabled(self.reportBundleCheck.isChecked())
        self._update_summary()

    def _missing_dependencies_for_code(self, code):
        # type: (str) -> tuple[List[str], List[str]]
        missing_required = []
        missing_optional = []
        for c, _name, needs_sk, needs_xgb, needs_cb in _CLASSIFIER_META:
            if c != code:
                continue
            if needs_sk and not self._deps.get("sklearn", False):
                missing_required.append("scikit-learn")
            if needs_xgb and not self._deps.get("xgboost", False):
                missing_required.append("xgboost")

            if needs_cb and not self._deps.get("catboost", False):
                missing_required.append("catboost")
            break
        if not self._deps.get("optuna", False):
            missing_optional.append("optuna")
        if not self._deps.get("shap", False):
            missing_optional.append("shap")
        if not self._deps.get("seaborn", False):
            missing_optional.append("seaborn")
        if not self._deps.get("imblearn", False):
            missing_optional.append("imblearn (SMOTE)")
        return missing_required, missing_optional

    def _classifier_name(self, code):
        # type: (str) -> str
        for c, name, _sk, _xgb, _cb in _CLASSIFIER_META:
            if c == code:
                return name
        return code

    def _prompt_dependency_install(self, code, missing_required, missing_optional):
        # type: (str, List[str], List[str]) -> bool
        if not missing_required:
            return True
        classifier_name = self._classifier_name(code)
        if not self._installer:
            pip_cmd = "python -m pip install dzetsaka[full]"
            QMessageBox.warning(
                self,
                "Dependencies Missing",
                (
                    f"{classifier_name} depends on {', '.join(missing_required)}.\n\n"
                    f"Install packages via PyPI (e.g., run `{pip_cmd}`) and restart QGIS."
                ),
            )
            return False
        req_list = ", ".join(missing_required)
        optional_line = ""
        if missing_optional:
            optional_line = f"Optional missing now: <code>{', '.join(missing_optional)}</code><br>"
        reply = QMessageBox.question(
            self,
            "Dependencies Missing",
            (
                "The selected classifier is not available yet.<br><br>"
                f"Required missing now: <code>{req_list}</code><br>"
                f"{optional_line}"
                f"Full bundle to install: <code>{_full_bundle_label()}</code><br><br>"
                "Install the full dzetsaka dependency bundle now?"
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return False
        to_install = _full_dependency_bundle()

        def _on_done(success):
            if success:
                self._deps = check_dependency_availability()
                self._update_summary()

        _run_async_install(self._installer, to_install, on_complete=_on_done)
        # Async: installation runs in background — return False so caller
        # does not assume deps are already available (they require restart).
        return False
        return True

    def _handle_classifier_changed(self, index):
        # type: (int) -> None
        code = str(self.classifierCombo.itemData(index) or _CLASSIFIER_META[0][0])
        missing_required, missing_optional = self._missing_dependencies_for_code(code)
        if missing_required:
            if not self._prompt_dependency_install(code, missing_required, missing_optional):
                self.classifierCombo.blockSignals(True)
                self.classifierCombo.setCurrentIndex(self._previous_classifier_index)
                self.classifierCombo.blockSignals(False)
                return
        self._previous_classifier_index = index
        self._update_summary()

    def _on_feature_toggle(self, checkbox, dependency_key, feature_name, state):
        # type: (QCheckBox, str, str, int) -> None
        if not checkbox.isChecked():
            return
        dep_available = self._deps.get(dependency_key.lower(), False)
        if dep_available:
            return
        installed = self._prompt_install_for_feature(feature_name, [dependency_key])
        if not installed:
            checkbox.blockSignals(True)
            checkbox.setChecked(False)
            checkbox.blockSignals(False)

    def _prompt_install_for_feature(self, feature_name, missing_required):
        # type: (str, List[str]) -> bool
        if not missing_required:
            return True
        if not self._installer:
            pip_cmd = "python -m pip install dzetsaka[full]"
            QMessageBox.warning(
                self,
                "Dependencies Missing",
                (
                    f"{feature_name} requires <code>{', '.join(missing_required)}</code>.<br><br>"
                    f"Install via PyPI (e.g., `{pip_cmd}`) and restart QGIS."
                ),
            )
            return False

        req_list = ", ".join(missing_required)
        reply = QMessageBox.question(
            self,
            f"{feature_name} requires additional packages",
            (
                f"{feature_name} depends on <code>{req_list}</code>.<br>"
                f"Full bundle includes: <code>{_full_bundle_label()}</code><br><br>"
                "Install now?"
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return False

        to_install = _full_dependency_bundle()

        def _on_done(success):
            if success:
                self._deps = check_dependency_availability()
                self._update_summary()

        _run_async_install(self._installer, to_install, on_complete=_on_done)
        # Async: return False; deps require QGIS restart anyway.
        return False

    def _apply_preset(self, preset):
        # type: (Optional[Dict[str, object]]) -> None
        if not isinstance(preset, dict):
            self._active_preset = None
            self._active_preset_label = "Custom"
            self._update_preset_info(None)
            return
        classifier_code = preset.get("classifier")
        if classifier_code:
            target_idx = self.classifierCombo.findData(classifier_code)
            if target_idx >= 0:
                self.classifierCombo.blockSignals(True)
                self.classifierCombo.setCurrentIndex(target_idx)
                self._previous_classifier_index = target_idx
                self.classifierCombo.blockSignals(False)
        self._active_preset = preset
        self._active_preset_label = preset.get("name", "Preset")
        self._set_checkbox(self.optunaCheck, preset.get("optuna", False))
        self.optunaTrialsSpin.setValue(int(preset.get("optuna_trials", self.optunaTrialsSpin.value())))
        self._set_checkbox(self.shapCheck, preset.get("shap", False))
        self.shapSampleSpin.setValue(int(preset.get("shap_sample", self.shapSampleSpin.value())))
        self._set_checkbox(self.smoteCheck, preset.get("smote", False))
        self.smoteKSpin.setValue(int(preset.get("smote_k", self.smoteKSpin.value())))
        self._set_checkbox(self.classWeightsCheck, preset.get("class_weights", False))
        strategy = preset.get("class_weight_strategy", self.classWeightStrategyCombo.currentText())
        idx = self.classWeightStrategyCombo.findText(strategy)
        if idx >= 0:
            self.classWeightStrategyCombo.setCurrentIndex(idx)
        self._set_checkbox(self.nestedCvCheck, preset.get("nested_cv", False))
        self.nestedInnerSpin.setValue(int(preset.get("nested_inner", self.nestedInnerSpin.value())))
        self.nestedOuterSpin.setValue(int(preset.get("nested_outer", self.nestedOuterSpin.value())))
        self.splitSpin.setValue(int(preset.get("split", self.splitSpin.value())))
        cv_mode = preset.get("cv_mode", self.cvModeCombo.currentText())
        cv_idx = self.cvModeCombo.findText(cv_mode)
        if cv_idx >= 0:
            self.cvModeCombo.setCurrentIndex(cv_idx)
        self._set_checkbox(self.reportBundleCheck, preset.get("report_bundle", False))
        self._set_checkbox(self.openReportCheck, preset.get("open_report", False))
        self._update_dynamic_state()
        self._update_preset_info(preset)

    def _update_preset_info(self, preset):
        # type: (Optional[Dict[str, object]]) -> None
        description = ""
        if isinstance(preset, dict):
            description = str(preset.get("description", "")).strip()
        self.presetDescription.setText(description)
        methods_summary = self._preset_methods_summary(preset)
        self.presetMethodsLabel.setText(methods_summary)

    def _on_preset_combo_changed(self, index):
        # type: (int) -> None
        preset = self.presetCombo.itemData(index)
        if not isinstance(preset, dict):
            self._apply_preset(None)
            return
        self._apply_preset(preset)

    def _preset_methods_summary(self, preset):
        # type: (Optional[Dict[str, object]]) -> str
        if not isinstance(preset, dict):
            return "Pick a preset to preview what it enables."
        features = []
        if preset.get("optuna") or preset.get("optuna_trials"):
            features.append("Optuna")
        if preset.get("shap"):
            features.append("SHAP")
        if preset.get("smote"):
            features.append("SMOTE")
        if preset.get("class_weights"):
            features.append("Class weights")
        if preset.get("nested_cv"):
            features.append("Nested CV")
        if preset.get("report_bundle"):
            features.append("Report bundle")
        cv = preset.get("cv_mode", "Random split").replace("_", " ").capitalize()
        split = preset.get("split", "")
        if split:
            features.append(f"{split}% split")
        if cv:
            features.append(cv)
        return " · ".join(features) if features else "Core model only."

    def _set_checkbox(self, checkbox, value):
        # type: (QCheckBox, bool) -> None
        checkbox.blockSignals(True)
        checkbox.setChecked(bool(value))
        checkbox.blockSignals(False)

    def _on_name_edited(self, _text):
        # type: (str) -> None
        self._user_edited_name = True

    def _try_auto_fill_name(self):
        # type: () -> None
        if self._user_edited_name:
            return
        new_name = self._build_auto_name()
        if not new_name or new_name == self._last_auto_name:
            return
        current_name = self.nameEdit.text().strip()
        if current_name and current_name != self._last_auto_name:
            return
        self._last_auto_name = new_name
        self.nameEdit.blockSignals(True)
        self.nameEdit.setText(new_name)
        self.nameEdit.blockSignals(False)

    def _build_auto_name(self):
        # type: () -> str
        classifier_name = self._current_classifier_name()
        preset_label = self._active_preset_label or "Custom"
        tags = []
        if self.optunaCheck.isChecked():
            tags.append("Optuna")
        if self.shapCheck.isChecked():
            tags.append("SHAP")
        if self.smoteCheck.isChecked():
            tags.append("SMOTE")
        if self.classWeightsCheck.isChecked():
            tags.append("Class weights")
        if self.nestedCvCheck.isChecked():
            tags.append("Nested CV")
        if not tags:
            tags.append("Core")
        cv_mode = self.cvModeCombo.currentText().replace("_", " ").title()
        return f"{preset_label} · {classifier_name} · {', '.join(tags)} · {self.splitSpin.value()}% {cv_mode}"

    def _current_classifier_name(self):
        # type: () -> str
        code = self.classifierCombo.itemData(self.classifierCombo.currentIndex())
        code = str(code or _CLASSIFIER_META[0][0])
        for c, name, *_ in _CLASSIFIER_META:
            if c == code:
                return name
        return code

    def _update_preset_description(self, preset):
        # type: (Optional[Dict[str, object]]) -> None
        description = ""
        if isinstance(preset, dict):
            description = str(preset.get("description", "")).strip()
        self.presetDescription.setText(description)

    def _build_recipe(self):
        # type: () -> Dict[str, object]
        base = normalize_recipe(_recipe_template())
        classifier_code = str(self.classifierCombo.currentData() or "GMM")

        extra = dict(base.get("extraParam", {}))
        extra.update(
            {
                "USE_OPTUNA": bool(self.optunaCheck.isChecked() and self.optunaCheck.isEnabled()),
                "OPTUNA_TRIALS": int(self.optunaTrialsSpin.value()),
                "COMPUTE_SHAP": bool(self.shapCheck.isChecked() and self.shapCheck.isEnabled()),
                "SHAP_OUTPUT": "",
                "SHAP_SAMPLE_SIZE": int(self.shapSampleSpin.value()),
                "USE_SMOTE": bool(self.smoteCheck.isChecked() and self.smoteCheck.isEnabled()),
                "SMOTE_K_NEIGHBORS": int(self.smoteKSpin.value()),
                "USE_CLASS_WEIGHTS": bool(self.classWeightsCheck.isChecked() and self.classWeightsCheck.isEnabled()),
                "CLASS_WEIGHT_STRATEGY": str(self.classWeightStrategyCombo.currentText()),
                "USE_NESTED_CV": bool(self.nestedCvCheck.isChecked()),
                "NESTED_INNER_CV": int(self.nestedInnerSpin.value()),
                "NESTED_OUTER_CV": int(self.nestedOuterSpin.value()),
                "CV_MODE": str(self.cvModeCombo.currentText()),
                "GENERATE_REPORT_BUNDLE": bool(self.reportBundleCheck.isChecked()),
                "OPEN_REPORT_IN_BROWSER": bool(self.openReportCheck.isChecked()),
            }
        )

        recipe = {
            "name": self.nameEdit.text().strip(),
            "classifier": {"code": classifier_code},
            "preprocessing": {},
            "features": {"bands": "all"},
            "postprocess": {
                "confidence_map": False,
                "save_model": False,
                "confusion_matrix": bool(self.reportBundleCheck.isChecked()),
            },
            "validation": {
                "split_percent": int(self.splitSpin.value()),
                "nested_cv": bool(self.nestedCvCheck.isChecked()),
                "nested_inner_cv": int(self.nestedInnerSpin.value()),
                "nested_outer_cv": int(self.nestedOuterSpin.value()),
                "cv_mode": str(self.cvModeCombo.currentText()),
            },
            "extraParam": extra,
        }
        return normalize_recipe(recipe)

    def _update_summary(self):
        # type: () -> None
        recipe = self._build_recipe()
        self._recipe = recipe
        self.summaryEdit.setPlainText(format_recipe_summary(recipe))
        self._try_auto_fill_name()

    def _accept_if_valid(self, run_after=False):
        # type: () -> None
        name = self.nameEdit.text().strip()
        if not name:
            QMessageBox.warning(self, "Recipe name required", "Please provide a name for this recipe.")
            return
        self._recipe = self._build_recipe()
        self._run_requested = bool(run_after)
        self.accept()

    def _run_recipe(self):
        self._accept_if_valid(run_after=True)

    def selected_recipe(self):
        # type: () -> Dict[str, object]
        return normalize_recipe(dict(self._recipe))

    def run_requested(self):
        # type: () -> bool
        return bool(self._run_requested)


class RecipeHubDialog(QDialog):
    """Quad-layout recipe hub inspired by e-commerce mega menus."""

    def __init__(self, parent=None, recipes=None, current_recipe_name="", compact_mode=True):
        # type: (Optional[QWidget], Optional[List[Dict[str, object]]], str, bool) -> None
        super(RecipeHubDialog, self).__init__(parent)
        self.setWindowTitle("Recipe Hub")
        self._compact_mode = bool(compact_mode)
        if self._compact_mode:
            self.resize(680, 430)
            self.setMinimumSize(640, 400)
        else:
            self.resize(960, 620)
            self.setMinimumSize(760, 460)
        self._command = "apply"
        self._selected_recipe_name = ""
        self._current_recipe_name = str(current_recipe_name or "").strip()
        self._active_category = ""
        self._active_chip = "ALL"
        self._preset_focus = ""
        self._recipes = [normalize_recipe(dict(r)) for r in (recipes or []) if isinstance(r, dict)]
        self._category_items = {}  # type: Dict[str, List[Dict[str, object]]]

        root = QGridLayout(self)
        if self._compact_mode:
            root.setContentsMargins(4, 4, 4, 4)
            root.setHorizontalSpacing(4)
            root.setVerticalSpacing(4)
        else:
            root.setContentsMargins(10, 10, 10, 10)
            root.setHorizontalSpacing(8)
            root.setVerticalSpacing(8)

        self.headerTitle = QLabel("Recipe Hub")
        self.headerTitle.setObjectName("recipeHubTitle")
        self.headerSubtitle = QLabel("Browse templates like a web mega menu: pick category, preview recipe, apply.")
        self.headerSubtitle.setObjectName("recipeHubSubtitle")
        self.fastPresetBtn = QToolButton()
        self.fastPresetBtn.setText("Fast")
        self.fastPresetBtn.setObjectName("hubQuickPreset")
        self.qualityPresetBtn = QToolButton()
        self.qualityPresetBtn.setText("Highest quality")
        self.qualityPresetBtn.setObjectName("hubQuickPreset")
        self.searchEdit = QLineEdit()
        self.searchEdit.setPlaceholderText("Search recipes...")
        self.searchEdit.setClearButtonEnabled(True)
        self.searchEdit.setObjectName("hubSearch")
        self.headerTools = QWidget()
        header_tools_layout = QHBoxLayout(self.headerTools)
        header_tools_layout.setContentsMargins(0, 0, 0, 0)
        header_tools_layout.setSpacing(4)
        header_tools_layout.addWidget(self.fastPresetBtn)
        header_tools_layout.addWidget(self.qualityPresetBtn)
        header_tools_layout.addWidget(self.searchEdit)
        if self._compact_mode:
            self.headerSubtitle.setVisible(False)
        root.addWidget(self.headerTitle, 0, 0, 1, 1)
        root.addWidget(self.headerTools, 0, 1, 1, 1, _qt_align_right())
        root.addWidget(self.headerSubtitle, 1, 0, 1, 2)

        self.topBar = QFrame()
        self.topBar.setObjectName("hubTopBar")
        top_layout = QHBoxLayout(self.topBar)
        top_layout.setContentsMargins(8, 6, 8, 6)
        top_layout.setSpacing(6)
        self.statsLabel = QLabel("")
        self.statsLabel.setObjectName("hubStatPill")
        top_layout.addWidget(self.statsLabel)
        self.chipButtons = {}  # type: Dict[str, QToolButton]
        for key, label in [
            ("ALL", "All"),
            ("OPTUNA", "Optuna"),
            ("SHAP", "SHAP"),
            ("SMOTE", "SMOTE"),
            ("CUSTOM", "Custom"),
        ]:
            btn = QToolButton()
            btn.setText(label)
            btn.setCheckable(True)
            btn.setObjectName("hubChip")
            btn.clicked.connect(lambda _checked=False, k=key: self._set_active_chip(k))
            self.chipButtons[key] = btn
            top_layout.addWidget(btn)
        top_layout.addStretch()
        self.sortCombo = QComboBox()
        self.sortCombo.addItems(["Featured", "Name (A-Z)", "Fastest", "Highest Accuracy"])
        self.sortCombo.setObjectName("hubSort")
        top_layout.addWidget(self.sortCombo)
        root.addWidget(self.topBar, 2, 0, 1, 2)
        if self._compact_mode:
            self.topBar.setVisible(False)

        categories_group = QGroupBox("Categories")
        categories_group.setObjectName("hubPanel")
        categories_layout = QVBoxLayout(categories_group)
        categories_layout.setContentsMargins(4, 8, 4, 4)
        self.categoryList = QListWidget()
        self.categoryList.setObjectName("hubList")
        self.categoryList.setSpacing(1 if self._compact_mode else 4)
        self.categoryList.setVerticalScrollBarPolicy(_Qt_ScrollBarAsNeeded)
        self.categoryList.setHorizontalScrollBarPolicy(_Qt_ScrollBarAlwaysOff)
        categories_layout.addWidget(self.categoryList)
        root.addWidget(categories_group, 3, 0)
        if self._compact_mode:
            categories_group.setMaximumWidth(220)

        recipes_group = QGroupBox("Recipes")
        recipes_group.setObjectName("hubPanel")
        recipes_layout = QVBoxLayout(recipes_group)
        recipes_layout.setContentsMargins(4, 8, 4, 4)
        self.recipeList = QListWidget()
        self.recipeList.setObjectName("hubList")
        self.recipeList.setSpacing(1 if self._compact_mode else 4)
        recipes_layout.addWidget(self.recipeList)
        root.addWidget(recipes_group, 3, 1)

        actions_group = QGroupBox("Quick Actions")
        actions_group.setObjectName("hubPanel")
        actions_layout = QVBoxLayout(actions_group)
        actions_layout.setContentsMargins(4, 8, 4, 4)
        self.createBtn = QPushButton("Create / Customize...")
        self.importBtn = QPushButton("Import Recipe...")
        self.exportBtn = QPushButton("Export Selected")
        self.createBtn.setObjectName("hubPrimary")
        self.importBtn.setObjectName("hubSecondary")
        self.exportBtn.setObjectName("hubSecondary")
        actions_layout.addWidget(self.createBtn)
        actions_layout.addWidget(self.importBtn)
        actions_layout.addWidget(self.exportBtn)
        actions_layout.addStretch()
        root.addWidget(actions_group, 4, 0)
        if self._compact_mode:
            actions_group.setMaximumWidth(220)

        details_group = QGroupBox("Recipe Details")
        details_group.setObjectName("hubPanel")
        details_layout = QVBoxLayout(details_group)
        details_layout.setContentsMargins(4, 8, 4, 4)
        self.detailsLabel = QLabel("Select a recipe to view details.")
        self.detailsLabel.setWordWrap(True)
        self.detailsLabel.setTextFormat(Qt.TextFormat.RichText)
        self.detailsLabel.setObjectName("detailsCard")
        details_layout.addWidget(self.detailsLabel)
        footer = QHBoxLayout()
        footer.addStretch()
        self.applyBtn = QPushButton("Apply Recipe")
        self.cancelBtn = QPushButton("Close")
        self.applyBtn.setObjectName("hubPrimary")
        self.cancelBtn.setObjectName("hubGhost")
        self.applyBtn.setEnabled(False)
        if self._compact_mode:
            self.createBtn.setFixedHeight(26)
            self.importBtn.setFixedHeight(26)
            self.exportBtn.setFixedHeight(26)
            self.applyBtn.setFixedHeight(26)
            self.cancelBtn.setFixedHeight(26)
        footer.addWidget(self.cancelBtn)
        footer.addWidget(self.applyBtn)
        details_layout.addLayout(footer)
        root.addWidget(details_group, 4, 1)
        if self._compact_mode:
            actions_group.setMaximumHeight(150)
            details_group.setMaximumHeight(190)

        root.setColumnStretch(0, 3)
        root.setColumnStretch(1, 7)
        root.setRowStretch(3, 5 if self._compact_mode else 7)
        root.setRowStretch(4, 2 if self._compact_mode else 6)

        self.categoryList.currentRowChanged.connect(self._on_category_changed)
        self.searchEdit.textChanged.connect(self._on_search_changed)
        self.fastPresetBtn.clicked.connect(self._select_fast_recipe)
        self.qualityPresetBtn.clicked.connect(self._select_highest_quality_recipe)
        self.sortCombo.currentIndexChanged.connect(self._on_sort_changed)
        self.recipeList.currentItemChanged.connect(self._on_recipe_changed)
        self.recipeList.itemDoubleClicked.connect(lambda _item: self._apply_selection())
        self.applyBtn.clicked.connect(self._apply_selection)
        self.cancelBtn.clicked.connect(self.reject)

        self.createBtn.clicked.connect(lambda: self._finish_with_command("create"))
        self.importBtn.clicked.connect(lambda: self._finish_with_command("import"))
        self.exportBtn.clicked.connect(lambda: self._finish_with_command("export"))
        self._alt_f4_shortcut = QShortcut(QKeySequence("Alt+F4"), self)
        self._alt_f4_shortcut.activated.connect(self.reject)

        self._apply_web_style()
        self._populate_categories()
        self._set_active_chip("ALL")
        self._restore_initial_selection()

    def command(self):
        # type: () -> str
        return self._command

    def selected_recipe_name(self):
        # type: () -> str
        return self._selected_recipe_name

    def _finish_with_command(self, command_name):
        # type: (str) -> None
        self._command = command_name
        self.accept()

    def _populate_categories(self):
        # type: () -> None
        self.categoryList.clear()
        self._category_items = {}
        self._categories = []  # type: List[str]
        templates_by_category = {"Beginner": [], "Intermediate": [], "Advanced": []}
        user_recipes = []
        for recipe in self._recipes:
            if is_builtin_recipe(recipe):
                metadata = recipe.get("metadata", {})
                category = metadata.get("category", "intermediate") if isinstance(metadata, dict) else "intermediate"
                category = str(category).capitalize()
                if category not in templates_by_category:
                    category = "Intermediate"
                templates_by_category[category].append(recipe)
            else:
                user_recipes.append(recipe)

        all_recipes = list(self._recipes)
        self._categories.append("All")
        self._category_items["All"] = all_recipes
        item = QListWidgetItem(f"All ({len(all_recipes)})")
        item.setSizeHint(QSize(0, 24 if self._compact_mode else 34))
        self.categoryList.addItem(item)

        for label in ("Beginner", "Intermediate", "Advanced"):
            count = len(templates_by_category[label])
            if count > 0:
                self._categories.append(label)
                self._category_items[label] = templates_by_category[label]
                item = QListWidgetItem(f"{label} ({count})")
                item.setSizeHint(QSize(0, 24 if self._compact_mode else 34))
                self.categoryList.addItem(item)
        if user_recipes:
            self._categories.append("My Recipes")
            self._category_items["My Recipes"] = user_recipes
            item = QListWidgetItem(f"My Recipes ({len(user_recipes)})")
            item.setSizeHint(QSize(0, 24 if self._compact_mode else 34))
            self.categoryList.addItem(item)

        if self.categoryList.count() > 0:
            self.categoryList.setCurrentRow(0)
        self._autosize_category_list()

    def _autosize_category_list(self):
        # type: () -> None
        if self.categoryList.count() <= 0:
            return
        default_row_height = 24 if self._compact_mode else 34
        row_heights = []
        for idx in range(self.categoryList.count()):
            hint = self.categoryList.sizeHintForRow(idx)
            row_heights.append(hint if hint > 0 else default_row_height)
        content_height = sum(row_heights)
        spacing = self.categoryList.spacing()
        frame = self.categoryList.frameWidth() * 2
        visible = content_height + (spacing * max(0, self.categoryList.count() - 1)) + frame + 8
        # Keep a little headroom to avoid clipping/auto-scroll jitter on selection.
        self.categoryList.setMinimumHeight(visible)
        self.categoryList.setMaximumHeight(visible + default_row_height)

    def _recipes_for_category(self, category):
        # type: (str) -> List[Dict[str, object]]
        if category not in self._category_items:
            return list(self._category_items.get("All", []))
        return list(self._category_items.get(category, []))

    def _recipe_feature_tags(self, recipe):
        # type: (Dict[str, object]) -> List[str]
        extra = recipe.get("extraParam", {})
        tags = []
        if extra.get("USE_OPTUNA"):
            tags.append("Optuna")
        if extra.get("COMPUTE_SHAP"):
            tags.append("SHAP")
        if extra.get("USE_SMOTE"):
            tags.append("SMOTE")
        if extra.get("USE_CLASS_WEIGHTS"):
            tags.append("Class weights")
        if extra.get("USE_NESTED_CV") or recipe.get("validation", {}).get("nested_cv"):
            tags.append("Nested CV")
        return tags

    def _classifier_name(self, recipe):
        # type: (Dict[str, object]) -> str
        classifier = recipe.get("classifier", {})
        classifier_code = str(classifier.get("code", "GMM"))
        for code, label, _sk, _xgb, _cb in _CLASSIFIER_META:
            if code == classifier_code:
                return label
        return classifier_code

    def _accuracy_rank(self, recipe):
        # type: (Dict[str, object]) -> int
        value = str(recipe.get("expected_accuracy_class", "")).lower()
        if "very_high" in value or "highest" in value:
            return 4
        if "high" in value:
            return 3
        if "medium" in value:
            return 2
        if "low" in value or "baseline" in value:
            return 1
        return 2

    def _runtime_rank(self, recipe):
        # type: (Dict[str, object]) -> int
        value = str(recipe.get("expected_runtime_class", "")).lower()
        if "fast" in value:
            return 1
        if "slow" in value:
            return 3
        return 2

    def _sort_recipes(self, recipes):
        # type: (List[Dict[str, object]]) -> List[Dict[str, object]]
        mode = self.sortCombo.currentText().strip().lower()
        items = list(recipes)
        if mode.startswith("name"):
            return sorted(items, key=lambda r: str(r.get("name", "")).lower())
        if mode.startswith("fastest"):
            return sorted(items, key=lambda r: (self._runtime_rank(r), str(r.get("name", "")).lower()))
        if mode.startswith("highest"):
            return sorted(items, key=lambda r: (-self._accuracy_rank(r), str(r.get("name", "")).lower()))
        return sorted(
            items,
            key=lambda r: (
                0 if is_builtin_recipe(r) else 1,
                self._runtime_rank(r),
                -self._accuracy_rank(r),
                str(r.get("name", "")).lower(),
            ),
        )

    def _passes_chip_filter(self, recipe):
        # type: (Dict[str, object]) -> bool
        if self._active_chip == "ALL":
            return True
        tags = {t.upper() for t in self._recipe_feature_tags(recipe)}
        if self._active_chip == "CUSTOM":
            return not is_builtin_recipe(recipe)
        return self._active_chip in tags

    def _set_active_chip(self, key, clear_preset=True):
        # type: (str, bool) -> None
        if clear_preset:
            self._preset_focus = ""
        self._active_chip = key
        for chip_key, btn in self.chipButtons.items():
            btn.setChecked(chip_key == key)
        self._rebuild_recipe_list()

    def _apply_preset_focus(self, recipes):
        # type: (List[Dict[str, object]]) -> List[Dict[str, object]]
        if not recipes:
            return []
        if self._preset_focus == "FAST":
            best_runtime = min(self._runtime_rank(r) for r in recipes)
            return [r for r in recipes if self._runtime_rank(r) == best_runtime]
        if self._preset_focus == "QUALITY":
            best_quality = max(self._accuracy_rank(r) for r in recipes)
            return [r for r in recipes if self._accuracy_rank(r) == best_quality]
        return recipes

    def _update_stats_pill(self):
        # type: () -> None
        search_term = self.searchEdit.text().strip()
        if search_term:
            total = len(self._recipes)
            category = "All"
        else:
            total = len(self._recipes_for_category(self._active_category)) if self._active_category else 0
            category = self._active_category if self._active_category else "None"
        shown = self.recipeList.count()
        chip = self.chipButtons.get(self._active_chip)
        chip_label = chip.text() if chip else "All"
        preset_label = ""
        if self._preset_focus == "FAST":
            preset_label = " | Preset: Fast"
        elif self._preset_focus == "QUALITY":
            preset_label = " | Preset: Highest quality"
        self.statsLabel.setText(f"{shown} / {total} recipes | {category} | Filter: {chip_label}{preset_label}")

    def _build_recipe_card_widget(self, recipe):
        # type: (Dict[str, object]) -> QWidget
        # Legacy helper kept for compatibility. Current UI uses title-only rows.
        card = QFrame()
        card.setObjectName("recipeCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)

        name = str(recipe.get("name", "Unnamed Recipe"))
        classifier_name = self._classifier_name(recipe)
        metadata = recipe.get("metadata", {})
        category = metadata.get("category", "Custom") if isinstance(metadata, dict) else "Custom"
        description = str(recipe.get("description", "No description available"))
        description = description if len(description) <= 130 else description[:127] + "..."
        runtime = str(recipe.get("expected_runtime_class", "medium")).capitalize()
        accuracy = str(recipe.get("expected_accuracy_class", "high")).capitalize()
        tags = self._recipe_feature_tags(recipe)

        top = QLabel(
            f"<span style='font-size:14px; font-weight:700; color:#102a43;'>{name}</span> "
            f"<span style='color:#5f748a;'>({classifier_name})</span>"
        )
        top.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(top)

        meta = QLabel(
            f"<span style='color:#37516a;'>Category: {category}</span>  •  "
            f"<span style='color:#37516a;'>Runtime: {runtime}</span>  •  "
            f"<span style='color:#37516a;'>Accuracy: {accuracy}</span>"
        )
        meta.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(meta)

        desc = QLabel(description)
        desc.setWordWrap(True)
        desc.setStyleSheet("color:#334e68;")
        layout.addWidget(desc)

        badges = QLabel("  ".join([f"#{t.replace(' ', '')}" for t in tags]) if tags else "#Baseline")
        badges.setStyleSheet("color:#0b74de; font-weight:600;")
        layout.addWidget(badges)
        return card

    def _rebuild_recipe_list(self):
        # type: () -> None
        self.recipeList.clear()
        self.applyBtn.setEnabled(False)
        self.detailsLabel.setText("Select a recipe to view details.")
        if not self._active_category or self._active_category not in self._category_items:
            self._active_category = "All"
        search_term = self.searchEdit.text().strip().lower()
        base_recipes = list(self._recipes) if search_term else self._recipes_for_category(self._active_category)
        recipes = self._sort_recipes(base_recipes)
        recipes = self._apply_preset_focus(recipes)
        for recipe in recipes:
            if not self._passes_chip_filter(recipe):
                continue
            name = str(recipe.get("name", "Unnamed Recipe"))
            desc = str(recipe.get("description", ""))
            classifier_code = str(recipe.get("classifier", {}).get("code", "GMM")).lower()
            tags = [tag.lower() for tag in self._recipe_feature_tags(recipe)]
            blob = f"{name} {desc} {classifier_code} {' '.join(tags)}".lower()
            if search_term and search_term not in blob:
                continue
            item = QListWidgetItem(name)
            item.setData(_Qt_UserRole, name)
            item.setToolTip(desc)
            item.setSizeHint(QSize(0, 24 if self._compact_mode else 32))
            self.recipeList.addItem(item)
        if self.recipeList.count() > 0:
            self.recipeList.setCurrentRow(0)
        else:
            self.detailsLabel.setText("No recipes match this filter.")
        self._update_stats_pill()

    def _on_category_changed(self, row):
        # type: (int) -> None
        self._preset_focus = ""
        if row < 0 or row >= len(getattr(self, "_categories", [])):
            self._active_category = "All"
            self._rebuild_recipe_list()
            return
        self._active_category = self._categories[row]
        self._rebuild_recipe_list()

    def _on_search_changed(self, _text):
        # type: (str) -> None
        self._preset_focus = ""
        # Search always operates on All recipes; keep All selected while filtering.
        if self.searchEdit.text().strip() and self.categoryList.count() > 0 and self.categoryList.currentRow() != 0:
            self.categoryList.setCurrentRow(0)
            return
        self._rebuild_recipe_list()

    def _on_sort_changed(self, _index):
        # type: (int) -> None
        self._preset_focus = ""
        self._rebuild_recipe_list()

    def _ensure_all_category_selected(self):
        # type: () -> None
        if self.categoryList.count() <= 0:
            return
        if self.categoryList.currentRow() != 0:
            self.categoryList.setCurrentRow(0)

    def _select_fast_recipe(self):
        # type: () -> None
        self._ensure_all_category_selected()
        self.searchEdit.clear()
        idx = self.sortCombo.findText("Fastest")
        if idx >= 0:
            self.sortCombo.setCurrentIndex(idx)
        self._preset_focus = "FAST"
        self._set_active_chip("ALL", clear_preset=False)
        self._rebuild_recipe_list()
        if self.recipeList.count() > 0:
            self.recipeList.setCurrentRow(0)

    def _select_highest_quality_recipe(self):
        # type: () -> None
        self._ensure_all_category_selected()
        self.searchEdit.clear()
        idx = self.sortCombo.findText("Highest Accuracy")
        if idx >= 0:
            self.sortCombo.setCurrentIndex(idx)
        self._preset_focus = "QUALITY"
        self._set_active_chip("ALL", clear_preset=False)
        self._rebuild_recipe_list()
        if self.recipeList.count() > 0:
            self.recipeList.setCurrentRow(0)

    def _details_html(self, recipe):
        # type: (Dict[str, object]) -> str
        name = str(recipe.get("name", "Unnamed Recipe"))
        description = str(recipe.get("description", "No description available"))
        classifier = recipe.get("classifier", {})
        classifier_code = str(classifier.get("code", "GMM"))
        classifier_name = classifier_code
        for code, label, _sk, _xgb, _cb in _CLASSIFIER_META:
            if code == classifier_code:
                classifier_name = label
                break
        metadata = recipe.get("metadata", {})
        category = metadata.get("category", "Custom") if isinstance(metadata, dict) else "Custom"
        extra = recipe.get("extraParam", {})
        features = []
        if extra.get("USE_OPTUNA"):
            features.append("Optuna")
        if extra.get("COMPUTE_SHAP"):
            features.append("SHAP")
        if extra.get("USE_SMOTE"):
            features.append("SMOTE")
        if extra.get("USE_CLASS_WEIGHTS"):
            features.append("Class weights")
        if extra.get("USE_NESTED_CV") or recipe.get("validation", {}).get("nested_cv"):
            features.append("Nested CV")
        features_text = ", ".join(features) if features else "Baseline"
        guidance = ""
        if classifier_code == "CB":
            guidance = (
                "<br><span style='color:#2f6f44;'>"
                "CatBoost typically delivers stronger accuracy than Random Forest with efficient CPU usage."
                "</span>"
            )
        return (
            f"<b>{name}</b><br>"
            f"<span style='color:#2f4f6a;'><b>{classifier_name}</b> | {category}</span><br>"
            f"<span style='color:#5f748a;'>Features: {features_text}</span><br><br>"
            f"{description}{guidance}<br><br>"
            f"<span style='color:#7c8ea1;'>Tip: double-click recipe card to apply instantly.</span>"
        )

    def _on_recipe_changed(self, current, _previous):
        # type: (Optional[QListWidgetItem], Optional[QListWidgetItem]) -> None
        if current is None:
            self._selected_recipe_name = ""
            self.applyBtn.setEnabled(False)
            self.detailsLabel.setText("Select a recipe to view details.")
            return
        recipe_name = str(current.data(_Qt_UserRole) or "").strip()
        self._selected_recipe_name = recipe_name
        self.applyBtn.setEnabled(bool(recipe_name))
        selected = None
        for recipe in self._recipes:
            if str(recipe.get("name", "")).strip() == recipe_name:
                selected = recipe
                break
        if selected is None:
            self.detailsLabel.setText("Select a recipe to view details.")
            return
        self.detailsLabel.setText(self._details_html(selected))

    def _restore_initial_selection(self):
        # type: () -> None
        # Always start on All Recipes; optionally pre-select current recipe in that list.
        if self.categoryList.count() > 0:
            self.categoryList.setCurrentRow(0)
        if not self._current_recipe_name or self.recipeList.count() <= 0:
            return
        target = self._current_recipe_name
        for idx in range(self.recipeList.count()):
            item = self.recipeList.item(idx)
            if item and str(item.data(_Qt_UserRole) or "").strip() == target:
                self.recipeList.setCurrentRow(idx)
                break

    def _apply_selection(self):
        # type: () -> None
        if not self._selected_recipe_name:
            return
        self._command = "apply"
        self.accept()

    def _apply_web_style(self):
        # type: () -> None
        if self._compact_mode:
            # Compact mode: mimic QGIS plugin-manager palette and density.
            self.setStyleSheet(
                """
                QDialog {
                    background: #efefef;
                }
                QLabel#recipeHubTitle {
                    color: #111111;
                    font-size: 14px;
                    font-weight: 700;
                }
                QLabel#recipeHubSubtitle {
                    color: #555555;
                    font-size: 11px;
                }
                QGroupBox {
                    background: #f7f7f7;
                    border: 0;
                    border-radius: 0;
                    margin-top: 6px;
                    color: #222222;
                    font-weight: 600;
                }
                QGroupBox::title {
                    subcontrol-origin: margin;
                    left: 6px;
                    padding: 0 3px;
                }
                QLineEdit#hubSearch, QComboBox#hubSort {
                    background: #ffffff;
                    border: 0;
                    border-radius: 0;
                    padding: 2px 6px;
                    color: #222222;
                }
                QToolButton#hubQuickPreset {
                    background: #f4f4f4;
                    color: #222222;
                    border: 0;
                    padding: 2px 7px;
                    min-height: 22px;
                }
                QToolButton#hubQuickPreset:hover {
                    background: #eaeaea;
                }
                QListWidget#hubList {
                    background: #ffffff;
                    border: 0;
                    outline: 0;
                }
                QListWidget#hubList::item {
                    border: 0;
                    padding: 2px 6px;
                    color: #222222;
                }
                QListWidget#hubList::item:selected {
                    background: #d9d9d9;
                    color: #111111;
                }
                QListWidget#hubList::item:hover {
                    background: #ececec;
                }
                QLabel#detailsCard {
                    background: #ffffff;
                    border: 0;
                    border-radius: 0;
                    padding: 6px;
                    color: #222222;
                }
                QPushButton {
                    background: #f4f4f4;
                    color: #222222;
                    border: 0;
                    border-radius: 0;
                    padding: 2px 8px;
                    min-height: 22px;
                }
                QPushButton:hover {
                    background: #eaeaea;
                }
                QPushButton:pressed {
                    background: #dddddd;
                }
                """
            )
            return

        self.setStyleSheet(
            """
            QDialog {
                background: #f3f3f3;
            }
            QLabel#recipeHubTitle {
                color: #202020;
                font-size: 16px;
                font-weight: 700;
            }
            QLabel#recipeHubSubtitle {
                color: #4a4a4a;
                font-size: 11px;
            }
            QFrame#hubTopBar {
                background: #f3f3f3;
                border: 1px solid #d0d0d0;
                border-radius: 0;
            }
            QLabel#hubStatPill {
                color: #333333;
                background: #f3f3f3;
                border: 1px solid #d0d0d0;
                border-radius: 0;
                padding: 3px 8px;
                font-weight: 500;
            }
            QToolButton#hubChip {
                background: #f8f8f8;
                color: #333333;
                border: 1px solid #d0d0d0;
                border-radius: 0;
                padding: 3px 8px;
            }
            QToolButton#hubChip:checked {
                background: #e6edf7;
                border: 1px solid #8ca9cc;
                color: #1f3f5f;
                font-weight: 700;
            }
            QComboBox#hubSort {
                border: 1px solid #c6c6c6;
                border-radius: 0;
                padding: 4px 8px;
                background: #ffffff;
            }
            QGroupBox#hubPanel {
                border: 1px solid #d0d0d0;
                border-radius: 0;
                margin-top: 6px;
                background: #ffffff;
                font-weight: 600;
                color: #2a2a2a;
            }
            QGroupBox#hubPanel::title {
                subcontrol-origin: margin;
                left: 6px;
                padding: 0 6px;
            }
            QLineEdit#hubSearch {
                border: 1px solid #c6c6c6;
                border-radius: 0;
                padding: 3px 6px;
                background: #ffffff;
                min-width: 200px;
                max-width: 240px;
            }
            QToolButton#hubQuickPreset {
                background: #f8f8f8;
                color: #252525;
                border: 1px solid #c6c6c6;
                border-radius: 0;
                padding: 1px 6px;
                min-height: 22px;
            }
            QLineEdit#hubSearch:focus {
                border: 1px solid #2196f3;
                background: #ffffff;
            }
            QListWidget#hubList {
                border: 1px solid #d0d0d0;
                background: #ffffff;
                padding: 0;
                outline: 0;
            }
            QListWidget#hubList::item {
                background: #ffffff;
                border: 0;
                border-bottom: 1px solid #ececec;
                border-radius: 0;
                padding: 2px 8px;
                color: #252525;
            }
            QListWidget#hubList::item:hover {
                background: #f3f3f3;
            }
            QListWidget#hubList::item:selected {
                background: #e6edf7;
                border: 0;
                color: #1f3f5f;
                font-weight: 700;
            }
            QFrame#recipeCard {
                background: transparent;
                border: 0;
            }
            QLabel#detailsCard {
                background: #ffffff;
                border: 1px solid #d0d0d0;
                border-radius: 0;
                padding: 6px;
                color: #252525;
            }
            QPushButton#hubPrimary {
                background: #f8f8f8;
                color: #252525;
                border: 1px solid #c6c6c6;
                border-radius: 0;
                padding: 1px 6px;
                font-weight: 600;
                min-height: 22px;
            }
            QPushButton#hubPrimary:hover {
                background: #f0f0f0;
            }
            QPushButton#hubSecondary, QPushButton#hubGhost {
                background: #f8f8f8;
                color: #252525;
                border: 1px solid #c6c6c6;
                border-radius: 0;
                padding: 1px 6px;
                min-height: 22px;
            }
            QPushButton#hubSecondary:hover, QPushButton#hubGhost:hover {
                background: #f0f0f0;
                border: 1px solid #b8b8b8;
            }
            """
        )


class QuickClassificationPanel(QWidget):
    """The dzetsaka panel: pick the data and an algorithm, run, see the progress.

    Settings most users can leave alone are folded under "More options". Whatever is
    missing is written in the panel itself, next to the button, instead of in a pop-up.
    """

    classificationRequested = pyqtSignal(dict)

    # Field names that usually hold the class, best first, and names that never do
    _CLASS_FIELD_NAMES = ("class", "classe", "label", "code", "landcover", "land_cover", "lc", "type", "gridcode")
    _ID_FIELD_NAMES = ("fid", "id", "ogc_fid", "objectid", "gid", "uid")
    _LAST_FOLDER_SETTING = "/dzetsaka/lastFolder"
    _MAX_FEATURES_SUMMARIZED = 50000

    def __init__(self, parent=None, installer=None):
        super(QuickClassificationPanel, self).__init__(parent)
        self._installer = installer
        self._deps = installed_packages()
        self._recipes = load_recipes(QSettings())
        self._recipe_extra_params = {}  # type: Dict[str, object]
        self._applying_recipe = False
        self._model_path = ""
        self._previous_algorithm = 0
        self._field_error = ""
        self._class_counts = Counter()  # type: Counter
        self._task = None
        self._run_message = ""

        self._setup_ui()
        self._setup_shortcuts()
        _recipe_notifier.recipesUpdated.connect(self.reload_recipes_from_settings)

    # ------------------------------------------------------------------ layout

    def _setup_ui(self):
        # type: () -> None
        from qgis.core import QgsMapLayerProxyModel, QgsProviderRegistry
        from qgis.gui import QgsCollapsibleGroupBox, QgsMapLayerComboBox

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # --- data
        form = QGridLayout()
        form.setColumnStretch(1, 1)
        form.setVerticalSpacing(6)

        self._raster_combo = QgsMapLayerComboBox()
        self._raster_combo.setAllowEmptyLayer(True)
        self._raster_combo.setExcludedProviders(
            [key for key in QgsProviderRegistry.instance().providerList() if key != "gdal"]
        )
        self._raster_combo.setFilters(getattr(QgsMapLayerProxyModel, "Filter", QgsMapLayerProxyModel).RasterLayer)
        self._raster_combo.setToolTip("Image to classify.")
        self.rasterBrowse = self._browse_button("Open an image file", self._browse_raster)
        self._add_row(form, 0, "Image", self._raster_combo, self.rasterBrowse)

        self._vector_combo = QgsMapLayerComboBox()
        self._vector_combo.setAllowEmptyLayer(True)
        self._vector_combo.setFilters(getattr(QgsMapLayerProxyModel, "Filter", QgsMapLayerProxyModel).HasGeometry)
        self._vector_combo.setToolTip("Polygons (or points) drawn over places whose class you know.")
        self.vectorBrowse = self._browse_button("Open a vector file", self._browse_vector)
        self._training_label = self._add_row(form, 1, "Training data", self._vector_combo, self.vectorBrowse)

        self.classFieldCombo = QComboBox()
        self.classFieldCombo.setToolTip("Field that holds the class of each polygon: a name (forest, water…) or a number (1, 2, 3…)")
        self._field_label = self._add_row(form, 2, "Class field", self.classFieldCombo)

        self.fieldStatusLabel = QLabel("")
        self.fieldStatusLabel.setWordWrap(True)
        form.addWidget(self.fieldStatusLabel, 3, 1)
        self.classListButton = QToolButton()
        self.classListButton.setText("List…")
        self.classListButton.setToolTip("Show every class and how much training data it has.")
        self.classListButton.clicked.connect(self._show_class_list)
        form.addWidget(self.classListButton, 3, 2)

        self.classifierCombo = QComboBox()
        for _code, name, _sk, _xgb, _cb in _CLASSIFIER_META:
            self.classifierCombo.addItem(name)
        self.classifierCombo.insertSeparator(len(_CLASSIFIER_META))
        self.classifierCombo.addItem("Use a saved model…")
        self._saved_model_index = self.classifierCombo.count() - 1
        self.classifierCombo.setToolTip(
            "Gaussian Mixture Model is fast and needs no extra package. "
            "Random Forest is a good next choice.<br>"
            "<i>Use a saved model</i> skips the training."
        )
        self._add_row(form, 4, "Algorithm", self.classifierCombo)

        self.outputFile = self._file_widget("Temporary file", "GeoTIFF (*.tif)")
        self._add_row(form, 5, "Save map as", self.outputFile, span=2)
        root.addLayout(form)

        self.reportCheck = QCheckBox("Accuracy report")
        self.reportCheck.setChecked(True)
        self.reportCheck.setToolTip(
            "Keeps part of the training data aside, compares it with the result, "
            "and opens a report with the confusion matrix and the scores of each class."
        )
        root.addWidget(self.reportCheck)

        # --- options most users can ignore
        self.moreOptions = QgsCollapsibleGroupBox("More options")
        self.moreOptions.setSaveCollapsedState(False)
        options = QVBoxLayout(self.moreOptions)
        options.setContentsMargins(4, 4, 4, 4)
        options.setSpacing(6)

        recipe_row = QHBoxLayout()
        recipe_row.addWidget(QLabel("Recipe"))
        self.recipeCombo = _InWindowPopupComboBox()
        self.recipeCombo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.recipeCombo.setMinimumContentsLength(8)  # long names elide so the dock can be narrow
        # Scrollable popup: some styles otherwise list every item and run off-screen.
        self.recipeCombo.setStyleSheet("QComboBox { combobox-popup: 0; }")
        self.recipeCombo.setMaxVisibleItems(10)
        self.recipeCombo.setToolTip("Saved set of options. Choosing one sets the algorithm and the options below.")
        recipe_row.addWidget(self.recipeCombo, 1)
        self.recipeHubBtn = QPushButton("Manage…")
        self.recipeHubBtn.setToolTip("Create, import, export and compare recipes.")
        self.recipeHubBtn.clicked.connect(self._open_recipe_hub)
        recipe_row.addWidget(self.recipeHubBtn)
        options.addLayout(recipe_row)

        self.confidenceCheck = self._option("Confidence map", "Second raster: how sure the model is, for each pixel.")
        self.optunaCheck = self._option(
            "Tune the settings (Optuna, slow)", "Tries many settings of the algorithm and keeps the best."
        )
        self.weightsCheck = self._option(
            "Weight rare classes more", "Helps when some classes have far fewer training pixels than others."
        )
        self.smoteCheck = self._option(
            "Oversample rare classes (SMOTE)", "Adds synthetic samples to classes with few training pixels."
        )
        self.shapCheck = self._option(
            "Band importance (SHAP, slow)", "Adds to the report how much each band counts."
        )
        for check in (self.confidenceCheck, self.optunaCheck, self.weightsCheck, self.smoteCheck, self.shapCheck):
            options.addWidget(check)

        holdout_row = QHBoxLayout()
        self.holdoutLabel = QLabel("Hold out")
        holdout_row.addWidget(self.holdoutLabel)
        self.holdoutLabel.setToolTip("Share of the training data set aside to check the accuracy.")
        self.holdoutSpin = QSpinBox()
        self.holdoutSpin.setRange(5, 90)
        self.holdoutSpin.setValue(25)
        self.holdoutSpin.setSuffix(" %")
        holdout_row.addWidget(self.holdoutSpin)
        self.holdoutUnitCombo = QComboBox()
        self.holdoutUnitCombo.addItem("of polygons", "POLYGON_GROUP")
        self.holdoutUnitCombo.addItem("of pixels", "RANDOM_SPLIT")
        self.holdoutUnitCombo.setToolTip(
            "Pixels of one polygon look alike. Setting whole polygons aside gives an honest accuracy; "
            "setting pixels aside gives a higher one than you will get elsewhere on the map."
        )
        holdout_row.addWidget(self.holdoutUnitCombo, 1)
        options.addLayout(holdout_row)

        model_row = QHBoxLayout()
        self.saveModelLabel = QLabel("Save model as")
        model_row.addWidget(self.saveModelLabel)
        self.modelFile = self._file_widget("Not saved", "dzetsaka model (*.model)")
        self.modelFile.setToolTip("A saved model can classify other images without training again.")
        model_row.addWidget(self.modelFile, 1)
        options.addLayout(model_row)

        self.checkQualityBtn = QPushButton("Check training data…")
        self.checkQualityBtn.setToolTip(
            "Looks for classes with few samples, unbalanced classes, invalid geometries and clustered samples."
        )
        self.checkQualityBtn.clicked.connect(self._check_data_quality)
        self.checkQualityBtn.setVisible(_QUALITY_CHECKER_AVAILABLE)
        options.addWidget(self.checkQualityBtn)
        self.moreOptions.setCollapsed(True)
        root.addWidget(self.moreOptions)

        # --- run
        install_row = QHBoxLayout()
        self.depStatusLabel = QLabel()
        self.depStatusLabel.setWordWrap(True)
        install_row.addWidget(self.depStatusLabel, 1)
        self.installButton = QPushButton("Install")
        self.installButton.setToolTip(f"Installs the dzetsaka packages: {_full_bundle_label()}")
        self.installButton.clicked.connect(self._install_missing)
        install_row.addWidget(self.installButton)
        root.addLayout(install_row)

        self.runButton = QPushButton("Run classification")
        self.runButton.setObjectName("quickPrimaryAction")
        self.runButton.setMinimumHeight(30)
        self.runButton.setToolTip("Train on your data, then classify the image.")
        self.runButton.clicked.connect(self._emit_config)
        self.runButton.setStyleSheet(
            "QPushButton#quickPrimaryAction:enabled { background-color: #2b7cd3; color: white; "
            "border: 1px solid #1f5fa0; border-radius: 3px; font-weight: 700; padding: 4px 14px; }"
            "QPushButton#quickPrimaryAction:enabled:hover { background-color: #2369b3; }"
        )
        root.addWidget(self.runButton)

        progress_row = QHBoxLayout()
        self.progressBar = QProgressBar()
        progress_row.addWidget(self.progressBar, 1)
        self.cancelButton = QPushButton("Cancel")
        self.cancelButton.clicked.connect(self._cancel_task)
        progress_row.addWidget(self.cancelButton)
        root.addLayout(progress_row)
        self.progressBar.setVisible(False)
        self.cancelButton.setVisible(False)

        self.statusLabel = QLabel("")
        self.statusLabel.setWordWrap(True)
        root.addWidget(self.statusLabel)
        root.addStretch()

        # Long layer and algorithm names elide instead of widening the dock
        for combo in (
            self._raster_combo,
            self._vector_combo,
            self.classFieldCombo,
            self.classifierCombo,
            self.holdoutUnitCombo,
        ):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(6)

        # --- behaviour
        self._refresh_recipe_combo()
        self._raster_combo.layerChanged.connect(self._refresh_state)
        self._vector_combo.layerChanged.connect(self._on_vector_changed)
        self.classFieldCombo.currentIndexChanged.connect(self._on_field_changed)
        self.classifierCombo.activated.connect(self._on_algorithm_chosen)
        self.classifierCombo.currentIndexChanged.connect(self._on_option_edited)
        self.outputFile.fileChanged.connect(self._refresh_state)
        self.recipeCombo.currentIndexChanged.connect(self._apply_selected_recipe)
        for check in (self.reportCheck, self.optunaCheck, self.weightsCheck, self.smoteCheck, self.shapCheck):
            check.toggled.connect(self._on_option_edited)
        self.confidenceCheck.toggled.connect(self._on_option_edited)
        self.holdoutSpin.valueChanged.connect(self._on_option_edited)
        self.holdoutUnitCombo.currentIndexChanged.connect(self._on_option_edited)

        # Start with the layers already in the project, when there is one obvious choice
        for combo in (self._raster_combo, self._vector_combo):
            if combo.currentLayer() is None and combo.count() == 2:
                combo.setCurrentIndex(1)
        self._on_vector_changed()

    @staticmethod
    def _add_row(form, row, text, widget, button=None, span=1):
        # type: (QGridLayout, int, str, QWidget, Optional[QWidget], int) -> QLabel
        label = QLabel(text)
        label.setBuddy(widget)
        form.addWidget(label, row, 0)
        widget.setMinimumWidth(80)
        widget.setSizePolicy(_QSizePolicy_Expanding, _QSizePolicy_Fixed)
        form.addWidget(widget, row, 1, 1, span if button is not None or span > 1 else 2)
        if button is not None:
            form.addWidget(button, row, 2)
        return label

    @staticmethod
    def _browse_button(tooltip, slot):
        # type: (str, object) -> QToolButton
        button = QToolButton()
        button.setText("…")
        button.setToolTip(tooltip)
        button.clicked.connect(slot)
        return button

    @staticmethod
    def _option(text, tooltip):
        # type: (str, str) -> QCheckBox
        check = QCheckBox(text)
        check.setToolTip(tooltip)
        return check

    @staticmethod
    def _file_widget(placeholder, file_filter):
        # type: (str, str) -> QWidget
        from qgis.gui import QgsFileWidget

        widget = QgsFileWidget()
        widget.setStorageMode(getattr(QgsFileWidget, "StorageMode", QgsFileWidget).SaveFile)
        widget.setFilter(file_filter)
        widget.lineEdit().setPlaceholderText(placeholder)
        return widget

    def _setup_shortcuts(self):
        # type: () -> None
        """Add shortcuts that only work while the panel has the focus.

        With the default context they would act on the whole QGIS window, so Ctrl+Return
        in the Python console would start a classification.
        """
        context = getattr(Qt, "ShortcutContext", Qt).WidgetWithChildrenShortcut
        for keys, button, slot in (
            ("Ctrl+Shift+Q", self.checkQualityBtn, self._check_data_quality),
            ("Ctrl+Return", self.runButton, self._emit_config),
        ):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(context)
            shortcut.activated.connect(slot)
            button.setToolTip(f"{button.toolTip()}<br><br><i>Keyboard shortcut: {keys}</i>")

    # ------------------------------------------------------------------ data

    def _browse_raster(self):
        # type: () -> None
        from qgis.core import QgsProviderRegistry, QgsRasterLayer

        path = self._ask_file("Choose an image", QgsProviderRegistry.instance().fileRasterFilters())
        if path:
            self._add_layer(QgsRasterLayer(path, Path(path).stem), self._raster_combo, path)

    def _browse_vector(self):
        # type: () -> None
        from qgis.core import QgsProviderRegistry, QgsVectorLayer

        path = self._ask_file("Choose the training data", QgsProviderRegistry.instance().fileVectorFilters())
        if not path:
            return
        # A GeoPackage can hold several tables: let QGIS ask which one
        iface = getattr(self._installer, "iface", None)
        layer = iface.addVectorLayer(path, "", "ogr") if iface is not None else QgsVectorLayer(path, Path(path).stem)
        if layer is not None:
            self._add_layer(layer, self._vector_combo, path)

    def _ask_file(self, title, filters):
        # type: (str, str) -> str
        folder = QSettings().value(self._LAST_FOLDER_SETTING, "", str)
        path, _filter = QFileDialog.getOpenFileName(self, title, folder, filters)
        if path:
            QSettings().setValue(self._LAST_FOLDER_SETTING, os.path.dirname(path))
        return path

    def _add_layer(self, layer, combo, path):
        # type: (object, object, str) -> None
        """Add a layer to the project if needed and select it."""
        from qgis.core import QgsProject

        if not layer.isValid():
            self._set_status(f"QGIS cannot open {path}")
            return
        if QgsProject.instance().mapLayer(layer.id()) is None:
            QgsProject.instance().addMapLayer(layer)
        combo.setLayer(layer)

    def _on_vector_changed(self, *_args):
        # type: (object) -> None
        """List the fields of the training layer and preselect the likely class field."""
        layer = self._vector_combo.currentLayer()
        names, best = [], ""
        if layer is not None:
            fields = list(layer.fields())
            names = [field.name() for field in fields]
            best = self._guess_class_field(fields)
        self.classFieldCombo.blockSignals(True)
        self.classFieldCombo.clear()
        self.classFieldCombo.addItems(names)
        if best:
            self.classFieldCombo.setCurrentText(best)
        self.classFieldCombo.blockSignals(False)
        self._on_field_changed()

    @classmethod
    def _guess_class_field(cls, fields):
        # type: (List[object]) -> str
        """Return the field that most likely holds the classes."""

        def rank(field):
            name = field.name().lower()
            if name in cls._CLASS_FIELD_NAMES:
                by_name = cls._CLASS_FIELD_NAMES.index(name)
            elif any(word in name for word in ("class", "label", "code")):
                by_name = 50
            else:
                by_name = 200 if name in cls._ID_FIELD_NAMES else 100
            type_name = field.typeName().lower()
            if "int" in type_name:
                kind = 0
            elif any(word in type_name for word in ("string", "text", "char")):
                kind = 1
            else:
                kind = 2 if field.isNumeric() else 3  # measures are seldom classes, dates never
            return (kind == 3, by_name // 100, kind, by_name)

        return min(fields, key=rank).name() if fields else ""

    def _on_field_changed(self, *_args):
        # type: (object) -> None
        """Show the classes found in the field, or why it cannot be used."""
        layer = self._vector_combo.currentLayer()
        name = self.classFieldCombo.currentText()
        self._field_error, self._class_counts, text = "", Counter(), ""
        if layer is not None and name:
            self._field_error, self._class_counts = self._count_classes(layer, name)
            text = self._field_error or self._summarize_classes(self._class_counts)
        self.fieldStatusLabel.setText(text)
        self.fieldStatusLabel.setStyleSheet("color: #c0392b;" if self._field_error else "")
        self._refresh_state()

    @classmethod
    def _count_classes(cls, layer, name):
        # type: (object, str) -> Tuple[str, Counter]
        """Return ``(error, number of features of each class)`` for a field of names or numbers."""
        from dzetsaka.infrastructure.geo.vector_split import number_text_classes
        from qgis.core import QgsFeatureRequest

        request = QgsFeatureRequest()
        request.setFlags(getattr(QgsFeatureRequest, "Flag", QgsFeatureRequest).NoGeometry)
        request.setSubsetOfAttributes([name], layer.fields())
        request.setLimit(cls._MAX_FEATURES_SUMMARIZED)
        values = Counter()  # type: Counter
        for feature in layer.getFeatures(request):
            value = feature[name]
            if isinstance(value, str):
                value = value.strip()
            if value is None or str(value) in ("", "NULL"):
                continue
            if not isinstance(value, (str, int, float)):
                return "This field cannot be used. Choose one with class names or numbers.", Counter()
            values[value] += 1

        counts = Counter()  # type: Counter
        if values and all(isinstance(value, str) for value in values) and number_text_classes(values):
            counts = values
        else:
            for value, count in values.items():
                number = float(value)
                if not number.is_integer() or not 0 <= number <= 65535:
                    return f"Classes must be names, or whole numbers from 1 to 65535. Found {value}.", Counter()
                if number:  # 0 means "no class"
                    counts[int(number)] += count
        if not counts:
            return "This field has no class: it is empty.", counts
        if len(counts) == 1:
            return "Only one class found. At least two are needed.", counts
        return "", counts

    @classmethod
    def _summarize_classes(cls, counts):
        # type: (Counter) -> str
        """Describe any number of classes in one or two short lines."""
        text = f"{len(counts)} classes"
        truncated = sum(counts.values()) >= cls._MAX_FEATURES_SUMMARIZED
        single = sum(1 for count in counts.values() if count == 1)
        if single and not truncated:
            text += f"\n⚠ {single} too small"  # the list tells which ones, and why
        return text

    @staticmethod
    def _feature_noun(layer):
        # type: (object) -> str
        """Return what the features of a layer are called."""
        from qgis.core import QgsWkbTypes

        name = QgsWkbTypes.geometryDisplayString(layer.geometryType()).lower()
        return f"{name}s" if name in ("polygon", "point", "line") else "features"

    def _show_class_list(self):
        # type: () -> None
        """Open the table of all classes."""
        layer = self._vector_combo.currentLayer()
        if layer is not None and self._class_counts:
            ClassListDialog(self._class_counts, self._feature_noun(layer), self).exec()

    def _get_raster_path(self):
        # type: () -> str
        layer = self._raster_combo.currentLayer()
        return layer.dataProvider().dataSourceUri() if layer is not None else ""

    def _get_vector_path(self):
        # type: () -> str
        """Return a source the pipeline can read. Scratch layers are saved to a temporary file."""
        from dzetsaka.qgis.layer_sources import vector_layer_source

        layer = self._vector_combo.currentLayer()
        return vector_layer_source(layer) if layer is not None else ""

    def _check_data_quality(self):
        # type: () -> None
        """Open the report on the training data."""
        if not _QUALITY_CHECKER_AVAILABLE or self._vector_combo.currentLayer() is None:
            self._set_status("Choose the training data first.")
            return
        dialog = TrainingDataQualityChecker(
            vector_path=self._get_vector_path(),
            class_field=self.classFieldCombo.currentText(),
            parent=self,
        )
        dialog.exec()

    # ------------------------------------------------------------------ algorithm and options

    def _uses_saved_model(self):
        # type: () -> bool
        return self.classifierCombo.currentIndex() == self._saved_model_index

    def _get_classifier_code(self):
        # type: () -> str
        index = self.classifierCombo.currentIndex()
        return _CLASSIFIER_META[index][0] if 0 <= index < len(_CLASSIFIER_META) else "GMM"

    def _on_algorithm_chosen(self, index):
        # type: (int) -> None
        """Ask for the file when "Use a saved model" is chosen."""
        if index != self._saved_model_index:
            self._previous_algorithm = index
            return
        path = self._ask_file("Choose a saved model", "dzetsaka model (*.model);;All files (*)")
        if path:
            self._model_path = path
        if not self._model_path:
            self.classifierCombo.setCurrentIndex(self._previous_algorithm)
            return
        self.classifierCombo.setItemText(index, f"Saved model: {Path(self._model_path).name}")
        self._refresh_state()

    def _on_option_edited(self, *_args):
        # type: (object) -> None
        """A setting changed by hand: the options no longer match the chosen recipe."""
        if self._applying_recipe:
            return
        if self.recipeCombo.currentIndex() > 0:
            self.recipeCombo.blockSignals(True)
            self.recipeCombo.setCurrentIndex(0)
            self.recipeCombo.blockSignals(False)
        self._refresh_state()

    def _missing_packages(self):
        # type: () -> List[str]
        """Return the packages that the current choices need and that are not installed."""
        if self._uses_saved_model():
            return []
        needed = []  # type: List[Tuple[str, str]]
        code = self._get_classifier_code()
        for meta_code, _name, needs_sk, needs_xgb, needs_cb in _CLASSIFIER_META:
            if meta_code == code:
                if needs_sk:
                    needed.append(("sklearn", "scikit-learn"))
                if needs_xgb:
                    needed.append(("xgboost", "xgboost"))
                if needs_cb:
                    needed.append(("catboost", "catboost"))
        for check, module, package in (
            (self.optunaCheck, "optuna", "optuna"),
            (self.smoteCheck, "imblearn", "imbalanced-learn"),
            (self.shapCheck, "shap", "shap"),
        ):
            if self._is_on(check):
                needed.append((module, package))
        return [package for module, package in needed if not self._deps.get(module, False)]

    @staticmethod
    def _is_on(check):
        # type: (QCheckBox) -> bool
        return check.isEnabled() and check.isChecked()

    def _install_missing(self):
        # type: () -> None
        if self._installer is None:
            self._set_status("Install the missing packages with pip, then restart QGIS.")
            return

        def _on_done(_success):
            self._deps = installed_packages()
            self.installButton.setEnabled(True)
            self._refresh_state()

        self.installButton.setEnabled(False)
        _run_async_install(self._installer, self._missing_packages(), on_complete=_on_done)

    # ------------------------------------------------------------------ state of the panel

    def _refresh_state(self, *_args):
        # type: (object) -> None
        """Enable what applies to the current choices and say what is missing to run."""
        saved_model = self._uses_saved_model()
        code = self._get_classifier_code()
        for widget in (
            self._training_label,
            self._vector_combo,
            self.vectorBrowse,
            self._field_label,
            self.classFieldCombo,
            self.fieldStatusLabel,
        ):
            widget.setVisible(not saved_model)
        self.fieldStatusLabel.setVisible(not saved_model and bool(self.fieldStatusLabel.text()))
        self.classListButton.setVisible(not saved_model and not self._field_error and bool(self._class_counts))
        for widget in (self.reportCheck, self.saveModelLabel, self.modelFile, self.smoteCheck, self.checkQualityBtn):
            widget.setEnabled(not saved_model)
        self.optunaCheck.setEnabled(not saved_model and code != "GMM")
        self.weightsCheck.setEnabled(not saved_model and code not in ("GMM", "KNN", "MLP"))
        report = self._is_on(self.reportCheck)
        for widget in (self.shapCheck, self.holdoutLabel, self.holdoutSpin, self.holdoutUnitCombo):
            widget.setEnabled(report)

        missing = self._missing_packages()
        self.depStatusLabel.setText(f"Needs {', '.join(missing)}.")
        self.depStatusLabel.setVisible(bool(missing))
        self.installButton.setVisible(bool(missing))

        running = self._task is not None
        blocker = self._what_is_missing()
        self.runButton.setVisible(not running)
        self.progressBar.setVisible(running)
        self.cancelButton.setVisible(running)
        self.runButton.setEnabled(not blocker and not missing)
        if not running:
            self.statusLabel.setText(blocker or self._run_message)
            self.statusLabel.setVisible(bool(self.statusLabel.text()))

    def _what_is_missing(self):
        # type: () -> str
        """Return the next thing to do before running, or an empty string."""
        raster = self._raster_combo.currentLayer()
        if raster is None:
            return "Choose the image to classify."
        if not self._uses_saved_model():
            if self._vector_combo.currentLayer() is None:
                return "Choose the training data: polygons with a class name or number."
            if not self.classFieldCombo.currentText():
                return "The training data has no field. Add one with the class of each polygon."
            if self._field_error:
                return "Choose another class field."
        output = self._output_path()
        if output and os.path.normcase(os.path.abspath(output)) == os.path.normcase(
            os.path.abspath(self._get_raster_path())
        ):
            return "The map would replace the image. Choose another file name."
        return ""

    def _set_status(self, text):
        # type: (str) -> None
        self.statusLabel.setText(text)
        self.statusLabel.setVisible(bool(text))

    # ------------------------------------------------------------------ run

    def _output_path(self):
        # type: () -> str
        path = self.outputFile.filePath().strip()
        if path and not path.lower().endswith((".tif", ".tiff")):
            path += ".tif"
        return path

    def _quick_extra_params(self):
        # type: () -> Dict[str, object]
        """Return the pipeline parameters: those of the recipe, then what the panel shows."""
        report_enabled = self._is_on(self.reportCheck)
        params = {
            "OPTUNA_TRIALS": OPTUNA_N_TRIALS_DEFAULT,
            "SHAP_OUTPUT": "",
            "SHAP_SAMPLE_SIZE": SHAP_SAMPLE_SIZE_DEFAULT,
            "SMOTE_K_NEIGHBORS": SMOTE_K_NEIGHBORS_DEFAULT,
            "CLASS_WEIGHT_STRATEGY": "balanced",
            "CUSTOM_CLASS_WEIGHTS": {},
            "REPORT_OUTPUT_DIR": "",
            "REPORT_LABEL_COLUMN": "",
            "REPORT_LABEL_MAP": "",
        }  # type: Dict[str, object]
        params.update(self._recipe_extra_params)
        params.update(
            {
                "USE_OPTUNA": self._is_on(self.optunaCheck),
                "USE_CLASS_WEIGHTS": self._is_on(self.weightsCheck),
                "USE_SMOTE": self._is_on(self.smoteCheck),
                "COMPUTE_SHAP": self._is_on(self.shapCheck),
                "CV_MODE": self.holdoutUnitCombo.currentData(),
                "USE_NESTED_CV": False,  # separate Processing tool
                "GENERATE_REPORT_BUNDLE": report_enabled,
                "OPEN_REPORT_IN_BROWSER": report_enabled,
            }
        )
        return params

    def _emit_config(self):
        # type: () -> None
        """Start the classification with the choices shown in the panel."""
        if self._task is not None or not self.runButton.isEnabled():
            return
        try:
            saved_model = self._uses_saved_model()
            model = self.modelFile.filePath().strip()
            if model and not Path(model).suffix:
                model += ".model"
            config = {
                "raster": self._get_raster_path(),
                "vector": "" if saved_model else self._get_vector_path(),
                "class_field": "" if saved_model else self.classFieldCombo.currentText(),
                "load_model": self._model_path if saved_model else "",
                "classifier": self._get_classifier_code(),
                "extraParam": self._quick_extra_params(),
                "output_raster": self._output_path(),
                "confidence_map": self.confidenceCheck.isChecked(),
                "save_model": "" if saved_model else model,
                "confusion_matrix": "",
                "split_percent": 100 - self.holdoutSpin.value(),
            }
        except Exception as exc:
            _show_issue_popup(
                owner=self,
                installer=self._installer,
                title="Quick Run Failed",
                error_type="Runtime Error",
                error_message=f"Unexpected error while preparing the run: {exc!s}",
                context="classification_workflow_ui._emit_config",
            )
            return
        self._run_message = ""
        self.classificationRequested.emit(config)

    def track_task(self, task):
        # type: (object) -> None
        """Show the progress of a running task in place of the Run button."""
        self._task = task
        self.progressBar.setValue(0)
        self.cancelButton.setEnabled(True)
        task.progressChanged.connect(self._on_task_progress)
        task.taskCompleted.connect(lambda: self._on_task_ended(task, "Done. The map was added to the project."))
        task.taskTerminated.connect(
            lambda: self._on_task_ended(task, "Cancelled." if task.isCanceled() else "The classification failed.")
        )
        self._set_status("Starting…")
        self._refresh_state()

    def _on_task_progress(self, value):
        # type: (float) -> None
        if self._task is None or self._task.isCanceled():
            return
        self.progressBar.setValue(int(value))
        self._set_status(getattr(self._task, "status_message", ""))

    def _on_task_ended(self, task, message):
        # type: (object, str) -> None
        if task is self._task:
            self._task = None
            self._run_message = message
            self._refresh_state()

    def _cancel_task(self):
        # type: () -> None
        if self._task is not None:
            self.cancelButton.setEnabled(False)
            self._set_status("Cancelling… the current step has to finish first.")
            self._task.cancel()

    # ------------------------------------------------------------------ recipes

    def _refresh_recipe_combo(self, preferred_name=""):
        # type: (str) -> None
        current_name = (preferred_name or str(self.recipeCombo.currentData() or "")).strip()
        self.recipeCombo.blockSignals(True)
        self.recipeCombo.clear()
        self.recipeCombo.addItem("None", "")
        for recipe in self._recipes:
            name = str(recipe.get("name", "Unnamed Recipe"))
            self.recipeCombo.addItem(name, name)
            self.recipeCombo.setItemData(
                self.recipeCombo.count() - 1, self._build_recipe_tooltip(recipe), _Qt_ToolTipRole
            )
        self.recipeCombo.setCurrentIndex(max(0, self.recipeCombo.findData(current_name)))
        self.recipeCombo.blockSignals(False)
        if preferred_name:
            self._apply_selected_recipe()

    def _apply_selected_recipe(self, _index=None):
        # type: (Optional[int]) -> None
        """Set the algorithm and the options stored in the selected recipe."""
        name = str(self.recipeCombo.currentData() or "").strip()
        selected = next((r for r in self._recipes if str(r.get("name", "")).strip() == name), None) if name else None
        if selected is None:
            return
        selected = normalize_recipe(dict(selected))
        extra = selected.get("extraParam", {})
        validation = selected.get("validation", {})
        post = selected.get("postprocess", {})
        code = str(selected.get("classifier", {}).get("code", "GMM"))

        self._applying_recipe = True
        try:
            self._recipe_extra_params = dict(extra)
            index = next((i for i, meta in enumerate(_CLASSIFIER_META) if meta[0] == code), 0)
            self.classifierCombo.setCurrentIndex(index)
            self._previous_algorithm = index
            self.optunaCheck.setChecked(bool(extra.get("USE_OPTUNA", False)))
            self.weightsCheck.setChecked(bool(extra.get("USE_CLASS_WEIGHTS", False)))
            self.smoteCheck.setChecked(bool(extra.get("USE_SMOTE", False)))
            self.shapCheck.setChecked(bool(extra.get("COMPUTE_SHAP", False)))
            self.confidenceCheck.setChecked(bool(post.get("confidence_map", False)))
            self.reportCheck.setChecked(
                bool(extra.get("GENERATE_REPORT_BUNDLE", False) or post.get("confusion_matrix", False))
            )
            try:
                train_percent = int(validation.get("split_percent", 75))
            except (TypeError, ValueError):
                train_percent = 75
            self.holdoutSpin.setValue(100 - train_percent if train_percent < 100 else 25)
            cv_mode = str(validation.get("cv_mode", "POLYGON_GROUP"))
            self.holdoutUnitCombo.setCurrentIndex(max(0, self.holdoutUnitCombo.findData(cv_mode)))
        finally:
            self._applying_recipe = False
        self._refresh_state()

    def _build_recipe_tooltip(self, recipe):
        # type: (Dict[str, object]) -> str
        """Build a detailed tooltip for a recipe."""

        def _accuracy_label(value):
            # type: (object) -> str
            if value is None:
                return ""
            text = str(value).strip().lower()
            if not text:
                return ""
            if "highest" in text:
                return "Highest"
            if "high" in text:
                return "High"
            if "medium" in text:
                return "Medium"
            if "low" in text or "baseline" in text:
                return "Baseline"
            nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]
            if nums:
                avg = sum(nums) / len(nums)
                if avg >= 92:
                    return "Highest"
                if avg >= 85:
                    return "High"
                if avg >= 75:
                    return "Medium"
                return "Baseline"
            return ""

        name = recipe.get("name", "Unnamed Recipe")
        is_template = is_builtin_recipe(recipe)
        metadata = recipe.get("metadata", {})
        category = metadata.get("category", "Custom") if isinstance(metadata, dict) else "Custom"
        description = recipe.get("description", "No description available")

        # Get classifier info
        classifier = recipe.get("classifier", {})
        classifier_code = str(classifier.get("code", "GMM"))
        classifier_name = classifier_code
        for code, name_str, _sk, _xgb, _cb in _CLASSIFIER_META:
            if code == classifier_code:
                classifier_name = name_str
                break

        # Build feature list
        extra = recipe.get("extraParam", {})
        features = []
        if extra.get("USE_OPTUNA"):
            features.append("Optuna")
        if extra.get("COMPUTE_SHAP"):
            features.append("SHAP")
        if extra.get("USE_SMOTE"):
            features.append("SMOTE")
        if extra.get("USE_CLASS_WEIGHTS"):
            features.append("Class Weights")
        if extra.get("USE_NESTED_CV") or recipe.get("validation", {}).get("nested_cv"):
            features.append("Nested CV")

        # Build tooltip
        icon = "📦" if is_template else "⚙️"
        tooltip_parts = [f"{icon} {name}"]

        if is_template:
            tooltip_parts.append("")
            tooltip_parts.append(f"Category: {category}")

        tooltip_parts.append(f"Algorithm: {classifier_name}")

        if features:
            tooltip_parts.append(f"Features: {', '.join(features)}")

        if is_template:
            accuracy_range = metadata.get("expected_accuracy_range", "") if isinstance(metadata, dict) else ""
            accuracy_class = (
                recipe.get("expected_accuracy_class", "")
                or (metadata.get("expected_accuracy_class", "") if isinstance(metadata, dict) else "")
            )
            accuracy_profile = _accuracy_label(accuracy_class) or _accuracy_label(accuracy_range)
            use_cases = metadata.get("use_cases", []) if isinstance(metadata, dict) else []
            best_for = ", ".join(use_cases) if use_cases else ""

            if accuracy_profile:
                tooltip_parts.append(f"Accuracy profile: {accuracy_profile}")
            if best_for:
                tooltip_parts.append("")
                tooltip_parts.append(f"Example contexts: {best_for}")
                tooltip_parts.append("Use-case tags are guidance only, not strict algorithm constraints.")
            if classifier_code == "CB":
                tooltip_parts.append("")
                tooltip_parts.append(
                    "Note: CatBoost often outperforms Random Forest on tabular remote-sensing tasks "
                    "while staying compute-efficient on CPU."
                )

        # Add required dependencies
        deps_required = []
        for code, _name, needs_sk, needs_xgb, needs_cb in _CLASSIFIER_META:
            if code == classifier_code:
                if needs_sk:
                    deps_required.append("scikit-learn")
                if needs_xgb:
                    deps_required.append("XGBoost")
                if needs_cb:
                    deps_required.append("CatBoost")
                break
        if extra.get("USE_OPTUNA"):
            deps_required.append("Optuna")
        if extra.get("COMPUTE_SHAP"):
            deps_required.append("SHAP")
        if extra.get("USE_SMOTE"):
            deps_required.append("imbalanced-learn")

        if deps_required:
            tooltip_parts.append("")
            tooltip_parts.append(f"Requires: {', '.join(set(deps_required))}")

        return "\n".join(tooltip_parts)

    def _apply_recipe_by_name(self, recipe_name):
        # type: (str) -> None
        target = str(recipe_name or "").strip()
        if not target:
            return
        for i in range(self.recipeCombo.count()):
            if str(self.recipeCombo.itemData(i) or "").strip() == target:
                self.recipeCombo.setCurrentIndex(i)
                return

    def _open_recipe_hub(self):
        # type: () -> None
        current_name = str(self.recipeCombo.currentData() or "").strip()
        dialog = RecipeHubDialog(self, recipes=list(self._recipes), current_recipe_name=current_name)
        accepted = dialog.exec()
        if accepted != 1:
            return

        command = dialog.command()
        if command == "apply":
            self._apply_recipe_by_name(dialog.selected_recipe_name())
        elif command == "create":
            self._open_recipe_shop()
        elif command == "import":
            self._import_recipe()
        elif command == "export":
            self._export_recipe()

    def reload_recipes_from_settings(self, preferred_name=""):
        # type: (str) -> None
        """Reload recipes from QSettings (e.g., after external updates) and refresh combo."""
        self._recipes = load_recipes(QSettings())
        self._refresh_recipe_combo(preferred_name=preferred_name)

    def _build_recipe_seed_from_quick_state(self):
        # type: () -> Dict[str, object]
        return normalize_recipe(
            {
                "name": "",
                "description": "",
                "classifier": {"code": self._get_classifier_code()},
                "preprocessing": {},
                "features": {"bands": "all"},
                "postprocess": {
                    "confidence_map": self.confidenceCheck.isChecked(),
                    "save_model": bool(self.modelFile.filePath().strip()),
                    "confusion_matrix": self.reportCheck.isChecked(),
                },
                "validation": {
                    "split_percent": 100 - self.holdoutSpin.value(),
                    "nested_cv": False,
                    "nested_inner_cv": 3,
                    "nested_outer_cv": 5,
                    "cv_mode": self.holdoutUnitCombo.currentData(),
                },
                "extraParam": self._quick_extra_params(),
            }
        )

    def _recipe_context_summary(self):
        # type: () -> str
        raster_layer, vector_layer = self._raster_combo.currentLayer(), self._vector_combo.currentLayer()
        raster = raster_layer.name() if raster_layer is not None else "<not selected>"
        vector = vector_layer.name() if vector_layer is not None else "<not selected>"
        class_field = self.classFieldCombo.currentText().strip() or "<not selected>"
        return f"Using current dashboard data: raster={raster} | vector={vector} | class field={class_field}"

    def _open_recipe_shop(self):
        # type: () -> None
        dialog = RecipeShopDialog(
            self,
            deps=self._deps,
            installer=self._installer,
            seed_recipe=self._build_recipe_seed_from_quick_state(),
            context_text=self._recipe_context_summary(),
        )
        accepted = dialog.exec()
        if accepted != 1:
            return

        recipe = dialog.selected_recipe()
        name = str(recipe.get("name", "")).strip()
        if not name:
            return

        # Check if trying to overwrite a template
        existing_recipe = next((r for r in self._recipes if str(r.get("name", "")).strip() == name), None)
        if existing_recipe and is_builtin_recipe(existing_recipe):
            QMessageBox.warning(
                self,
                "Cannot Overwrite Template",
                f"'{name}' is a built-in template and cannot be overwritten.\n\n"
                "Please choose a different name for your custom recipe.",
            )
            return

        already_exists = any(str(r.get("name", "")).strip() == name for r in self._recipes)
        if already_exists:
            overwrite = QMessageBox.question(
                self,
                "Overwrite recipe?",
                f"A recipe named '{name}' already exists. Overwrite it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if overwrite != QMessageBox.StandardButton.Yes:
                return

        # Ensure it's marked as user recipe (remove template metadata)
        if "metadata" in recipe and isinstance(recipe["metadata"], dict):
            recipe["metadata"]["is_template"] = False
        updated = [r for r in self._recipes if str(r.get("name", "")).strip() != name]
        updated.append(recipe)
        self._recipes = updated
        save_recipes(QSettings(), self._recipes)
        # Notify other components
        notify_recipes_updated()
        self._refresh_recipe_combo(preferred_name=name)
        if dialog.run_requested():
            self._emit_config()

    def _export_recipe(self):
        # type: () -> None
        """Export current recipe to a .dzrecipe or .json file."""
        # Get current recipe from combo or build from current state
        recipe = None
        current_value = self.recipeCombo.currentData()
        name = str(current_value or "").strip()
        for r in self._recipes:
            if str(r.get("name", "")).strip() == name:
                recipe = normalize_recipe(dict(r))
                break

        # If no recipe selected or "Add custom" is selected, build from current UI state
        if recipe is None:
            recipe = self._build_recipe_seed_from_quick_state()
            recipe["name"] = "Custom Recipe"

        # Ask for export location
        default_name = str(recipe.get("name", "recipe")).replace(" ", "_") + ".dzrecipe"
        path, _filter = QFileDialog.getSaveFileName(
            self,
            "Export Recipe",
            default_name,
            "dzetsaka Recipe (*.dzrecipe);;JSON Files (*.json)"
        )
        if not path:
            return

        # Write recipe to file
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(recipe, f, indent=2, ensure_ascii=False)

            QMessageBox.information(
                self,
                "Recipe Exported",
                f"Recipe exported successfully to:<br><br><code>{path}</code><br><br>"
                "You can share this file with colleagues or import it later."
            )
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Export Failed",
                f"Failed to export recipe:<br><br>{exc!s}"
            )

    def _import_recipe(self):
        # type: () -> None
        """Import recipe from a .dzrecipe or .json file."""
        # Ask for file to import
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Import Recipe",
            "",
            "dzetsaka Recipe (*.dzrecipe);;JSON Files (*.json);;All Files (*)"
        )
        if not path:
            return

        # Read and parse JSON
        try:
            with open(path, "r", encoding="utf-8") as f:
                recipe = json.load(f)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Import Failed",
                f"Failed to read recipe file:<br><br>{exc!s}"
            )
            return

        # Handle wrapped format (recipes array)
        if isinstance(recipe, dict) and "recipes" in recipe and isinstance(recipe.get("recipes"), list):
            recipes_list = recipe.get("recipes") or []
            if not recipes_list:
                QMessageBox.warning(self, "Import Failed", "No recipes found in file.")
                return
            recipe = recipes_list[0]
        elif isinstance(recipe, list):
            if not recipe:
                QMessageBox.warning(self, "Import Failed", "Recipe list is empty.")
                return
            recipe = recipe[0]

        if not isinstance(recipe, dict):
            QMessageBox.warning(
                self,
                "Import Failed",
                "Recipe file must contain a JSON object or recipe list."
            )
            return

        # Validate schema - check required fields
        if "name" not in recipe:
            recipe["name"] = "Imported Recipe"
        if "classifier" not in recipe or not isinstance(recipe.get("classifier"), dict):
            QMessageBox.warning(
                self,
                "Invalid Recipe",
                "Recipe is missing required 'classifier' field."
            )
            return
        if "extraParam" not in recipe:
            recipe["extraParam"] = {}

        # Normalize recipe (adds missing fields, upgrades to v2 if needed)
        recipe = normalize_recipe(recipe)

        # Check if recipe with same name exists
        name = str(recipe.get("name", "Imported Recipe")).strip()
        already_exists = any(str(r.get("name", "")).strip() == name for r in self._recipes)
        if already_exists:
            overwrite = QMessageBox.question(
                self,
                "Recipe Exists",
                f"A recipe named '{name}' already exists. Overwrite it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if overwrite != QMessageBox.StandardButton.Yes:
                # Ask for new name
                new_name, ok = QInputDialog.getText(
                    self,
                    "Rename Recipe",
                    "Enter a new name for the imported recipe:",
                    text=f"{name} (imported)"
                )
                if not ok or not new_name.strip():
                    return
                name = new_name.strip()
                recipe["name"] = name

        # Add to recipe list
        updated = [r for r in self._recipes if str(r.get("name", "")).strip() != name]
        updated.append(recipe)
        self._recipes = updated
        save_recipes(QSettings(), self._recipes)
        # Notify other components
        notify_recipes_updated()
        self._refresh_recipe_combo(preferred_name=name)

        QMessageBox.information(
            self,
            "Recipe Imported",
            f"Recipe '{name}' imported successfully!<br><br>"
            "The recipe is now available in the recipe dropdown."
        )


class ClassificationDashboardDock(QDockWidget):
    """Dock that holds the dzetsaka panel."""

    closingRequested = pyqtSignal()
    classificationRequested = pyqtSignal(dict)

    def __init__(self, parent=None, installer=None):
        super(ClassificationDashboardDock, self).__init__(parent)
        self.setWindowTitle("dzetsaka Classifier")
        self.setObjectName("DzetsakaClassificationDashboardDock")
        self.setMinimumWidth(260)
        self.setMinimumHeight(260)
        self.resize(340, 480)
        self._installer = installer

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        banner_container = QWidget()
        banner_container.setMinimumHeight(60)
        banner_container.setMaximumHeight(60)
        banner_stack = QStackedLayout(banner_container)
        if hasattr(QStackedLayout, "StackingMode"):
            banner_stack.setStackingMode(QStackedLayout.StackingMode.StackAll)
        else:
            banner_stack.setStackingMode(QStackedLayout.StackAll)

        self.banner = _CoverPixmapLabel()
        self.banner.setMinimumHeight(60)
        self.banner.setMaximumHeight(60)
        self.banner.setAlignment(_qt_align_hcenter())
        self.banner.setSizePolicy(_QSizePolicy_Expanding, _QSizePolicy_Fixed)
        banner_pixmap = QPixmap(":/plugins/dzetsaka/img/parcguyane.jpg")
        if not banner_pixmap.isNull():
            self.banner.set_cover_pixmap(banner_pixmap)
            self.banner.setToolTip("dzetsaka")
        banner_stack.addWidget(self.banner)

        layout.addWidget(banner_container)

        self.quickPanel = QuickClassificationPanel(installer=installer)
        self.quickPanel.classificationRequested.connect(self.classificationRequested)

        # Scroll rather than cut the panel when the options are open on a small screen
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(getattr(QFrame, "Shape", QFrame).NoFrame)
        scroll.setWidget(self.quickPanel)
        layout.addWidget(scroll, 1)

        self.setWidget(container)

    def closeEvent(self, event):
        self.closingRequested.emit()
        event.accept()

