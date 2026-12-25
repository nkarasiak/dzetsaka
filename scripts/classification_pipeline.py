"""Core machine learning functions for dzetsaka classification.

This module contains the main implementation of machine learning algorithms,
model training, image classification, and accuracy assessment for dzetsaka.
It provides a comprehensive interface between the QGIS GUI and the underlying
classification algorithms.

Key Components:
--------------
- LearnModel: Train classification models with various algorithms
- ClassifyImage: Classify entire raster images using trained models
- ConfusionMatrix: Compute accuracy statistics from classifications
- Backward compatibility decorators for parameter name changes
- Advanced cross-validation methods (SLOO, STAND)
- Label encoding wrappers for XGBoost and CatBoost

Supported Algorithms:
--------------------
- GMM: Gaussian Mixture Model (built-in)
- RF: Random Forest (sklearn)
- SVM: Support Vector Machine (sklearn)
- KNN: K-Nearest Neighbors (sklearn)
- XGB: XGBoost (requires xgboost package)
- CB: CatBoost (requires catboost package)
- ET: Extra Trees (sklearn)
- GBC: Gradient Boosting Classifier (sklearn)
- LR: Logistic Regression (sklearn)
- NB: Gaussian Naive Bayes (sklearn)
- MLP: Multi-layer Perceptron (sklearn)

Author:
-------
Nicolas Karasiak <karasiak.nicolas@gmail.com>
Based on original work by Mathieu Fauvel

License:
--------
GNU General Public License v2.0 or later

"""

try:
    # Preferred package-relative imports (plugin/runtime context)
    from . import accuracy_index as ai
    from . import function_dataraster as dataraster
except ImportError:
    # Standalone/script fallback
    try:
        from dzetsaka.scripts import accuracy_index as ai
        from dzetsaka.scripts import function_dataraster as dataraster
    except ImportError:
        import accuracy_index as ai
        import function_dataraster as dataraster

try:
    # QGIS runtime progress bar helper
    from . import progress_bar
except Exception:
    try:
        from dzetsaka.scripts import progress_bar
    except Exception:

        class _NoOpProgressBar:
            """Fallback progress bar for non-QGIS contexts (tests/CLI)."""

            def __init__(self, *args, **kwargs):
                pass

            def addStep(self, step=1):
                pass

            def reset(self):
                pass

        class _NoOpProgressModule:
            ProgressBar = _NoOpProgressBar

        progress_bar = _NoOpProgressModule()

import base64
import contextlib
import csv
import html
import json
import math
import os
import pickle  # nosec B403
import shutil
import tempfile
import warnings
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from osgeo import gdal

# Try to import Optuna optimizer (optional)
try:
    from .optimization.optuna_optimizer import OptunaOptimizer

    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    OptunaOptimizer = None


class OptunaOptimizationError(RuntimeError):
    """Raised when Optuna fails and a GridSearchCV fallback should not run."""


class PolygonCoverageInsufficientError(RuntimeError):
    """Raised when polygon-based CV cannot run because some classes lack polygons."""


class InputDataError(RuntimeError):
    """Raised when the run cannot proceed because of the user's data, model file, or environment.

    The message is meant to be shown as is; it is not a plugin defect to report.
    """


# Try to import SHAP explainer (optional)
try:
    from .explainability.shap_explainer import SHAP_AVAILABLE, ModelExplainer
except Exception:
    SHAP_AVAILABLE = False
    ModelExplainer = None

# Try to import sampling techniques (Phase 3)
try:
    from .sampling.class_weights import (
        compute_class_weights,
        recommend_strategy,
    )
    from .sampling.smote_sampler import IMBLEARN_AVAILABLE, SMOTESampler, apply_smote_if_needed

    SAMPLING_AVAILABLE = True
except ImportError:
    SAMPLING_AVAILABLE = False
    IMBLEARN_AVAILABLE = False
    SMOTESampler = None
    apply_smote_if_needed = None
    compute_class_weights = None

# Try to import validation techniques (Phase 3)
try:
    from .validation.metrics import ValidationMetrics
    from .validation.nested_cv import NestedCrossValidator

    VALIDATION_AVAILABLE = True
except ImportError:
    VALIDATION_AVAILABLE = False
    NestedCrossValidator = None
    ValidationMetrics = None

# Import sklearn modules (optional dependency)
try:
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.metrics import confusion_matrix
    from sklearn.preprocessing import LabelEncoder

    SKLEARN_AVAILABLE = True
except ImportError:
    # Create dummy classes when sklearn is not available
    class BaseEstimator:
        """Dummy BaseEstimator class when sklearn is not available."""

    class ClassifierMixin:
        """Dummy ClassifierMixin class when sklearn is not available."""

    class LabelEncoder:
        """Dummy LabelEncoder class when sklearn is not available."""

        def fit(self, y):
            """Dummy fit method."""
            return self

        def transform(self, y):
            """Dummy transform method."""
            return y

        def fit_transform(self, y):
            """Dummy fit_transform method."""
            return y

    confusion_matrix = None
    SKLEARN_AVAILABLE = False

try:
    from .. import classifier_config
except ImportError:
    try:
        from dzetsaka import classifier_config
    except ImportError:
        import classifier_config
from dzetsaka.constants import (  # noqa: E402
    ACCURACY_EXCELLENT_THRESHOLD,
    ACCURACY_FAIR_THRESHOLD,
    ACCURACY_GOOD_THRESHOLD,
    ACCURACY_MEDIUM_THRESHOLD,
    COLOR_ERROR,
    COLOR_SUCCESS,
    COLOR_TEAL,
    COLOR_WARNING,
    FAST_MODE_MAX_OPTUNA_TRIALS,
    FAST_MODE_MAX_SAMPLES,
    MEMORY_LIMIT_MB,
    SHAP_SAMPLE_SIZE_DEFAULT,
)
from dzetsaka.logging import Reporter  # noqa: E402

from .wrappers.label_encoders import (  # noqa: E402
    SKLEARN_AVAILABLE as WRAPPERS_SKLEARN_AVAILABLE,
)
from .wrappers.label_encoders import (  # noqa: E402
    CBClassifierWrapper,
    XGBLabelWrapper,
)

# Update SKLEARN_AVAILABLE if needed
if not SKLEARN_AVAILABLE and WRAPPERS_SKLEARN_AVAILABLE:
    SKLEARN_AVAILABLE = WRAPPERS_SKLEARN_AVAILABLE


def _get_catboost_wrapper():
    """Return a usable CatBoost wrapper, reloading wrapper module if needed."""
    global CBClassifierWrapper
    if CBClassifierWrapper is not None:
        return CBClassifierWrapper

    try:
        import importlib

        try:
            from .wrappers import label_encoders as label_encoders_module
        except ImportError:
            import wrappers.label_encoders as label_encoders_module

        label_encoders_module = importlib.reload(label_encoders_module)
        wrapper = getattr(label_encoders_module, "CBClassifierWrapper", None)
        if wrapper is not None:
            CBClassifierWrapper = wrapper
        return wrapper
    except Exception:
        return None


def _get_xgboost_wrapper():
    """Return a usable XGBoost wrapper, refreshing runtime state if needed."""
    if XGBLabelWrapper is None:
        _refresh_runtime_dependency_state()
    return XGBLabelWrapper


def _refresh_runtime_dependency_state():
    """Refresh optional dependency state after in-session installations."""
    global XGBLabelWrapper, CBClassifierWrapper
    global WRAPPERS_SKLEARN_AVAILABLE, SKLEARN_AVAILABLE
    global OPTUNA_AVAILABLE, OptunaOptimizer
    global SHAP_AVAILABLE, ModelExplainer
    global SAMPLING_AVAILABLE, IMBLEARN_AVAILABLE
    global SMOTESampler, apply_smote_if_needed, compute_class_weights
    global apply_class_weights_to_model, compute_sample_weights, recommend_strategy
    global VALIDATION_AVAILABLE, NestedCrossValidator, perform_nested_cv
    global ValidationMetrics, create_classification_summary

    import importlib

    # Wrappers (XGB/CB + sklearn availability in wrapper layer)
    try:
        try:
            from .wrappers import label_encoders as label_encoders_module
        except ImportError:
            import wrappers.label_encoders as label_encoders_module
        label_encoders_module = importlib.reload(label_encoders_module)
        XGBLabelWrapper = getattr(label_encoders_module, "XGBLabelWrapper", None)
        CBClassifierWrapper = getattr(label_encoders_module, "CBClassifierWrapper", None)
        WRAPPERS_SKLEARN_AVAILABLE = bool(getattr(label_encoders_module, "SKLEARN_AVAILABLE", False))
        if WRAPPERS_SKLEARN_AVAILABLE:
            SKLEARN_AVAILABLE = True
    except Exception:
        WRAPPERS_SKLEARN_AVAILABLE = False

    # Optuna optimizer
    try:
        try:
            from .optimization import optuna_optimizer as optuna_optimizer_module
        except ImportError:
            import optimization.optuna_optimizer as optuna_optimizer_module
        optuna_optimizer_module = importlib.reload(optuna_optimizer_module)
        OptunaOptimizer = getattr(optuna_optimizer_module, "OptunaOptimizer", None)
        OPTUNA_AVAILABLE = OptunaOptimizer is not None
    except Exception:
        OPTUNA_AVAILABLE = False
        OptunaOptimizer = None

    # SHAP explainer
    try:
        try:
            from .explainability import shap_explainer as shap_explainer_module
        except ImportError:
            import explainability.shap_explainer as shap_explainer_module
        shap_explainer_module = importlib.reload(shap_explainer_module)
        ModelExplainer = getattr(shap_explainer_module, "ModelExplainer", None)
        SHAP_AVAILABLE = bool(getattr(shap_explainer_module, "SHAP_AVAILABLE", False) and ModelExplainer is not None)
    except Exception:
        SHAP_AVAILABLE = False
        ModelExplainer = None

    # Sampling utilities
    try:
        try:
            from .sampling import class_weights as class_weights_module
            from .sampling import smote_sampler as smote_sampler_module
        except ImportError:
            import sampling.class_weights as class_weights_module
            import sampling.smote_sampler as smote_sampler_module
        smote_sampler_module = importlib.reload(smote_sampler_module)
        class_weights_module = importlib.reload(class_weights_module)
        SMOTESampler = getattr(smote_sampler_module, "SMOTESampler", None)
        apply_smote_if_needed = getattr(smote_sampler_module, "apply_smote_if_needed", None)
        IMBLEARN_AVAILABLE = bool(getattr(smote_sampler_module, "IMBLEARN_AVAILABLE", False))
        compute_class_weights = getattr(class_weights_module, "compute_class_weights", None)
        apply_class_weights_to_model = getattr(class_weights_module, "apply_class_weights_to_model", None)
        compute_sample_weights = getattr(class_weights_module, "compute_sample_weights", None)
        recommend_strategy = getattr(class_weights_module, "recommend_strategy", None)
        SAMPLING_AVAILABLE = True
    except Exception:
        SAMPLING_AVAILABLE = False
        IMBLEARN_AVAILABLE = False
        SMOTESampler = None
        apply_smote_if_needed = None
        compute_class_weights = None
        apply_class_weights_to_model = None
        compute_sample_weights = None
        recommend_strategy = None

    # Validation utilities
    try:
        try:
            from .validation import metrics as metrics_module
            from .validation import nested_cv as nested_cv_module
        except ImportError:
            import validation.metrics as metrics_module
            import validation.nested_cv as nested_cv_module
        nested_cv_module = importlib.reload(nested_cv_module)
        metrics_module = importlib.reload(metrics_module)
        NestedCrossValidator = getattr(nested_cv_module, "NestedCrossValidator", None)
        perform_nested_cv = getattr(nested_cv_module, "perform_nested_cv", None)
        ValidationMetrics = getattr(metrics_module, "ValidationMetrics", None)
        create_classification_summary = getattr(metrics_module, "create_classification_summary", None)
        VALIDATION_AVAILABLE = True
    except Exception:
        VALIDATION_AVAILABLE = False
        NestedCrossValidator = None
        perform_nested_cv = None
        ValidationMetrics = None
        create_classification_summary = None


# Note: Label encoding wrappers (XGBLabelWrapper, CBClassifierWrapper)
# are now imported from .wrappers.label_encoders module (see imports at top)

# Configuration constants
CLASSIFIER_CONFIGS = {
    "RF": {
        "param_grid": {
            "n_estimators": [100],
            "max_features": lambda x_shape: range(1, max(2, x_shape), max(1, int(x_shape / 3))),
        },
        "n_splits": 3,
    },
    "SVM": {
        "param_grid": {"gamma": 2.0 ** np.arange(-2, 3), "C": 10.0 ** np.arange(-1, 3)},
        "n_splits": 3,
    },
    "KNN": {"param_grid": {"n_neighbors": [1, 3, 10]}, "n_splits": 3},
    "XGB": {
        "param_grid": {
            "n_estimators": [100],
            "max_depth": [9],
            "learning_rate": [0.01],
        },
        "n_splits": 3,
    },
    "CB": {
        "param_grid": {
            "iterations": [100, 300],
            "depth": [4, 6, 8],
            "learning_rate": [0.01, 0.1, 0.2],
            "l2_leaf_reg": [1, 3, 5],
            "loss_function": ["MultiClass"],
        },
        "n_splits": 3,
    },
    "ET": {
        "param_grid": {
            "n_estimators": [50, 200],
            "max_features": lambda x_shape: range(1, max(2, x_shape), max(1, int(x_shape / 2))),
        },
        "n_splits": 3,
    },
    "GBC": {
        "param_grid": {
            "n_estimators": [50, 200],
            "max_depth": [3, 7],
            "learning_rate": [0.01, 0.2],
        },
        "n_splits": 3,
    },
    "LR": {
        "param_grid": {
            "C": 10.0 ** np.arange(-2, 3, 2),  # [-2, 0, 2] -> [0.01, 1, 100]
            "solver": ["liblinear", "lbfgs"],
        },
        "n_splits": 3,
    },
    "NB": {
        "param_grid": {"var_smoothing": 10.0 ** np.arange(-9, -3, 3)},  # [-9, -6, -3]
        "n_splits": 3,
    },
    "MLP": {
        "param_grid": {
            "hidden_layer_sizes": [(50,), (100, 50)],  # Keep simple and complex
            "alpha": [0.0001, 0.01],  # Keep low and high regularization
            "learning_rate_init": [0.001, 0.01],
        },
        "n_splits": 3,
    },
}

def _get_available_memory_mb() -> int:
    """Return a safe fraction of available system RAM for block sizing (capped at 4096 MB)."""
    with contextlib.suppress(Exception):
        import psutil

        available_mb = psutil.virtual_memory().available // (1024 * 1024)
        return min(int(available_mb * 0.25), 4096)
    with contextlib.suppress(Exception):
        import ctypes
        import platform
        if platform.system() == "Windows":
            class _MEMSTATUS(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = _MEMSTATUS()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            available_mb = stat.ullAvailPhys // (1024 * 1024)
            return min(int(available_mb * 0.25), 4096)
        else:
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        available_kb = int(line.split()[1])
                        return min(int(available_kb // 1024 * 0.25), 4096)
    return 2048


MAX_MEMORY_MB = MEMORY_LIMIT_MB
MIN_CROSS_VALIDATION_SPLITS = 2
# Classifiers without a class_weight parameter whose fit() accepts per-sample weights
SAMPLE_WEIGHT_CLASSIFIERS = ("XGB", "CB", "GBC", "NB")
LOG_TAG = "Dzetsaka"


def _ensure_parent_dir(path: str) -> None:
    """Create the folder that will hold ``path`` when it does not exist yet."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)


def _param_grid_size(param_grid: Dict[str, Any]) -> int:
    """Estimate number of combinations in a parameter grid."""
    size = 1
    for values in param_grid.values():
        if isinstance(values, (list, tuple, np.ndarray)):
            size *= max(1, len(values))
        else:
            size *= 1
    return int(size)


def _reduce_param_grid_for_fast_mode(param_grid: Dict[str, Any], classifier_code: str) -> Dict[str, Any]:
    """Return a reduced parameter grid for faster default training."""
    reduced = {}
    for key, values in param_grid.items():
        if not isinstance(values, (list, tuple, np.ndarray)):
            reduced[key] = values
            continue
        vals = list(values)
        if len(vals) <= 2:
            reduced[key] = vals
            continue

        # Keep representative values (first and last) for speed.
        reduced[key] = [vals[0], vals[-1]]

    # Algorithm-specific fast defaults.
    if classifier_code in {"RF", "ET"} and "n_estimators" in reduced:
        est_vals = reduced["n_estimators"]
        if isinstance(est_vals, list):
            reduced["n_estimators"] = [min(est_vals)]
    if classifier_code == "MLP":
        reduced = {
            "hidden_layer_sizes": [(50,)],
            "alpha": [0.0001],
            "learning_rate_init": [0.001],
        }
    return reduced


def _build_tuning_subset_indices(y: np.ndarray, max_samples: int, random_seed: int) -> np.ndarray:
    """Build stratified subset indices for faster hyperparameter search."""
    n = int(y.shape[0])
    if n <= max_samples:
        return np.arange(n, dtype=int)

    rng = np.random.RandomState(random_seed)
    classes, counts = np.unique(y, return_counts=True)
    counts_by_class = {cls: int(cnt) for cls, cnt in zip(classes, counts)}

    # Initial proportional allocation with at least 1 sample per class.
    target_per_class = {}
    total_target = 0
    for cls, cnt in zip(classes, counts):
        target = round((cnt / n) * max_samples)
        target = max(1, min(int(cnt), target))
        target_per_class[cls] = target
        total_target += target

    # Trim overflow while preserving at least one sample per class.
    if total_target > max_samples:
        overflow = total_target - max_samples
        sorted_classes = sorted(classes, key=lambda c: target_per_class[c], reverse=True)
        for cls in sorted_classes:
            if overflow <= 0:
                break
            reducible = max(0, target_per_class[cls] - 1)
            delta = min(reducible, overflow)
            target_per_class[cls] -= delta
            overflow -= delta

    total_target = sum(target_per_class.values())

    # Fill deficit from larger classes if needed.
    if total_target < max_samples:
        deficit = max_samples - total_target
        sorted_classes = sorted(classes, key=lambda cls: counts_by_class[cls], reverse=True)
        for cls in sorted_classes:
            if deficit <= 0:
                break
            cnt = counts_by_class[cls]
            available = max(0, cnt - target_per_class[cls])
            delta = min(available, deficit)
            target_per_class[cls] += delta
            deficit -= delta

    chosen = []
    for cls in classes:
        cls_idx = np.where(y == cls)[0]
        k = min(int(target_per_class[cls]), int(cls_idx.size))
        if k <= 0:
            continue
        if k >= cls_idx.size:
            chosen.append(cls_idx)
        else:
            chosen.append(rng.choice(cls_idx, size=k, replace=False))

    if not chosen:
        return np.arange(min(n, max_samples), dtype=int)
    return np.concatenate(chosen).astype(int)


def _report(report: Reporter, message: Any) -> None:
    """Send info/warning/error or progress updates to QGIS."""
    if isinstance(message, (int, float)):
        report.progress(message)
        return

    text = str(message)
    lowered = text.lower()
    if text.startswith("Warning:"):
        report.warning(text)
    elif lowered.startswith("error") or " failed" in lowered or "cannot" in lowered:
        report.error(text)
    else:
        report.info(text)


def _parse_label_map_text(mapping_text: str) -> Dict[str, str]:
    """Parse a user mapping like '1:Forest,2:Water' into a dict."""
    result: Dict[str, str] = {}
    text = str(mapping_text or "").strip()
    if not text:
        return result
    chunks = []
    for part in text.replace("\n", ",").replace(";", ",").split(","):
        token = part.strip()
        if token:
            chunks.append(token)
    for token in chunks:
        if ":" not in token:
            continue
        k, v = token.split(":", 1)
        key = k.strip()
        val = v.strip()
        if key and val:
            result[key] = val
    return result


def _value_key(value: Any) -> str:
    """Normalize class value key to match manual mappings."""
    with contextlib.suppress(Exception):
        fv = float(value)
        if float(int(fv)) == fv:
            return str(int(fv))
    return str(value)


def _build_label_name_map(
    vector_path: str,
    class_field: str,
    label_column: str,
    manual_map: Dict[str, str],
    class_numbers: Dict[str, int],
) -> Dict[str, str]:
    """Build class value -> display name map from manual map and optional vector label column.

    ``class_numbers`` gives the number of each class when the class field holds names.
    """
    result = {str(class_numbers.get(key, key)): name for key, name in manual_map.items()}
    names = {str(number): name for name, number in class_numbers.items()}
    if not vector_path or not label_column:
        return {**names, **result}
    try:
        _ds, lyr = dataraster.open_vector_layer(vector_path)
    except RuntimeError:
        return {**names, **result}
    for feat in lyr:
        cls_val = feat.GetField(class_field)
        lbl_val = feat.GetField(label_column)
        if cls_val in (None, "") or lbl_val in (None, ""):
            continue
        key = _value_key(class_numbers.get(str(cls_val).strip(), cls_val))
        if key not in result:
            result[key] = str(lbl_val)
    return {**names, **result}


def _compute_metrics_from_cm(cm: np.ndarray) -> Dict[str, Any]:
    """Compute confusion-matrix metrics including F1 without sklearn helpers."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    pred_sum = cm.sum(axis=0)

    precision = np.divide(tp, pred_sum, out=np.zeros_like(tp), where=pred_sum != 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support != 0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(tp), where=denom != 0)

    total = float(cm.sum()) if cm.size else 0.0
    accuracy = float(tp.sum() / total) if total else 0.0
    macro_f1 = float(np.mean(f1)) if f1.size else 0.0
    weighted_f1 = float(np.sum(f1 * support) / support.sum()) if support.sum() else 0.0
    micro_f1 = accuracy  # for multiclass single-label, micro-F1 == accuracy

    return {
        "accuracy": accuracy,
        "f1_macro": macro_f1,
        "f1_weighted": weighted_f1,
        "f1_micro": micro_f1,
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "support_per_class": support.astype(int).tolist(),
    }


def _confusion_matrix_from_labels(y_true: np.ndarray, y_pred: np.ndarray, labels: List[Any]) -> np.ndarray:
    """Compute confusion matrix with fixed label order without relying on sklearn."""
    if confusion_matrix is not None:
        return confusion_matrix(y_true, y_pred, labels=labels)
    index = {lbl: i for i, lbl in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in index and p in index:
            cm[index[t], index[p]] += 1
    return cm


def _labels_to_1d(values: Any) -> np.ndarray:
    """Normalize labels/predictions to a 1D vector for reporting metrics."""
    if isinstance(values, tuple) and values:
        values = values[0]
    arr = np.asarray(values)
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # Common case: (n, 1) or (1, n)
        if 1 in arr.shape:
            return arr.reshape(-1)
        # If matrix-like predictions are provided, use class index by argmax.
        return np.argmax(arr, axis=1)
    return arr.reshape(-1)


def _write_report_bundle(
    report_dir: str,
    cm: np.ndarray,
    class_values: List[Any],
    class_names: List[str],
    summary_metrics: Dict[str, Any],
    config_meta: Dict[str, Any],
    y_true: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
) -> None:
    """Write a detailed classification report bundle to disk."""
    os.makedirs(report_dir, exist_ok=True)

    def _fmt_metric(value: Any) -> str:
        try:
            return f"{float(value):.6f}"
        except Exception:
            return str(value)

    def _is_temporary_path(path_value: Any) -> bool:
        path_text = str(path_value or "").strip()
        if not path_text:
            return False
        with contextlib.suppress(Exception):
            normalized = os.path.abspath(os.path.expanduser(os.path.expandvars(path_text)))
            temp_root = os.path.abspath(tempfile.gettempdir())
            return normalized == temp_root or normalized.startswith(temp_root + os.sep)
        return False

    def _sanitize_config_for_rerun(raw_config: Dict[str, Any]) -> Dict[str, Any]:
        sanitized = dict(raw_config)
        if _is_temporary_path(sanitized.get("matrix_path", "")):
            sanitized["matrix_path"] = ""
            sanitized["matrix_path_note"] = (
                "Temporary matrix path omitted. Set a persistent confusion matrix path in output options."
            )
        return sanitized

    # Above this number of classes, charts are unreadable and tables say the same twice
    many_classes = len(class_names) > 20

    def _confusions_html_table(matrix: np.ndarray, names: List[str], limit: int = 15) -> str:
        """List the pairs of classes that are confused most often."""
        errors = matrix.astype(int).copy()
        np.fill_diagonal(errors, 0)
        totals = matrix.astype(int).sum(axis=1)
        rows = []
        for index in np.argsort(errors, axis=None, kind="stable")[::-1][:limit]:
            i, j = np.unravel_index(index, errors.shape)
            if errors[i, j] == 0:
                break
            rows.append(
                f"<tr><td>{html.escape(str(names[i]))}</td><td>{html.escape(str(names[j]))}</td>"
                f"<td>{errors[i, j]}</td><td>{100 * errors[i, j] / totals[i]:.1f}%</td></tr>"
            )
        if not rows:
            return "<p>No confusion: every validation sample was classified correctly.</p>"
        return (
            "<table><thead><tr><th>Reference class</th><th>Classified as</th><th>Samples</th>"
            "<th>Share of the reference class</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )

    def _confusion_matrix_html_table(matrix: np.ndarray, names: List[str]) -> str:
        header_cells = "".join(f"<th>{html.escape(str(n))}</th>" for n in names)
        body_rows = []
        matrix_int = matrix.astype(int)
        for i, row in enumerate(matrix_int):
            label = html.escape(str(names[i]))
            cells = "".join(
                f"<td class='{'zero' if not v else 'ok' if i == j else 'error'}'>{int(v)}</td>" for j, v in enumerate(row)
            )
            body_rows.append(f"<tr><th>{label}</th>{cells}</tr>")
        return (
            "<div class='scroll'><table class='cm'>"
            "<thead><tr><th>true/pred</th>"
            + header_cells
            + "</tr></thead><tbody>"
            + "".join(body_rows)
            + "</tbody></table></div>"
        )

    def _per_class_metrics_html_table(values: List[Any], names: List[str], metrics: Dict[str, Any]) -> str:
        rows = []
        total_support = sum(metrics["support_per_class"])
        for i, cls_val in enumerate(values):
            support = int(metrics["support_per_class"][i])
            support_pct = (support / total_support * 100) if total_support > 0 else 0.0

            # Color coding for metrics
            precision = metrics["precision_per_class"][i]
            recall = metrics["recall_per_class"][i]
            f1 = metrics["f1_per_class"][i]

            def metric_cell(value, checked=support > 0):
                if not checked:
                    return "<td class='muted'>not checked</td>"
                color = (
                    COLOR_SUCCESS
                    if value >= ACCURACY_GOOD_THRESHOLD
                    else COLOR_WARNING
                    if value >= ACCURACY_FAIR_THRESHOLD
                    else COLOR_ERROR
                )
                return f"<td style='color:{color};font-weight:600;'>{_fmt_metric(value)}</td>"

            rows.append(
                "<tr>"
                f"<td style='text-align:center;'>{html.escape(str(cls_val))}</td>"
                f"<td style='text-align:left;'>{html.escape(str(names[i]))}</td>"
                + metric_cell(precision)
                + metric_cell(recall)
                + metric_cell(f1)
                + f"<td style='text-align:right;'>{support}</td>"
                + f"<td style='text-align:right;color:var(--muted);font-size:12px;'>{support_pct:.1f}%</td>"
                + "</tr>",
            )
        return (
            "<table>"
            "<thead><tr><th style='text-align:center;'>Class</th><th style='text-align:left;'>Name</th>"
            "<th>Precision</th><th>Recall</th><th>F1-Score</th><th style='text-align:right;'>Samples</th>"
            "<th style='text-align:right;'>%</th></tr></thead>"
            "<tbody>" + "".join(rows) + "</tbody></table>"
        )

    numeric_csv = os.path.join(report_dir, "confusion_matrix_numeric.csv")
    np.savetxt(numeric_csv, cm.astype(int), delimiter=",", fmt="%d")

    labeled_csv = os.path.join(report_dir, "confusion_matrix_labeled.csv")
    with open(labeled_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["true/pred", *class_names])
        for i, row in enumerate(cm.astype(int)):
            writer.writerow([class_names[i], *row])

    per_class_csv = os.path.join(report_dir, "per_class_metrics.csv")
    with open(per_class_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["class_value", "class_name", "precision", "recall", "f1", "support"])
        for i, cls_val in enumerate(class_values):
            scores = [f"{summary_metrics[key][i]:.6f}" for key in ("precision_per_class", "recall_per_class", "f1_per_class")]
            writer.writerow([cls_val, class_names[i], *scores, summary_metrics["support_per_class"][i]])

    metrics_json = os.path.join(report_dir, "metrics.json")
    with open(metrics_json, "w", encoding="utf-8") as handle:
        json.dump(summary_metrics, handle, indent=2)

    rerun_config = _sanitize_config_for_rerun(config_meta)
    config_json = os.path.join(report_dir, "run_config.json")
    with open(config_json, "w", encoding="utf-8") as handle:
        json.dump(rerun_config, handle, indent=2, default=str)

    # Sprint 1 reproducibility artifacts:
    # - run_manifest.json: machine-readable index of run metadata and artifacts.
    # - trust_card.json: concise quality + risk snapshot for quick decision support.
    split_mode = str(config_meta.get("split_mode", "") or "")
    split_config = config_meta.get("split_config", "")
    risk_flags = []
    if split_mode == "RANDOM_SPLIT":
        risk_flags.append("spatial_leakage_risk")
    if float(summary_metrics.get("accuracy", 0.0)) < 0.60:
        risk_flags.append("low_overall_accuracy")
    min_support = min(summary_metrics.get("support_per_class", [0]) or [0])
    if int(min_support) < 10:
        risk_flags.append("low_minority_support")

    run_manifest = {
        "schema_version": 1,
        "artifact": "dzetsaka_run_manifest",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds") + "Z",
        "run": {
            "classifier_code": config_meta.get("classifier_code", ""),
            "classifier_name": config_meta.get("classifier_name", ""),
            "execution_date": config_meta.get("execution_date", ""),
            "split_mode": split_mode,
            "split_config": split_config,
            "class_field": config_meta.get("class_field", ""),
            "raster_path": config_meta.get("raster_path", ""),
            "vector_path": config_meta.get("vector_path", ""),
            "optimization_method": config_meta.get("optimization_method", ""),
            "best_hyperparameters": config_meta.get("best_hyperparameters", {}),
        },
        "metrics": {
            "accuracy": summary_metrics.get("accuracy", 0.0),
            "f1_macro": summary_metrics.get("f1_macro", 0.0),
            "f1_weighted": summary_metrics.get("f1_weighted", 0.0),
            "f1_micro": summary_metrics.get("f1_micro", 0.0),
            "overall_accuracy_conf": summary_metrics.get("overall_accuracy_conf", 0.0),
            "f1_mean_conf": summary_metrics.get("f1_mean_conf", 0.0),
        },
        "artifacts": {
            "run_config": os.path.basename(config_json),
            "metrics_json": "metrics.json",
            "confusion_matrix_numeric_csv": "confusion_matrix_numeric.csv",
            "confusion_matrix_labeled_csv": "confusion_matrix_labeled.csv",
            "per_class_metrics_csv": "per_class_metrics.csv",
            "summary_markdown": "report_summary.md",
            "html_report": "classification_report.html",
        },
    }
    run_manifest_json = os.path.join(report_dir, "run_manifest.json")
    with open(run_manifest_json, "w", encoding="utf-8") as handle:
        json.dump(run_manifest, handle, indent=2, default=str)

    trust_card = {
        "schema_version": 1,
        "artifact": "dzetsaka_trust_card",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds") + "Z",
        "validation": {
            "mode": split_mode,
            "split_config": split_config,
        },
        "quality": {
            "accuracy": summary_metrics.get("accuracy", 0.0),
            "f1_macro": summary_metrics.get("f1_macro", 0.0),
            "overall_accuracy_conf": summary_metrics.get("overall_accuracy_conf", 0.0),
        },
        "risk_flags": risk_flags,
        "notes": [
            "Use POLYGON_GROUP mode when spatial leakage is a concern.",
            "Inspect confusion_matrix_labeled.csv for per-class failure patterns.",
        ],
    }
    trust_card_json = os.path.join(report_dir, "trust_card.json")
    with open(trust_card_json, "w", encoding="utf-8") as handle:
        json.dump(trust_card, handle, indent=2, default=str)

    heatmap_png = os.path.join(report_dir, "confusion_matrix_heatmap.png")
    clf_heatmap_png = os.path.join(report_dir, "classification_report_heatmap.png")
    try:
        import matplotlib.pyplot as plt

        # Short enough for the axes, and without "$", which starts a formula
        axis_names = [(f"{n[:23]}…" if len(n) > 24 else n).replace("$", r"\$") for n in map(str, class_names)]

        def _apply_text_contrast(ax, values, threshold, light="#f8fafc", dark="#111827"):
            arr = np.asarray(values, dtype=float)
            n_cols = arr.shape[1] if arr.ndim == 2 else 0
            for idx, txt in enumerate(ax.texts):
                r = idx // max(1, n_cols)
                c = idx % max(1, n_cols)
                val = arr[r, c] if r < arr.shape[0] and c < arr.shape[1] else 0.0
                txt.set_color(light if val >= threshold else dark)

        try:
            import seaborn as sns

            fig = plt.figure(figsize=(10, 7))
            ax = fig.add_subplot(111)
            cm_int = cm.astype(int)
            try:
                import pandas as pd

                cm_df = pd.DataFrame(cm_int, index=axis_names, columns=axis_names)
                # Real confusion matrix counts (no normalization), as requested.
                sns.heatmap(cm_df, annot=not many_classes, fmt="g", ax=ax)
            except Exception:
                sns.heatmap(cm_int, annot=not many_classes, fmt="g", ax=ax)
        except Exception:
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111)
            im = ax.imshow(cm.astype(int), cmap="Blues")
            fig.colorbar(im, ax=ax)
            for r in range(0 if many_classes else cm.shape[0]):
                for c in range(cm.shape[1]):
                    ax.text(c, r, str(int(cm[r, c])), ha="center", va="center", fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Reference")
        # seaborn draws cell i from i to i + 1, imshow centres it on i. Label at most 30 classes.
        offset = 0.5 if min(ax.get_xlim()) >= 0 else 0
        step = -(-len(class_names) // 30)
        ticks = [index + offset for index in range(0, len(class_names), step)]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        crowded = many_classes or sum(map(len, axis_names)) > 60
        ax.set_xticklabels(axis_names[::step], rotation=90 if crowded else 0, ha="center")
        ax.set_yticklabels(axis_names[::step], rotation=0)
        fig.tight_layout()
        fig.savefig(heatmap_png, dpi=150)
        plt.close(fig)

        # Classification-report heatmap (precision/recall/F1)
        if y_true is not None and y_pred is not None and not many_classes:
            with contextlib.suppress(Exception):
                import pandas as pd
                from sklearn.metrics import classification_report as sk_classification_report

                report_dict = sk_classification_report(
                    y_true,
                    y_pred,
                    labels=class_values,
                    target_names=[str(n).replace("$", r"\$") for n in class_names],
                    output_dict=True,
                    zero_division=0,
                )
                # Exact style requested:
                # sns.heatmap(pd.DataFrame(clf_report).iloc[:-1, :].T, annot=True)
                metric_df = pd.DataFrame(report_dict).iloc[:-1, :].T
                fig2 = plt.figure(figsize=(10, 7))
                ax2 = fig2.add_subplot(111)
                with contextlib.suppress(Exception):
                    import seaborn as sns

                    sns.heatmap(metric_df, annot=True, ax=ax2)
                ax2.set_title("Classification report heatmap")
                ax2.set_xlabel("")
                ax2.set_ylabel("")
                ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0)
                ax2.set_yticklabels(ax2.get_yticklabels(), rotation=0)
                fig2.tight_layout()
                fig2.savefig(clf_heatmap_png, dpi=160)
                plt.close(fig2)
    except Exception:
        # Heatmap generation is optional; keep report generation resilient.
        embedded_clf_heatmap = ""

    embedded_heatmap = ""
    if os.path.exists(heatmap_png):
        with contextlib.suppress(Exception):
            with open(heatmap_png, "rb") as handle:
                encoded = base64.b64encode(handle.read()).decode("ascii")
            embedded_heatmap = (
                f"<img class='heatmap' alt='Confusion matrix heatmap' src='data:image/png;base64,{encoded}'/>"
            )
    embedded_clf_heatmap = ""
    if os.path.exists(clf_heatmap_png):
        with contextlib.suppress(Exception):
            with open(clf_heatmap_png, "rb") as handle:
                encoded = base64.b64encode(handle.read()).decode("ascii")
            embedded_clf_heatmap = (
                f"<img class='heatmap' alt='Classification report heatmap' src='data:image/png;base64,{encoded}'/>"
            )

    summary_md = os.path.join(report_dir, "report_summary.md")
    with open(summary_md, "w", encoding="utf-8") as handle:
        handle.write("# dzetsaka Classification Report\n\n")
        handle.write(f"- Algorithm: `{config_meta.get('classifier_name', config_meta.get('classifier_code', ''))}`\n")
        handle.write(f"- Execution date: `{config_meta.get('execution_date', '')}`\n")
        handle.write(f"- Split/CV mode: `{config_meta.get('split_mode', '')}`\n")
        handle.write(f"- Train/validation setting: `{config_meta.get('split_config', '')}`\n")
        handle.write(f"- Class field: `{config_meta.get('class_field', '')}`\n")
        handle.write(f"- Best hyperparameters: `{config_meta.get('best_hyperparameters', {})}`\n")
        handle.write("\n## Global metrics\n\n")
        handle.write(f"- Accuracy: `{summary_metrics['accuracy']:.6f}`\n")
        handle.write(f"- F1 macro: `{summary_metrics['f1_macro']:.6f}`\n")
        handle.write(f"- F1 weighted: `{summary_metrics['f1_weighted']:.6f}`\n")
        handle.write(f"- F1 micro: `{summary_metrics['f1_micro']:.6f}`\n")
        handle.write("\n## Files\n\n")
        handle.write("- `confusion_matrix_numeric.csv`\n")
        handle.write("- `confusion_matrix_labeled.csv`\n")
        handle.write("- `per_class_metrics.csv`\n")
        handle.write("- `metrics.json`\n")
        handle.write("- `run_config.json`\n")
        handle.write("- `run_manifest.json`\n")
        handle.write("- `trust_card.json`\n")
        if os.path.exists(heatmap_png):
            handle.write("- `confusion_matrix_heatmap.png`\n")
        if os.path.exists(clf_heatmap_png):
            handle.write("- `classification_report_heatmap.png`\n")
        handle.write("- `classification_report.html`\n")

    # Compute total samples and samples per class
    total_samples = sum(summary_metrics.get("support_per_class", []))
    support_per_class = summary_metrics.get("support_per_class", [])

    # Build per-class sample distribution table
    def _class_distribution_html_table(values: List[Any], names: List[str], support: List[int]) -> str:
        total = sum(support)
        rows = []
        for i, cls_val in enumerate(values):
            count = int(support[i])
            percentage = (count / total * 100) if total > 0 else 0.0
            rows.append(
                "<tr>"
                f"<td>{html.escape(str(cls_val))}</td>"
                f"<td>{html.escape(str(names[i]))}</td>"
                f"<td>{count}</td>"
                f"<td>{percentage:.1f}%</td>"
                "</tr>",
            )
        return (
            "<table>"
            "<thead><tr><th>Class value</th><th>Class name</th><th>Samples</th><th>Percentage</th></tr></thead>"
            "<tbody>" + "".join(rows) + f"<tr style='font-weight:bold;background:var(--head);'>"
            f"<td colspan='2'>Total</td><td>{total}</td><td>100.0%</td></tr>" + "</tbody></table>"
        )

    def _class_distribution_pie_svg(values: List[Any], names: List[str], support: List[int]) -> str:
        total = sum(int(v) for v in support)
        if total <= 0:
            return "<p class='muted'>Pie chart unavailable (no sample distribution data).</p>"

        colors = [
            "#2563eb",
            "#059669",
            "#d97706",
            "#dc2626",
            "#7c3aed",
            "#0891b2",
            "#ca8a04",
            "#db2777",
            "#0f766e",
            "#7c2d12",
        ]
        cx, cy, r = 120, 120, 92
        start_angle = -90.0
        wedges: List[str] = []
        legend_rows: List[str] = []

        for i, _cls_val in enumerate(values):
            count = int(support[i])
            if count <= 0:
                continue

            pct = count / total
            sweep = pct * 360.0
            end_angle = start_angle + sweep
            color = colors[i % len(colors)]

            if pct >= 0.999999:
                wedges.append(f"<circle cx='{cx}' cy='{cy}' r='{r}' fill='{color}' stroke='white' stroke-width='1' />")
            else:
                x1 = cx + r * math.cos(math.radians(start_angle))
                y1 = cy + r * math.sin(math.radians(start_angle))
                x2 = cx + r * math.cos(math.radians(end_angle))
                y2 = cy + r * math.sin(math.radians(end_angle))
                large_arc = 1 if sweep > 180.0 else 0
                path = f"M {cx:.2f} {cy:.2f} L {x1:.2f} {y1:.2f} A {r:.2f} {r:.2f} 0 {large_arc} 1 {x2:.2f} {y2:.2f} Z"
                wedges.append(f"<path d=\"{path}\" fill='{color}' stroke='white' stroke-width='1' />")

            legend_rows.append(
                "<tr>"
                f"<td><span class='legend-dot' style='background:{color};'></span>{html.escape(str(names[i]))}</td>"
                "</tr>",
            )
            start_angle = end_angle

        return (
            "<div class='pie-wrap'>"
            f"<svg class='pie-svg' viewBox='0 0 240 240' role='img' aria-label='Class distribution pie chart'>{''.join(wedges)}</svg>"
            "<table class='pie-legend'>"
            f"<tbody>{''.join(legend_rows)}</tbody></table>"
            "</div>"
        )

    def _generate_classification_abstract(
        summary_metrics: Dict[str, Any],
        config_meta: Dict[str, Any],
        class_values: List[Any],
        class_names: List[str],
    ) -> str:
        """Generate a rule-based executive summary of classification results."""
        # 1. Classify accuracy level
        accuracy = summary_metrics.get("accuracy", 0.0)
        if accuracy >= ACCURACY_EXCELLENT_THRESHOLD:
            accuracy_label, accuracy_color, accuracy_icon = "excellent", COLOR_SUCCESS, "✓"
        elif accuracy >= ACCURACY_GOOD_THRESHOLD:
            accuracy_label, accuracy_color, accuracy_icon = "good", COLOR_SUCCESS, "✓"
        elif accuracy >= ACCURACY_MEDIUM_THRESHOLD:
            accuracy_label, accuracy_color, accuracy_icon = "medium", COLOR_WARNING, "⚠"
        elif accuracy >= ACCURACY_FAIR_THRESHOLD:
            accuracy_label, accuracy_color, accuracy_icon = "fair", COLOR_WARNING, "⚠"
        else:
            accuracy_label, accuracy_color, accuracy_icon = "poor", COLOR_ERROR, "⚠"

        # 2. Build hyperparameter description
        best_params = config_meta.get("best_hyperparameters", {})
        if best_params and isinstance(best_params, dict):
            param_items = list(best_params.items())[:3]
            param_text = ", ".join([f"{k}={v}" for k, v in param_items])
            if len(best_params) > 3:
                param_text += f", and {len(best_params) - 3} other parameter{'s' if len(best_params) - 3 > 1 else ''}"
            params_desc = f"optimized with {param_text}"
        else:
            params_desc = "using default parameters"

        # 3. Compare OA vs F1 Macro for imbalance detection
        oa = summary_metrics.get("accuracy", 0.0)
        f1_macro = summary_metrics.get("f1_macro", 0.0)
        diff_pct = abs(oa - f1_macro) * 100

        if diff_pct < 5.0:
            balance_status, balance_color = "balanced", COLOR_SUCCESS
            balance_explanation = (
                "The small difference between Overall Accuracy and F1 Macro indicates "
                "balanced performance across classes with no significant class imbalance issues."
            )
        elif diff_pct < 10.0:
            balance_status, balance_color = "moderate imbalance", COLOR_WARNING
            balance_explanation = (
                "The moderate difference suggests some variation in per-class performance. "
                "Review per-class metrics to identify underperforming classes."
            )
        else:
            balance_status, balance_color = "significant imbalance", COLOR_ERROR
            balance_explanation = (
                "The large gap indicates significant class imbalance or poor performance on specific classes. "
                "Examine the confusion matrix and per-class F1 scores for problematic classes."
            )

        # 4. Generate expert insights
        insights = []

        # Class distribution analysis
        support_per_class = summary_metrics.get("support_per_class", [])
        if support_per_class:
            min_support = min((n for n in support_per_class if n), default=0)  # classes that were checked
            max_support = max(support_per_class)
            imbalance_ratio = max_support / min_support if min_support > 0 else float("inf")

            if imbalance_ratio > 10:
                insights.append(
                    f"Severe class imbalance detected (ratio {imbalance_ratio:.1f}:1). "
                    "Consider resampling techniques or class-weighted training.",
                )
            elif imbalance_ratio > 5:
                insights.append(
                    f"Moderate class imbalance detected (ratio {imbalance_ratio:.1f}:1). "
                    "Monitor minority class performance.",
                )

            if min_support < 10:
                insights.append(
                    f"Warning: Minority class has only {min_support} samples, which may lead to unreliable metrics.",
                )

        # Validation method assessment
        split_mode = config_meta.get("split_mode", "")
        if split_mode == "RANDOM_SPLIT":
            insights.append(
                "Note: Random split validation may overestimate accuracy for spatial data. "
                "Consider using POLYGON_GROUP mode to avoid spatial leakage.",
            )
        elif split_mode == "POLYGON_GROUP":
            insights.append(
                "Polygon-based validation provides realistic accuracy for spatial data "
                "by preventing spatial autocorrelation bias.",
            )

        # 5. Build HTML
        classifier_name = html.escape(str(config_meta.get("classifier_name", "Unknown")))
        opt_method = config_meta.get("optimization_method", "None")
        if not opt_method or opt_method.lower() in ("none", "null", ""):
            opt_method = "Grid Search (default)"
        opt_method = html.escape(str(opt_method))

        insights_html = ""
        if insights:
            insights_items = "".join([f"<li>{html.escape(insight)}</li>" for insight in insights])
            insights_html = (
                f"<div class='insight-list'><strong>Expert Insights:</strong><ul>{insights_items}</ul></div>"
            )

        return (
            "<div class='abstract'>"
            "<h3>📋 Executive Summary</h3>"
            "<p><strong>Process:</strong> This classification employed "
            f"<span class='highlight'>{classifier_name}</span> using "
            f"<span class='highlight'>{opt_method}</span>, {html.escape(params_desc)}.</p>"
            "<p><strong>Overall Performance:</strong> The model achieved "
            f"<span class='highlight' style='color:{accuracy_color}'>{accuracy_icon} {accuracy:.1%} accuracy</span>, "
            f"classified as <strong>{accuracy_label}</strong> performance. "
            f"F1 Macro score of {f1_macro:.1%} represents the mean F1 across all classes, treating each class equally.</p>"
            f"<p><strong>Balance Analysis:</strong> With a difference of {diff_pct:.1f} percentage points "
            "between Overall Accuracy and F1 Macro, the classification shows "
            f"<span class='highlight' style='color:{balance_color}'>{balance_status}</span>. "
            f"{html.escape(balance_explanation)}</p>"
            f"{insights_html}"
            "</div>"
        )

    html_report = os.path.join(report_dir, "classification_report.html")
    global_metrics_rows = "".join(
        [
            f"<tr><th>Accuracy</th><td>{_fmt_metric(summary_metrics.get('accuracy', 0.0))}</td></tr>",
            f"<tr><th>F1 macro</th><td>{_fmt_metric(summary_metrics.get('f1_macro', 0.0))}</td></tr>",
            f"<tr><th>F1 weighted</th><td>{_fmt_metric(summary_metrics.get('f1_weighted', 0.0))}</td></tr>",
            f"<tr><th>F1 micro</th><td>{_fmt_metric(summary_metrics.get('f1_micro', 0.0))}</td></tr>",
            f"<tr><th>OA (CONF)</th><td>{_fmt_metric(summary_metrics.get('overall_accuracy_conf', 0.0))}</td></tr>",
            f"<tr><th>F1 mean (CONF)</th><td>{_fmt_metric(summary_metrics.get('f1_mean_conf', 0.0))}</td></tr>",
        ],
    )
    run_config_pretty = html.escape(json.dumps(rerun_config, indent=2, default=str))
    matrix_display = str(rerun_config.get("matrix_path", "")).strip() or "<auto-generated at run time>"

    # Format hyperparameters nicely
    best_params = config_meta.get("best_hyperparameters", {})
    if best_params and isinstance(best_params, dict):
        params_html = "<ul style='margin:4px 0;padding-left:20px;'>"
        for key, value in best_params.items():
            params_html += f"<li><code>{html.escape(str(key))}</code>: <code>{html.escape(str(value))}</code></li>"
        params_html += "</ul>"
    else:
        params_html = "<span class='muted'>Default parameters (no optimization)</span>"

    with open(html_report, "w", encoding="utf-8") as handle:
        handle.write(
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>dzetsaka Classification Report</title>"
            "<style>"
            f":root{{--bg:#f6f8fb;--fg:#111827;--muted:#6b7280;--card:#ffffff;--line:#e0e7f1;--head:#f3f7fc;--accent:{COLOR_TEAL};--success:{COLOR_SUCCESS};--warning:{COLOR_WARNING};}}"
            "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;margin:0;color:var(--fg);"
            "background:linear-gradient(180deg,#f8fafc 0%,var(--bg) 50%,#f1f5f9 100%);line-height:1.6;}"
            ".wrap{max-width:900px;margin:20px auto;padding:0 20px;}"
            "h1{font-size:28px;margin:0 0 8px;font-weight:700;color:#0f172a;}"
            "h2{font-size:20px;margin:32px 0 12px;font-weight:600;color:#1e293b;border-bottom:2px solid var(--line);padding-bottom:6px;}"
            "h3{font-size:16px;margin:20px 0 10px;font-weight:600;color:#334155;}"
            ".muted{color:var(--muted);font-size:14px;}"
            ".hero{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:24px;"
            "box-shadow:0 4px 16px rgba(15,23,42,.08);margin-bottom:24px;}"
            ".intro{background:linear-gradient(135deg,#f0fdfa 0%,#ecfeff 100%);border:1px solid #99f6e4;border-radius:10px;"
            "padding:16px;margin-bottom:24px;}"
            ".intro h3{margin-top:0;color:var(--accent);}"
            ".intro-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-top:12px;}"
            ".intro-item{background:white;padding:10px;border-radius:6px;border:1px solid #d1fae5;}"
            ".intro-label{font-size:11px;text-transform:uppercase;letter-spacing:0.5px;color:var(--muted);font-weight:600;margin-bottom:4px;}"
            ".intro-value{font-size:14px;color:var(--fg);font-weight:500;}"
            ".abstract{background:linear-gradient(135deg,#fefce8 0%,#fef3c7 100%);border:1px solid #fde68a;border-radius:10px;"
            "padding:20px;margin-bottom:24px;}"
            ".abstract h3{margin-top:0;color:#854d0e;font-size:18px;}"
            ".abstract p{margin:12px 0;line-height:1.7;}"
            ".abstract .highlight{font-weight:600;padding:2px 6px;border-radius:4px;background:rgba(255,255,255,0.6);}"
            ".abstract .insight-list{background:rgba(255,255,255,0.4);border-left:3px solid #fbbf24;padding:12px 16px;"
            "margin:12px 0;border-radius:4px;}"
            ".abstract .insight-list ul{margin:8px 0;padding-left:20px;}"
            ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px;margin-bottom:24px;}"
            ".card{border:1px solid var(--line);border-radius:10px;padding:16px;background:var(--card);box-shadow:0 2px 8px rgba(15,23,42,.04);}"
            ".card h3{margin-top:0;}"
            "table{border-collapse:collapse;width:100%;font-size:13px;margin-top:8px;}"
            "th,td{border:1px solid var(--line);padding:8px 10px;text-align:left;}"
            "th{background:var(--head);font-weight:600;color:#374151;}"
            "td{text-align:center;}"
            "table.cm{margin:12px 0;}"
            "table.cm th{text-align:center;font-size:12px;}"
            ".scroll{max-height:75vh;overflow:auto;border:1px solid var(--line);border-radius:8px;margin:12px 0;}"
            ".scroll table.cm{margin:0;}.cm thead th{position:sticky;top:0;z-index:1;}"
            ".cm tbody th{position:sticky;left:0;}.cm thead th:first-child{left:0;z-index:2;}"
            ".cm .zero{color:#cbd5e1;}.cm .ok{background:#d1fae5;}.cm .error{background:#fee2e2;font-weight:600;}"
            "table.cm td{font-family:Consolas,Monaco,'Courier New',monospace;}"
            "pre{background:#0f172a;color:#e2e8f0;padding:16px;border-radius:8px;overflow-x:auto;"
            "border:1px solid #334155;font-size:12px;line-height:1.5;}"
            "code{background:#f1f5f9;padding:2px 6px;border-radius:4px;font-size:12px;color:#0f172a;font-family:Consolas,Monaco,monospace;}"
            ".heatmap{max-width:100%;height:auto;border:1px solid var(--line);border-radius:8px;background:#fff;margin:12px 0;"
            "box-shadow:0 2px 8px rgba(15,23,42,.06);}"
            ".pill{display:inline-block;background:#ecfeff;color:var(--accent);font-size:12px;border:1px solid #99f6e4;"
            "padding:4px 12px;border-radius:999px;margin-bottom:8px;font-weight:600;}"
            ".metric-highlight{font-size:24px;font-weight:700;color:var(--success);}"
            "ul{margin:8px 0;padding-left:24px;}"
            "li{margin:4px 0;}"
            ".section{margin-bottom:32px;}"
            ".pie-wrap{display:grid;grid-template-columns:minmax(180px,260px) 1fr;gap:12px;align-items:center;margin-top:12px;}"
            ".pie-svg{width:100%;height:auto;max-width:240px;justify-self:center;background:#fff;border:1px solid var(--line);border-radius:8px;padding:4px;}"
            ".pie-legend{margin-top:0;}"
            ".pie-legend th,.pie-legend td{text-align:left;}"
            ".legend-dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px;vertical-align:middle;}"
            "@media (max-width:700px){.pie-wrap{grid-template-columns:1fr;}.pie-svg{max-width:220px;}}"
            "</style></head><body><div class='wrap'>",
        )
        handle.write("<div class='hero'><span class='pill'>dzetsaka report bundle</span>")
        handle.write("<h1>Classification Report</h1>")
        handle.write(
            "<p class='muted'>"
            f"Generated on <b>{html.escape(str(config_meta.get('execution_date', '')))}</b> | "
            f"Validation samples: <b>{total_samples:,}</b> | "
            f"Classes: <b>{len(class_values)}</b>"
            "</p>",
        )
        handle.write("</div>")

        # Generate and write executive summary
        abstract_html = _generate_classification_abstract(summary_metrics, config_meta, class_values, class_names)
        handle.write(abstract_html)

        # Methodology Section
        handle.write("<div class='section'><h2>📖 Methodology</h2>")
        handle.write("<h3>Classification Algorithm</h3>")
        classifier_name = html.escape(str(config_meta.get("classifier_name", "Unknown")))
        handle.write(f"<p>This analysis employed <strong>{classifier_name}</strong> for supervised classification. ")

        # Add algorithm-specific description
        classifier_code = config_meta.get("classifier_code", "")
        algo_descriptions = {
            "RF": "Random Forest is an ensemble method that constructs multiple decision trees during training and outputs the mode of their predictions. It reduces overfitting through bagging and random feature selection.",
            "SVM": "Support Vector Machine finds the optimal hyperplane that maximizes the margin between classes in a high-dimensional feature space, using kernel functions for non-linear decision boundaries.",
            "XGB": "XGBoost (Extreme Gradient Boosting) is an optimized gradient boosting algorithm that builds an ensemble of weak learners (decision trees) sequentially, with each tree correcting errors from previous trees.",
            "CB": "CatBoost (Categorical Boosting) is a gradient boosting algorithm optimized for categorical features, using ordered boosting to reduce overfitting and symmetric trees for faster prediction.",
            "KNN": "K-Nearest Neighbors is a non-parametric method that classifies samples based on the majority vote of their k nearest neighbors in feature space.",
            "GMM": "Gaussian Mixture Model with Ridge regression uses probabilistic clustering with multivariate Gaussian distributions to model class distributions.",
            "ET": "Extra Trees (Extremely Randomized Trees) is an ensemble method similar to Random Forest but with more randomization in split point selection, reducing variance further.",
            "GBC": "Gradient Boosting Classifier builds an ensemble of weak learners sequentially, where each tree is trained to correct the residual errors of the previous ensemble.",
            "LR": "Logistic Regression models the probability of class membership using a logistic function, suitable for linearly separable classes.",
            "NB": "Naive Bayes assumes feature independence and models class-conditional densities using Gaussian distributions, providing fast probabilistic predictions.",
            "MLP": "Multi-layer Perceptron is a feedforward neural network with one or more hidden layers, capable of learning complex non-linear decision boundaries.",
        }
        algo_desc = algo_descriptions.get(classifier_code, "")
        if algo_desc:
            handle.write(algo_desc)
        handle.write("</p>")

        # Validation strategy
        handle.write("<h3>Validation Strategy</h3>")
        split_mode = config_meta.get("split_mode", "")
        split_config = config_meta.get("split_config", "")
        if split_mode == "POLYGON_GROUP":
            handle.write("<p><strong>Spatial validation using StratifiedGroupKFold</strong>: ")
            handle.write("The dataset was split using <code>sklearn.model_selection.StratifiedGroupKFold</code> ")
            handle.write(f"with {html.escape(str(split_config))} train/validation split. ")
            handle.write("This method combines two critical properties:</p><ul>")
            handle.write("<li><strong>Group constraint</strong>: All pixels from the same polygon ")
            handle.write("(training feature) are assigned to either the training set or validation set, ")
            handle.write("but never split between them. This prevents <em>spatial leakage</em> where nearby pixels ")
            handle.write("(which are spatially autocorrelated) appear in both sets, which would artificially ")
            handle.write("inflate accuracy metrics.</li>")
            handle.write("<li><strong>Stratification</strong>: The algorithm ensures that class proportions are ")
            handle.write("approximately preserved in each fold, which is critical for imbalanced datasets. ")
            handle.write("This provides more stable and representative performance estimates across folds.</li></ul>")
            handle.write("<p><strong>Implementation:</strong> Each training polygon (vector feature) is assigned ")
            handle.write("a unique group ID (FID). During cross-validation, StratifiedGroupKFold creates folds where: ")
            handle.write("(1) no group appears in multiple folds simultaneously, and (2) class distributions are ")
            handle.write("balanced across folds. This is the <strong>gold standard</strong> for remote sensing ")
            handle.write("classification, providing realistic accuracy estimates that account for spatial structure ")
            handle.write("in the data.</p>")
        elif split_mode == "RANDOM_SPLIT":
            handle.write("<p><strong>Random split validation (StratifiedKFold)</strong>: ")
            handle.write("The dataset was split using <code>sklearn.model_selection.StratifiedKFold</code> ")
            handle.write(f"({html.escape(str(split_config))}). Pixels are randomly assigned to ")
            handle.write("training/validation sets while preserving class proportions. ")
            handle.write("<strong>⚠ Warning:</strong> Random splitting does not account for spatial autocorrelation. ")
            handle.write("When pixels from the same polygon appear in both training and validation sets, the model ")
            handle.write(
                "can exploit spatial proximity (not spectral information) to achieve artificially high accuracy. ",
            )
            handle.write(
                "This leads to <em>overly optimistic</em> performance estimates that don't generalize to new areas. ",
            )
            handle.write(
                "<strong>Recommendation:</strong> Use POLYGON_GROUP mode for realistic spatial validation.</p>",
            )
        else:
            handle.write(f"<p>Validation configuration: {html.escape(str(split_config))}</p>")

        # Hyperparameter optimization
        optimization_method = config_meta.get("optimization_method", "none")
        best_hyperparameters = config_meta.get("best_hyperparameters", {})

        handle.write("<h3>Hyperparameter Optimization</h3>")
        if optimization_method == "optuna":
            optuna_stats = config_meta.get("optuna_stats", {})
            n_trials = (
                optuna_stats.get("n_complete", 0) + optuna_stats.get("n_pruned", 0) + optuna_stats.get("n_failed", 0)
            )
            best_score = optuna_stats.get("best_value", 0.0)
            handle.write(f"<p><strong>Bayesian optimization with Optuna</strong>: Explored {n_trials} hyperparameter ")
            handle.write("combinations using Tree-structured Parzen Estimator (TPE) algorithm. ")
            handle.write(f"Best cross-validation F1-weighted score: <strong>{best_score:.4f}</strong>. ")
            handle.write("TPE samples the parameter space, focusing on promising regions and pruning ")
            handle.write("poor-performing trials early (2-10x faster than exhaustive grid search).</p>")

            # Show best parameters found by Optuna
            if best_hyperparameters:
                handle.write("<p><strong>Optimal hyperparameters discovered:</strong></p>")
                handle.write("<ul style='margin:4px 0 12px 20px;'>")
                for key, value in sorted(best_hyperparameters.items()):
                    handle.write(
                        f"<li><code>{html.escape(str(key))}</code> = <code>{html.escape(str(value))}</code></li>",
                    )
                handle.write("</ul>")

        elif optimization_method == "grid_search":
            grid_combinations = config_meta.get("grid_search_combinations")
            if grid_combinations:
                handle.write("<p><strong>Grid Search with cross-validation</strong>: Systematically tested ")
                handle.write(
                    f"<strong>{grid_combinations} different hyperparameter combinations</strong> using stratified ",
                )
                handle.write("K-fold cross-validation with F1-weighted scoring to find the optimal configuration.</p>")
            else:
                handle.write(
                    "<p><strong>Grid Search with cross-validation</strong>: Systematically evaluated hyperparameter ",
                )
                handle.write("combinations using stratified K-fold cross-validation with F1-weighted scoring.</p>")

            # Show best parameters found by Grid Search
            if best_hyperparameters:
                handle.write("<p><strong>Best hyperparameters found:</strong></p>")
                handle.write("<ul style='margin:4px 0 12px 20px;'>")
                for key, value in sorted(best_hyperparameters.items()):
                    handle.write(
                        f"<li><code>{html.escape(str(key))}</code> = <code>{html.escape(str(value))}</code></li>",
                    )
                handle.write("</ul>")
        else:
            handle.write("<p>Default hyperparameters were used (no optimization performed).</p>")

        # Class imbalance handling
        handle.write("<h3>Class Imbalance Handling</h3>")
        support_per_class = summary_metrics.get("support_per_class", [])
        if support_per_class and len(support_per_class) > 1:
            min_support = min((n for n in support_per_class if n), default=0)  # classes that were checked
            max_support = max(support_per_class)
            imbalance_ratio = max_support / min_support if min_support > 0 else float("inf")
            if imbalance_ratio > 5:
                handle.write(f"<p>The dataset exhibits class imbalance (ratio {imbalance_ratio:.1f}:1). ")
                handle.write(
                    "Class-weighted training or resampling techniques (SMOTE) can help improve minority class performance.",
                )
                handle.write("</p>")
            else:
                handle.write("<p>The dataset is relatively balanced across classes (no special handling required).</p>")
        else:
            handle.write("<p>Class distribution information not available.</p>")

        # Feature importance analysis
        shap_config = config_meta.get("shap_config", {})
        if shap_config.get("enabled"):
            handle.write("<h3>Explainability Analysis</h3>")
            handle.write(
                "<p><strong>SHAP (SHapley Additive exPlanations)</strong> was computed to quantify feature importance. ",
            )
            handle.write(
                f"SHAP values were calculated on {shap_config.get('sample_size', SHAP_SAMPLE_SIZE_DEFAULT):,} randomly sampled training pixels, ",
            )
            handle.write("providing a game-theoretic measure of each feature's marginal contribution to predictions. ")
            handle.write(
                "This method accounts for feature interactions and provides consistent, interpretable importance scores.</p>",
            )

        handle.write("</div>")

        # Model Configuration Section
        opt_method = config_meta.get("optimization_method", "None")
        if not opt_method or opt_method.lower() in ("none", "null", ""):
            opt_method = "Grid Search (default)"
        handle.write("<div class='intro'><h3>🤖 Model Configuration</h3>")
        handle.write("<div class='intro-grid'>")
        handle.write(
            "<div class='intro-item'><div class='intro-label'>Algorithm</div>"
            f"<div class='intro-value'>{html.escape(str(config_meta.get('classifier_name', config_meta.get('classifier_code', 'Unknown'))))}</div></div>",
        )
        handle.write(
            f"<div class='intro-item'><div class='intro-label'>Optimization Method</div>"
            f"<div class='intro-value'>{html.escape(str(opt_method))}</div></div>",
        )
        handle.write(
            f"<div class='intro-item'><div class='intro-label'>Validation Mode</div>"
            f"<div class='intro-value'>{html.escape(str(config_meta.get('split_mode', 'Unknown')))}</div></div>",
        )
        handle.write(
            f"<div class='intro-item'><div class='intro-label'>Split Configuration</div>"
            f"<div class='intro-value'>{html.escape(str(config_meta.get('split_config', 'N/A')))}</div></div>",
        )
        handle.write("</div>")
        handle.write("<h3 style='margin-top:16px;margin-bottom:8px;'>Hyperparameters</h3>")
        handle.write(params_html)
        handle.write("</div>")

        # Hyperparameter Optimization Details (if Optuna was used)
        optuna_stats = config_meta.get("optuna_stats")
        if optuna_stats and optimization_method == "optuna":
            handle.write(
                "<div class='intro' style='background:linear-gradient(135deg,#f0f9ff 0%,#e0f2fe 100%);border-color:#bae6fd;'>",
            )
            handle.write("<h3>🔬 Hyperparameter Optimization Details</h3>")
            handle.write("<p><strong>Method:</strong> Bayesian optimization using Optuna (TPE algorithm)</p>")
            handle.write(f"<p><strong>Trials:</strong> {optuna_stats.get('n_complete', 0)} completed, ")
            handle.write(f"{optuna_stats.get('n_pruned', 0)} pruned, ")
            handle.write(f"{optuna_stats.get('n_failed', 0)} failed</p>")
            handle.write(f"<p><strong>Best trial:</strong> #{optuna_stats.get('best_trial', 0)} ")
            handle.write(
                f"with cross-validation score of <strong>{optuna_stats.get('best_value', 0.0):.4f}</strong></p>",
            )
            handle.write(
                "<p><strong>Search strategy:</strong> Tree-structured Parzen Estimator (TPE) with median pruning. ",
            )
            handle.write("Optuna samples the hyperparameter space, focusing on promising regions and ")
            handle.write("pruning poor-performing trials early. This is 2-10x faster than exhaustive GridSearchCV.</p>")
            handle.write("</div>")

        # Feature Importance (if SHAP was used)
        feature_importance = config_meta.get("feature_importance")
        shap_config = config_meta.get("shap_config", {})
        shap_enabled = shap_config.get("enabled", False)

        if feature_importance and shap_enabled:
            # SHAP was enabled and succeeded
            handle.write(
                "<div class='intro' style='background:linear-gradient(135deg,#fdf4ff 0%,#fae8ff 100%);border-color:#f0abfc;'>",
            )
            handle.write("<h3>🎯 Feature Importance (SHAP Analysis)</h3>")
            handle.write("<p><strong>Method:</strong> SHAP (SHapley Additive exPlanations) values computed on ")
            handle.write(
                f"{shap_config.get('sample_size', SHAP_SAMPLE_SIZE_DEFAULT):,} randomly sampled training pixels.</p>",
            )
            handle.write("<p><strong>Interpretation:</strong> Higher values indicate features that contribute more ")
            handle.write("to the model's predictions. SHAP values represent the marginal contribution of each ")
            handle.write("feature to the prediction, based on Shapley values from cooperative game theory.</p>")

            # Sort by importance and create table
            sorted_features = sorted(feature_importance.items(), key=lambda x: -x[1])
            handle.write("<table style='margin-top:12px;'><thead><tr>")
            handle.write("<th style='text-align:left;'>Feature</th>")
            handle.write("<th style='text-align:right;'>Mean |SHAP|</th>")
            handle.write("<th style='text-align:left;'>Importance</th>")
            handle.write("</tr></thead><tbody>")

            max_importance = max(v for _, v in sorted_features) if sorted_features else 1.0
            for feature, importance_val in sorted_features:
                pct = (importance_val / max_importance * 100) if max_importance > 0 else 0
                bar_width = max(5, int(pct))
                handle.write("<tr>")
                handle.write(f"<td style='text-align:left;'><code>{html.escape(str(feature))}</code></td>")
                handle.write(f"<td style='text-align:right;'><code>{importance_val:.4f}</code></td>")
                handle.write("<td style='text-align:left;'>")
                handle.write(
                    f"<div style='background:#a855f7;height:12px;width:{bar_width}%;border-radius:2px;'></div>",
                )
                handle.write("</td></tr>")

            handle.write("</tbody></table></div>")
        elif shap_enabled and not feature_importance:
            # SHAP was requested but failed or produced no results
            handle.write(
                "<div class='intro' style='background:linear-gradient(135deg,#fef3c7 0%,#fde68a 100%);border-color:#fbbf24;'>",
            )
            handle.write("<h3>⚠️ SHAP Explainability</h3>")
            handle.write("<p><strong>Status:</strong> SHAP analysis was requested but did not produce results.</p>")
            handle.write("<p><strong>Possible reasons:</strong></p>")
            handle.write("<ul style='margin:8px 0 8px 20px;'>")
            handle.write(
                "<li>SHAP library may not be installed (install with: <code>pip install shap>=0.41.0</code>)</li>",
            )
            handle.write(
                "<li>The selected classifier may not be compatible with SHAP (GMM has limited SHAP support)</li>",
            )
            handle.write("<li>An error occurred during SHAP computation (check the QGIS log for details)</li>")
            handle.write("</ul>")
            handle.write(
                "<p><strong>Recommendation:</strong> Use Random Forest (RF) or XGBoost (XGB) ",
            )
            handle.write("for best SHAP compatibility.</p>")
            handle.write("</div>")

        # Metrics Grid
        handle.write("<div class='grid'>")
        handle.write("<div class='card'><h3>📊 Overall Accuracy</h3>")
        handle.write(f"<div class='metric-highlight'>{summary_metrics.get('accuracy', 0.0):.1%}</div>")
        handle.write("<table style='margin-top:12px;'><tbody>")
        handle.write(global_metrics_rows)
        handle.write("</tbody></table></div>")

        handle.write("<div class='card'><h3>📈 Sample Distribution</h3>")
        handle.write(f"<p style='margin:8px 0;'><strong>Total samples:</strong> {total_samples:,}</p>")
        if many_classes:
            handle.write("<p>See the per-class metrics below for the samples of each class.</p>")
        else:
            handle.write(_class_distribution_html_table(class_values, class_names, support_per_class))
            if len(class_names) <= 10:  # one colour each
                handle.write(_class_distribution_pie_svg(class_values, class_names, support_per_class))
        handle.write("</div>")
        handle.write("</div>")

        if many_classes:
            handle.write("<div class='section'><h2>Most Frequent Confusions</h2>")
            handle.write(_confusions_html_table(cm, class_names))
            handle.write("</div>")

        # Confusion Matrix
        handle.write("<div class='section'><h2>Confusion Matrix</h2>")
        handle.write("<p class='muted'>Rows = Reference (true labels), Columns = Predicted labels</p>")
        handle.write(_confusion_matrix_html_table(cm, class_names))
        if embedded_heatmap:
            handle.write("<h3 style='margin-top:20px;'>Confusion Matrix Visualization</h3>")
            handle.write(embedded_heatmap)
        handle.write("</div>")

        # Classification Report Heatmap
        if embedded_clf_heatmap:
            handle.write("<div class='section'><h2>Per-Class Metrics Heatmap</h2>")
            handle.write("<p class='muted'>Visualization of Precision, Recall, and F1-Score for each class</p>")
            handle.write(embedded_clf_heatmap)
            handle.write("</div>")

        # Per-class Metrics Table
        handle.write("<div class='section'><h2>Per-Class Metrics</h2>")
        handle.write("<p class='muted'>Detailed performance metrics for each class</p>")
        handle.write(_per_class_metrics_html_table(class_values, class_names, summary_metrics))
        handle.write("</div>")

        # Run Metadata
        handle.write("<div class='section'><h2>Run Metadata</h2>")
        handle.write("<table><tbody>")
        for label, key in [
            ("Raster path", "raster_path"),
            ("Vector path", "vector_path"),
            ("Class field", "class_field"),
            ("Execution date", "execution_date"),
            ("Matrix path", "matrix_path"),
        ]:
            value = rerun_config.get(key, "")
            if key == "matrix_path" and not str(value).strip():
                value = matrix_display
            handle.write(
                f"<tr><th style='width:180px;'>{html.escape(label)}</th><td style='text-align:left;word-break:break-all;'>{html.escape(str(value))}</td></tr>",
            )
        handle.write("</tbody></table></div>")

        # Run Configuration
        handle.write("<div class='section'><h2>Run Configuration (JSON)</h2>")
        handle.write(
            "<p class='muted'>Use this JSON as reference for reproducibility. "
            "In dzetsaka, reruns are managed through Expert mode recipe tools "
            "(Save Current / Gallery / JSON import), not by pasting this block directly.</p>",
        )
        handle.write("<pre>")
        handle.write(run_config_pretty)
        handle.write("</pre>")
        handle.write("</div></body></html>")


def _extract_shap_settings(extra_param: Optional[Dict[str, Any]]) -> Tuple[bool, int]:
    """Normalize SHAP settings coming from ``extra_param``."""
    if not extra_param:
        return False, SHAP_SAMPLE_SIZE_DEFAULT

    enabled = bool(extra_param.get("COMPUTE_SHAP", False))
    sample_size = extra_param.get("SHAP_SAMPLE_SIZE", SHAP_SAMPLE_SIZE_DEFAULT)
    try:
        sample_size = int(sample_size)
    except (TypeError, ValueError):
        sample_size = SHAP_SAMPLE_SIZE_DEFAULT

    return enabled, sample_size


class LearnModel:
    """Machine learning model training class for dzetsaka classification."""

    # Number of each class name, when the class field holds text
    class_numbers: Dict[str, int] = {}  # noqa: RUF012 - replaced, never changed

    def __init__(
        self,
        raster_path: Union[str, np.ndarray] = None,
        vector_path: Union[str, np.ndarray] = None,
        class_field: str = "Class",
        model_path: Optional[str] = None,
        split_config: Union[int, float, str] = 100,
        random_seed: int = 0,
        matrix_path: Optional[str] = None,
        classifier: str = "GMM",
        extra_param: Optional[Dict[str, Any]] = None,
        feedback=None,
    ):
        """Learn model with a shapefile and a raster image.

        Parameters
        ----------
        raster_path : str or np.ndarray
            Filtered image path or numpy array
        vector_path : str or np.ndarray
            Training shapefile path or numpy array
        class_field : str, default="Class"
            Column name where class numbers are stored
        split_config : int, float, or str, default=100
            Training split percentage, 'SLOO', or 'STAND'
        random_seed : int, default=0
            Random seed for reproducibility
        model_path : str, optional
            Model output file path
        matrix_path : str, optional
            Confusion matrix output file path
        classifier : str, default="GMM"
            Classifier type. Available options:
            - 'GMM': Gaussian Mixture Model (built-in, no dependencies)
            - 'RF': Random Forest (sklearn)
            - 'SVM': Support Vector Machine (sklearn)
            - 'KNN': K-Nearest Neighbors (sklearn)
            - 'XGB': XGBoost (requires: pip install xgboost)
            - 'CB': CatBoost (requires: pip install catboost)
            - 'ET': Extra Trees (sklearn)
            - 'GBC': Gradient Boosting Classifier (sklearn)
            - 'LR': Logistic Regression (sklearn)
            - 'NB': Gaussian Naive Bayes (sklearn)
            - 'MLP': Multi-layer Perceptron (sklearn)
        extra_param : dict, optional
            Additional parameters for advanced configurations:

            Optimization (Phase 1):
            - 'USE_OPTUNA': bool, default=False
                Use Optuna for hyperparameter optimization (2-10x faster than GridSearchCV)
            - 'OPTUNA_TRIALS': int, default=100
                Number of optimization trials for Optuna

            Explainability (Phase 2):
            - 'COMPUTE_SHAP': bool, default=False
                Compute SHAP feature importance after training (requires shap>=0.41.0)
            - 'SHAP_OUTPUT': str, optional
                Path to save feature importance raster (e.g., 'importance.tif')
            - 'SHAP_SAMPLE_SIZE': int, default=1000
                Number of pixels to sample for SHAP computation

            Imbalance Handling (Phase 3):
            - 'USE_SMOTE': bool, default=False
                Apply SMOTE oversampling for imbalanced datasets (requires imbalanced-learn)
            - 'SMOTE_K_NEIGHBORS': int, default=5
                Number of neighbors for SMOTE
            - 'USE_CLASS_WEIGHTS': bool, default=False
                Apply class weights for cost-sensitive learning
            - 'CLASS_WEIGHT_STRATEGY': str, default='balanced'
                Weight strategy ('balanced', 'custom')
            - 'CUSTOM_CLASS_WEIGHTS': dict, optional
                Custom weights {class_label: weight}

            Validation (Phase 3):
            - 'CV_SPLITS': int, optional
                Number of folds for hyperparameter tuning (default depends on the algorithm)
            - 'USE_NESTED_CV': bool, default=False
                Use nested cross-validation for unbiased evaluation
            - 'NESTED_INNER_CV': int, default=3
                Inner CV folds for parameter tuning
            - 'NESTED_OUTER_CV': int, default=5
                Outer CV folds for evaluation

            Other:
            - 'param_grid': dict, optional
                Custom parameter grid for GridSearchCV (overrides defaults)
        feedback : object, optional
            Feedback object for progress reporting

        Returns
        -------
        None
            Stores model in self.model, scaling parameters in self.M and self.m

        """
        # Re-evaluate optional backends at runtime so newly installed
        # dependencies are picked up without restarting the Python process.
        _refresh_runtime_dependency_state()

        self.report = Reporter.from_feedback(feedback, tag=LOG_TAG)
        report = self.report
        # Validate required parameters
        if raster_path is None:
            raise ValueError("raster_path is required")
        if vector_path is None:
            raise ValueError("vector_path is required")

        # Initialize and validate parameters
        self._validate_inputs(raster_path, vector_path, classifier, feedback)
        extra_param = extra_param or {}
        self.class_numbers = {}

        # Setup progress tracking
        total = 100 / 10
        progress = self._setup_progress_feedback(feedback)

        # Load and prepare data
        try:
            X, Y, coords, distance_matrix, stand_ids, polygon_groups, vector_test_path = self._load_and_prepare_data(
                raster_path,
                vector_path,
                class_field,
                split_config,
                extra_param,
                feedback,
            )

        except Exception as e:
            if progress and hasattr(progress, "reset"):
                progress.reset()
            raise InputDataError(self._data_loading_error_message(e, class_field)) from e

        # The rest of the training only distinguishes "a percentage" from "a named mode or vector path".
        split_value = int(split_config) if isinstance(split_config, float) else split_config

        # Validate labels before any training
        finite_mask = np.isfinite(Y)
        if not np.all(finite_mask):
            dropped = int(np.size(Y) - np.count_nonzero(finite_mask))
            _report(
                report,
                f"Warning: Non-finite class labels detected. Dropping {dropped} samples before training.",
            )
            keep = np.ravel(finite_mask)
            X = X[keep]
            Y = Y[keep]
            if polygon_groups is not None:
                polygon_groups = polygon_groups[keep]
            if X.size == 0 or Y.size == 0:
                raise InputDataError("No valid training labels remain after removing empty class values.")

        # Cleanup handled in _load_and_prepare_data method
        # os.remove(filename)
        # os.rmdir(temp_folder)

        # Phase 3: Class imbalance handling
        self._handle_class_imbalance(X, Y, classifier, extra_param)

        if extra_param.get("USE_NESTED_CV", False):
            _report(
                report,
                "Warning: USE_NESTED_CV is ignored during training. "
                "Run the 'Nested cross-validation' processing tool to get nested CV scores.",
            )

        # Scale the data
        X, M, m = self.scale(X)

        _report(report, int(1 * total))
        if feedback == "gui":
            progress.prgBar.setValue(10)
        # Learning process take split of groundthruth pixels for training and
        # the remaining for testing

        try:
            if isinstance(split_value, int) and split_value < 100:
                train_idx, test_idx = self._split_train_test(Y, polygon_groups, split_value, random_seed)
                x, y = X[train_idx, :], Y[train_idx]
                xt, yt = X[test_idx, :], Y[test_idx]
                if polygon_groups is not None:
                    polygon_groups = polygon_groups[train_idx]
            else:
                x, y = X, Y
                self.x = x
                self.y = y
        except Exception as e:
            _report(report, f"Problem during train/test split: {e}")
            raise

        # When a separate test vector was provided, scale its data with
        # the same M/m used for the training set and expose it as xt/yt
        # so the accuracy-assessment block (line ~2599) can use them.
        if vector_test_path and hasattr(self, "_test_data"):
            Xt_raw, yt = self._test_data
            if np.float64 != Xt_raw.dtype.type:
                Xt_raw = Xt_raw.astype("float")
            den = M - m
            den_safe = np.where(den != 0, den, 1.0)
            xt = 2.0 * (Xt_raw - m) / den_safe - 1.0
            zero_range_mask = den == 0
            if np.any(zero_range_mask):
                xt[:, zero_range_mask] = Xt_raw[:, zero_range_mask]

        # Rebalance the training part only: synthetic samples in the validation part
        # would inflate the reported accuracy.
        if extra_param.get("USE_SMOTE", False) and split_value not in ("SLOO", "STAND"):
            n_before = len(y)
            x, y = self._apply_smote(x, np.ravel(y), extra_param)
            if polygon_groups is not None and len(y) != n_before:
                _report(
                    report,
                    "Warning: SMOTE samples belong to no polygon; hyperparameters are tuned with pixel-based folds.",
                )
                polygon_groups = None

        self.class_weights_ = None
        if extra_param.get("USE_CLASS_WEIGHTS", False):
            self.class_weights_ = self._compute_weights(y, extra_param)

        _report(report, int(2 * total))
        if feedback == "gui":
            progress.prgBar.setValue(20)

        classifier_code_input = str(classifier).upper()
        selected_hyperparameters: Dict[str, Any] = {}
        optimization_method = "none"
        optuna_stats = None  # Initialize for all classifiers (GMM and non-GMM)
        grid_search_combinations = None  # Track Grid Search search space size

        _report(report, "Starting model training process...")
        _report(
            report,
            "Training phase in progress. This may take several minutes depending on your data size and classifier settings. The progress bar may appear to pause during hyperparameter optimization - this is normal.",
        )

        if feedback == "gui":
            progress.prgBar.setValue(25)
        # Train Classifier
        if classifier == "GMM":
            try:
                from . import gmm_ridge as gmmr
            except BaseException:
                import gmm_ridge as gmmr

            try:
                # tau=10.0**sp.arange(-8,8,0.5)
                model = gmmr.GMMR()
                model.learn(x, y)
                if self.class_weights_:
                    _report(report, "Warning: GMM does not support class weights; they are ignored.")
                # htau,err = model.cross_validation(x,y,tau)
                # model.tau = htau
            except Exception as e:
                _report(report, f"Cannot train with GMM: {e}")
                raise
        else:
            # from sklearn import neighbors
            # from sklearn.svm import SVC
            # from sklearn.ensemble import RandomForestClassifier

            # model_selection = True
            try:
                from sklearn.base import clone as sklearn_clone
                from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold

                joblib = __import__("joblib")  # Test for joblib dependency
            except ImportError as e:
                missing = "joblib" if "joblib" in str(e) else "scikit-learn"
                raise InputDataError(
                    f"{classifier_code_input} needs {missing}. Install it with: pip install {missing} ({e})"
                ) from e

            try:
                if extra_param and "param_algo" in extra_param:
                    param_algo = extra_param["param_algo"]

                # AS Qgis in Windows doensn't manage multiprocessing, force to
                # use 1 thread for not linux system

                if split_value == "STAND":
                    label = np.copy(Y)

                    if extra_param:
                        sloo_enabled = extra_param.get("SLOO", False)
                        max_iter = extra_param.get("maxIter", 5)
                    else:
                        sloo_enabled = False
                        max_iter = 5

                    try:
                        from .function_vector import StandCV
                    except ImportError:
                        from function_vector import StandCV

                    raw_cv = StandCV(label, stand_ids, max_iter, sloo_enabled, seed=random_seed)
                    cv_distance = []
                    for tr, vl in raw_cv:
                        # sts.append(stat)
                        cv_distance.append((tr, vl))

                if split_value == "SLOO":
                    # Compute CV for Learning later

                    label = np.copy(Y)
                    if extra_param:
                        if "distance" in extra_param:
                            distance = extra_param["distance"]
                        else:
                            _report(report, "You need distance in extra_param")

                        min_train = float(extra_param["minTrain"]) if "minTrain" in extra_param else -1

                        sloo_enabled = extra_param.get("SLOO", True)

                        max_iter = extra_param.get("maxIter", False)

                        other_level = extra_param.get("otherLevel", False)
                    # sts = []
                    cv_distance = []

                    """
                    raw_cv = DistanceCV(distance_matrix,label,distanceThresold=distance,minTrain=min_train,SLOO=sloo_enabled,maxIter=max_iter,verbose=False,stats=False)

                    """
                    # feedback.setProgressText('distance is '+str(extra_param['distance']))
                    _report(report, "label is " + str(label.shape))
                    _report(report, "distance array shape is " + str(distance_matrix.shape))
                    _report(report, "minTrain is " + str(min_train))
                    _report(report, "SLOO is " + str(sloo_enabled))
                    _report(report, "maxIter is " + str(max_iter))

                    # Import distanceCV dynamically when needed
                    try:
                        from function_vector import DistanceCV
                    except ImportError:
                        from .function_vector import DistanceCV

                    raw_cv = DistanceCV(
                        distance_matrix,
                        label,
                        distanceThresold=distance,
                        minTrain=min_train,
                        SLOO=sloo_enabled,
                        maxIter=max_iter,
                        stats=False,
                    )

                    _report(report, "Computing SLOO Cross Validation")

                    for tr, vl in raw_cv:
                        _report(report, "Training size is " + str(tr.shape))
                        _report(report, "Validation size is " + str(vl.shape))
                        # sts.append(stat)
                        cv_distance.append((tr, vl))
                    """
                    for tr,vl,stat in raw_cv :
                        sts.append(stat)
                        cv_distance.append((tr,vl))
                    """
                    #

                if classifier == "RF":
                    from sklearn.ensemble import RandomForestClassifier

                    config = CLASSIFIER_CONFIGS["RF"]
                    param_grid = config["param_grid"].copy()
                    # Handle lambda function for max_features
                    if callable(param_grid.get("max_features")):
                        try:
                            max_features_range = param_grid["max_features"](x.shape[1])
                            # Convert to list to avoid range object issues
                            param_grid["max_features"] = list(max_features_range)
                            _report(report, f"RF max_features range: {param_grid['max_features']}")
                        except Exception as e:
                            _report(report, f"Error generating max_features range for RF: {e}")
                            # Fallback to safe values
                            param_grid["max_features"] = [1, min(x.shape[1], 3)]

                    if "param_algo" in locals():
                        classifier = RandomForestClassifier(random_state=random_seed, **param_algo)
                    else:
                        classifier = RandomForestClassifier(random_state=random_seed)
                    n_splits = config["n_splits"]

                elif classifier == "SVM":
                    from sklearn.svm import SVC

                    config = CLASSIFIER_CONFIGS["SVM"]
                    param_grid = config["param_grid"]

                    if "param_algo" in locals():
                        classifier = SVC(probability=True, random_state=random_seed, **param_algo)
                    else:
                        classifier = SVC(probability=True, kernel="rbf", random_state=random_seed)
                    n_splits = config["n_splits"]

                elif classifier == "KNN":
                    from sklearn import neighbors

                    config = CLASSIFIER_CONFIGS["KNN"]
                    param_grid = config["param_grid"]
                    if "param_algo" in locals():
                        classifier = neighbors.KNeighborsClassifier(**param_algo)
                    else:
                        classifier = neighbors.KNeighborsClassifier()

                    n_splits = config["n_splits"]

                elif classifier == "XGB":
                    import importlib.util

                    if importlib.util.find_spec("xgboost") is None:
                        raise InputDataError("XGBoost not found. Install it with: pip install xgboost")
                    xgb_wrapper = _get_xgboost_wrapper()
                    if xgb_wrapper is None:
                        raise InputDataError(
                            "XGBoost requires a usable scikit-learn runtime for label encoding. "
                            "Install it with: pip install scikit-learn, then restart QGIS."
                        )

                    config = CLASSIFIER_CONFIGS["XGB"]
                    param_grid = config["param_grid"]
                    if "param_algo" in locals():
                        classifier = xgb_wrapper(
                            random_state=random_seed,
                            eval_metric="logloss",
                            **param_algo,
                        )
                    else:
                        classifier = xgb_wrapper(random_state=random_seed, eval_metric="logloss")
                    n_splits = config["n_splits"]

                elif classifier == "CB":
                    import importlib.util

                    if importlib.util.find_spec("catboost") is None:
                        raise InputDataError("CatBoost not found. Install it with: pip install catboost")
                    cb_wrapper = _get_catboost_wrapper()
                    if cb_wrapper is None:
                        raise InputDataError(
                            "CatBoost requires a usable scikit-learn runtime for label encoding. "
                            "Install it with: pip install scikit-learn, then restart QGIS."
                        )

                    config = CLASSIFIER_CONFIGS["CB"]
                    param_grid = config["param_grid"].copy()

                    # CatBoost grid search can become very slow on large or severely imbalanced datasets.
                    # Use a reduced default search space in those situations to keep runtime practical.
                    try:
                        class_counts = np.unique(y, return_counts=True)[1]
                        min_count = int(np.min(class_counts)) if class_counts.size else 0
                        max_count = int(np.max(class_counts)) if class_counts.size else 0
                        imbalance_ratio = (max_count / max(min_count, 1)) if max_count > 0 else 0.0
                        sample_count = int(x.shape[0])

                        if sample_count > 30000 or imbalance_ratio > 100:
                            param_grid = {
                                "iterations": [100, 200],
                                "depth": [4, 6],
                                "learning_rate": [0.05, 0.1],
                                "l2_leaf_reg": [3],
                                "loss_function": ["MultiClass"],
                            }
                            _report(
                                report,
                                "Using faster CatBoost search space for large/imbalanced data "
                                f"(samples={sample_count}, imbalance_ratio={imbalance_ratio:.2f}).",
                            )
                    except Exception:
                        _report(report, "Using default CatBoost search space due to auto-tuning pre-check failure.")

                    if "param_algo" in locals():
                        classifier = cb_wrapper(
                            random_seed=random_seed,
                            verbose=False,
                            allow_writing_files=False,
                            **param_algo,
                        )
                    else:
                        classifier = cb_wrapper(
                            random_seed=random_seed,
                            verbose=False,
                            allow_writing_files=False,
                        )
                    n_splits = config["n_splits"]

                elif classifier == "ET":
                    from sklearn.ensemble import ExtraTreesClassifier

                    config = CLASSIFIER_CONFIGS["ET"]
                    param_grid = config["param_grid"].copy()
                    # Handle lambda function for max_features
                    if callable(param_grid.get("max_features")):
                        try:
                            max_features_range = param_grid["max_features"](x.shape[1])
                            # Convert to list to avoid range object issues
                            param_grid["max_features"] = list(max_features_range)
                            _report(report, f"ET max_features range: {param_grid['max_features']}")
                        except Exception as e:
                            _report(report, f"Error generating max_features range for ET: {e}")
                            # Fallback to safe values
                            param_grid["max_features"] = [1, min(x.shape[1], 3)]

                    if "param_algo" in locals():
                        classifier = ExtraTreesClassifier(random_state=random_seed, **param_algo)
                    else:
                        classifier = ExtraTreesClassifier(random_state=random_seed)
                    n_splits = config["n_splits"]

                elif classifier == "GBC":
                    from sklearn.ensemble import GradientBoostingClassifier

                    config = CLASSIFIER_CONFIGS["GBC"]
                    param_grid = config["param_grid"]
                    if "param_algo" in locals():
                        classifier = GradientBoostingClassifier(random_state=random_seed, **param_algo)
                    else:
                        classifier = GradientBoostingClassifier(random_state=random_seed)
                    n_splits = config["n_splits"]

                elif classifier == "LR":
                    from sklearn.linear_model import LogisticRegression

                    config = CLASSIFIER_CONFIGS["LR"]
                    param_grid = config["param_grid"]
                    if "param_algo" in locals():
                        classifier = LogisticRegression(random_state=random_seed, max_iter=1000, **param_algo)
                    else:
                        classifier = LogisticRegression(random_state=random_seed, max_iter=1000)
                    n_splits = config["n_splits"]

                elif classifier == "NB":
                    from sklearn.naive_bayes import GaussianNB

                    config = CLASSIFIER_CONFIGS["NB"]
                    param_grid = config["param_grid"]
                    classifier = GaussianNB(**param_algo) if "param_algo" in locals() else GaussianNB()
                    n_splits = config["n_splits"]

                elif classifier == "MLP":
                    from sklearn.neural_network import MLPClassifier

                    config = CLASSIFIER_CONFIGS["MLP"]
                    param_grid = config["param_grid"]
                    if "param_algo" in locals():
                        classifier = MLPClassifier(random_state=random_seed, max_iter=500, **param_algo)
                    else:
                        classifier = MLPClassifier(random_state=random_seed, max_iter=500)
                    n_splits = config["n_splits"]

            except InputDataError:
                raise
            except ImportError as e:
                raise InputDataError(f"Could not import what {classifier_code_input} needs: {e}") from e
            except Exception as e:
                raise RuntimeError(f"Could not initialize classifier {classifier_code_input}: {e}") from e

            if feedback == "gui":
                progress.prgBar.setValue(30)

            y.shape = (y.size,)

            # Validate training data before proceeding
            if x.shape[0] == 0 or y.shape[0] == 0:
                raise InputDataError("No training data found. Check your training samples.")

            if x.shape[0] != y.shape[0]:
                raise InputDataError("Mismatch between feature data and labels. Check your training data.")

            # Check for any NaN or infinite values
            if np.any(np.isnan(x)) or np.any(np.isinf(x)):
                _report(
                    report,
                    "Warning: NaN or infinite values detected in training data. These will be handled automatically.",
                )
                x = np.nan_to_num(x, nan=0.0, posinf=1e10, neginf=-1e10)

            # Check if all classes have sufficient samples for cross-validation
            unique_classes, class_counts = np.unique(y, return_counts=True)
            if len(unique_classes) < 2:
                raise InputDataError(
                    f"Only one class ({self._class_label(unique_classes[0])}) has training pixels. At least two are needed. "
                    f"Check the '{class_field}' field and that every class has polygons over the image."
                )
            min_samples = np.min(class_counts)
            if min_samples < 2:
                rare = ", ".join(self._class_label(c) for c in unique_classes[class_counts < 2])
                raise InputDataError(f"Class {rare} has only one training pixel. Add more samples for it.")
            max_samples = np.max(class_counts)
            sample_count = int(x.shape[0])
            imbalance_ratio = float(max_samples / max(min_samples, 1))
            fast_mode_enabled = bool(extra_param.get("FAST_MODE", True))
            fast_mode_active = fast_mode_enabled and (sample_count > 20000 or imbalance_ratio > 50 or min_samples < 30)

            if fast_mode_active:
                _report(
                    report,
                    "Fast mode enabled for heavy/imbalanced data "
                    f"(samples={sample_count}, imbalance_ratio={imbalance_ratio:.2f}, min_class={min_samples}).",
                )

                if n_splits > 2:
                    n_splits = 2
                    _report(report, "Fast mode: reduced cross-validation folds to 2.")

            if "CV_SPLITS" in extra_param:
                n_splits = max(2, int(extra_param["CV_SPLITS"]))

            if min_samples < n_splits:
                n_splits = max(2, min_samples)
                _report(report, f"Adjusting cross-validation splits to {n_splits} due to small class sizes")

            # Initialize cross-validation after validation and potential n_splits adjustment
            # Use StratifiedGroupKFold for polygon-based CV (POLYGON_GROUP mode)
            polygon_groups_for_cv = polygon_groups if isinstance(split_value, int) else None
            if (
                polygon_groups_for_cv is not None
                and split_value < 100
                and self._classes_with_too_few_polygons(y, polygon_groups_for_cv, MIN_CROSS_VALIDATION_SPLITS)
            ):
                # The accuracy check already holds out whole polygons; only the tuning folds change.
                _report(
                    report,
                    "Warning: some classes keep a single training polygon; "
                    "hyperparameters are tuned with pixel-based folds.",
                )
                polygon_groups_for_cv = None
            if polygon_groups_for_cv is not None:
                # Every fold needs each class, so folds cannot outnumber the polygons of the rarest class.
                self._ensure_polygon_group_counts(y, polygon_groups_for_cv, MIN_CROSS_VALIDATION_SPLITS)
                n_splits = min(
                    n_splits,
                    min(len(np.unique(polygon_groups_for_cv[y == cls])) for cls in unique_classes),
                )
            if polygon_groups_for_cv is not None:
                # Polygon-based cross-validation: ensure pixels from same polygon stay together
                n_unique_groups = len(np.unique(polygon_groups_for_cv))
                if n_unique_groups < n_splits:
                    n_splits = max(2, n_unique_groups)
                    _report(
                        report,
                        f"Adjusting CV splits to {n_splits} due to limited number of polygons ({n_unique_groups})",
                    )
                cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
                groups_for_cv = polygon_groups_for_cv
                _report(
                    report,
                    f"Using StratifiedGroupKFold: {n_splits} folds across {n_unique_groups} polygons (spatial CV)",
                )
            elif isinstance(split_value, int):
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
                groups_for_cv = None
            elif split_value in ("STAND", "SLOO"):
                cv = cv_distance
                groups_for_cv = None
            else:
                # split_value is a validation vector path or other non-standard value;
                # use StratifiedKFold for hyperparameter search CV.
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
                groups_for_cv = None

            x_search = x
            y_search = y
            cv_search = cv
            groups_search = groups_for_cv
            if fast_mode_active and isinstance(split_value, int) and sample_count > FAST_MODE_MAX_SAMPLES:
                tune_idx = _build_tuning_subset_indices(y, FAST_MODE_MAX_SAMPLES, random_seed)
                x_search = x[tune_idx, :]
                y_search = y[tune_idx]
                if groups_for_cv is not None:
                    groups_search = groups_for_cv[tune_idx]
                    cv_search = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed + 7)
                else:
                    cv_search = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed + 7)
                _report(
                    report,
                    f"Fast mode: hyperparameter search subset size {x_search.shape[0]} "
                    f"(from {sample_count}). Final model is still fit on full data.",
                )

            # Class weights: native parameter where the estimator has one, per-sample weights otherwise.
            use_sample_weight = False
            if self.class_weights_:
                if "class_weight" in classifier.get_params():
                    classifier.set_params(class_weight=self.class_weights_)
                elif classifier_code_input in SAMPLE_WEIGHT_CLASSIFIERS:
                    use_sample_weight = True
                else:
                    _report(
                        report,
                        f"Warning: {classifier_code_input} does not support class weights; they are ignored.",
                    )

            def _weights_for(labels):
                """Fit keyword arguments carrying the per-sample weights, when they are in use."""
                if not use_sample_weight:
                    return {}
                return {"sample_weight": compute_sample_weights(labels, self.class_weights_)}

            # Check if Optuna should be used for hyperparameter optimization
            use_optuna = extra_param.get("USE_OPTUNA", False) if extra_param else False
            optuna_trials = extra_param.get("OPTUNA_TRIALS", 100) if extra_param else 100
            # Note: optuna_stats is initialized at the top of __init__ for all classifiers
            if fast_mode_active and use_optuna and optuna_trials > FAST_MODE_MAX_OPTUNA_TRIALS:
                optuna_trials = FAST_MODE_MAX_OPTUNA_TRIALS
                _report(
                    report,
                    f"Fast mode: reduced Optuna trials to {optuna_trials}.",
                )

            if use_optuna and OPTUNA_AVAILABLE:
                # Use Optuna for faster hyperparameter optimization
                _report(
                    report,
                    f"Using Optuna optimization with {optuna_trials} trials (2-10x faster than GridSearchCV)...",
                )

                try:
                    # Get classifier code from classifier name
                    classifier_code = classifier_code_input

                    # Create Optuna optimizer
                    optimizer = OptunaOptimizer(
                        classifier_code=classifier_code,
                        n_trials=optuna_trials,
                        random_seed=random_seed,
                        verbose=False,
                    )

                    # Run optimization
                    best_params = optimizer.optimize(
                        X=x_search,
                        y=y_search,
                        cv=cv_search,
                        scoring="f1_weighted",
                        groups=groups_search,
                        base_estimator=classifier,
                    )
                    selected_hyperparameters = dict(best_params)
                    optimization_method = "optuna"

                    # Capture Optuna optimization statistics
                    optuna_stats = optimizer.get_optimization_stats()

                    _report(
                        report,
                        f"Optuna optimization completed. Best score: {optimizer.study.best_value:.4f}",
                    )
                    _report(report, f"Best parameters: {best_params}")

                    # Rebuild from the seeded base classifier so reruns give the same model
                    # and fixed settings (class weights, max_iter, probability...) are kept.
                    model = sklearn_clone(classifier).set_params(**best_params)
                    model.fit(x, y, **_weights_for(y))
                    _report(report, "Final model training completed with Optuna parameters")

                except Exception as e:
                    message = f"Optuna optimization failed: {e!s}"
                    _report(report, message)
                    raise OptunaOptimizationError(message) from e

            elif use_optuna and not OPTUNA_AVAILABLE:
                _report(
                    report,
                    "Optuna is not installed. Falling back to GridSearchCV. Install Optuna with: pip install optuna",
                )
                use_optuna = False

            # Use GridSearchCV if Optuna is not used
            if not use_optuna:
                custom_param_grid = bool(extra_param and "param_grid" in extra_param)
                if extra_param and "param_grid" in extra_param:
                    param_grid = extra_param["param_grid"]

                    _report(report, "Custom param for Grid Search CV has been found : " + str(param_grid))
                elif fast_mode_active:
                    before = _param_grid_size(param_grid)
                    param_grid = _reduce_param_grid_for_fast_mode(param_grid, classifier_code_input)
                    after = _param_grid_size(param_grid)
                    if after < before:
                        _report(
                            report,
                            f"Fast mode: reduced hyperparameter search from {before} to {after} combinations.",
                        )

                # Capture grid search space size for reporting
                grid_search_combinations = _param_grid_size(param_grid)

                # Provide feedback about potentially long training time for SVM
                if classifier_code_input == "SVM":
                    _report(report, "Training SVM with GridSearchCV - this may take several minutes...")

                try:
                    grid = GridSearchCV(classifier, param_grid=param_grid, cv=cv_search)
                    # Pass groups parameter if using StratifiedGroupKFold
                    fit_params = {} if groups_search is None else {"groups": groups_search}
                    fit_params.update(_weights_for(y_search))
                    grid.fit(x_search, y_search, **fit_params)

                    _report(report, "GridSearchCV completed, fitting final model...")
                    model = grid.best_estimator_
                    model.fit(x, y, **_weights_for(y))
                    if hasattr(grid, "best_params_"):
                        selected_hyperparameters = dict(grid.best_params_)
                    optimization_method = "grid_search"
                except MemoryError as e:
                    raise InputDataError(
                        "Not enough memory to train. Use fewer training samples or a smaller image."
                    ) from e
                except ValueError as e:
                    raise InputDataError(f"The training data was rejected by {classifier_code_input}: {e}") from e

            if split_value in ("SLOO", "STAND"):
                CM = []
                testIndex = []
                # Get save_dir from extra_param if available
                save_dir = extra_param.get("saveDir", tempfile.gettempdir())
                for train_index, test_index in cv.split(X, y) if hasattr(cv, "split") else cv:
                    X_train, X_test = X[train_index], X[test_index]
                    y_train, y_test = y[train_index], y[test_index]

                    # Evaluate on a copy: `model` stays fitted on all the training data.
                    fold_model = sklearn_clone(model)
                    fold_model.fit(X_train, y_train, **_weights_for(y_train))
                    X_pred = fold_model.predict(X_test)
                    CM.append(confusion_matrix(y_test, X_pred))
                    testIndex.append(test_index)
                for i, _j in enumerate(CM):
                    if split_value == "SLOO":
                        # np.savetxt((save_dir+'matrix/'+str(distance)+'_'+str(class_field)+'_'+str(min_train)+'_'+str(i)+'.csv'),CM[i],delimiter=',',fmt='%.d')
                        np.savetxt(
                            os.path.join(
                                save_dir,
                                "matrix/"
                                + str(distance)
                                + "_"
                                + str(class_field)
                                + "_"
                                + str(min_train)
                                + "_"
                                + str(i)
                                + ".csv",
                            ),
                            CM[i],
                            delimiter=",",
                            fmt="%.d",
                        )
                        if other_level is not False:
                            other_level_folder = os.path.join(save_dir, "matrix/level3/")
                            if not os.path.exists(other_level_folder):
                                os.makedirs(other_level_folder)
                            bigCM = np.zeros([14, 14], dtype=np.byte)

                            arr = CM[i]
                            curLevel = other_level[testIndex[i]]
                            curLevel = np.sort(curLevel, axis=0)
                            for lvl in range(curLevel.shape[0]):
                                bigCM[
                                    curLevel.astype(int) - 1,
                                    curLevel[lvl].astype(int) - 1,
                                ] = arr[:, lvl].reshape(-1, 1)
                            np.savetxt(
                                os.path.join(
                                    other_level_folder,
                                    str(distance)
                                    + "_"
                                    + str(class_field)
                                    + "_"
                                    + str(min_train)
                                    + "_"
                                    + str(i)
                                    + ".csv",
                                ),
                                bigCM,
                                delimiter=",",
                                fmt="%.d",
                            )

                    elif split_value == "STAND":
                        # np.savetxt((save_dir+'matrix/stand_'+str(class_field)+'_'+str(i)+'.csv'),CM[i],delimiter=',',fmt='%.d')
                        np.savetxt(
                            os.path.join(
                                save_dir,
                                "matrix/stand_" + str(class_field) + "_" + str(i) + ".csv",
                            ),
                            CM[i],
                            delimiter=",",
                            fmt="%.d",
                        )

        _report(report, int(9 * total))

        # Assess the quality of the model
        if feedback == "gui":
            progress.prgBar.setValue(90)

        self.shap_was_enabled, self.shap_sample_size = _extract_shap_settings(extra_param)
        if self.shap_was_enabled:
            self._compute_shap_importance(
                model=model,
                raster_path=raster_path,
                X_train=x,
                feature_names=None,
                shap_output_path=extra_param.get("SHAP_OUTPUT"),
                sample_size=self.shap_sample_size,
                M=M,
                m=m,
            )

        if (vector_test_path or isinstance(split_value, int)) and (split_value != 100 or vector_test_path):
            # from sklearn.metrics import cohen_kappa_score,accuracy_score,f1_score
            # if classifier == 'GMM':
            #          = model.predict(xt)[0]
            # else:
            yp = model.predict(xt)
            conf = ai.ConfusionMatrix()
            conf.compute_confusion_matrix(yp, yt)

            if matrix_path is not None:
                _ensure_parent_dir(matrix_path)
                shown = set(np.ravel(yp).astype(int)) | set(np.ravel(yt).astype(int))
                legend = [f"{number}={name}" for name, number in self.class_numbers.items() if number in shown]
                np.savetxt(
                    matrix_path,
                    conf.confusion_matrix,
                    delimiter=",",
                    header="\n".join(["Columns=prediction,Lines=reference.", *legend]),
                    fmt="%d",
                    encoding="utf-8",
                )

            if optimization_method == "grid_search" and selected_hyperparameters:
                for key, value in selected_hyperparameters.items():
                    _report(report, f"best {key} : {value}")

            """
                self.kappa = cohen_kappa_score(yp,yt)
                self.f1 = f1_score(yp,yt,average='micro')
                self.oa = accuracy_score(yp,yt)
                """
            res = {
                "Overall Accuracy": conf.OA,
                "F1 macro": conf.F1mean,
            }

            for estim in res:
                _report(report, f"{estim}: {res[estim]:.2f}")

            if extra_param.get("GENERATE_REPORT_BUNDLE", False):
                report_dir = str(extra_param.get("REPORT_OUTPUT_DIR", "")).strip()
                if not report_dir:
                    report_dir = tempfile.mkdtemp(prefix="dzetsaka_report_")
                yt_report = _labels_to_1d(yt)
                yp_report = _labels_to_1d(yp)
                if yt_report.size != yp_report.size:
                    n = min(int(yt_report.size), int(yp_report.size))
                    _report(
                        report,
                        "Warning: report labels length mismatch; truncating to "
                        f"{n} samples (y_true={yt_report.size}, y_pred={yp_report.size}).",
                    )
                    yt_report = yt_report[:n]
                    yp_report = yp_report[:n]

                labels_order = np.unique(np.concatenate((yt_report, yp_report))).tolist()
                cm_report = _confusion_matrix_from_labels(yt_report, yp_report, labels_order)
                manual_map = _parse_label_map_text(str(extra_param.get("REPORT_LABEL_MAP", "")))
                label_column = str(extra_param.get("REPORT_LABEL_COLUMN", "")).strip()
                label_name_map = _build_label_name_map(
                    vector_path, class_field, label_column, manual_map, self.class_numbers
                )
                class_names = [label_name_map.get(_value_key(v), str(v)) for v in labels_order]
                metrics = _compute_metrics_from_cm(cm_report)
                metrics["overall_accuracy_conf"] = conf.OA
                metrics["f1_mean_conf"] = conf.F1mean
                config_meta = {
                    "classifier_code": classifier_code_input,
                    "classifier_name": classifier_config.get_classifier_name(classifier_code_input),
                    "execution_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "split_mode": str(extra_param.get("CV_MODE", "RANDOM_SPLIT")),
                    "split_config": split_value,
                    "class_field": class_field,
                    "vector_path": vector_path,
                    "raster_path": raster_path,
                    "optimization_method": optimization_method,
                    "best_hyperparameters": selected_hyperparameters,
                    "optuna_stats": optuna_stats,
                    "grid_search_combinations": grid_search_combinations,
                    "feature_importance": getattr(self, "feature_importance", None),
                    "shap_config": {
                        "enabled": getattr(self, "shap_was_enabled", False),
                        "sample_size": getattr(self, "shap_sample_size", SHAP_SAMPLE_SIZE_DEFAULT),
                    },
                    "matrix_path": matrix_path,
                }
                _write_report_bundle(
                    report_dir=report_dir,
                    cm=cm_report,
                    class_values=labels_order,
                    class_names=class_names,
                    summary_metrics=metrics,
                    config_meta=config_meta,
                    y_true=yt_report,
                    y_pred=yp_report,
                )
                _report(report, f"Detailed report bundle saved to: {report_dir}")
                open_report = bool(extra_param.get("OPEN_REPORT_IN_BROWSER", True))
                if open_report:
                    report_html = Path(report_dir) / "classification_report.html"
                    if report_html.exists():
                        with contextlib.suppress(Exception), warnings.catch_warnings():
                            warnings.simplefilter("ignore", ResourceWarning)
                            webbrowser.open(report_html.resolve().as_uri())
                            _report(report, f"Opened report in browser: {report_html}")

        # Update progress after model training completion
        if feedback == "gui":
            progress.prgBar.setValue(95)
        elif feedback is not None and hasattr(feedback, "setProgress"):
            feedback.setProgress(95)

        # Save Tree model
        self.model = model
        self.M = M
        self.m = m
        self.best_params = selected_hyperparameters

        if model_path is not None:
            _ensure_parent_dir(model_path)
            with open(model_path, "wb") as output:
                # `classifier` holds the estimator by now; prediction needs the short code (GMM, SVM...).
                saved = [model, M, m, classifier_code_input]
                if self.class_numbers:  # added only when needed: older versions refuse a fifth item
                    known = {int(number) for number in np.ravel(model.classes_)}
                    saved.append({number: name for name, number in self.class_numbers.items() if number in known})
                pickle.dump(saved, output)

        _report(report, int(10 * total))
        if feedback == "gui":
            progress.reset()
            progress = None
        elif feedback is not None and hasattr(feedback, "setProgress"):
            feedback.setProgress(100)

    def scale(self, x, M=None, m=None):
        """Standardize the data using min-max scaling to [-1, 1] range.

        Parameters
        ----------
        x : np.ndarray
            The data array of shape (n_samples, n_features).
        M : np.ndarray, optional
            The max vector (unused, computed from x).
        m : np.ndarray, optional
            The min vector (unused, computed from x).

        Returns
        -------
        xs : np.ndarray
            The standardized data.
        M : np.ndarray
            The max vector.
        m : np.ndarray
            The min vector.

        """
        if np.float64 != x.dtype.type:
            x = x.astype("float")

        # Get the parameters of the scaling
        M, m = np.amax(x, axis=0), np.amin(x, axis=0)

        # Vectorized scaling: avoid division by zero with safe denominator
        den = M - m
        den_safe = np.where(den != 0, den, 1.0)

        # Vectorized computation across all columns at once
        xs = 2.0 * (x - m) / den_safe - 1.0

        # Restore original values for columns with zero range
        zero_range_mask = den == 0
        if np.any(zero_range_mask):
            xs[:, zero_range_mask] = x[:, zero_range_mask]

        return xs, M, m

    def _compute_shap_importance(
        self,
        model: Any,
        raster_path: Union[str, np.ndarray],
        X_train: np.ndarray,
        feature_names: Optional[List[str]],
        shap_output_path: Optional[str],
        sample_size: int,
        M: Optional[np.ndarray] = None,
        m: Optional[np.ndarray] = None,
    ) -> None:
        """Compute SHAP feature importance and optionally create raster output.

        Parameters
        ----------
        model : Any
            Trained classifier model
        raster_path : str or np.ndarray
            Path to raster or numpy array
        X_train : np.ndarray
            Training data for background samples
        feature_names : List[str], optional
            Names of features (bands)
        shap_output_path : str, optional
            Path to save importance raster
        sample_size : int
            Number of samples for SHAP computation
        M, m : np.ndarray, optional
            Scaling bounds of the training data, applied to the pixels sampled from the raster

        """
        report = self.report
        if not SHAP_AVAILABLE:
            _report(report, "SHAP is not installed. Install with: pip install shap>=0.41.0")
            return

        try:
            _report(report, "Computing SHAP feature importance...")

            # Generate feature names if not provided
            n_features = X_train.shape[1]
            if feature_names is None:
                feature_names = [f"Band_{i + 1}" for i in range(n_features)]

            # Training rows are grouped by class: shuffle so the samples cover every class
            X_shuffled = X_train[np.random.RandomState(0).permutation(len(X_train))]

            # Create ModelExplainer
            explainer = ModelExplainer(
                model=model,
                feature_names=feature_names,
                background_data=X_shuffled[:100],  # Use up to 100 samples as background
            )

            # Compute feature importance on training sample
            sample_for_shap = X_shuffled[:sample_size]
            importance = explainer.get_feature_importance(
                X_sample=sample_for_shap,
                aggregate_method="mean_abs",
            )

            # Log importance scores
            _report(report, "\nFeature Importance (SHAP values):")
            for feat, score in sorted(importance.items(), key=lambda x: -x[1]):
                _report(report, f"  {feat}: {score:.4f}")

            # Store importance in model metadata
            self.feature_importance = importance

            # Create importance raster if output path provided and raster_path is a file
            if shap_output_path and isinstance(raster_path, str):
                _report(report, f"Generating feature importance raster: {shap_output_path}")

                # Create progress callback for SHAP raster generation
                def shap_progress_callback(pct):
                    if self.report.feedback is not None and hasattr(self.report.feedback, "setProgress"):
                        # Map SHAP progress (0-100) to remaining progress window
                        self.report.feedback.setProgress(int(95 + pct * 0.05))

                explainer.create_importance_raster(
                    raster_path=raster_path,
                    output_path=shap_output_path,
                    sample_size=sample_size,
                    progress_callback=shap_progress_callback if self.report.feedback else None,
                    scaling=None if M is None else (M, m),
                )

                _report(report, f"Feature importance raster saved to: {shap_output_path}")

        except Exception as e:
            import traceback

            error_details = traceback.format_exc()
            _report(
                report,
                f"Warning: SHAP computation failed: {e!s}\n\nThis is often due to:\n"
                "  1. SHAP library not installed (install with: pip install shap>=0.41.0)\n"
                "  2. Incompatible classifier (GMM has limited SHAP support)\n"
                "  3. Model complexity or data size issues\n\n"
                "Continuing without SHAP analysis. For best SHAP compatibility, use RF or XGB.\n\n"
                f"Technical details:\n{error_details}",
            )
            # Don't raise - continue with normal workflow

    def _handle_class_imbalance(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        classifier: str,
        extra_param: Dict[str, Any],
    ) -> None:
        """Analyze class imbalance and log recommendations.

        Parameters
        ----------
        X : np.ndarray
            Training features
        Y : np.ndarray
            Training labels
        classifier : str
            Classifier code
        extra_param : dict
            Extra parameters

        """
        report = self.report
        if not SAMPLING_AVAILABLE:
            return

        # Check imbalance ratio
        unique, counts = np.unique(Y, return_counts=True)
        if len(unique) < 2:
            return

        ratio = counts.max() / counts.min()

        # Log class distribution
        _report(report, "Class distribution:")
        for cls, count in zip(unique, counts):
            pct = (count / len(Y)) * 100
            _report(report, f"  Class {self._class_label(cls)}: {int(count)} samples ({pct:.1f}%)")
        _report(report, f"  Imbalance ratio: {ratio:.2f}")

        # Recommend strategy if not already configured
        if not extra_param.get("USE_SMOTE", False) and not extra_param.get("USE_CLASS_WEIGHTS", False):
            strategy = recommend_strategy(Y)
            if strategy == "smote":
                _report(
                    report,
                    "Warning: Dataset is severely imbalanced. "
                    "Consider enabling USE_SMOTE=True or USE_CLASS_WEIGHTS=True.",
                )
            elif strategy == "class_weights":
                _report(
                    report,
                    "Note: Dataset is moderately imbalanced. "
                    "Consider enabling USE_CLASS_WEIGHTS=True for better performance.",
                )

    def _apply_smote(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        extra_param: Dict[str, Any],
    ) -> tuple:
        """Apply SMOTE oversampling if conditions are met.

        Parameters
        ----------
        X : np.ndarray
            Training features
        Y : np.ndarray
            Training labels
        extra_param : dict
            Extra parameters

        Returns
        -------
        X_resampled : np.ndarray
            Resampled features
        Y_resampled : np.ndarray
            Resampled labels

        """
        report = self.report
        if not SAMPLING_AVAILABLE or not IMBLEARN_AVAILABLE:
            _report(
                report,
                "Warning: SMOTE requires imbalanced-learn. Install with: pip install imbalanced-learn>=0.10.0",
            )
            return X, Y

        k_neighbors = extra_param.get("SMOTE_K_NEIGHBORS", 5)

        try:
            _report(report, "Applying SMOTE oversampling...")
            original_size = len(Y)

            sampler = SMOTESampler(k_neighbors=k_neighbors, random_state=0)
            X_resampled, Y_resampled = sampler.fit_resample(X, Y)

            new_size = len(Y_resampled)
            _report(
                report,
                f"SMOTE complete: {original_size} -> {new_size} samples ({new_size - original_size} synthetic)",
            )

            return X_resampled, Y_resampled

        except Exception as e:
            _report(report, f"Warning: SMOTE failed: {e!s}. Continuing with original data.")
            return X, Y

    def _compute_weights(
        self,
        Y: np.ndarray,
        extra_param: Dict[str, Any],
    ) -> Optional[Dict[int, float]]:
        """Compute class weights for cost-sensitive learning.

        Parameters
        ----------
        Y : np.ndarray
            Training labels
        extra_param : dict
            Extra parameters

        Returns
        -------
        weights : dict or None
            Class weights or None if computation fails

        """
        if not SAMPLING_AVAILABLE:
            return None

        strategy = extra_param.get("CLASS_WEIGHT_STRATEGY", "balanced")
        custom_weights = extra_param.get("CUSTOM_CLASS_WEIGHTS")
        if custom_weights:
            custom_weights = {self.class_numbers.get(key, key): weight for key, weight in custom_weights.items()}

        try:
            weights = compute_class_weights(Y, strategy=strategy, custom_weights=custom_weights)

            _report(self.report, "Class weights computed:")
            for cls, weight in sorted(weights.items()):
                _report(self.report, f"  Class {self._class_label(cls)}: {weight:.4f}")

            return weights

        except Exception as e:
            _report(
                self.report,
                f"Warning: Class weight computation failed: {e!s}. Continuing without class weights.",
            )
            return None

    def _validate_inputs(
        self,
        raster_path: Union[str, np.ndarray],
        vector_path: Union[str, np.ndarray],
        classifier: str,
        feedback,
    ) -> None:
        """Validate input parameters."""
        valid_classifiers = classifier_config.CLASSIFIER_CODES
        if classifier not in valid_classifiers:
            raise ValueError(f"Invalid classifier: {classifier}. Must be one of {valid_classifiers}")

        if isinstance(raster_path, np.ndarray) and not isinstance(vector_path, np.ndarray):
            msg = "You have to give an array for labels when using array for raster"
            _report(self.report, msg)
            raise ValueError(msg)

    def _setup_progress_feedback(self, feedback):
        """Setup progress feedback based on feedback type."""
        if feedback == "gui":
            return progress_bar.ProgressBar("Learning...", 100)
        if feedback is not None and hasattr(feedback, "setProgress"):
            feedback.setProgressText("Learning...")
            feedback.setProgress(0)
            return None
        return None

    def _load_and_prepare_data(
        self,
        raster_path: Union[str, np.ndarray],
        vector_path: Union[str, np.ndarray],
        class_field: str,
        split_config: Union[int, float, str],
        extra_param: Dict[str, Any],
        feedback,
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[str],
    ]:
        """Load and prepare training data."""
        need_xy = True
        coords = None
        distance_matrix = None
        stand_ids = None
        polygon_groups = None  # polygon IDs of the samples when CV_MODE is POLYGON_GROUP
        vector_test_path = None

        _report(self.report, "Learning model...")
        _report(self.report, 0)

        # Handle numpy array inputs
        if isinstance(raster_path, np.ndarray):
            need_xy = False
            X = raster_path
            if isinstance(vector_path, np.ndarray):
                Y = vector_path
            else:
                raise ValueError("Label array required when using raster array")
        else:
            # Handle vector inputs and extra parameters
            X, Y = None, None

            # Setup save directory if specified
            if "saveDir" in extra_param:
                self._setup_save_directory(extra_param["saveDir"])

            # Check for test vector
            if isinstance(split_config, str) and split_config not in ("SLOO", "STAND"):
                vector_test_path = split_config

            # Handle special roi reading
            if extra_param.get("readROIFromVector", False):
                X, Y = self._read_roi_from_vector(vector_path, extra_param, class_field, feedback)
                need_xy = False
                coords = extra_param.get("coords")

            # Standard rasterization approach
            if need_xy:
                sources = [vector_path, vector_test_path] if vector_test_path else [vector_path]
                self.class_numbers = dataraster.read_text_classes(sources, class_field)
                for name, number in self.class_numbers.items():
                    _report(self.report, f"Class {number}: {name}")
                roi = rasterize(raster_path, vector_path, class_field, self.class_numbers)

                # Check CV mode for polygon-based cross-validation
                cv_mode = extra_param.get("CV_MODE", "RANDOM_SPLIT") if extra_param else "RANDOM_SPLIT"

                if split_config == "SLOO":
                    X, Y, coords, distance_matrix = self._prepare_sloo_data(raster_path, roi, extra_param, feedback)
                elif split_config == "STAND":
                    X, Y, stand_ids = self._prepare_stand_data(
                        raster_path,
                        vector_path,
                        roi,
                        class_field,
                        extra_param,
                        feedback,
                    )
                elif cv_mode == "POLYGON_GROUP" and isinstance(split_config, (int, float)):
                    # Use polygon-based CV: extract polygon IDs for StratifiedGroupKFold
                    X, Y, polygon_groups = self._prepare_polygon_group_data(raster_path, vector_path, roi, feedback)
                else:
                    X, Y = dataraster.get_samples_from_roi(raster_path, roi)

                # Handle test vector if specified
                if vector_test_path:
                    roi_test = rasterize(raster_path, vector_test_path, class_field, self.class_numbers)
                    Xt, yt = dataraster.get_samples_from_roi(raster_path, roi_test)
                    # Store test data for later use
                    self._test_data = (Xt, yt)

        return X, Y, coords, distance_matrix, stand_ids, polygon_groups, vector_test_path

    def _class_label(self, value) -> str:
        """Return the name of a class, or its number when it has no name."""
        return next((name for name, number in self.class_numbers.items() if number == int(value)), f"{int(value)}")

    def _setup_save_directory(self, save_dir: str) -> None:
        """Create save directory and subdirectories."""
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        matrix_dir = os.path.join(save_dir, "matrix/")
        if not os.path.exists(matrix_dir):
            os.makedirs(matrix_dir)

    def _read_roi_from_vector(self, vector_path, extra_param, class_field, feedback):
        """Read roi data from vector using custom function."""
        try:
            from function_vector import readROIFromVector

            return readROIFromVector(vector_path, extra_param["readROIFromVector"], class_field)
        except ImportError:
            msg = "Problem when importing readFieldVector from functions in dzetsaka"
            _report(self.report, msg)
            raise

    def _prepare_sloo_data(self, raster_path, roi, extra_param, feedback):
        """Prepare data for Spatial Leave-One-Out cross-validation."""
        try:
            from function_vector import distMatrix
        except ImportError:
            from .function_vector import distMatrix

        if extra_param.get("readROIFromVector", False):
            coords = extra_param.get("coords")
            if coords is None:
                _report(self.report, "Can't read coords array")
                raise ValueError("Coordinates not found in extra_param")
            X, Y = None, None  # Will be set elsewhere
        else:
            X, Y, coords = dataraster.get_samples_from_roi(raster_path, roi, getCoords=True)

        distance_matrix = distMatrix(coords)
        return X, Y, coords, distance_matrix

    def _prepare_stand_data(self, raster_path, vector_path, roi, class_field, extra_param, feedback):
        """Prepare data for stand-based cross-validation."""
        in_stand = extra_param.get("inStand", "stand")
        stand_raster = rasterize(raster_path, vector_path, in_stand)
        X, Y, stand_ids = dataraster.get_samples_from_roi(raster_path, roi, stand_raster)
        return X, Y, stand_ids

    def _prepare_polygon_group_data(self, raster_path, vector_path, roi, feedback):
        """Prepare data for polygon-based cross-validation using feature IDs.

        This extracts polygon IDs (FID) for each training sample to enable
        StratifiedGroupKFold cross-validation, ensuring pixels from the same
        polygon are never split between training and validation sets.
        """
        report = Reporter.from_feedback(feedback, tag=LOG_TAG)

        try:
            # Rasterize the FID (Feature ID) field to get polygon IDs
            from osgeo import ogr

            _report(report, "Extracting polygon IDs for spatial cross-validation...")

            # Open vector file
            vector_ds, layer = dataraster.open_vector_layer(vector_path)  # vector_ds keeps the layer alive

            # Create temporary shapefile with FID field
            temp_dir = tempfile.mkdtemp()
            temp_vector = os.path.join(temp_dir, "temp_with_fid.shp")

            # Create output shapefile
            driver = ogr.GetDriverByName("ESRI Shapefile")
            temp_ds = driver.CreateDataSource(temp_vector)
            temp_layer = temp_ds.CreateLayer("fid_layer", layer.GetSpatialRef(), layer.GetGeomType())

            # Add FID field
            fid_field = ogr.FieldDefn("polygon_id", ogr.OFTInteger)
            temp_layer.CreateField(fid_field)

            # Copy features and add FID
            layer.ResetReading()
            # Number the polygons 1..n: FIDs can exceed the UInt16 raster range.
            for polygon_number, feature in enumerate(layer, start=1):
                new_feature = ogr.Feature(temp_layer.GetLayerDefn())
                new_feature.SetGeometry(feature.GetGeometryRef())
                new_feature.SetField("polygon_id", polygon_number)
                temp_layer.CreateFeature(new_feature)
                new_feature = None

            # Flush to disk
            temp_ds = None
            del layer, vector_ds

            # Rasterize the polygon_id field
            polygon_id_raster = rasterize(raster_path, temp_vector, "polygon_id")

            # Get samples with polygon IDs
            X, Y, polygon_groups = dataraster.get_samples_from_roi(raster_path, roi, polygon_id_raster)

            # Clean up temporary files
            with contextlib.suppress(Exception):
                shutil.rmtree(temp_dir)

            # Flatten polygon_groups to 1D array
            polygon_groups = polygon_groups.ravel()

            n_polygons = len(np.unique(polygon_groups))
            _report(report, f"Extracted polygon IDs: {n_polygons} unique polygons for spatial CV")

            return X, Y, polygon_groups

        except Exception as e:
            _report(report, f"Warning: Could not extract polygon IDs: {e}. Using standard data loading.")
            # Fallback to standard loading without polygon IDs
            X, Y = dataraster.get_samples_from_roi(raster_path, roi)
            return X, Y, None

    def _classes_with_too_few_polygons(self, y, polygon_groups, min_polygons):
        """Return classes with fewer than `min_polygons` unique polygons."""
        if polygon_groups is None:
            return []
        class_polygons: dict[Any, set[Any]] = {}
        for label, polygon_id in zip(y, polygon_groups):
            class_polygons.setdefault(label, set()).add(polygon_id)
        return [(label, len(polygons)) for label, polygons in class_polygons.items() if len(polygons) < min_polygons]

    def _ensure_polygon_group_counts(self, y, polygon_groups, min_polygons):
        """Raise if any class has fewer than `min_polygons` polygons."""
        insufficient = self._classes_with_too_few_polygons(y, polygon_groups, min_polygons)
        if not insufficient:
            return

        cls_msgs = ", ".join(f"{self._class_label(cls)} ({count})" for cls, count in insufficient)
        raise PolygonCoverageInsufficientError(
            "Polygon-based cross-validation requires each class to span "
            f"at least {min_polygons} polygons. Classes with too few polygons: {cls_msgs}.",
        )

    @staticmethod
    def _split_train_test(Y, polygon_groups, train_percent, random_seed):
        """Return (train, test) row indices, stratified by class.

        With ``polygon_groups`` whole polygons are held out, so neighbouring pixels of one
        polygon never end up on both sides. Every class keeps at least one unit for training,
        and gives at least one to the test part when it has several.
        """
        rng = np.random.RandomState(random_seed)
        labels = np.ravel(Y)
        train_parts, test_parts = [], []
        for cls in np.unique(labels):
            rows = np.where(labels == cls)[0]
            units = rows if polygon_groups is None else np.unique(polygon_groups[rows])
            shuffled = units[rng.permutation(units.size)]
            n_train = int(units.size * train_percent / 100.0)
            n_train = max(1, min(n_train, units.size - 1))
            if polygon_groups is None:
                train_parts.append(shuffled[:n_train])
                test_parts.append(shuffled[n_train:])
            else:
                in_train = np.isin(polygon_groups[rows], shuffled[:n_train])
                train_parts.append(rows[in_train])
                test_parts.append(rows[~in_train])
        test_idx = np.concatenate(test_parts)
        if test_idx.size == 0:
            raise InputDataError(
                "Every class has a single training polygon, so none can be kept aside to check the accuracy.\n"
                "Draw at least two polygons per class, hold out pixels instead of polygons, "
                "or turn the accuracy report off."
            )
        return np.concatenate(train_parts), test_idx

    @staticmethod
    def _data_loading_error_message(error: Exception, class_field: str) -> str:
        """Explain in plain words why the training samples could not be read."""
        if isinstance(error, InputDataError):
            return str(error)
        if isinstance(error, dataraster.NoTrainingPixelsError):
            return (
                "No training pixels were found.\n"
                f"- The '{class_field}' field must hold class names, or class numbers above 0 (1, 2, 3...).\n"
                "- The training polygons must overlap the image.\n"
                "- Pixels without data (nodata) are ignored."
            )
        return f"Could not read the training samples: {error}"


CLASS_NAMES_KEY = "DZETSAKA_CLASSES"  # metadata item of the output raster: JSON {class number: name}


class ClassifyImage:
    """Classify a raster image from a trained model and optional mask."""

    # {class number: name}, when the model was trained with names
    class_names: Dict[int, str] = {}  # noqa: RUF012 - replaced, never changed

    def initPredict(
        self,
        raster_path: Optional[str] = None,
        model_path: Optional[str] = None,
        output_path: Optional[str] = None,
        mask_path: Optional[str] = None,
        confidenceMap: Optional[str] = None,
        confidenceMapPerClass: Optional[str] = None,
        NODATA: int = 0,
        feedback=None,
    ) -> Optional[str]:
        """Initialize prediction with raster and model paths."""
        if not raster_path:
            raise ValueError("raster_path is required")
        if not model_path:
            raise ValueError("model_path is required")
        if not output_path:
            raise ValueError("output_path is required")

        self.report = Reporter.from_feedback(feedback, tag=LOG_TAG)

        try:
            tree, M, m, classifier = self._load_model(model_path)
        except Exception as e:
            raise InputDataError(
                f"Could not load the model file {model_path}: {e}\n"
                "It may come from another version of dzetsaka or scikit-learn. Train it again."
            ) from e

        return self.predict_image(
            raster_path,
            output_path,
            tree,
            mask_path,
            confidenceMap,
            confidenceMapPerClass=confidenceMapPerClass,
            NODATA=NODATA,
            SCALE=[M, m],
            classifier=classifier,
            feedback=feedback,
        )

    def _load_model(self, model_path: str) -> Tuple[Any, np.ndarray, np.ndarray, str]:
        """Load pickled model with proper error handling.

        Parameters
        ----------
        model_path : str
            Path to the pickled model file

        Returns
        -------
        tuple
            (model, M, m, classifier) where M and m are scaling parameters

        Raises
        ------
        FileNotFoundError
            If model file doesn't exist
        pickle.UnpicklingError
            If model file is corrupted

        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        try:
            with open(model_path, "rb") as model_file:
                model_data = pickle.load(model_file)  # nosec B301

            # Validate model data structure
            if not isinstance(model_data, (list, tuple)) or len(model_data) not in (4, 5):
                raise ValueError("Invalid model file format. Expected 4 or 5 components.")

            tree, M, m, classifier = model_data[:4]
            self.class_names = model_data[4] if len(model_data) == 5 else {}  # {class number: name}

            # Basic validation of components
            if tree is None:
                raise ValueError("Model is None")
            if not isinstance(M, np.ndarray) or not isinstance(m, np.ndarray):
                raise ValueError("Scaling parameters M and m must be numpy arrays")
            if not isinstance(classifier, str):
                raise ValueError(f"Classifier must be a string, got {type(classifier)}: {classifier}")

            # Models saved up to 5.1.1 store the estimator's repr instead of the short code.
            if classifier.startswith("SVC("):
                classifier = "SVM"
            return tree, M, m, classifier

        except (pickle.UnpicklingError, EOFError) as e:
            raise pickle.UnpicklingError(f"corrupted or empty file ({e})") from e

    def scale(
        self,
        x: np.ndarray,
        M: Optional[np.ndarray] = None,
        m: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Standardize the data using min-max scaling to [-1, 1] range.

        Parameters
        ----------
        x : np.ndarray
            The data array of shape (n_samples, n_features).
        M : np.ndarray, optional
            The max vector. If None, computed from x.
        m : np.ndarray, optional
            The min vector. If None, computed from x.

        Returns
        -------
        xs : np.ndarray
            The standardized data.

        """
        if np.float64 != x.dtype.type:
            x = x.astype("float")

        # Get the parameters of the scaling
        if M is None:
            M, m = np.amax(x, axis=0), np.amin(x, axis=0)

        # Vectorized scaling: avoid division by zero with safe denominator
        den = M - m
        den_safe = np.where(den != 0, den, 1.0)

        # Vectorized computation across all columns at once
        xs = 2.0 * (x - m) / den_safe - 1.0

        # Restore original values for columns with zero range
        zero_range_mask = den == 0
        if np.any(zero_range_mask):
            xs[:, zero_range_mask] = x[:, zero_range_mask]

        return xs

    def predict_image(
        self,
        raster_path: str,
        output_path: str,
        model=None,
        mask_path: Optional[str] = None,
        confidenceMap: Optional[str] = None,
        confidenceMapPerClass: Optional[str] = None,
        NODATA: int = 0,
        SCALE: Optional[List[np.ndarray]] = None,
        classifier: str = "GMM",
        feedback=None,
    ) -> str:
        """Classify the whole raster image using per-block image analysis.

        Parameters
        ----------
        raster_path : str
            Input raster image path
        output_path : str
            Output classification raster path
        model : object
            Trained classification model
        mask_path : str, optional
            Mask raster path
        confidenceMap : str, optional
            Confidence map output path
        confidenceMapPerClass : str, optional
            Per-class confidence map output path
        NODATA : int, default=0
            No data value
        SCALE : list of np.ndarray, optional
            Scaling parameters [M, m]
        classifier : str, default="GMM"
            Classifier type
        feedback : object, optional
            Feedback interface

        Returns
        -------
        str
            Path to output raster

        """
        # Open Raster and get additional information
        raster = gdal.Open(raster_path, gdal.GA_ReadOnly)
        if raster is None:
            raise RuntimeError(f"Cannot open raster: {raster_path}")

        if mask_path is None:
            mask = None
        else:
            mask = gdal.Open(mask_path, gdal.GA_ReadOnly)
            if mask is None:
                raise RuntimeError(f"Cannot open mask: {mask_path}")
            # Check size
            if (raster.RasterXSize != mask.RasterXSize) or (raster.RasterYSize != mask.RasterYSize):
                raise InputDataError("The mask must have the same size as the image.")
        if SCALE is not None:
            M, m = np.asarray(SCALE[0]), np.asarray(SCALE[1])

        # Get the size of the image
        d = raster.RasterCount
        nc = raster.RasterXSize
        nl = raster.RasterYSize

        if SCALE is not None and d != M.size:
            raise InputDataError(
                f"This model was trained on {M.size} bands but the image has {d}. "
                "Use an image with the same bands, in the same order, as the training image."
            )

        # Provide feedback for multi-band images
        if d > 3:
            _report(
                self.report,
                f"Processing {d}-band image. This may take longer than standard RGB images.",
            )

        # Optimize block size for memory efficiency
        x_block_size, y_block_size = self._calculate_optimal_block_size(raster, d, feedback)

        # Get the geoinformation
        GeoTransform = raster.GetGeoTransform()
        Projection = raster.GetProjection()

        # Initialize the output
        _ensure_parent_dir(output_path)

        driver = gdal.GetDriverByName("GTiff")

        max_class = np.amax(model.classes_)
        dtype = gdal.GDT_UInt16 if max_class > 255 else gdal.GDT_Byte
        # The output is unsigned: a value such as -9999 cannot be stored, GIS software would
        # show unclassified pixels as a class. 0 is never a class number.
        if not 0 <= NODATA <= (65535 if dtype == gdal.GDT_UInt16 else 255):
            NODATA = 0

        dst_ds = driver.Create(output_path, nc, nl, 1, dtype)
        if dst_ds is None:
            raise InputDataError(f"Cannot write the output raster: {output_path}")
        dst_ds.SetGeoTransform(GeoTransform)
        dst_ds.SetProjection(Projection)
        out = dst_ds.GetRasterBand(1)
        class_names = self.class_names
        if class_names:
            # In the file itself for the legend in QGIS, and as category names for other software
            dst_ds.SetMetadataItem(CLASS_NAMES_KEY, json.dumps(class_names))
            out.SetCategoryNames([class_names.get(number, "") for number in range(max(class_names) + 1)])

        nClass = len(model.classes_)
        if confidenceMapPerClass and classifier == "GMM":
            _report(self.report, "Warning: per-class confidence is not available with GMM; it is skipped.")
            confidenceMapPerClass = None
        if confidenceMap:
            dst_confidenceMap = driver.Create(confidenceMap, nc, nl, 1, gdal.GDT_Int16)
            dst_confidenceMap.SetGeoTransform(GeoTransform)
            dst_confidenceMap.SetProjection(Projection)
            out_confidenceMap = dst_confidenceMap.GetRasterBand(1)

        if confidenceMapPerClass:
            dst_confidenceMapPerClass = driver.Create(confidenceMapPerClass, nc, nl, nClass, gdal.GDT_Int16)
            dst_confidenceMapPerClass.SetGeoTransform(GeoTransform)
            dst_confidenceMapPerClass.SetProjection(Projection)

        # Perform the classification

        total = nl

        if d > 3:
            _report(self.report, f"Predicting model for {d}-band image...")
        else:
            _report(self.report, "Predicting model...")

        if feedback == "gui":
            progress_text = f"Predicting model ({d} bands)..." if d > 3 else "Predicting model..."
            progress = progress_bar.ProgressBar(progress_text, 100)
        elif feedback is not None and hasattr(feedback, "setProgress"):
            # Handle batch processing feedback
            progress_text = f"Predicting model for {d}-band image..." if d > 3 else "Predicting model..."
            feedback.setProgressText(progress_text)
            feedback.setProgress(0)

        is_canceled = getattr(feedback, "isCanceled", None)
        for i in range(0, nl, y_block_size):
            if callable(is_canceled) and is_canceled():
                _report(self.report, "Classification canceled; removing the incomplete output.")
                out = out_confidenceMap = out_confidenceMapPerClass = None
                dst_ds = dst_confidenceMap = dst_confidenceMapPerClass = None
                for partial in (output_path, confidenceMap, confidenceMapPerClass):
                    if partial and os.path.exists(partial):
                        with contextlib.suppress(OSError):
                            os.remove(partial)
                return None
            if "lastBlock" not in locals():
                lastBlock = i
            if int(lastBlock / total * 100) != int(i / total * 100):
                lastBlock = i
                pct = int(i / total * 100)
                _report(self.report, pct)
                if feedback == "gui":
                    progress.prgBar.setValue(pct)

            lines = y_block_size if i + y_block_size < nl else nl - i  # Check for size consistency in Y
            for j in range(0, nc, x_block_size):  # Check for size consistency in X
                cols = x_block_size if j + x_block_size < nc else nc - j

                # Load the data efficiently
                X = self._load_block_data(raster, d, j, i, cols, lines, feedback)
                if X is None:
                    raise RuntimeError(f"Could not read the image near column {j}, row {i}.")

                # Predict only pixels that hold data in every band and are inside the mask
                valid = dataraster.valid_pixels(X, raster.GetRasterBand(1).GetNoDataValue())
                if mask is not None:
                    valid &= mask.GetRasterBand(1).ReadAsArray(j, i, cols, lines).reshape(cols * lines) != 0
                t = np.where(valid)[0]
                yp = np.full(cols * lines, NODATA, dtype=float)
                if confidenceMapPerClass or (confidenceMap and classifier != "GMM"):
                    K = np.full((cols * lines, nClass), -1.0)
                else:
                    K = np.full(cols * lines, -1.0)

                if t.size > 0:
                    if confidenceMap and classifier == "GMM":
                        yp[t], K[t] = model.predict(self.scale(X[t, :], M=M, m=m), None, confidenceMap)

                    elif confidenceMap or (confidenceMapPerClass and classifier != "GMM"):
                        Xs = self.scale(X[t, :], M=M, m=m)
                        proba = model.predict_proba(Xs)
                        # One model pass: class = argmax of proba. SVC.predict uses the decision
                        # function, which can disagree with its Platt-scaled proba, so keep it separate.
                        if classifier == "SVM":
                            yp[t] = model.predict(Xs)
                        else:
                            yp[t] = np.asarray(model.classes_)[np.argmax(proba, axis=1)]
                        K[t, :] = proba * 100

                    else:
                        yp[t] = model.predict(self.scale(X[t, :], M=M, m=m))

                        # QgsMessageLog.logMessage('amax from predict proba is : '+str(sp.amax(model.predict.proba(self.scale(X[t,:],M=M,m=m)),axis=1)))

                # Write the data
                out.WriteArray(yp.reshape(lines, cols), j, i)
                out.SetNoDataValue(NODATA)
                out.FlushCache()

                if confidenceMap and classifier == "GMM":
                    K[t] *= 100
                    out_confidenceMap.WriteArray(K.reshape(lines, cols), j, i)
                    out_confidenceMap.SetNoDataValue(-1)
                    out_confidenceMap.FlushCache()

                if confidenceMap and classifier != "GMM":
                    Kconf = np.amax(K, axis=1)
                    out_confidenceMap.WriteArray(Kconf.reshape(lines, cols), j, i)
                    out_confidenceMap.SetNoDataValue(-1)
                    out_confidenceMap.FlushCache()

                if confidenceMapPerClass and classifier != "GMM":
                    for band in range(nClass):
                        gdalBand = band + 1
                        out_confidenceMapPerClass = dst_confidenceMapPerClass.GetRasterBand(gdalBand)
                        out_confidenceMapPerClass.SetNoDataValue(-1)
                        out_confidenceMapPerClass.WriteArray(K[:, band].reshape(lines, cols), j, i)
                        out_confidenceMapPerClass.FlushCache()

                # Explicit memory cleanup
                del X, yp
                if "K" in locals():
                    del K

        # Clean/Close variables
        if feedback == "gui":
            progress.reset()
        elif feedback is not None and hasattr(feedback, "setProgress"):
            feedback.setProgress(100)

        raster = None
        dst_ds = None
        return output_path

    def _calculate_optimal_block_size(self, raster, num_bands: int, feedback) -> Tuple[int, int]:
        """Calculate optimal block size for memory efficiency."""
        # Get default block size
        band = raster.GetRasterBand(1)
        block_sizes = band.GetBlockSize()
        x_block_size = block_sizes[0]
        y_block_size = block_sizes[1]
        del band

        # Files are often stored in one-line strips. Predicting so few pixels at a time costs far
        # more in model call overhead than in work, so group blocks. Not too many:
        # progress is shown, and cancelling is possible, between blocks only.
        target_pixels = max(1, min(250_000, (_get_available_memory_mb() * 1024 * 1024) // (64 * num_bands)))
        x_repeat = max(1, min(-(-raster.RasterXSize // x_block_size), target_pixels // (x_block_size * y_block_size)))
        x_block_size *= x_repeat
        y_block_size *= max(1, target_pixels // (x_block_size * y_block_size))

        # Memory optimization for large multi-band images
        if num_bands > 3:
            pixel_size_bytes = 8 * num_bands  # Assume 8 bytes per pixel per band
            max_pixels_per_block = (_get_available_memory_mb() * 1024 * 1024) // pixel_size_bytes

            current_block_pixels = x_block_size * y_block_size
            if current_block_pixels > max_pixels_per_block:
                scale_factor = (max_pixels_per_block / current_block_pixels) ** 0.5
                x_block_size = max(32, int(x_block_size * scale_factor))
                y_block_size = max(32, int(y_block_size * scale_factor))
                _report(
                    self.report,
                    f"Adjusted block size to {x_block_size}x{y_block_size} for memory optimization",
                )

        return x_block_size, y_block_size

    def _load_block_data(
        self,
        raster,
        num_bands: int,
        x_offset: int,
        y_offset: int,
        cols: int,
        lines: int,
        feedback,
    ) -> Optional[np.ndarray]:
        """Load raster block data with memory optimization."""
        try:
            # Use memory-efficient data type for multi-band images
            dtype = np.float32 if num_bands > 3 else np.float64
            X = np.empty((cols * lines, num_bands), dtype=dtype)

            for band_idx in range(num_bands):
                band_data = raster.GetRasterBand(band_idx + 1).ReadAsArray(x_offset, y_offset, cols, lines)
                if band_data is None:
                    _report(self.report, f"Error reading band {band_idx + 1}")
                    return None
                X[:, band_idx] = band_data.reshape(cols * lines)

                # Free band_data immediately
                del band_data

            return X

        except MemoryError:
            _report(
                self.report,
                "Memory error loading block data. Consider reducing block size or using fewer bands.",
            )
            return None
        except Exception as e:
            _report(self.report, f"Error loading block data: {e}")
            return None


class ConfusionMatrix:
    """Class for computing confusion matrix statistics from raster predictions."""

    def __init__(self):
        self.confusion_matrix: Optional[np.ndarray] = None
        self.overall_accuracy: Optional[float] = None
        self.kappa: Optional[float] = None

    def compute_statistics(
        self,
        raster_path: Optional[str] = None,
        shapefile_path: Optional[str] = None,
        class_field: Optional[str] = None,
        feedback=None,
    ) -> None:
        """Compute confusion matrix statistics.

        Parameters
        ----------
        raster_path : str
            Path to prediction raster
        shapefile_path : str
            Path to reference shapefile
        class_field : str
            Field name containing reference classes
        feedback : object, optional
            Feedback interface for progress reporting

        """
        report = Reporter.from_feedback(feedback, tag=LOG_TAG)
        if not raster_path:
            raise ValueError("raster_path is required")
        if not shapefile_path:
            raise ValueError("shapefile_path is required")
        if not class_field:
            raise ValueError("class_field is required")

        try:
            rasterized = rasterize(raster_path, shapefile_path, class_field)
            y_pred, y_true = dataraster.get_samples_from_roi(raster_path, rasterized)
            conf = ai.ConfusionMatrix()
            conf.compute_confusion_matrix(y_pred, y_true)
            self.confusion_matrix = conf.confusion_matrix
            self.kappa = conf.Kappa
            self.overall_accuracy = conf.OA

            # Clean up temporary raster
            with contextlib.suppress(OSError):
                os.remove(rasterized)

        except Exception as e:
            error_msg = f"Error during statistics calculation: {e}"
            _report(report, error_msg)
            raise RuntimeError(error_msg) from e


def rasterize(
    raster_path: Optional[str] = None,
    shapefile_path: Optional[str] = None,
    class_field: Optional[str] = None,
    class_numbers: Optional[Dict[str, int]] = None,
) -> str:
    """Rasterize vector data to match raster extent and resolution.

    Parameters
    ----------
    raster_path : str
        Reference raster path
    shapefile_path : str
        Vector shapefile path
    class_field : str
        Attribute field to rasterize
    class_numbers : dict, optional
        Number to write for each class name, when the field holds text

    Returns
    -------
    str
        Path to temporary rasterized file

    """
    if not raster_path:
        raise ValueError("raster_path is required")
    if not shapefile_path:
        raise ValueError("shapefile_path is required")
    if not class_field:
        raise ValueError("class_field is required")

    fd, filename = tempfile.mkstemp(suffix=".tif")
    os.close(fd)

    data, dst_ds, shp, lyr = None, None, None, None
    numbered_folder = None
    try:
        if class_numbers:
            numbered_folder = tempfile.mkdtemp(prefix="dzetsaka_classes_")
            numbered_path = os.path.join(numbered_folder, "classes.gpkg")
            dataraster.write_class_numbers(shapefile_path, class_field, class_numbers, numbered_path)
            shapefile_path, class_field = numbered_path, "class_number"

        data = gdal.Open(raster_path, gdal.GA_ReadOnly)
        if data is None:
            raise RuntimeError(f"Cannot open raster: {raster_path}")

        shp, lyr = dataraster.open_vector_layer(shapefile_path)  # noqa: F841 - keeps the dataset alive
        if lyr.GetLayerDefn().GetFieldIndex(class_field) < 0:
            raise RuntimeError(f"Field '{class_field}' not found in {shapefile_path}")

        driver = gdal.GetDriverByName("GTiff")
        dst_ds = driver.Create(filename, data.RasterXSize, data.RasterYSize, 1, gdal.GDT_UInt16)

        if dst_ds is None:
            raise RuntimeError(f"Cannot create output raster: {filename}")

        dst_ds.SetGeoTransform(data.GetGeoTransform())
        dst_ds.SetProjection(data.GetProjection())

        rasterize_options = f"ATTRIBUTE={class_field}"
        result = gdal.RasterizeLayer(dst_ds, [1], lyr, None, options=[rasterize_options])

        if result != gdal.CE_None:
            raise RuntimeError(f"Rasterization failed for field {class_field}")

    except Exception as e:
        # Clean up on error
        if os.path.exists(filename):
            with contextlib.suppress(OSError):
                os.remove(filename)
        raise RuntimeError(f"Rasterization error: {e}") from e
    finally:
        # Ensure GDAL objects are properly closed
        data, dst_ds, shp, lyr = None, None, None, None  # noqa: F841
        if numbered_folder:
            shutil.rmtree(numbered_folder, ignore_errors=True)

    return filename
