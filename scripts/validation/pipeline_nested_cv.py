"""Nested cross-validation of the full dzetsaka training pipeline.

Every outer fold trains with ``LearnModel`` exactly as a normal run does (scaling, class
imbalance handling, hyperparameter tuning), then scores the pixels it never saw.
"""

from __future__ import annotations

import csv
from typing import Any

import numpy as np

from .. import classification_pipeline as pipeline


def evaluate_nested_cv(
    *,
    raster_path: str,
    vector_path: str,
    class_field: str,
    classifier: str,
    inner_cv: int = 3,
    outer_cv: int = 5,
    random_seed: int = 0,
    extra_param: dict[str, Any] | None = None,
    feedback=None,
) -> dict[str, Any]:
    """Estimate the accuracy of a classifier on samples unseen by training and tuning.

    Outer folds keep whole polygons together when every class has at least ``outer_cv``
    polygons. Pixels of one polygon look alike, so splitting them gives optimistic scores.

    Returns
    -------
    dict
        ``folds``: one dict per fold (accuracy, f1_macro, sample counts, best_params),
        ``by_polygon``: whether folds keep polygons whole, ``class_counts``: samples per class.

    """
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    class_numbers = pipeline.dataraster.read_text_classes([vector_path], class_field)
    names = {number: name for name, number in class_numbers.items()}
    X, y, groups = load_samples(raster_path, vector_path, class_field, class_numbers)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise pipeline.InputDataError("At least two classes are needed.")
    if counts.min() < outer_cv:
        rarest = int(classes[counts.argmin()])
        raise pipeline.InputDataError(
            f"Class {names.get(rarest, rarest)} has only {counts.min()} pixels: use fewer outer folds or add samples."
        )

    by_polygon = all(len(np.unique(groups[y == cls])) >= outer_cv for cls in classes)
    folds_class = StratifiedGroupKFold if by_polygon else StratifiedKFold
    outer = folds_class(n_splits=outer_cv, shuffle=True, random_state=random_seed)

    params = {**(extra_param or {}), "CV_SPLITS": inner_cv}
    folds = []
    for number, (train, test) in enumerate(outer.split(X, y, groups), start=1):
        if feedback is not None and feedback.isCanceled():
            break
        model = pipeline.LearnModel(
            raster_path=X[train],
            vector_path=y[train].reshape(-1, 1),
            class_field=class_field,
            model_path=None,
            split_config=100,
            random_seed=random_seed,
            classifier=classifier,
            extra_param=dict(params),
            feedback=None,
        )
        predicted = np.ravel(model.model.predict(pipeline.dataraster.scale(X[test], M=model.M, m=model.m)))
        folds.append(
            {
                "fold": number,
                "accuracy": float(accuracy_score(y[test], predicted)),
                "f1_macro": float(f1_score(y[test], predicted, average="macro")),
                "train_samples": len(train),
                "test_samples": len(test),
                "best_params": model.best_params,
            }
        )
        if feedback is not None:
            feedback.setProgress(100 * number / outer_cv)

    return {
        "folds": folds,
        "by_polygon": by_polygon,
        "class_counts": {str(names.get(int(cls), int(cls))): int(count) for cls, count in zip(classes, counts)},
    }


def load_samples(raster_path: str, vector_path: str, class_field: str, class_numbers: dict[str, int] | None = None):
    """Return ``(X, y, polygon number of each pixel)`` for the labelled pixels.

    ``class_numbers`` gives the number of each class name when the field holds text.
    """
    import tempfile
    from pathlib import Path

    from osgeo import ogr

    dataraster = pipeline.dataraster
    dataset, layer = dataraster.open_vector_layer(vector_path)
    with tempfile.TemporaryDirectory() as folder:
        # Same polygons, numbered 1..n, to know which one each pixel comes from
        numbered_path = str(Path(folder) / "polygons.gpkg")
        numbered = ogr.GetDriverByName("GPKG").CreateDataSource(numbered_path)
        numbered_layer = numbered.CreateLayer("polygons", layer.GetSpatialRef(), layer.GetGeomType())
        numbered_layer.CreateField(ogr.FieldDefn("number", ogr.OFTInteger))
        numbered_layer.StartTransaction()
        for number, feature in enumerate(layer, start=1):
            copy = ogr.Feature(numbered_layer.GetLayerDefn())
            copy.SetGeometry(feature.GetGeometryRef())
            copy.SetField("number", number)
            numbered_layer.CreateFeature(copy)
        numbered_layer.CommitTransaction()
        del copy, numbered_layer, numbered, layer, dataset

        class_raster = pipeline.rasterize(raster_path, vector_path, class_field, class_numbers)
        polygon_raster = pipeline.rasterize(raster_path, numbered_path, "number")
        try:
            X, y, groups = dataraster.get_samples_from_roi(raster_path, class_raster, polygon_raster)
        except dataraster.NoTrainingPixelsError as exc:
            raise pipeline.InputDataError(pipeline.LearnModel._data_loading_error_message(exc, class_field)) from exc
        finally:
            for path in (class_raster, polygon_raster):
                Path(path).unlink(missing_ok=True)
    return X, np.ravel(y), np.ravel(groups)


def write_results_csv(results: dict[str, Any], path: str) -> None:
    """Write one line per fold, then the mean and standard deviation."""
    folds = results["folds"]
    accuracy = [fold["accuracy"] for fold in folds]
    f1 = [fold["f1_macro"] for fold in folds]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fold", "accuracy", "f1_macro", "train_samples", "test_samples", "best_params"])
        for fold in folds:
            writer.writerow(
                [
                    fold["fold"],
                    f"{fold['accuracy']:.4f}",
                    f"{fold['f1_macro']:.4f}",
                    fold["train_samples"],
                    fold["test_samples"],
                    fold["best_params"],
                ]
            )
        writer.writerow(["mean", f"{np.mean(accuracy):.4f}", f"{np.mean(f1):.4f}", "", "", ""])
        writer.writerow(["std", f"{np.std(accuracy):.4f}", f"{np.std(f1):.4f}", "", "", ""])
