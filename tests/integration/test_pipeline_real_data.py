"""Train and classify small synthetic rasters, for bugs that only show with real files."""

from __future__ import annotations

import csv

import numpy as np
import pytest

gdal = pytest.importorskip("osgeo.gdal")
pytest.importorskip("sklearn")
from osgeo import ogr, osr  # noqa: E402

from dzetsaka.infrastructure.geo.vector_split import split_vector_stratified  # noqa: E402
from dzetsaka.scripts import classification_pipeline as pipeline  # noqa: E402
from dzetsaka.scripts import function_dataraster as dataraster  # noqa: E402

SIZE = 60
WIDTH = SIZE // 3  # three vertical stripes, classes 1, 2 and 3
NAMES = {1: "wood", 2: "water", 3: "field"}


def _srs():
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32631)
    return srs


def make_raster(path, dtype=gdal.GDT_Float32, nodata=None, first_rows=None, noise=40, bands=3):
    rng = np.random.default_rng(0)
    raster = gdal.GetDriverByName("GTiff").Create(str(path), SIZE, SIZE, bands, dtype)
    raster.SetGeoTransform((500000, 10, 0, 4600000, 0, -10))
    raster.SetProjection(_srs().ExportToWkt())
    stripes = np.arange(SIZE) // WIDTH
    means = np.array([[200, 500, 800], [800, 200, 500], [300, 700, 400]])
    for band in range(bands):
        values = means[band % 3][stripes][None, :] + rng.normal(0, noise, (SIZE, SIZE))
        if first_rows is not None:
            values[:5] = first_rows
        raster.GetRasterBand(band + 1).WriteArray(values)
        if nodata is not None:
            raster.GetRasterBand(band + 1).SetNoDataValue(nodata)
    raster = None
    return str(path)


def make_polygons(path, field="Class", layers=("training",), counts=(4, 4, 4), text=False):
    """Draw ``counts[i]`` polygons of 5x5 pixels in the stripe of class ``i + 1``, in the last layer."""
    dataset = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
    for name in layers:
        layer = dataset.CreateLayer(name, _srs(), ogr.wkbPolygon)
        layer.CreateField(ogr.FieldDefn(field, ogr.OFTString if text else ogr.OFTInteger))
    for index, count in enumerate(counts):
        for number in range(count):
            left, top = index * WIDTH + 2 + 8 * (number % 2), 2 + 9 * (number // 2)
            x, y = 500000 + 10 * left, 4600000 - 10 * top
            feature = ogr.Feature(layer.GetLayerDefn())
            feature.SetField(field, NAMES[index + 1] if text else index + 1)
            feature.SetGeometry(
                ogr.CreateGeometryFromWkt(f"POLYGON(({x} {y},{x + 50} {y},{x + 50} {y - 50},{x} {y - 50},{x} {y}))")
            )
            layer.CreateFeature(feature)
    feature = layer = dataset = None
    return str(path)


def train(raster, vector, model, classifier="KNN", split=100, field="Class", extra=None, matrix=None):
    return pipeline.LearnModel(
        raster_path=raster,
        vector_path=vector,
        class_field=field,
        model_path=str(model),
        split_config=split,
        random_seed=0,
        matrix_path=str(matrix) if matrix else None,
        classifier=classifier,
        extra_param=extra or {},
    )


def classify(raster, model, output, **kwargs):
    return pipeline.ClassifyImage().initPredict(
        raster_path=raster, model_path=str(model), output_path=str(output), NODATA=-9999, **kwargs
    )


def read(path):
    dataset = gdal.Open(str(path))
    return dataset.ReadAsArray(), dataset.GetRasterBand(1).GetNoDataValue()


def test_train_then_classify(tmp_path):
    raster, vector = make_raster(tmp_path / "image.tif"), make_polygons(tmp_path / "training.gpkg")
    train(raster, vector, tmp_path / "knn.model")
    classify(raster, tmp_path / "knn.model", tmp_path / "new folder" / "map.tif")
    result, _ = read(tmp_path / "new folder" / "map.tif")
    assert (result == np.arange(SIZE) // WIDTH + 1).mean() > 0.95


@pytest.mark.parametrize("value, nodata", [(np.nan, None), (np.nan, np.nan), (-9999, -9999), (-3.4e38, -3.4e38)])
def test_pixels_without_data_are_neither_learned_nor_classified(tmp_path, value, nodata):
    raster = make_raster(tmp_path / "image.tif", first_rows=value, nodata=nodata)
    model = train(raster, make_polygons(tmp_path / "training.gpkg"), tmp_path / "knn.model")
    assert np.all(np.isfinite(model.M)) and np.all(model.m > -1000)

    classify(raster, tmp_path / "knn.model", tmp_path / "map.tif")
    result, output_nodata = read(tmp_path / "map.tif")
    assert output_nodata == 0  # -9999 does not fit in an unsigned raster
    assert np.all(result[:5] == 0) and np.all(result[5:] > 0)


def test_second_layer_of_a_geopackage(tmp_path):
    raster = make_raster(tmp_path / "image.tif")
    vector = make_polygons(tmp_path / "training.gpkg", layers=("empty", "training"))
    model = train(raster, f"{vector}|layername=training", tmp_path / "knn.model")
    assert set(model.model.classes_) == {1, 2, 3}
    model = train(raster, f'{vector}|layername=training|subset="Class" < 3', tmp_path / "knn.model")
    assert set(model.model.classes_) == {1, 2}


@pytest.mark.parametrize("text", [True, False])
def test_unusable_training_data_is_explained(tmp_path, text):
    raster = make_raster(tmp_path / "image.tif")
    vector = make_polygons(tmp_path / "training.gpkg", text=text, counts=(4, 4, 4) if text else (4, 0, 0))
    with pytest.raises(pipeline.InputDataError, match="must hold class numbers" if text else "Only one class"):
        train(raster, vector, tmp_path / "knn.model")
    assert not (tmp_path / "knn.model").exists()


def test_smote_does_not_touch_the_validation_samples(tmp_path):
    pytest.importorskip("imblearn")
    raster = make_raster(tmp_path / "image.tif", noise=200)
    vector = make_polygons(tmp_path / "training.gpkg", counts=(4, 4, 2))
    for smote in (False, True):
        train(
            raster, vector, tmp_path / "a.model", split=60, matrix=tmp_path / f"{smote}.csv", extra={"USE_SMOTE": smote}
        )
    checked = [np.loadtxt(tmp_path / f"{smote}.csv", delimiter=",").sum(axis=1) for smote in (False, True)]
    np.testing.assert_array_equal(*checked)


@pytest.mark.parametrize("classifier", ["RF", "GBC"])
def test_class_weights_change_the_model(tmp_path, classifier):
    raster = make_raster(tmp_path / "image.tif", noise=300)
    vector = make_polygons(tmp_path / "training.gpkg", counts=(6, 6, 1))
    grid = {"max_depth": [2], "n_estimators": [10]}
    maps = []
    for weights in (False, True):
        train(
            raster, vector, tmp_path / "a.model", classifier, extra={"USE_CLASS_WEIGHTS": weights, "param_grid": grid}
        )
        classify(raster, tmp_path / "a.model", tmp_path / f"{weights}.tif")
        maps.append(read(tmp_path / f"{weights}.tif")[0])
    assert (maps[1] == 3).sum() > (maps[0] == 3).sum()


def test_whole_polygons_are_held_out(tmp_path):
    raster, vector = make_raster(tmp_path / "image.tif"), make_polygons(tmp_path / "training.gpkg")
    train(
        raster, vector, tmp_path / "a.model", split=75, matrix=tmp_path / "cm.csv", extra={"CV_MODE": "POLYGON_GROUP"}
    )
    matrix = np.loadtxt(tmp_path / "cm.csv", delimiter=",")
    np.testing.assert_array_equal(matrix.sum(axis=1), [25, 25, 25])  # one polygon of 25 pixels per class


def test_every_class_with_one_polygon_is_explained(tmp_path):
    raster = make_raster(tmp_path / "image.tif")
    vector = make_polygons(tmp_path / "training.gpkg", counts=(1, 1, 1))
    with pytest.raises(pipeline.InputDataError, match="at least two polygons per class"):
        train(
            raster,
            vector,
            tmp_path / "a.model",
            split=75,
            matrix=tmp_path / "c.csv",
            extra={"CV_MODE": "POLYGON_GROUP"},
        )


@pytest.mark.parametrize("count", [4, 60])
def test_report_adapts_to_the_number_of_classes(tmp_path, count):
    rng = np.random.default_rng(0)
    truth = np.repeat(np.arange(1, count), 20)  # the last class has no validation sample
    predicted = np.where(rng.random(truth.size) < 0.8, truth, rng.integers(1, count + 1, truth.size))
    matrix = np.zeros((count, count), dtype=int)
    np.add.at(matrix, (truth - 1, predicted - 1), 1)
    names = [str(number) for number in range(1, count + 1)]
    support = matrix.sum(axis=1).tolist()
    metrics = {f"{key}_per_class": [0.5] * count for key in ("precision", "recall", "f1")}
    metrics.update(accuracy=0.8, f1_macro=0.8, f1_weighted=0.8, f1_micro=0.8, support_per_class=support)
    pipeline._write_report_bundle(
        str(tmp_path), matrix, list(range(1, count + 1)), names, metrics, config_meta={"algorithm": "GMM"}
    )
    page = (tmp_path / "classification_report.html").read_text(encoding="utf-8")
    assert ("Most Frequent Confusions" in page) == (count == 60)
    assert ("<svg class='pie-svg'" in page) == (count == 4)
    assert "not checked" in page and "ratio inf" not in page


def test_wrong_model_files_and_images_are_explained(tmp_path):
    raster = make_raster(tmp_path / "image.tif")
    (tmp_path / "empty.model").touch()
    with pytest.raises(pipeline.InputDataError, match="empty.model"):
        classify(raster, tmp_path / "empty.model", tmp_path / "map.tif")

    train(raster, make_polygons(tmp_path / "training.gpkg"), tmp_path / "a.model")
    with pytest.raises(pipeline.InputDataError, match="3 bands but the image has 2"):
        classify(make_raster(tmp_path / "other.tif", bands=2), tmp_path / "a.model", tmp_path / "map.tif")


def test_cancelling_leaves_no_partial_map(tmp_path):
    class Cancelled:
        def isCanceled(self):
            return True

        def setProgress(self, _value):
            pass

        def setProgressText(self, _text):
            pass

    raster, vector = make_raster(tmp_path / "image.tif"), make_polygons(tmp_path / "training.gpkg")
    train(raster, vector, tmp_path / "a.model")
    assert classify(raster, tmp_path / "a.model", tmp_path / "map.tif", feedback=Cancelled()) is None
    assert not (tmp_path / "map.tif").exists()


@pytest.mark.parametrize("classifier", ["SVM", "MLP", "LR", "XGB"])
def test_optuna_returns_parameters_the_algorithm_accepts(tmp_path, classifier):
    pytest.importorskip("optuna")
    if classifier == "XGB":
        pytest.importorskip("xgboost")
    raster, vector = make_raster(tmp_path / "image.tif"), make_polygons(tmp_path / "training.gpkg")
    model = train(raster, vector, tmp_path / "a.model", classifier, extra={"USE_OPTUNA": True, "OPTUNA_TRIALS": 3})
    assert model.best_params.items() <= model.model.get_params().items()


def test_split_keeps_long_field_names(tmp_path):
    vector = make_polygons(tmp_path / "training.gpkg", field="land_cover_class")
    parts = split_vector_stratified(vector, "land_cover_class", 50)
    raster = make_raster(tmp_path / "image.tif")
    for part in parts:
        assert set(train(raster, part, tmp_path / "a.model", field="land_cover_class").model.classes_) == {1, 2, 3}


def test_sample_coordinates_are_positions_in_the_image(tmp_path):
    raster = make_raster(tmp_path / "image.tif")
    roi = pipeline.rasterize(raster, make_polygons(tmp_path / "training.gpkg"), "Class")
    _X, Y, coords = dataraster.get_samples_from_roi(raster, roi, getCoords=True)
    labels = read(roi)[0]
    np.testing.assert_array_equal(labels[coords[:, 1].astype(int), coords[:, 0].astype(int)], np.ravel(Y))


def test_nested_cv_scores_every_fold(tmp_path):
    from dzetsaka.scripts.validation.pipeline_nested_cv import evaluate_nested_cv, write_results_csv

    results = evaluate_nested_cv(
        raster_path=make_raster(tmp_path / "image.tif"),
        vector_path=make_polygons(tmp_path / "training.gpkg"),
        class_field="Class",
        classifier="KNN",
        inner_cv=2,
        outer_cv=4,
    )
    assert results["by_polygon"] and [fold["test_samples"] for fold in results["folds"]] == [75] * 4
    write_results_csv(results, str(tmp_path / "scores.csv"))
    rows = list(csv.reader((tmp_path / "scores.csv").open()))
    assert [row[0] for row in rows] == ["fold", "1", "2", "3", "4", "mean", "std"]
