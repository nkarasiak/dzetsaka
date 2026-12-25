"""Drive the dzetsaka panel and the batch dialog in a real QGIS application."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

qgis_core = pytest.importorskip("qgis.core")
if not hasattr(qgis_core, "QgsApplication"):
    pytest.skip("Real QGIS is unavailable", allow_module_level=True)
pytest.importorskip("sklearn")

from qgis.core import QgsFeature, QgsProject, QgsRasterLayer, QgsVectorLayer  # noqa: E402
from test_pipeline_real_data import make_polygons, make_raster, train  # noqa: E402

pytestmark = [pytest.mark.qgis, pytest.mark.usefixtures("qgis_app", "no_popup")]


@pytest.fixture
def no_popup(monkeypatch, tmp_path):
    """Fail when a pop-up opens, and keep the settings of the test user untouched."""
    from qgis.PyQt.QtCore import QSettings
    from qgis.PyQt.QtWidgets import QMessageBox

    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    for name in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QMessageBox, name, lambda *args: pytest.fail(f"Pop-up: {args[1:3]}"))
    yield
    QgsProject.instance().clear()


@pytest.fixture
def data(tmp_path):
    raster = make_raster(tmp_path / "image.tif")
    vector = make_polygons(tmp_path / "training.gpkg", layers=("empty", "training"))
    QgsProject.instance().addMapLayer(QgsRasterLayer(raster, "image"))
    QgsProject.instance().addMapLayer(QgsVectorLayer(f"{vector}|layername=training", "training", "ogr"))
    return SimpleNamespace(raster=raster, vector=vector)


@pytest.fixture
def panel(qgis_app):
    from dzetsaka.ui.classification_workflow_ui import QuickClassificationPanel

    panel = QuickClassificationPanel()
    panel.configs = []
    panel.classificationRequested.connect(panel.configs.append)
    return panel


def test_ready_as_soon_as_the_project_has_one_image_and_one_training_layer(data, panel):
    assert panel.classFieldCombo.currentText() == "Class"  # not "fid"
    assert panel.fieldStatusLabel.text() == "3 classes"
    panel.runButton.click()
    config = panel.configs[0]
    assert config["raster"] == data.raster
    assert config["vector"] == f"{data.vector}|layername=training"
    assert (config["classifier"], config["split_percent"]) == ("GMM", 75)
    assert config["extraParam"]["CV_MODE"] == "POLYGON_GROUP"


@pytest.mark.parametrize("classes, small", [(3, 0), (200, 0), (200, 12)])
def test_any_number_of_classes_fits_in_the_panel(panel, classes, small):
    from dzetsaka.ui.class_list_dialog import ClassListDialog

    counts = {number: 1 if number <= small else number for number in range(1, classes + 1)}
    if not small:
        counts[1] = 2
    text = panel._summarize_classes(counts)
    assert len(text) < 40
    assert text == f"{classes} classes" + (f"\n⚠ {small} too small" if small else "")

    table = ClassListDialog(counts, "polygons", panel).table
    assert table.rowCount() == classes
    table.sortByColumn(1, 1)  # descending: sorted as numbers, not as text
    assert table.item(0, 0).text() == str(classes)


def test_class_list_button_is_shown_with_the_classes(data, panel):
    assert panel.classListButton.isVisibleTo(panel)
    panel._vector_combo.setCurrentIndex(0)
    panel._vector_combo.activated.emit(0)  # QGIS tells the panel about choices of the user only
    assert not panel.classListButton.isVisibleTo(panel)


def test_empty_project_says_what_to_do(panel):
    assert panel.statusLabel.text() == "Choose the image to classify."
    assert not panel.runButton.isEnabled()
    panel._emit_config()  # keyboard shortcut
    assert not panel.configs


def test_a_class_with_one_polygon_opens_no_popup(tmp_path, data):
    """The accuracy of the other classes is still checked on whole polygons."""
    from dzetsaka.qgis.dashboard_execution import execute_dashboard_config

    plugin = Mock()
    plugin._validate_classification_request.return_value = True
    plugin._ensure_classifier_runtime_ready.return_value = True
    vector = make_polygons(tmp_path / "single.gpkg", counts=(4, 4, 1))
    config = {"raster": data.raster, "vector": vector, "class_field": "Class", "classifier": "GMM"}
    config.update(split_percent=75, output_raster=str(tmp_path / "map.tif"))
    config["extraParam"] = {"CV_MODE": "POLYGON_GROUP", "GENERATE_REPORT_BUNDLE": True}
    execute_dashboard_config(plugin, config)
    plugin._show_github_issue_popup.assert_not_called()
    assert plugin._start_classification_task.call_args.kwargs["extra_params"]["CV_MODE"] == "POLYGON_GROUP"


def test_text_field_is_refused_in_the_panel(tmp_path, panel):
    QgsProject.instance().addMapLayer(QgsRasterLayer(make_raster(tmp_path / "image.tif"), "image"))
    layer = QgsVectorLayer(make_polygons(tmp_path / "t.gpkg", field="name", text=True), "training", "ogr")
    QgsProject.instance().addMapLayer(layer)
    panel._raster_combo.setCurrentIndex(1)
    panel._vector_combo.setLayer(layer)
    panel.classFieldCombo.setCurrentText("name")
    assert "text" in panel.fieldStatusLabel.text()
    assert not panel.runButton.isEnabled()


def test_scratch_layer_is_saved_for_the_pipeline(data, panel):
    from osgeo import ogr

    source = QgsVectorLayer(f"{data.vector}|layername=training", "", "ogr")
    scratch = QgsVectorLayer("Polygon?crs=EPSG:32631&field=Class:integer", "scratch", "memory")
    for feature in source.getFeatures():
        copy = QgsFeature(scratch.fields())
        copy.setGeometry(feature.geometry())
        copy["Class"] = feature["Class"]
        scratch.dataProvider().addFeature(copy)
    QgsProject.instance().addMapLayer(scratch)
    panel._vector_combo.setLayer(scratch)
    panel.runButton.click()
    dataset = ogr.Open(panel.configs[0]["vector"])
    assert dataset.GetLayer().GetFeatureCount() == 12


def test_missing_package_is_shown_in_the_panel(data, panel):
    panel._deps = dict.fromkeys(panel._deps, False)
    panel.classifierCombo.setCurrentText("CatBoost")
    assert panel.depStatusLabel.text() == "Needs scikit-learn, catboost."
    assert not panel.runButton.isEnabled()
    assert panel.classifierCombo.currentText() == "CatBoost"
    panel.classifierCombo.setCurrentIndex(0)
    assert panel.runButton.isEnabled()


def test_recipe_fills_the_options_and_is_left_when_they_change(data, panel):
    panel._apply_recipe_by_name("RF Imbalanced Guard (SMOTE + Weights)")
    params = panel._quick_extra_params()
    assert panel.classifierCombo.currentText() == "Random Forest"
    assert params["USE_SMOTE"] and params["USE_CLASS_WEIGHTS"]
    panel.smoteCheck.setChecked(False)
    assert panel.recipeCombo.currentText() == "None"
    assert not panel._quick_extra_params()["USE_SMOTE"]


def test_recipes_are_not_duplicated_by_saving(qgis_app):
    from qgis.PyQt.QtCore import QSettings

    from dzetsaka.ui.classification_workflow_ui import load_recipes, save_recipes

    before = [recipe["name"] for recipe in load_recipes(QSettings())]
    save_recipes(QSettings(), load_recipes(QSettings()))
    assert [recipe["name"] for recipe in load_recipes(QSettings())] == before


def test_refuses_to_replace_the_image(data, panel):
    panel.outputFile.setFilePath(data.raster)
    assert not panel.runButton.isEnabled()
    assert "replace the image" in panel.statusLabel.text()


def test_batch_classifies_every_raster_and_reports_failures(request, tmp_path, qgis_app, data):
    from qgis.PyQt import sip

    from dzetsaka.ui.batch_classification_dialog import BatchClassificationDialog

    train(data.raster, f"{data.vector}|layername=training", tmp_path / "a.model")
    (tmp_path / "other").mkdir()
    rasters = [data.raster, make_raster(tmp_path / "bad.tif", bands=2), make_raster(tmp_path / "other" / "image.tif")]

    dialog = BatchClassificationDialog(iface=Mock())
    request.addfinalizer(lambda: sip.delete(dialog))  # before the application ends
    dialog.model_edit.setText(str(tmp_path / "a.model"))
    dialog.output_dir_edit.setText(str(tmp_path / "maps"))
    dialog.add_rasters(rasters)
    dialog.start_btn.click()
    deadline = time.time() + 30
    while dialog.is_processing and time.time() < deadline:
        qgis_app.processEvents()

    assert sorted(path.name for path in (tmp_path / "maps").glob("*.tif")) == [
        "classified_image.tif",
        "classified_image_2.tif",
    ]
    assert [bool(result["error"]) for result in dialog.results] == [False, True, False]
    assert dialog.status_label.text().endswith("2 classified, 1 failed.")


def test_error_reports_do_not_open_windows_from_a_background_thread(qgis_app, monkeypatch):
    import threading

    from dzetsaka.qgis import logging as qgis_logging

    opened = []
    monkeypatch.setattr(qgis_logging, "_create_issue_dialog", lambda *args: opened.append(args))
    thread = threading.Thread(target=qgis_logging._show_error_dialog, args=("title", "message", None))
    thread.start()
    thread.join()
    assert not opened
    qgis_logging._show_error_dialog("title", "message", None)
    assert len(opened) == 1
