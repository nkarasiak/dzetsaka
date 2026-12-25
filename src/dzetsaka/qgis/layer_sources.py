"""Turn QGIS layers into sources that the classification pipeline can open."""

from __future__ import annotations

import tempfile
from pathlib import Path

from qgis.core import QgsCoordinateTransformContext, QgsVectorFileWriter

from dzetsaka.scripts.function_dataraster import get_layer_source_path


def vector_layer_source(layer) -> str:
    """Return an OGR source for a vector layer, with its table name and filter if any.

    Scratch layers, CSV points and database tables are first saved to a temporary GeoPackage,
    because the pipeline reads files.
    """
    if layer.providerType() == "ogr" and not layer.isEditable():
        return get_layer_source_path(layer)

    path = str(Path(tempfile.mkdtemp(prefix="dzetsaka_")) / "training.gpkg")
    options = QgsVectorFileWriter.SaveVectorOptions()
    options.driverName = "GPKG"
    options.layerOptions = ["FID=dzetsaka_fid"]  # leaves room for a "fid" field of the layer
    error, message, *_ = QgsVectorFileWriter.writeAsVectorFormatV3(
        layer, path, QgsCoordinateTransformContext(), options
    )
    if error != QgsVectorFileWriter.NoError:
        raise RuntimeError(f"Could not save layer '{layer.name()}' to a temporary file: {message}")
    return path
