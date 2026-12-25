"""Show the class names of a classification map in the QGIS legend."""

from __future__ import annotations

import json

from osgeo import gdal
from qgis.core import QgsPalettedRasterRenderer, QgsProcessingLayerPostProcessorInterface
from qgis.PyQt.QtGui import QColor

from dzetsaka.scripts.classification_pipeline import CLASS_NAMES_KEY


def class_names(path: str) -> dict[int, str]:
    """Return ``{class number: name}`` of a classification map, empty if it has no names."""
    try:
        dataset = gdal.Open(path)
        text = dataset.GetMetadataItem(CLASS_NAMES_KEY) if dataset is not None else None
        return {int(number): name for number, name in json.loads(text or "{}").items()}
    except (RuntimeError, ValueError):
        return {}


def class_color(number: int) -> QColor:
    """Return a colour that depends on the class number only, distinct from its neighbours."""
    lightness = (0.82, 0.62, 0.95)[number % 3]
    return QColor.fromHsvF((number * 0.618034) % 1.0, (0.65, 0.85, 0.5)[number % 3], lightness)


def show_class_names(layer) -> None:
    """Give one colour and its name to each class of a map. Maps without names are left as they are."""
    names = class_names(layer.source()) if layer is not None and layer.isValid() else {}
    if not names:
        return
    classes = [QgsPalettedRasterRenderer.Class(number, class_color(number), name) for number, name in names.items()]
    layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 1, classes))
    layer.triggerRepaint()


class ClassLegendPostProcessor(QgsProcessingLayerPostProcessorInterface):
    """Add the class names to a map loaded by a Processing tool."""

    def postProcessLayer(self, layer, context, feedback):
        show_class_names(layer)


# QGIS does not keep post-processors alive, and calls them after the tool is destroyed.
CLASS_LEGEND = ClassLegendPostProcessor()
