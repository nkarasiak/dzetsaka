"""Shared fixtures, and isolation of the fake GDAL and QGIS modules some test files install."""

from __future__ import annotations

import contextlib
import os
import sys

import pytest

# Some test files replace these with fakes when they are imported. pytest imports every file
# before the first test runs, so without isolation the fakes also reach the other files.
_ISOLATED = ("osgeo", "gdal", "ogr", "qgis", "dzetsaka", "ui", "scripts")

# Import the real ones first, if any: compiled modules must not be loaded twice.
for _name in (
    "osgeo.gdal",
    "osgeo.gdal_array",
    "osgeo.ogr",
    "osgeo.osr",
    "qgis.core",
    "qgis.gui",
    "qgis.PyQt.QtWidgets",
):
    with contextlib.suppress(ImportError):
        __import__(_name)

# Without GDAL there is nothing to protect: every file shares the fakes.
_HAS_GDAL = hasattr(sys.modules.get("osgeo.gdal"), "Open")
_modules_of_file: dict = {}


def _snapshot() -> dict:
    return {name: module for name, module in sys.modules.items() if name.split(".")[0] in _ISOLATED}


def _restore(modules: dict) -> None:
    for name in _snapshot():
        del sys.modules[name]
    sys.modules.update(modules)


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """Undo what importing a test file did to the isolated modules, and remember it."""
    if not _HAS_GDAL or not isinstance(collector, pytest.Module):
        yield
        return
    before = _snapshot()
    yield
    _modules_of_file[collector.nodeid] = _snapshot()
    _restore(before)


@pytest.fixture(scope="module", autouse=True)
def _isolated_modules(request):
    """Run the tests of a file with the modules that file was imported with."""
    before = _snapshot()
    _restore(_modules_of_file.get(request.node.nodeid, before))
    yield
    _restore(before)


@pytest.fixture(scope="session")
def qgis_app():
    """A running QGIS application, needed before any widget or layer is created."""
    qgis_core = pytest.importorskip("qgis.core")
    if not hasattr(qgis_core, "QgsApplication"):
        pytest.skip("Real QGIS is unavailable")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = qgis_core.QgsApplication.instance() or qgis_core.QgsApplication([], True)
    app.initQgis()
    return app
