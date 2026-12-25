"""Classify several rasters with one saved model.

The rasters are classified one after the other in QGIS background tasks. A raster that
fails is reported and the next ones still run.

Author:
    Nicolas Karasiak
"""

import os
from datetime import datetime
from pathlib import Path
from typing import List

from qgis.core import Qgis, QgsApplication, QgsMessageLog, QgsProject, QgsRasterLayer, QgsSettings
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from dzetsaka.infrastructure.ui.status_bar_feedback import show_batch_classification_completed
from dzetsaka.qgis.class_legend import show_class_names
from dzetsaka.qgis.task_runner import ClassificationTask

RASTER_SUFFIXES = {".tif", ".tiff", ".vrt", ".img", ".jp2"}
RASTER_FILTER = "Rasters (*.tif *.tiff *.vrt *.img *.jp2);;All files (*)"
FOLDER_SETTING = "/dzetsaka/lastFolder"


class BatchClassificationDialog(QDialog):
    """Dialog to classify a list of rasters with the same model."""

    def __init__(self, parent=None, iface=None, plugin=None):
        """Build the dialog.

        Parameters
        ----------
        parent : QWidget, optional
            Parent widget
        iface : QgisInterface, optional
            QGIS interface, for messages
        plugin : DzetsakaGUI, optional
            Plugin instance
        """
        super().__init__(parent)
        self.iface = iface
        self.plugin = plugin

        self.raster_queue: List[str] = []
        self.results: List[dict] = []
        self.is_processing = False
        self._task = None
        self._outputs: List[str] = []

        self.setWindowTitle("dzetsaka - Classify several rasters")
        self.setMinimumSize(560, 420)
        self._setup_ui()
        self._refresh()

    # ------------------------------------------------------------------ layout

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        form = QGridLayout()
        form.addWidget(QLabel("Model"), 0, 0)
        self.model_edit = QLineEdit()
        self.model_edit.setPlaceholderText("Model saved from the dzetsaka panel")
        self.model_edit.textChanged.connect(self._refresh)
        form.addWidget(self.model_edit, 0, 1)
        self.model_button = QPushButton("Browse…")
        self.model_button.clicked.connect(self._browse_model)
        form.addWidget(self.model_button, 0, 2)

        form.addWidget(QLabel("Save results in"), 1, 0)
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setPlaceholderText("Same folder as each raster")
        form.addWidget(self.output_dir_edit, 1, 1)
        self.output_dir_button = QPushButton("Browse…")
        self.output_dir_button.clicked.connect(self._browse_output_dir)
        form.addWidget(self.output_dir_button, 1, 2)
        layout.addLayout(form)

        row = QHBoxLayout()
        row.addWidget(QLabel("Rasters"))
        row.addStretch()
        self.add_files_button = QPushButton("Add files…")
        self.add_files_button.clicked.connect(self._add_raster_files)
        row.addWidget(self.add_files_button)
        self.add_folder_button = QPushButton("Add folder…")
        self.add_folder_button.clicked.connect(self._add_raster_folder)
        row.addWidget(self.add_folder_button)
        self.remove_button = QPushButton("Remove")
        self.remove_button.clicked.connect(self._remove_selected)
        row.addWidget(self.remove_button)
        layout.addLayout(row)

        self.queue_list = QListWidget()
        try:
            self.queue_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        except AttributeError:
            self.queue_list.setSelectionMode(QListWidget.ExtendedSelection)
        self.queue_list.itemSelectionChanged.connect(self._refresh)
        layout.addWidget(self.queue_list, 1)

        self.add_to_map_check = QCheckBox("Add the results to the map")
        self.add_to_map_check.setChecked(True)
        layout.addWidget(self.add_to_map_check)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        row = QHBoxLayout()
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        row.addWidget(self.status_label, 1)
        self.start_btn = QPushButton("Classify")
        self.start_btn.setDefault(True)
        self.start_btn.clicked.connect(self._start_batch)
        row.addWidget(self.start_btn)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop)
        row.addWidget(self.stop_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        row.addWidget(close_btn)
        layout.addLayout(row)

    def _refresh(self, *_args):
        """Enable what can be used now, and say what is missing."""
        idle = not self.is_processing
        for widget in (
            self.model_edit,
            self.model_button,
            self.output_dir_edit,
            self.output_dir_button,
            self.add_files_button,
            self.add_folder_button,
        ):
            widget.setEnabled(idle)
        self.remove_button.setEnabled(idle and bool(self.queue_list.selectedItems()))
        self.stop_btn.setVisible(self.is_processing)
        self.start_btn.setVisible(idle)
        self.start_btn.setEnabled(bool(self.model_edit.text().strip() and self.raster_queue))
        if idle and not self.results:
            count = len(self.raster_queue)
            if not self.model_edit.text().strip():
                self.status_label.setText("Choose a model.")
            elif not count:
                self.status_label.setText("Add the rasters to classify.")
            else:
                self.status_label.setText(f"{count} raster{'s' if count > 1 else ''} to classify.")

    # ------------------------------------------------------------------ inputs

    def _browse_model(self):
        folder = QgsSettings().value(FOLDER_SETTING, "", str)
        path, _ = QFileDialog.getOpenFileName(self, "Choose a model", folder, "All files (*)")
        if path:
            QgsSettings().setValue(FOLDER_SETTING, os.path.dirname(path))
            self.model_edit.setText(path)

    def _browse_output_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose the folder for the results")
        if folder:
            self.output_dir_edit.setText(folder)

    def _add_raster_files(self):
        folder = QgsSettings().value(FOLDER_SETTING, "", str)
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose rasters", folder, RASTER_FILTER)
        if paths:
            QgsSettings().setValue(FOLDER_SETTING, os.path.dirname(paths[0]))
            self.add_rasters(paths)

    def _add_raster_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder of rasters")
        if folder:
            found = [str(p) for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in RASTER_SUFFIXES]
            if found:
                self.add_rasters(found)
            else:
                self.status_label.setText(f"No raster found in {folder}")

    def add_rasters(self, paths):
        """Add raster paths to the list, skipping those already there."""
        for path in paths:
            if path not in self.raster_queue:
                self.raster_queue.append(path)
                item = QListWidgetItem(Path(path).name)
                item.setToolTip(path)
                self.queue_list.addItem(item)
        self.results = []
        self._refresh()

    def _remove_selected(self):
        for row in sorted((self.queue_list.row(item) for item in self.queue_list.selectedItems()), reverse=True):
            self.queue_list.takeItem(row)
            del self.raster_queue[row]
        self.results = []
        self._refresh()

    def _output_paths(self) -> List[str]:
        """One output per raster, never twice the same nor one of the inputs."""
        taken = {os.path.normcase(os.path.abspath(path)) for path in self.raster_queue}
        outputs = []
        for path in self.raster_queue:
            source = Path(path)
            folder = Path(self.output_dir_edit.text().strip() or source.parent)
            candidate, number = folder / f"classified_{source.stem}.tif", 2
            while os.path.normcase(os.path.abspath(candidate)) in taken:
                candidate, number = folder / f"classified_{source.stem}_{number}.tif", number + 1
            taken.add(os.path.normcase(os.path.abspath(candidate)))
            outputs.append(str(candidate))
        return outputs

    # ------------------------------------------------------------------ run

    def _start_batch(self):
        """Check the inputs, then classify the first raster."""
        model = self.model_edit.text().strip()
        if not os.path.isfile(model):
            QMessageBox.warning(self, "Model not found", f"This model file does not exist:\n{model}")
            return
        outputs = self._output_paths()
        existing = [path for path in outputs if os.path.exists(path)]
        if existing:
            shown = "\n".join(existing[:5]) + ("\n…" if len(existing) > 5 else "")
            answer = QMessageBox.question(
                self,
                "Replace existing files?",
                f"{len(existing)} result file(s) already exist and will be replaced:\n{shown}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        self._outputs = outputs
        self.results = []
        self.is_processing = True
        for row in range(self.queue_list.count()):
            self.queue_list.item(row).setText(Path(self.raster_queue[row]).name)
        self.progress_bar.setRange(0, 100 * len(self.raster_queue))
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self._refresh()
        self._classify_next()

    def _classify_next(self):
        """Classify the next raster of the list in a background task."""
        index = len(self.results)
        if index >= len(self.raster_queue) or not self.is_processing:
            self._finish_batch()
            return
        name = Path(self.raster_queue[index]).name
        self.status_label.setText(f"Classifying {name} ({index + 1} of {len(self.raster_queue)})")
        self._task = ClassificationTask(
            f"dzetsaka: classify {name}",
            do_training=False,
            raster_path=self.raster_queue[index],
            vector_path=None,
            class_field=None,
            model_path=self.model_edit.text().strip(),
            split_config=100,
            random_seed=0,
            matrix_path=None,
            classifier="",
            output_path=self._outputs[index],
            mask_path=None,
            confidence_map=None,
            nodata=-9999,
            extra_params=None,
            on_success=lambda output, _confidence: self._raster_done(index, output, ""),
            on_error=lambda _title, message: self._raster_done(index, "", message),
        )
        self._task.progressChanged.connect(lambda value: self.progress_bar.setValue(int(100 * index + value)))
        QgsApplication.taskManager().addTask(self._task)

    def _raster_done(self, index: int, output: str, error: str):
        """Record how one raster ended, then go on."""
        cancelled = self._task is not None and self._task.isCanceled()
        self._task = None
        name = Path(self.raster_queue[index]).name
        item = self.queue_list.item(index)
        if cancelled:
            self.is_processing = False
            item.setText(f"{name} - stopped")
            self._finish_batch()
            return

        self.results.append({"input": self.raster_queue[index], "output": output, "error": error})
        if error:
            item.setText(f"✗ {name} - {error.splitlines()[0]}")
            item.setToolTip(error)
            QgsMessageLog.logMessage(f"{self.raster_queue[index]}: {error}", "Dzetsaka", Qgis.Warning)
        else:
            item.setText(f"✓ {name}")
            item.setToolTip(output)
            if self.add_to_map_check.isChecked():
                layer = QgsRasterLayer(output, Path(output).stem)
                if layer.isValid():
                    show_class_names(layer)
                    QgsProject.instance().addMapLayer(layer)
        self._classify_next()

    def _finish_batch(self):
        """Show what was and was not classified."""
        self.is_processing = False
        self.progress_bar.setVisible(False)
        done = sum(1 for result in self.results if not result["error"])
        failed = len(self.results) - done
        left = len(self.raster_queue) - len(self.results)
        parts = [f"{done} classified"]
        if failed:
            parts.append(f"{failed} failed")
        if left:
            parts.append(f"{left} not processed")
        self._refresh()
        self.status_label.setText(f"{datetime.now():%H:%M}  " + ", ".join(parts) + ".")
        if self.iface and self.results:
            show_batch_classification_completed(self.iface, done, len(self.raster_queue))

    def stop(self):
        """Stop after cancelling the raster being classified. Finished results are kept."""
        self.is_processing = False
        if self._task is not None:
            self.status_label.setText("Stopping…")
            self._task.cancel()

    def keyPressEvent(self, event):
        """Do not close the window with Escape while it works."""
        escape = getattr(Qt, "Key", Qt).Key_Escape
        if self.is_processing and event.key() == escape:
            return
        super().keyPressEvent(event)
