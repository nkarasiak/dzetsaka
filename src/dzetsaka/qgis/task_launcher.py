"""Launch and lifecycle handling for background classification tasks."""

from __future__ import annotations

import contextlib
from datetime import datetime
from pathlib import Path

from qgis.core import QgsApplication, QgsTask
from qgis.PyQt.QtWidgets import QMessageBox

from dzetsaka.qgis.class_legend import show_class_names
from dzetsaka.qgis.task_runner import ClassificationTask


def start_classification_task(
    plugin,
    *,
    description,
    do_training,
    raster_path,
    vector_path,
    class_field,
    model_path,
    split_config,
    random_seed,
    matrix_path,
    classifier,
    output_path,
    mask_path,
    confidence_map,
    nodata,
    extra_params,
    error_context,
    success_prefix,
) -> None:
    """Submit a background classification task to the QGIS task manager."""
    if plugin._active_classification_task is not None:
        task_active = False
        try:
            status = plugin._active_classification_task.status()
            try:
                done_statuses = {QgsTask.TaskStatus.Complete, QgsTask.TaskStatus.Terminated}
            except AttributeError:
                done_statuses = {QgsTask.Complete, QgsTask.Terminated}
            task_active = status not in done_statuses
        except Exception:
            task_active = False

        if task_active:
            QMessageBox.information(
                plugin.iface.mainWindow(),
                "Task Already Running",
                "A dzetsaka classification task is already running in the QGIS Task Manager. "
                "Please wait for it to finish before starting a new one.",
                QMessageBox.StandardButton.Ok,
            )
            return

    def on_task_error(title, message):
        """Deferred via QTimer to avoid macOS AppKit crash (issue #48)."""
        from qgis.PyQt.QtCore import QTimer

        plugin._active_classification_task = None
        if task.isCanceled():
            plugin.log.info(f"[{success_prefix}] Cancelled by the user")
            QTimer.singleShot(0, lambda: plugin.iface.messageBar().pushInfo("dzetsaka", "Classification cancelled."))
            return
        config_info = plugin._get_debug_info()
        plugin.log.error(f"{title}: {message}")
        plugin.log.info("Configuration for issue reporting:")
        plugin.log.info(config_info)

        def _show():
            if task.user_error:
                QMessageBox.warning(
                    plugin.iface.mainWindow(),
                    title,
                    message,
                    QMessageBox.StandardButton.Ok,
                )
                return
            plugin._show_github_issue_popup(
                error_title=title,
                error_type="Runtime Error",
                error_message=message,
                context=error_context,
            )

        QTimer.singleShot(0, _show)

    def on_task_success(out_raster, out_confidence):
        """Deferred via QTimer to avoid macOS AppKit crash (issue #48)."""
        from qgis.PyQt.QtCore import QTimer

        plugin.log.info(f"[{success_prefix}] Classification completed successfully")

        duration_str = ""
        with contextlib.suppress(Exception):
            elapsed = datetime.now() - task._start_time
            secs = int(elapsed.total_seconds())
            duration_str = f"{secs // 60}m {secs % 60}s"

        def _add_layers():
            show_class_names(plugin.iface.addRasterLayer(out_raster))
            if out_confidence:
                plugin.iface.addRasterLayer(out_confidence)
            plugin._active_classification_task = None

            lines = [f"Output: {Path(out_raster).name}"]
            if out_confidence:
                lines.append(f"Confidence map: {Path(out_confidence).name}")
            if duration_str:
                lines.append(f"Duration: {duration_str}")

            QMessageBox.information(
                plugin.iface.mainWindow(),
                "Classification Complete",
                "\n".join(lines),
                QMessageBox.StandardButton.Ok,
            )

        QTimer.singleShot(0, _add_layers)

    task = ClassificationTask(
        description,
        do_training=do_training,
        raster_path=raster_path,
        vector_path=vector_path,
        class_field=class_field,
        model_path=model_path,
        split_config=split_config,
        random_seed=random_seed,
        matrix_path=matrix_path,
        classifier=classifier,
        output_path=output_path,
        mask_path=mask_path,
        confidence_map=confidence_map,
        nodata=nodata,
        extra_params=extra_params,
        on_success=on_task_success,
        on_error=on_task_error,
    )
    # Store start time for runtime calculation
    task._start_time = datetime.now()

    plugin._active_classification_task = task
    QgsApplication.taskManager().addTask(task)
    panel = getattr(plugin.dashboard_dock, "quickPanel", None)
    if panel is not None:
        panel.track_task(task)
    plugin.log.info(f"Task submitted to QGIS task manager: {description}")
