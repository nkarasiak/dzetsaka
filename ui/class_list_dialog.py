"""Table of the classes found in the training data."""

from __future__ import annotations

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)


class ClassListDialog(QDialog):
    """List every class with its number of features, whatever the number of classes."""

    def __init__(self, counts, noun="polygons", parent=None):
        """Fill the table.

        Parameters
        ----------
        counts : dict
            Number of features of each class. Classes are all numbers, or all names.
        noun : str
            What the features are, in the plural: "polygons", "points"...
        """
        super().__init__(parent)
        self.setWindowTitle("Classes in the training data")
        layout = QVBoxLayout(self)

        single = sum(1 for count in counts.values() if count == 1)
        if single:
            note = QLabel(f"⚠ One {noun[:-1]} only: the accuracy of the class cannot be checked.")
            note.setWordWrap(True)
            layout.addWidget(note)

        self.table = QTableWidget(len(counts), 3)
        self.table.setHorizontalHeaderLabels(["Class", noun.capitalize(), "Share"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(getattr(QAbstractItemView, "EditTrigger", QAbstractItemView).NoEditTriggers)
        self.table.setSelectionBehavior(getattr(QAbstractItemView, "SelectionBehavior", QAbstractItemView).SelectRows)
        self.table.setAlternatingRowColors(True)
        resize_mode = getattr(QHeaderView, "ResizeMode", QHeaderView)
        named = any(isinstance(name, str) for name in counts)
        self.table.horizontalHeader().setSectionResizeMode(resize_mode.Stretch)
        if named:  # leave the room to the names
            for column in (1, 2):
                self.table.horizontalHeader().setSectionResizeMode(column, resize_mode.ResizeToContents)
        total = sum(counts.values())
        summary = QLabel(f"{len(counts)} classes, {total} {noun}")
        layout.insertWidget(0, summary)
        for row, (name, count) in enumerate(counts.items()):
            self._set_cell(row, 0, name)
            self._set_cell(row, 1, count, "⚠ " if count == 1 else "")
            self._set_cell(row, 2, round(100 * count / total, 1), suffix=" %")
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0, getattr(Qt, "SortOrder", Qt).AscendingOrder)
        self.table.setToolTip("Click a column title to sort, for example to find the classes with little data.")
        layout.addWidget(self.table)

        buttons = QDialogButtonBox(getattr(QDialogButtonBox, "StandardButton", QDialogButtonBox).Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(420 if named else 320, min(560, 170 + 30 * len(counts)))

    def _set_cell(self, row, column, value, prefix="", suffix=""):
        """Write a value with text around it. Numbers are sorted as numbers, names alphabetically."""
        item = _ValueItem(f"{prefix}{value}{suffix}")
        item.value = value
        if isinstance(value, str):
            item.value = value.casefold()
            item.setToolTip(value)  # long names are cut
        else:
            item.setTextAlignment(getattr(Qt, "AlignmentFlag", Qt).AlignCenter)
        self.table.setItem(row, column, item)


class _ValueItem(QTableWidgetItem):
    """Cell sorted by ``value`` rather than by its text."""

    value = 0

    def __lt__(self, other):
        return self.value < other.value
