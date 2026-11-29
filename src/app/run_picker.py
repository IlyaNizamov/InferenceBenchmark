"""
Выбор строки истории, поверх которой ляжет новый замер

Отдельным файлом, а не методом окна: окно и так самый большой модуль
проекта, а диалог ни от чего в нём не зависит — ему нужен список прогонов,
каким его отдаёт `storage.db.list_runs`, и больше ничего.

Показывается он в одном-единственном случае: человек сохраняет результат
и говорит «не новой строкой, а вместо прежней». Отсюда и состав колонок —
по ним надо узнать свой прошлый замер: когда сохранён, что за модель,
на каком движке и уехал ли уже на портал.
"""

import logging
from typing import Dict, List, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout
)

logger = logging.getLogger(__name__)


# Колонка таблицы: подпись и ключ строки истории
COLUMNS = (
    ("№", "id"),
    ("Сохранён", "saved_at"),
    ("Описание", "description"),
    ("Модель", "model"),
    ("Движок", "inference"),
    ("Карты", "gpu_models"),
    ("Портал", "portal_state"),
)


class RunPicker(QDialog):
    """Список сохранённых прогонов с выбором одного из них"""

    def __init__(self, runs: List[Dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Какой прогон перезаписать")
        self.setMinimumSize(900, 480)
        self.runs = runs
        self.selected: Optional[Dict] = None

        layout = QVBoxLayout(self)

        explain = QLabel(
            "Новый замер ляжет вместо выбранной строки. Её номер в базе "
            "сохранится, вместе с ним — и связь с порталом: отправка после "
            "перезаписи обновит там ту же карточку, а не заведёт вторую.\n"
            "Прежние числа выбранной строки при этом исчезнут."
        )
        explain.setWordWrap(True)
        layout.addWidget(explain)

        self.table = QTableWidget(len(runs), len(COLUMNS))
        self.table.setHorizontalHeaderLabels([title for title, _ in COLUMNS])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)

        for row, item in enumerate(runs):
            for column, (_, key) in enumerate(COLUMNS):
                value = item.get(key)
                cell = QTableWidgetItem("" if value is None else str(value))
                cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, column, cell)

        header = self.table.horizontalHeader()
        for column, (_, key) in enumerate(COLUMNS):
            mode = (QHeaderView.ResizeMode.Stretch if key in ("description", "gpu_models")
                    else QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(column, mode)

        # Двойной клик по строке — тот же выбор: иначе до кнопки внизу
        # приходится тянуться мышью через весь список
        self.table.doubleClicked.connect(self.accept_selected)
        layout.addWidget(self.table)

        buttons = QHBoxLayout()
        buttons.addStretch()

        cancel_btn = QPushButton("Отмена")
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)

        self.pick_btn = QPushButton("Перезаписать выбранный")
        self.pick_btn.setDefault(True)
        self.pick_btn.clicked.connect(self.accept_selected)
        buttons.addWidget(self.pick_btn)

        layout.addLayout(buttons)

        if runs:
            self.table.selectRow(0)

    def accept_selected(self):
        """Запоминает выбранную строку и закрывает диалог"""
        rows = sorted(set(index.row() for index in self.table.selectedIndexes()))
        if not rows:
            return
        self.selected = self.runs[rows[0]]
        self.accept()


def pick_run(parent, runs: List[Dict]) -> Optional[Dict]:
    """
    Спрашивает, какую строку истории перезаписать

    Returns:
        строка истории целиком или None, если человек отказался
    """
    if not runs:
        return None

    dialog = RunPicker(runs, parent)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return dialog.selected
