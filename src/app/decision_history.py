"""Таблица сохранённых прогонов Decision и подробности по каждой ступени."""

import logging
import sqlite3
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPushButton, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from app.theme import apply_dark_title_bar
from core.router_benchmark import write_report
from storage import decision_runs


logger = logging.getLogger(__name__)
INFERENCE_NAMES = {"llama.cpp": "llama.cpp", "typesafe": "TypeSafe Jev"}
HISTORY_COLUMNS = (
    "Дата и время", "Инференс", "Модель", "Квант", "Параллельность", "Запросов/с",
    "Точность, %", "Верных", "Успешных", "Ошибок", "Запросов",
    "Мин., мс", "Средняя, мс", "P50, мс", "P95, мс", "Макс., мс",
    "Входные токены", "Усечено", "Ср. уверенность, %", "Проход, с",
    "Подготовка и прогрев, с", "Запросов прогрева", "Датасет",
)
COMPARISON_BEST = {
    "Запросов/с": max, "Точность, %": max, "Верных": max, "Успешных": max, "Ошибок": min,
    "Мин., мс": min, "Средняя, мс": min, "P50, мс": min, "P95, мс": min,
    "Макс., мс": min, "Проход, с": min,
}


def number(value, scale=1):
    return round(value * scale, 3) if type(value) in (int, float) else None


def history_values(report, level):
    latency = level["latency_ms"] or {}
    return (
        datetime.fromisoformat(report["started_at"]).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
        INFERENCE_NAMES.get(report["backend"], report["backend"]), report["model"],
        report["quantization"] or None, level["concurrency"], number(level["rps"]),
        number(level["accuracy"], 100), level["correct"], level["successful"], level["errors"], level["requests"],
        *(number(latency.get(key)) for key in ("min", "mean", "p50", "p95", "max")),
        level["input_tokens"], level["truncated"], number(level.get("mean_confidence"), 100),
        number(level["wall_s"]), number(report["startup_s"]), report["warmup"], report["dataset"],
    )


def make_table(columns):
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(columns)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setAlternatingRowColors(True)
    return table


def fill_row(table, row, values):
    for column, value in enumerate(values):
        item = QTableWidgetItem()
        item.setData(Qt.ItemDataRole.DisplayRole, "—" if value is None else value)
        if isinstance(value, str):
            item.setToolTip(value)
        table.setItem(row, column, item)


class DecisionHistory(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        self.table = make_table(HISTORY_COLUMNS)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setAccessibleName("Результаты Decision по уровням параллельности")
        self.table.horizontalHeaderItem(6).setToolTip("Верные решения среди успешно разобранных ответов")
        self.table.horizontalHeaderItem(5).setToolTip("Успешные ответы за секунду полного прохода")
        self.table.horizontalHeaderItem(19).setToolTip("Время прохода на этом уровне параллельности")
        layout.addWidget(self.table)
        self.status = QLabel()
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.details = QPushButton("Подробности ступени…")
        self.compare_button = QPushButton("Сравнить выбранные")
        self.compare_button.setToolTip("Выделите две или больше строк с помощью Ctrl или Shift")
        self.export_button = QPushButton("Сохранить отчёт JSON…")
        self.delete_button = QPushButton("Удалить прогон")
        self.delete_button.setToolTip("Удаляет весь прогон, включая все его ступени параллельности")
        for button in (self.details, self.compare_button, self.export_button, self.delete_button):
            actions.addWidget(button)
        actions.addStretch()
        layout.addLayout(actions)
        self.details.clicked.connect(self.show_details)
        self.compare_button.clicked.connect(self.compare_selected)
        self.export_button.clicked.connect(self.export)
        self.delete_button.clicked.connect(self.delete_selected)
        self.table.itemDoubleClicked.connect(self.show_details)
        self.table.itemSelectionChanged.connect(self.update_actions)
        self.refresh()

    def update_actions(self):
        count = len(self.table.selectionModel().selectedRows())
        self.details.setEnabled(count == 1)
        self.compare_button.setEnabled(count >= 2)
        self.export_button.setEnabled(count == 1)
        self.delete_button.setEnabled(count == 1)

    def add_report(self, report):
        try:
            decision_runs.save(report)
        except (sqlite3.Error, OSError) as exc:
            logger.warning("Не удалось сохранить прогон Decision: %s", exc)
            self.status.setText(f"Не удалось сохранить прогон: {exc}")
            return False
        return self.refresh()

    def refresh(self):
        try:
            reports = decision_runs.list_summaries()
        except (sqlite3.Error, ValueError, OSError) as exc:
            logger.warning("Не удалось прочитать историю Decision: %s", exc)
            self.status.setText(f"Не удалось прочитать историю: {exc}")
            self.update_actions()
            return False
        self.table.setSortingEnabled(False)
        self.table.clearSelection()
        self.table.setRowCount(sum(len(report["runs"]) for _, report in reports))
        row = 0
        for run_pk, report in reports:
            for level_index, level in enumerate(report["runs"]):
                fill_row(self.table, row, history_values(report, level))
                self.table.item(row, 0).setData(Qt.ItemDataRole.UserRole, (run_pk, level_index))
                row += 1
        self.table.setSortingEnabled(True)
        self.table.sortItems(0, Qt.SortOrder.DescendingOrder)
        self.table.resizeColumnsToContents()
        self.table.setColumnWidth(2, min(self.table.columnWidth(2), 300))
        self.table.setColumnWidth(len(HISTORY_COLUMNS) - 1, min(self.table.columnWidth(len(HISTORY_COLUMNS) - 1), 230))
        if row:
            self.table.selectRow(0)
        self.status.setText("" if row else "Здесь появятся завершённые прогоны Decision.")
        self.update_actions()
        return True

    def selected_report(self):
        rows = self.table.selectionModel().selectedRows()
        if len(rows) != 1:
            return None, None
        run_pk, level_index = rows[0].data(Qt.ItemDataRole.UserRole)
        try:
            report = decision_runs.read(run_pk)
        except (sqlite3.Error, ValueError, OSError) as exc:
            self.status.setText(f"Не удалось открыть отчёт: {exc}")
            return None, None
        if report is None:
            self.status.setText("Отчёт отсутствует в базе.")
        return report, level_index

    def compare_selected(self):
        rows = sorted(self.table.selectionModel().selectedRows(), key=lambda index: index.row())
        if len(rows) < 2:
            return
        selection = [index.data(Qt.ItemDataRole.UserRole) for index in rows]
        try:
            reports = decision_runs.comparison_data(dict.fromkeys(run_pk for run_pk, _ in selection))
        except (sqlite3.Error, ValueError, OSError) as exc:
            self.status.setText(f"Не удалось открыть сравнение: {exc}")
            return
        if any(run_pk not in reports for run_pk, _ in selection):
            if self.refresh():
                self.status.setText("Часть выбранных прогонов отсутствует в базе. Выберите строки снова.")
            return

        columns = ["Показатель"]
        values = []
        datasets = set()
        for run_pk, level_index in selection:
            report, dataset_hash = reports[run_pk]
            level = report["runs"][level_index]
            inference = INFERENCE_NAMES.get(report["backend"], report["backend"])
            columns.append(f"{report['model']}\n{inference} · {level['concurrency']} одновр.")
            values.append(history_values(report, level))
            datasets.add((dataset_hash, level["requests"]))
        comparable = len(datasets) == 1 and bool(next(iter(datasets))[0])

        dialog = QDialog(self)
        dialog.setWindowTitle("Сравнение результатов Decision")
        dialog.resize(1040, 660)
        apply_dark_title_bar(dialog)
        layout = QVBoxLayout(dialog)
        if not comparable:
            hint = QLabel("Проверьте состав датасетов и число запросов при сравнении показателей.")
            hint.setWordWrap(True)
            layout.addWidget(hint)
        table = make_table(columns)
        table.verticalHeader().hide()
        table.setRowCount(len(HISTORY_COLUMNS))
        for col, title in enumerate(columns):
            table.horizontalHeaderItem(col).setToolTip(title)
        for row, (label, *series) in enumerate(zip(HISTORY_COLUMNS, *values, strict=True)):
            fill_row(table, row, (label, *series))
            choose = COMPARISON_BEST.get(label) if comparable else None
            present = {value for value in series if value is not None}
            if choose is not None and len(present) >= 2:
                best = choose(present)
                for column, value in enumerate(series, 1):
                    if value == best:
                        item = table.item(row, column)
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                        item.setForeground(QColor("#50fa7b"))
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for col, title in enumerate(columns[1:], 1):
            width = max(header.fontMetrics().horizontalAdvance(line) for line in title.splitlines())
            table.setColumnWidth(col, min(360, max(155, width + 20)))
        layout.addWidget(table)
        close = QPushButton("Закрыть")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        dialog.exec()

    def delete_selected(self):
        rows = self.table.selectionModel().selectedRows()
        if len(rows) != 1:
            return
        index = rows[0]
        run_pk, _ = index.data(Qt.ItemDataRole.UserRole)
        model = self.table.item(index.row(), 2).text()
        reply = QMessageBox.question(
            self, "Удаление прогона Decision",
            f"Удалить прогон от {index.data()} ({model})?\n\n"
            "Удалятся все уровни параллельности и подробности по репликам.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            deleted = decision_runs.delete(run_pk)
        except (sqlite3.Error, OSError) as exc:
            QMessageBox.critical(self, "Удаление прогона Decision", f"Не удалось удалить прогон: {exc}")
            return
        if self.refresh():
            self.status.setText("Прогон удалён." if deleted else "Прогон уже отсутствует в базе.")

    def show_details(self):
        report, level_index = self.selected_report()
        if report is None:
            return
        level = report["runs"][level_index]
        dialog = QDialog(self)
        dialog.setWindowTitle(f"{report['model']} · параллельность {level['concurrency']}")
        dialog.resize(1000, 560)
        layout = QVBoxLayout(dialog)
        tabs = QTabWidget()
        layout.addWidget(tabs)

        labels = list(report["prompt"]["criteria"])
        matrix = make_table(("Ожидалось ↓ / Модель →", *labels))
        matrix.setRowCount(len(labels))
        for row, expected in enumerate(labels):
            counts = level["confusion"].get(expected, {})
            fill_row(matrix, row, (expected, *(counts.get(predicted, 0) for predicted in labels)))
        matrix.resizeColumnsToContents()
        tabs.addTab(matrix, "Матрица ошибок")

        items = make_table(("ID реплики", "Ожидалось", "Выбрано", "Верно", "Уверенность, %",
                            "Задержка, мс", "Входные токены", "Усечено", "Ошибка"))
        items.setRowCount(len(level["items"]))
        verdict = {True: "Да", False: "Нет"}
        for row, item in enumerate(level["items"]):
            usage = item.get("usage", {})
            truncated = usage.get("state_truncated")
            fill_row(items, row, (
                item["id"], item["expected"], item["predicted"], verdict.get(item["correct"]),
                number(item.get("confidence"), 100), number(item["latency_ms"]),
                usage.get("input_tokens", usage.get("prompt_tokens")),
                verdict[truncated] if isinstance(truncated, bool) else None, item["error"],
            ))
        items.resizeColumnsToContents()
        items.setColumnWidth(8, min(items.columnWidth(8), 320))
        tabs.addTab(items, "Ответы по репликам")
        dialog.exec()

    def export(self):
        report, _ = self.selected_report()
        if report is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Отчёт Decision", "decision-run.json", "JSON (*.json)")
        if path:
            try:
                write_report(Path(path), report)
            except OSError as exc:
                QMessageBox.warning(self, "Сохранение отчёта", str(exc))
