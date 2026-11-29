"""
Вкладка «Подбор»: сколько реплик и карт нужно под нагрузку

Qt здесь есть, а логики нет — она целиком в `core.capacity`, и проверяется
там же без окна (`scripts/check_capacity_math.py`). Вкладка собирает поля,
находит прогоны с лестницей параллельности и показывает ответ.

Источник кривой — прогон из истории или свежий, ещё не сохранённый. Без
лестницы считать нечего: ёмкость реплики берётся только из замера, а не
из паспорта карты.
"""

import logging
from typing import List, Optional, Tuple

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QTabWidget, QWidget
)

from app.capacity_portal import CapacityPortalDialog
from core.capacity import CapacityCurve, CapacityInput, plan_capacity
from app.capacity_estimate import HardwareEstimateDialog
from core.concurrency import queued
from runner.result import RunResult
from storage import db

logger = logging.getLogger(__name__)


# Колонки таблицы ступеней
STEP_COLUMNS = ("Батч", "Суммарно, ток/с", "На пользователя, ток/с",
                "ITL p95 на токен, мс", "TTFT p95, с", "Ступень")


class CapacityChart(QWidget):
    """Измеренный ITL на каждой ступени и текущий порог из формы."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.steps = []
        self.limit_ms = None
        self.setMinimumHeight(128)
        self.setAccessibleName("Время между токенами по ступеням параллельности")

    def set_curve(self, steps, limit_s):
        self.steps = sorted(steps, key=lambda step: step.concurrency)
        self.limit_ms = limit_s * 1000 if limit_s is not None else None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = self.palette().windowText().color()
        painter.setPen(ink)
        vals = [step.itl_p95_per_token if step.complete else None for step in self.steps]
        values_ms = [v * 1000 if v is not None else None for v in vals]
        if all(v is None for v in values_ms):
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Нет измерений ITL")
            return
        maximum = max([v for v in values_ms if v is not None] + [self.limit_ms or 0, 1]) * 1.12
        left, right, top, bottom = 48, self.width() - 38, 24, self.height() - 39
        def y(ms):
            return bottom - ms / maximum * (bottom - top)

        painter.drawText(6, 14, "ITL p95, мс/токен")
        painter.drawText(16, bottom + 3, "0")
        painter.drawText(5, top + 5, f"{maximum:.1f}")
        painter.drawLine(left, top, left, bottom)
        painter.drawLine(left, bottom, right, bottom)
        painter.drawText(left, self.height() - 4, "Одновременные запросы (батч)")
        if self.limit_ms is not None:
            threshold = QColor("#ffb86c")
            painter.setPen(QPen(threshold, 1, Qt.PenStyle.DashLine))
            level = y(self.limit_ms)
            painter.drawLine(QPointF(left, level), QPointF(right, level))
            painter.drawText(QPointF(right - 122, level - 3), f"Порог {self.limit_ms:.1f} мс")

        baseline = next((s for s in self.steps if s.complete), None)
        previous = None
        for i, (step, ms) in enumerate(zip(self.steps, values_ms)):
            x = (left + right) / 2 if len(self.steps) == 1 else left + i * (right - left) / (len(self.steps) - 1)
            painter.setPen(ink)
            label = str(step.concurrency)
            painter.drawText(QPointF(x - painter.fontMetrics().horizontalAdvance(label) / 2, bottom + 16), label)
            if ms is None:
                previous = None
                continue
            point = QPointF(x, y(ms))
            color = QColor("#8be9fd")
            painter.setPen(QPen(color, 2))
            if previous is not None:
                painter.drawLine(previous, point)
            painter.setBrush(color)
            if step.over_slots or queued(step, baseline):
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(point, 4, 4)
            previous = point


class CapacityTab(QWidget):
    """Форма калькулятора, выбор прогона и ответ"""

    def __init__(self, parent=None):
        super().__init__(parent)
        # (подпись, прогон): свежий прогон первым, за ним история
        self.sources: List[Tuple[str, RunResult]] = []
        self.current_run: Optional[RunResult] = None

        layout = QVBoxLayout(self)

        explain = QLabel("Задайте нагрузку и время ответа. Для расчёта по своему стенду "
                         "включите тест «Ёмкость: лестница параллельности» на вкладке «Параметры».")
        explain.setObjectName("test_hint")
        explain.setWordWrap(True)
        layout.addWidget(explain)

        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Прогон:"))
        self.source_combo = QComboBox()
        self.source_combo.setMinimumWidth(220)
        self.source_combo.currentIndexChanged.connect(self.recalculate)
        source_row.addWidget(self.source_combo, 1)
        self.refresh_button = QPushButton("Обновить список")
        self.refresh_button.clicked.connect(self.refresh_sources)
        source_row.addWidget(self.refresh_button)
        estimate = QPushButton("Оценить GPU…")
        estimate.clicked.connect(self.open_estimate)
        source_row.addWidget(estimate)
        self.portal_button = QPushButton("По порталу…")
        self.portal_button.clicked.connect(self.compare_portal)
        source_row.addWidget(self.portal_button)
        layout.addLayout(source_row)

        form_group = QGroupBox("Терпение пользователя и нагрузка")
        form = QFormLayout(form_group)
        # Поля чисел по размеру содержимого: растянутые на всю ширину окна,
        # они читаются хуже и прячут подписи от значений
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)

        self.ttft_limit = self._double(0.1, 120.0, 2.0, " с", 1,
                                       "Сколько пользователь готов ждать первого символа "
                                       "ответа (по 95% запросов)")
        form.addRow("Первый символ не позже:", self.ttft_limit)
        self.response_limit = self._double(0.0, 600.0, 15.0, " с", 1,
                                           "Сколько готов ждать ответа целиком. Ноль — "
                                           "не задано, тогда порог задаёт скорость ниже")
        form.addRow("Ответ целиком не позже:", self.response_limit)
        self.min_user_tps = self._double(0.0, 500.0, 0.0, " ток/с", 0,
                                         "Минимальная скорость на пользователя — для "
                                         "стриминга, где важно успевать за чтением "
                                         "(человек читает 15–20 ток/с). Ноль — не задано")
        form.addRow("Скорость не ниже:", self.min_user_tps)
        self.response_tokens = self._int(16, 32768, 300, " ток.",
                                         "Типичная длина ответа")
        form.addRow("Длина ответа:", self.response_tokens)
        self.reasoning_share = self._int(0, 1000, 0, " %",
                                         "Сколько думающая модель пишет рассуждений сверх "
                                         "ответа: 100% — рассуждений столько же, сколько "
                                         "ответа. Их ждут теми же шагами")
        form.addRow("Рассуждения сверх ответа:", self.reasoning_share)
        self.prompt_tokens = self._int(1, 1_000_000, 1000, " ток.",
                                       "Типичная длина промпта — для проверки, влезает "
                                       "ли батч в KV-кэш")
        form.addRow("Длина промпта:", self.prompt_tokens)
        self.peak_rps = self._double(0.01, 100000.0, 1.0, " запр./с", 2,
                                     "Пиковая нагрузка: сколько запросов в секунду")
        form.addRow("Пиковая нагрузка:", self.peak_rps)
        self.headroom = self._double(1.0, 10.0, 1.5, " ×", 2,
                                     "Запас на пик: пиковую нагрузку обычно прикидывают "
                                     "плохо, по умолчанию — в полтора раза")
        form.addRow("Запас:", self.headroom)
        self.price = self._double(0.0, 1e7, 0.0, "", 2,
                                  "Цена реплики в час в любой валюте — калькулятор цен "
                                  "не знает. Ноль — не считать")
        form.addRow("Цена реплики в час:", self.price)
        layout.addWidget(form_group)

        self.verdict = QLabel("")
        self.verdict.setWordWrap(True)
        self.verdict.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(self.verdict)
        self.notes = QLabel("")
        self.notes.setObjectName("test_hint")
        self.notes.setWordWrap(True)
        layout.addWidget(self.notes)

        self.table = QTableWidget(0, len(STEP_COLUMNS))
        self.table.setHorizontalHeaderLabels(STEP_COLUMNS)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        for index in range(len(STEP_COLUMNS) - 1):
            header.setSectionResizeMode(index, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(len(STEP_COLUMNS) - 1, QHeaderView.ResizeMode.Stretch)
        views = QTabWidget()
        self.chart = CapacityChart()
        self.chart.setToolTip("Закрашенная точка — замер ITL, пустая — очередь или батч сверх слотов. "
                              "Разрыв линии означает, что на этой ступени нет измерения ITL.")
        views.addTab(self.chart, "График задержки")
        views.addTab(self.table, "Таблица ступеней")
        layout.addWidget(views, 1)

        self.refresh_sources()

    # --- Поля -----------------------------------------------------------------

    def _double(self, low, high, value, suffix, decimals, tip) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(low, high)
        box.setDecimals(decimals)
        box.setValue(value)
        box.setSuffix(suffix)
        box.setToolTip(tip)
        box.setMinimumWidth(140)
        box.valueChanged.connect(self.recalculate)
        return box

    def _int(self, low, high, value, suffix, tip) -> QSpinBox:
        box = QSpinBox()
        box.setRange(low, high)
        box.setValue(value)
        box.setSuffix(suffix)
        box.setToolTip(tip)
        box.setMinimumWidth(140)
        box.valueChanged.connect(self.recalculate)
        return box

    def open_estimate(self):
        index = self.source_combo.currentIndex()
        run = self.sources[index][1] if 0 <= index < len(self.sources) else self.current_run
        HardwareEstimateDialog(self.wish(), run, self).exec()

    def wish(self) -> CapacityInput:
        """Поля формы — входом калькулятора; ноль в необязательных — «не задано»"""
        return CapacityInput(
            ttft_limit_s=self.ttft_limit.value(),
            response_limit_s=self.response_limit.value() or None,
            min_user_tps=self.min_user_tps.value() or None,
            response_tokens=self.response_tokens.value(),
            reasoning_share=self.reasoning_share.value() / 100.0,
            prompt_tokens=self.prompt_tokens.value(),
            peak_rps=self.peak_rps.value(),
            headroom=self.headroom.value(),
            replica_price_hour=self.price.value() or None,
        )

    # --- Прогоны --------------------------------------------------------------

    def compare_portal(self):
        dialog = CapacityPortalDialog(self, self.window().api_manager, self.wish())
        dialog.exec()
        dialog.deleteLater()

    def set_current_run(self, run: Optional[RunResult]):
        """Свежий прогон из «Результатов»: он встаёт первым в список"""
        self.current_run = run
        self.refresh_sources()

    def refresh_sources(self):
        """Прогоны с лестницей: свежий и все из истории, новые первыми"""
        self.sources = []
        if self.current_run is not None and CapacityCurve.from_run(self.current_run):
            self.sources.append(("Текущий прогон (ещё не сохранён)", self.current_run))
        try:
            rows = db.list_runs()
        except Exception as e:  # база может быть ещё не создана
            logger.warning("История для калькулятора не прочиталась: %s", e)
            rows = []
        for row in rows:
            # Колонка ёмкости пустая — лестницы в прогоне не было, и поднимать
            # его JSON незачем
            if row.get("capacity_at_itl") is None and row.get("capacity_peak_tps") is None:
                continue
            run = db.run_result_of(row["id"])
            if run is None or CapacityCurve.from_run(run) is None:
                continue
            label = (f"№{row['id']} · {row.get('saved_at') or ''} · "
                     f"{row.get('model') or ''} · {row.get('inference') or ''}")
            self.sources.append((label, run))

        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        for label, _ in self.sources:
            self.source_combo.addItem(label)
        self.source_combo.blockSignals(False)
        self.recalculate()

    # --- Расчёт ---------------------------------------------------------------

    def recalculate(self, *_):
        """Пересчёт на каждое изменение поля: арифметика мгновенная"""
        index = self.source_combo.currentIndex()
        if index < 0 or index >= len(self.sources):
            self.verdict.setText("Нет прогона с лестницей параллельности")
            self.notes.setText("Включите тест «Ёмкость: лестница параллельности» "
                               "на «Параметрах» и запустите прогон.")
            self.table.setRowCount(0)
            self.chart.set_curve([], None)
            return
        _, run = self.sources[index]
        curve = CapacityCurve.from_run(run)
        plan = plan_capacity(curve, self.wish())

        verdict = plan.verdict
        if plan.cost_hour is not None:
            verdict += f". В час — {plan.cost_hour:,.2f}".replace(",", " ")
        self.verdict.setText(verdict)
        notes = list(plan.notes)
        if plan.itl_limit_s is not None:
            notes.insert(0, f"Допустимое время между токенами — "
                            f"{plan.itl_limit_s * 1000:.1f} мс"
                         + (f", запрос живёт {plan.request_seconds:.2f} с"
                            if plan.request_seconds else ""))
        self.notes.setText("\n".join(f"• {note}" for note in notes))
        self._fill_table(curve, plan)
        self.chart.set_curve(curve.steps, plan.itl_limit_s)

    def _fill_table(self, curve: CapacityCurve, plan):
        """Ступени кривой с отметкой, уложилась ли каждая в пороги"""
        steps = sorted(curve.steps, key=lambda s: s.concurrency)
        baseline = next((s for s in steps if s.complete), None)
        self.table.setRowCount(len(steps))
        for row, step in enumerate(steps):
            itl = step.itl_p95_per_token
            cells = (
                str(step.concurrency),
                _fmt(step.aggregate_tps, 1),
                _fmt(step.per_user_tps, 1),
                "не измерен (пачка)" if step.buffered else _fmt(
                    None if itl is None else itl * 1000, 1),
                _fmt(step.ttft_p95, 2),
                _step_state(step, baseline, plan),
            )
            for col, text in enumerate(cells):
                self.table.setItem(row, col, QTableWidgetItem(text))


def _fmt(value, digits: int) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _step_state(step, baseline, plan) -> str:
    """Что эта ступень значит для ответа калькулятора"""
    if step.over_slots:
        return "сверх слотов — очередь"
    if not step.complete:
        return f"не состоялись {step.failed} из {step.attempted}"
    if queued(step, baseline):
        return "очередь"
    if plan.itl_limit_s is None:
        return ""
    if plan.ttft_limit_s is not None and step.ttft_p95 is None:
        return "TTFT не измерен"
    if (plan.ttft_limit_s is not None and step.ttft_p95 is not None
            and step.ttft_p95 > plan.ttft_limit_s):
        return "первый символ позже порога"
    if step.buffered:
        return "ITL не измерен — пропускается"
    itl = step.itl_p95_per_token
    if itl is None:
        return "ITL не измерен"
    if itl > plan.itl_limit_s:
        return "медленнее порога"
    if plan.capacity and step.concurrency == plan.capacity:
        return "ёмкость реплики"
    return "укладывается"
