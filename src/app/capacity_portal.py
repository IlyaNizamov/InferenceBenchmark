"""Сравнение замеров одной базовой модели при заданной во вкладке «Подбор» нагрузке."""

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from core.capacity import CapacityCurve, plan_capacity


class _Reply(QObject):
    received = pyqtSignal(object, str)


class _Request(QRunnable):
    def __init__(self, fetch):
        super().__init__()
        self.fetch = fetch
        self.reply = _Reply()

    def run(self):
        try:
            rows = self.fetch()
        except Exception as exc:  # исключение из фонового потока возвращается в окно
            self.reply.received.emit([], str(exc))
        else:
            self.reply.received.emit(rows, "")


class CapacityPortalDialog(QDialog):
    def __init__(self, parent, manager, wish):
        super().__init__(parent)
        self.manager = manager
        self.wish = wish
        self.setWindowTitle("Подбор по замерам портала")
        self.resize(940, 500)
        layout = QVBoxLayout(self)
        itl = wish.itl_limit_s()
        envelope = QLabel(
            f"Пиковая нагрузка {wish.peak_rps:g} запр/с × {wish.headroom:g}, "
            f"промпт {wish.prompt_tokens} ток., генерация {wish.generated_tokens:g} ток., "
            f"первый токен до {wish.ttft_limit_s:g} с. "
            + (f"Допустимый ITL p95 {itl * 1000:g} мс." if itl else "Порог ITL не задан.")
        )
        envelope.setWordWrap(True)
        layout.addWidget(envelope)
        select = QHBoxLayout()
        select.addWidget(QLabel("Базовая модель"))
        self.models = QComboBox()
        select.addWidget(self.models, 1)
        self.compare = QPushButton("Сравнить стенды")
        select.addWidget(self.compare)
        layout.addLayout(select)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Прогон и карты", "Сборка и движок", "Методика / режим",
                                             "Реплик", "Всего карт", "Расчёт"])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)
        self.compare.clicked.connect(self.fetch)
        self.models.currentIndexChanged.connect(self.clear_results)
        self.load(manager.capacity_models, self.show_models)

    def load(self, fetch, finished):
        self.compare.setEnabled(False)
        self.models.setEnabled(False)
        self.status.setText("Загрузка с портала…")
        task = _Request(fetch)
        task.reply.received.connect(finished)
        QThreadPool.globalInstance().start(task)

    def show_models(self, rows, error):
        self.models.clear()
        for row in rows:
            if isinstance(row.get("name"), str) and row["name"] and type(row.get("id")) is int:
                self.models.addItem(row["name"], row["id"])
        self.models.setEnabled(self.models.count() > 0)
        self.compare.setEnabled(True)
        self.status.setText(error or ("Выберите модель для сравнения" if self.models.count()
                                      else "В справочнике портала пока нет базовых моделей"))
        self.compare.setText("Сравнить стенды" if self.models.count() else "Повторить загрузку")

    def clear_results(self):
        self.table.setRowCount(0)
        self.status.clear()

    def fetch(self):
        model = self.models.currentData()
        if model is None:
            self.load(self.manager.capacity_models, self.show_models)
            return
        self.clear_results()
        self.load(lambda: self.manager.capacity_results(model), self.show_results)

    def show_results(self, rows, error):
        self.compare.setEnabled(True)
        self.models.setEnabled(True)
        if error:
            self.status.setText(error)
            return
        model_id = self.models.currentData()
        for row in rows:
            if row.get("base_model") != model_id or not row.get("capacity_curve"):
                continue
            devices = row.get("gpu_configs")
            cards = ", ".join(f"{gpu['count']} × {gpu['gpu_model_display']}"
                              for gpu in (devices if isinstance(devices, list) else []) if isinstance(gpu, dict)
                              and gpu.get("count") and gpu.get("gpu_model_display"))
            build = " · ".join(str(row[key]) for key in ("model_name_display", "inference_display",
                                                        "inference_version_display", "quantization") if row.get(key))
            environment = row.get("environment") or {}
            kv = environment.get("engine_kv_cache") if isinstance(environment, dict) else None
            spec = environment.get("engine_spec_decode") if isinstance(environment, dict) else None
            if isinstance(kv, dict) and kv.get("dtype"):
                build += f" · KV {kv['dtype']}"
            if isinstance(spec, dict) and spec.get("enabled"):
                build += " · спекуляция"
            try:
                curve = CapacityCurve.from_published(row["capacity_curve"])
                plan = plan_capacity(curve, self.wish)
                replicas, gpus = plan.replicas, plan.gpus
                verdict = plan.verdict
                tooltip = "\n".join([verdict, *plan.notes])
            except (ValueError, TypeError, OverflowError) as exc:
                replicas = gpus = None
                tooltip = verdict = f"Некорректная кривая: {exc}"
            index = self.table.rowCount()
            self.table.insertRow(index)
            for col, value in enumerate((
                f"№{row.get('id', '—')} · {cards or 'GPU неизвестен'}", build,
                f"{row.get('methodology_version') or '—'} / {row.get('measure_mode') or '—'}",
                replicas, gpus, verdict,
            )):
                cell = QTableWidgetItem(str(value) if value is not None else "—")
                cell.setToolTip(tooltip)
                self.table.setItem(index, col, cell)
        self.table.resizeRowsToContents()
        self.status.setText(f"Прогонов с нагрузочной кривой: {self.table.rowCount()}")
