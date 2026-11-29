"""Настройка промпта и запуск теста классификации диалогов."""

import asyncio
import json
import logging
from pathlib import Path

from PyQt6.QtCore import QByteArray, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from app import windows_credentials
from app.decision_history import DecisionHistory
from core.router_benchmark import BACKENDS, RouterConfig, benchmark, format_level, parse_levels, write_report
from core.routing import DEFAULT_DATASET, PRESETS, STRATEGIES, load_prompt


logger = logging.getLogger(__name__)


class RouterWorker(QThread):
    progress = pyqtSignal(str)
    result = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, cfg, key):
        super().__init__()
        self.cfg = cfg
        self.key = key

    def run(self):
        try:
            result = asyncio.run(benchmark(self.cfg, self.key, self.progress.emit,
                                           self.isInterruptionRequested))
        except Exception as exc:
            self.error.emit(str(exc) or type(exc).__name__)
        else:
            self.result.emit(result)


class RouterTab(QWidget):
    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.worker = None
        self.report = None
        self.current_preset = None
        self.pages = QTabWidget()
        QVBoxLayout(self).addWidget(self.pages)
        launch = QWidget()
        self.pages.addTab(launch, "Запуск")
        self.history = DecisionHistory()
        self.pages.addTab(self.history, "Результаты")
        layout = QVBoxLayout(launch)
        self.controls = QWidget()
        form = QFormLayout(self.controls)
        layout.addWidget(self.controls)

        self.backend = QComboBox()
        self.backend.addItem("Локально", "llama.cpp")
        self.backend.addItem("Jev", "typesafe")
        backend_index = self.backend.findData(settings.value("routers/backend", "llama.cpp"))
        if backend_index >= 0:
            self.backend.setCurrentIndex(backend_index)
        self.current_backend = self.backend.currentData()
        self.endpoints = {name: settings.value(f"routers/{name}/endpoint", BACKENDS[name][1])
                          for name in ("llama.cpp", "typesafe")}
        self.keys = {name: self.load_key(name) for name in self.endpoints}
        self.model = QLineEdit(settings.value("routers/model", ""))
        self.quantization = QLineEdit(settings.value("routers/quantization", ""))
        self.quantization.setPlaceholderText("Авто или вручную, если квант неизвестен")
        self.endpoint = QLineEdit(self.endpoints[self.current_backend])
        self.key = QLineEdit(self.keys[self.current_backend])
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.endpoint.textEdited.connect(self.key.clear)
        form.addRow("Бэкенд", self.backend)
        form.addRow("Модель", self.model)
        form.addRow("Квантование", self.quantization)
        form.addRow("URL метода", self.endpoint)
        form.addRow("Ключ API", self.key)
        self.backend.currentIndexChanged.connect(self.set_backend)
        self.set_backend()

        self.dataset = QLineEdit(settings.value("routers/dataset", ""))
        self.dataset.setPlaceholderText("Встроенный dialogs.jsonl")
        browse = QPushButton("Открыть JSONL…")
        browse.clicked.connect(self.select_dataset)
        data_row = QHBoxLayout()
        data_row.addWidget(self.dataset)
        data_row.addWidget(browse)
        form.addRow("Датасет", data_row)

        self.strategy = QComboBox()
        self.strategy.addItems(STRATEGIES)
        self.last_n = QSpinBox()
        self.last_n.setRange(1, 10000)
        self.last_n.setValue(settings.value("routers/last_n", 8, type=int))
        self.last_n.setEnabled(False)
        self.strategy.currentTextChanged.connect(lambda s: self.last_n.setEnabled(s == "last_n"))
        self.strategy.setCurrentText(settings.value("routers/strategy", "full"))
        history = QHBoxLayout()
        history.addWidget(self.strategy)
        history.addWidget(QLabel("Окно, реплик"))
        history.addWidget(self.last_n)
        form.addRow("История диалога", history)

        self.levels = QLineEdit(settings.value("routers/levels", "1"))
        self.levels.setToolTip("Уровни параллельности через запятую, например 1,8,32")
        self.limit = QSpinBox()
        self.limit.setRange(0, 1000000)
        self.limit.setSpecialValueText("все")
        self.limit.setValue(settings.value("routers/limit", 0, type=int))
        self.warmup = QSpinBox()
        self.warmup.setRange(0, 10000)
        self.warmup.setValue(settings.value("routers/warmup", 10, type=int))
        load = QHBoxLayout()
        load.addWidget(self.levels)
        load.addWidget(QLabel("Лимит реплик"))
        load.addWidget(self.limit)
        load.addWidget(QLabel("Прогрев"))
        load.addWidget(self.warmup)
        form.addRow("Параллельность", load)

        self.preset = QComboBox()
        self.preset.addItems(PRESETS)
        self.preset.setCurrentText(settings.value("routers/preset", "frida"))
        self.instructions = QPlainTextEdit()
        self.criteria = QPlainTextEdit()
        tabs = QTabWidget()
        tabs.addTab(self.instructions, "Инструкция")
        tabs.addTab(self.criteria, "Ветки (JSON)")
        reset = QPushButton("Восстановить шаблон")
        reset.clicked.connect(self.reset_prompt)
        preset_row = QHBoxLayout()
        preset_row.addWidget(self.preset)
        preset_row.addWidget(reset)
        form.addRow("Шаблон промпта", preset_row)
        form.addRow(tabs)
        self.preset.currentTextChanged.connect(self.set_preset)
        self.set_preset(self.preset.currentText())

        buttons = QHBoxLayout()
        self.start = QPushButton("Запустить тест")
        self.stop = QPushButton("Остановить")
        self.save = QPushButton("Сохранить отчёт JSON…")
        self.stop.setEnabled(False)
        self.save.setEnabled(False)
        self.start.clicked.connect(self.run_test)
        self.stop.clicked.connect(self.stop_test)
        self.save.clicked.connect(self.export)
        for button in (self.start, self.stop, self.save):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        layout.addWidget(self.output)

    def set_backend(self):
        name = self.backend.currentData()
        if name != self.current_backend:
            self.endpoints[self.current_backend] = self.endpoint.text()
            self.keys[self.current_backend] = self.key.text()
            self.current_backend = name
            self.endpoint.setText(self.endpoints[name])
            self.key.setText(self.keys[name])
        self.model.setPlaceholderText("Определить по /v1/models" if name == "llama.cpp" else BACKENDS[name][0])
        self.endpoint.setToolTip("Адрес llama.cpp или vllm-sr, либо полный URL /v1/systemone"
                                 if name == "llama.cpp" else "")
        self.key.setPlaceholderText("TYPESAFE_API_KEY или ключ вручную" if name == "typesafe" else "Необязательно")

    def select_dataset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Размеченные диалоги", "", "JSON Lines (*.jsonl)")
        if path:
            self.dataset.setText(path)

    def save_prompt(self):
        if self.current_preset:
            group = f"routers/{self.current_preset}"
            self.settings.setValue(f"{group}/instructions", self.instructions.toPlainText())
            self.settings.setValue(f"{group}/criteria", self.criteria.toPlainText())
            self.settings.setValue("routers/preset", self.current_preset)

    def load_key(self, name):
        if windows_credentials.AVAILABLE:
            data = self.settings.value(f"routers/{name}/protected_key", QByteArray(), type=QByteArray)
            if data:
                try:
                    return windows_credentials.unprotect(bytes(data))
                except (OSError, UnicodeError):
                    logger.warning("Не удалось прочитать ключ Decision для %s", name)
        return ""

    def save_settings(self):
        self.save_prompt()
        self.endpoints[self.current_backend] = self.endpoint.text()
        self.keys[self.current_backend] = self.key.text()
        values = {
            "backend": self.current_backend, "model": self.model.text(),
            "quantization": self.quantization.text(), "dataset": self.dataset.text(),
            "strategy": self.strategy.currentText(), "last_n": self.last_n.value(),
            "levels": self.levels.text(), "limit": self.limit.value(), "warmup": self.warmup.value(),
        }
        for name, endpoint in self.endpoints.items():
            values[f"{name}/endpoint"] = endpoint
            if windows_credentials.AVAILABLE:
                setting = f"{name}/protected_key"
                key = self.keys[name]
                if key:
                    try:
                        values[setting] = QByteArray(windows_credentials.protect(key))
                    except OSError:
                        self.settings.remove(f"routers/{setting}")
                        logger.warning("Не удалось сохранить ключ Decision для %s", name)
                else:
                    self.settings.remove(f"routers/{setting}")
        for name, value in values.items():
            self.settings.setValue(f"routers/{name}", value)
        self.settings.sync()

    def set_preset(self, name):
        self.save_prompt()
        self.current_preset = name
        self.reset_prompt()
        group = f"routers/{name}"
        self.instructions.setPlainText(self.settings.value(f"{group}/instructions", self.instructions.toPlainText()))
        self.criteria.setPlainText(self.settings.value(f"{group}/criteria", self.criteria.toPlainText()))

    def reset_prompt(self):
        prompt = load_prompt(self.current_preset)
        self.instructions.setPlainText(prompt["instructions"])
        self.criteria.setPlainText(json.dumps(prompt["criteria"], ensure_ascii=False, indent=2))

    def run_test(self):
        try:
            prompt = dict(instructions=self.instructions.toPlainText(), criteria=json.loads(self.criteria.toPlainText()))
            dataset = self.dataset.text().strip()
            name = self.backend.currentData()
            model = self.model.text().strip() or BACKENDS[name][0]
            cfg = RouterConfig(name, model, self.endpoint.text().strip(),
                               self.current_preset, prompt, Path(dataset) if dataset else DEFAULT_DATASET,
                               self.strategy.currentText(), self.last_n.value(), parse_levels(self.levels.text()),
                               self.warmup.value(), self.limit.value() or None,
                               quantization=self.quantization.text())
            cfg.validate()
        except ValueError as exc:
            self.output.setPlainText(str(exc))
            return
        self.save_settings()
        self.output.clear()
        self.controls.setEnabled(False)
        self.start.setEnabled(False)
        self.save.setEnabled(False)
        self.stop.setEnabled(True)
        self.report = None
        self.worker = RouterWorker(cfg, self.key.text().strip())
        self.worker.progress.connect(self.output.appendPlainText)
        self.worker.result.connect(self.show_result)
        self.worker.error.connect(self.output.appendPlainText)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def show_result(self, report):
        self.report = report
        for level in report["runs"]:
            self.output.appendPlainText(format_level(level))
        if self.history.add_report(report):
            self.pages.setCurrentWidget(self.history)
        else:
            self.output.appendPlainText("История недоступна. Сохраните отчёт JSON.")

    def finished(self):
        self.controls.setEnabled(True)
        self.start.setEnabled(True)
        self.stop.setEnabled(False)
        self.save.setEnabled(self.report is not None)
        self.worker = None

    def stop_test(self):
        if self.worker:
            self.worker.requestInterruption()
            self.stop.setEnabled(False)
            self.output.appendPlainText("Остановка прогона…")

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Отчёт Decision", "decision-run.json", "JSON (*.json)")
        if path:
            try:
                write_report(Path(path), self.report)
            except OSError as exc:
                QMessageBox.warning(self, "Сохранение отчёта", str(exc))
