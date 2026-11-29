"""Расчёт для выбранного GPU по паспорту памяти и размерам модели."""

from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                             QDoubleSpinBox, QFormLayout, QLabel, QSpinBox, QVBoxLayout)

from core.gpu_specs import GPU_SPECS, GpuSpec, active_fraction, estimate_hardware, gpu_spec


class HardwareEstimateDialog(QDialog):
    def __init__(self, wish, run, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Оценка для неизмеренного оборудования")
        self.setMinimumWidth(500)
        env = run.environment if run else {}
        target = run.target if run else {}
        self.wish = wish
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.gpu = QComboBox()
        self.gpu.addItems([spec.name for spec in GPU_SPECS] + ["Другая карта"])
        cards = env.get("gpus") or []
        if cards:
            known = gpu_spec(cards[0].get("name"))
            if known:
                self.gpu.setCurrentText(known.name)
        form.addRow("Модель GPU", self.gpu)

        def field(label, value, maximum, decimals=0, minimum=0):
            box = QDoubleSpinBox() if decimals else QSpinBox()
            if decimals:
                box.setDecimals(decimals)
            box.setRange(minimum, maximum)
            box.setValue(value if decimals else int(value))
            form.addRow(label, box)
            return box

        self.vram = field("VRAM одной карты, ГиБ", 0, 4096, 1)
        self.bandwidth = field("Пропускная способность, ГБ/с", 0, 100000, 1)
        launch = target.get("launch_facts") or {}
        self.tp = field("Тензорный параллелизм (TP)", launch.get("tensor_parallel") or 1, 256, minimum=1)
        self.pp = field("Конвейерный параллелизм (PP)", launch.get("pipeline_parallel") or 1, 256, minimum=1)
        placement = env.get("engine_placement") or {}
        weights = sum((placement.get("buffers_mb") or {}).values()) / 1024
        model_size = (env.get("engine_props") or {}).get("model_size")
        if not weights and isinstance(model_size, (int, float)) and model_size > 0:
            weights = model_size / 2**30
        self.weights = field("Веса модели целиком, ГиБ", weights, 100000, 3)
        self.moe = QCheckBox("Смесь экспертов (MoE)")
        fraction = active_fraction(target.get("model") or "")
        self.moe.setChecked(fraction != 1)
        form.addRow(self.moe)
        self.active = field("Активные веса на токен, %", 100 * (fraction or 0), 100, 3)
        kv = env.get("engine_kv_cache") or {}
        self.kv = field("KV-кэш, байт на токен", kv.get("bytes_per_token") or 0, 100000000, 2)
        self.kv.setToolTip(kv.get("source") or "Размер K и V для всех слоёв в выбранном формате кэша")
        self.reserve = field("Резерв на движок на карту, ГиБ", 2, 4096, 2)
        self.ttft = field("Ожидаемый TTFT под нагрузкой, с", 0, 120, 3)
        self.result = QLabel()
        self.result.setWordWrap(True)
        layout.addWidget(self.result)
        self.gpu.currentIndexChanged.connect(self.select_gpu)
        self.moe.toggled.connect(self.update_estimate)
        for box in self.findChildren(QSpinBox) + self.findChildren(QDoubleSpinBox):
            box.valueChanged.connect(self.update_estimate)
        self.select_gpu()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def select_gpu(self):
        index = self.gpu.currentIndex()
        known = index < len(GPU_SPECS)
        self.vram.setEnabled(not known)
        self.bandwidth.setEnabled(not known)
        self.vram.setValue(GPU_SPECS[index].gib if known else 0)
        self.bandwidth.setValue(GPU_SPECS[index].gbps if known else 0)
        self.update_estimate()

    def update_estimate(self):
        self.active.setEnabled(self.moe.isChecked())
        if not self.vram.value() or not self.bandwidth.value():
            self.result.setText("Введите объём и пропускную способность памяти карты.")
            return
        gpu = GpuSpec(self.gpu.currentText(), self.vram.value(), self.bandwidth.value())
        fraction = (self.active.value() / 100 or None) if self.moe.isChecked() else 1
        self.result.setText(estimate_hardware(
            self.wish, gpu, self.tp.value(), self.pp.value(), self.weights.value(), self.kv.value(),
            self.reserve.value(), fraction, self.ttft.value()))
