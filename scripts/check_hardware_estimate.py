"""Паспортный потолок, ограничения модели, UI и вывод рассчитанного потолка в отчёт."""

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PyQt6.QtWidgets import QApplication
from app.capacity_estimate import HardwareEstimateDialog
from core.capacity import CapacityInput
from core.gpu_specs import active_fraction, estimate_hardware, gpu_spec, report_ceiling, weight_step_seconds
from report.model import build_report
from report.webpage import render_page


gpu = gpu_spec("NVIDIA GeForce RTX 3090")
assert gpu.gbps == 936 and gpu.gib == 24
assert gpu_spec("NVIDIA GeForce RTX 5070 Ti").gbps == 896
for unknown in ("NVIDIA GeForce RTX 3090 Ti", "RTX 4090 Laptop GPU", "A100 80GB", "H100 NVL"):
    assert gpu_spec(unknown) is None
assert gpu_spec("NVIDIA A100-SXM4-80GB").gbps == 2039
assert active_fraction("Qwen3-30B-A3B-Q4") == 0.1
assert active_fraction("Qwen3-32B") == 1
assert active_fraction("Mixtral-8x7B") is None

shards = [(10e9, 1000), (10e9, 500)]
assert math.isclose(weight_step_seconds(shards, 1), 0.03)
assert math.isclose(weight_step_seconds(shards, 2), 0.02)
assert math.isclose(weight_step_seconds(shards, 2, 1e9, 100, 0.5), 0.015)
assert weight_step_seconds(shards, 1, 1e9) is None

env = {"gpus": [{"index": i, "name": gpu.name} for i in range(4)],
       "engine_props": {"model_size": 20e9}}
data = {"target": {"model": "dense", "launch_facts": {"replica_gpus": 2, "tensor_parallel": 2}},
        "environment": env}
ceiling, assumed = report_ceiling(data)
assert assumed and math.isclose(ceiling, gpu.gbps / 10)
env["gpus"][3]["name"] = "NVIDIA GeForce RTX 5070 Ti"
assert report_ceiling(data) is None
env["engine_placement"] = {"buffers_mb": {"CUDA0": 1024, "CPU_Mapped": 1024}}
env["hardware"] = {"memory": {"bandwidth": {"read_gbps": 50}}}
data["target"]["launch_facts"] = {}
ceiling, assumed = report_ceiling(data)
assert not assumed and math.isclose(ceiling, 1 / (2**30 / 1e9 * (1 / 936 + 1 / 50)))
page = render_page(build_report(data, metrics={"decode_tps": 25}))
assert "потолка decode" in page and "25.0 ток/с" in page
data["target"]["model"] = "Mixtral-8x7B"
assert report_ceiling(data) is None

wish = CapacityInput(peak_rps=10, ttft_limit_s=1)
assert "Теоретическая оценка" in estimate_hardware(wish, gpu, 2, 1, 20, 65536, 2, 1, 0.5)
assert "недостаточно VRAM" in estimate_hardware(wish, gpu, 1, 1, 25, 65536, 0, 1, 0.5)
assert "долю активных" in estimate_hardware(wish, gpu, 1, 1, 10, 65536, 0, None, 0.5)
assert "TTFT" in estimate_hardware(wish, gpu, 1, 1, 10, 65536, 0, 1, 2.0)
app = QApplication([])
dialog = HardwareEstimateDialog(wish, None)
dialog.weights.setValue(9)
dialog.kv.setValue(65536)
dialog.ttft.setValue(0.1)
assert "Теоретическая оценка" in dialog.result.text()
dialog.gpu.setCurrentText("Другая карта")
assert dialog.vram.isEnabled() and dialog.bandwidth.isEnabled()
dialog.vram.setValue(4)
dialog.bandwidth.setValue(700)
assert "недостаточно VRAM" in dialog.result.text()
print("OK")
