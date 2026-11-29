"""Проход от справочника и публичного HTTP GET до сравнения двух стендов в Qt."""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from app.capacity_portal import CapacityPortalDialog
from core.capacity import CapacityCurve, CapacityInput
from core.concurrency import ConcurrencyStep
from storage.portal import ApiDataManager


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/base-models/":
            rows = [{"id": 4, "name": "model"}, {"id": 7, "name": "empty"}]
        elif url.path == "/results/":
            params = parse_qs(url.query)
            assert params["include"] == ["capacity"]
            rows = []
            if params["base_model"] == ["4"]:
                for i, delay in enumerate((0.02, 0.16), start=1):
                    step = ConcurrencyStep(1, attempted=2, itl_p95=delay, ttft_p50=0.2, ttft_p95=0.3)
                    curve = CapacityCurve(steps=[step], replica_gpus=i, kv_capacity_tokens=10000)
                    rows.append({"id": i, "base_model": 4, "inference_display": "vLLM",
                                 "model_name_display": "model-q4", "methodology_version": 4,
                                 "gpu_configs": [{"count": i, "gpu_model_display": f"GPU {i}"}],
                                 "capacity_curve": curve.published()})
        else:
            self.send_error(404)
            return
        body = json.dumps(rows).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def wait_until(check):
    end = time.monotonic() + 5
    while not check() and time.monotonic() < end:
        QTest.qWait(20)
    assert check()


def main():
    app = QApplication([])
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        manager = ApiDataManager()
        manager.BASE_URL = f"http://127.0.0.1:{server.server_port}/"
        try:
            dialog = CapacityPortalDialog(None, manager, CapacityInput())
            wait_until(lambda: dialog.models.count() == 2)
            dialog.compare.click()
            wait_until(lambda: dialog.table.rowCount() == 2)
            assert "GPU 1" in dialog.table.item(0, 0).text()
            assert int(dialog.table.item(0, 4).text()) > 0
            assert dialog.table.item(1, 4).text() == "—"
            dialog.models.setCurrentIndex(1)
            assert dialog.table.rowCount() == 0
            dialog.compare.click()
            wait_until(dialog.compare.isEnabled)
            assert dialog.table.rowCount() == 0 and "0" in dialog.status.text()
            dialog.close()
            app.processEvents()
        finally:
            server.shutdown()
            thread.join()
    print("OK")


if __name__ == "__main__":
    main()
