"""Проверка формата запросов, подсчёта ошибок и редактирования промпта в GUI."""

import asyncio
import json
import os
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PyQt6.QtCore import QEventLoop, QItemSelectionModel, QSettings, Qt, QTimer
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox, QTableWidget

from app import windows_credentials
from app.decision_history import HISTORY_COLUMNS
from app.router_tab import RouterTab
from core.router_benchmark import BACKENDS, RouterConfig, benchmark
from core.routing import DEFAULT_DATASET, load_cases, load_prompt, route_request
from storage import db, decision_runs


def main():
    prompt = load_prompt("jev")
    prompt["instructions"] = "Тестовая инструкция"
    prompt["criteria"]["greeting"] = "Изменённое описание"
    cases, _ = load_cases(DEFAULT_DATASET, prompt["criteria"])
    sample = cases[2]
    for strategy, roles in [("current_only", []), ("user_only", ["customer", "customer"]),
                            ("last_n", ["operator"])]:
        req = route_request(sample, prompt, "jev", strategy, 1)
        assert [m["speaker"] for m in req["state"].get("history", [])] == roles
    text = route_request(sample, prompt, "frida", "full", 8)["state"]
    assert text.startswith("Текущее сообщение клиента: " + sample.message)
    assert text.index(sample.history[-1]["content"]) < text.index(sample.history[0]["content"])

    original_client = httpx.AsyncClient
    for backend in ("vllm", "typesafe", "chat", "llama.cpp", "vllm-sr"):
        model, endpoint = BACKENDS[backend]
        cfg = RouterConfig(backend, model or "test", endpoint, "jev", prompt,
                           levels=(1, 2), limit=2, warmup=1, quantization="INT8")
        calls = []

        def reply(http_request):
            assert http_request.headers["Authorization"] == "Bearer test-key"
            if http_request.method == "GET":
                if backend == "llama.cpp":
                    assert http_request.url.path == "/v1/models"
                    return httpx.Response(200, json={"data": [{"id": cfg.model}], "models": [{"name": cfg.model}]})
                assert backend == "vllm-sr" and http_request.url.path == "/v1/systemone/models"
                return httpx.Response(200, json={"models": [{"name": cfg.model}]})
            assert http_request.method == "POST" and str(http_request.url) == endpoint
            body = json.loads(http_request.content)
            assert body["model"] == cfg.model
            calls.append(body)
            choice = "greeting" if len(calls) % 2 == 0 else "products"
            if len(calls) == 5:
                choice = "invalid"
            answer = {"answers": {"route": {"choice": choice}}, "usage": {"input_tokens": 7}}
            if backend == "chat":
                assert prompt["instructions"] in body["messages"][0]["content"]
                assert prompt["criteria"]["greeting"] in body["messages"][0]["content"]
                assert "current_message" in json.loads(body["messages"][1]["content"])
                answer = {"choices": [{"message": {"content": json.dumps({"route": choice})}}],
                          "usage": {"prompt_tokens": 7}}
            else:
                request = body["data"] if backend == "vllm" else body
                assert request["questions"]["route"] == {"type": "choice", **prompt}
                assert request["state"]["current_message"]
                if backend == "vllm":
                    answer = {"data": answer}
            return httpx.Response(200, json=answer)

        def client(**kwargs):
            return original_client(transport=httpx.MockTransport(reply), **kwargs)

        with patch("core.router_benchmark.httpx.AsyncClient", client):
            report = asyncio.run(benchmark(cfg, api_key="test-key"))
        first, second = report["runs"]
        assert len(calls) == 5 and first["accuracy"] == 1 and first["input_tokens"] == 14
        assert second["successful"] == 1 and second["errors"] == 1
        assert second["items"][1]["id"] == cases[1].id and second["items"][1]["error"]
        assert report["prompt"] == prompt and "test-key" not in json.dumps(report)
        assert report["backend"] == backend and report["quantization"] == "INT8"

    server = "http://127.0.0.1:9090"
    model_id = "ggml-org/vllm-d3-mini-GGUF:Q8_0"
    for address in (server, f"{server}/v1/", f"{server}/v1/systemone/"):
        cfg = RouterConfig("llama.cpp", "", address, "jev", prompt)
        assert cfg.request_url == f"{server}/v1/systemone"

    def decision_error(request):
        return httpx.Response(501, json={"error": {"message": "Decision model required"}})

    def error_client(**kwargs):
        return original_client(transport=httpx.MockTransport(decision_error), **kwargs)

    cfg = RouterConfig("llama.cpp", model_id, server, "jev", prompt, limit=1, warmup=0)
    with patch("core.router_benchmark.httpx.AsyncClient", error_client):
        error_report = asyncio.run(benchmark(cfg))
    error = error_report["runs"][0]["items"][0]["error"]
    assert f"POST {server}/v1/systemone" in error and "HTTP 501 · Decision model required" in error

    sr_model = "vllm-sr/d3-mini"
    sr_models = {"models": [{"name": sr_model, "card": {"api": "systemone", "id": sr_model}}]}

    def sr_reply(request):
        if request.method == "GET":
            assert request.url.path == "/v1/models"
            return httpx.Response(200, json=sr_models)
        assert request.url.path == "/v1/decisions" and json.loads(request.content)["model"] == sr_model
        return httpx.Response(200, json={"answers": {"route": {"choice": "greeting"}}})

    def sr_client(**kwargs):
        return original_client(transport=httpx.MockTransport(sr_reply), **kwargs)

    cfg = RouterConfig("llama.cpp", "", f"{server}/v1/decisions", "jev", prompt, limit=1, warmup=0)
    with patch("core.router_benchmark.httpx.AsyncClient", sr_client):
        report = asyncio.run(benchmark(cfg))
        assert report["backend"] == "vllm-sr" and report["model"] == sr_model
        assert report["runs"][0]["accuracy"] == 1
        cfg.model = model_id
        try:
            asyncio.run(benchmark(cfg))
        except ValueError as exc:
            assert sr_model in str(exc) and model_id in str(exc)
        else:
            raise AssertionError("Старый идентификатор модели должен быть отклонён")

    app = QApplication([])
    with tempfile.TemporaryDirectory() as folder, patch.object(db, "DB_FILE", Path(folder) / "test.db"):
        settings_path = str(Path(folder) / "test.ini")
        settings = QSettings(settings_path, QSettings.Format.IniFormat)
        tab = RouterTab(settings)
        assert [tab.backend.itemText(index) for index in range(tab.backend.count())] == ["Локально", "Jev"]
        assert (tab.model.text(), tab.endpoint.text()) == BACKENDS["llama.cpp"]
        tab.preset.setCurrentText("jev")
        tab.instructions.setPlainText(prompt["instructions"])
        tab.criteria.setPlainText(json.dumps(prompt["criteria"]))
        tab.preset.setCurrentText("frida")
        tab.preset.setCurrentText("jev")
        assert tab.instructions.toPlainText() == prompt["instructions"]
        tab.model.setText(model_id)
        tab.endpoint.setText(server)
        tab.backend.setCurrentText("Jev")
        assert (tab.model.text(), tab.endpoint.text()) == (model_id, BACKENDS["typesafe"][1])
        jev_url = "http://localhost:9091/v1/systemone"
        tab.endpoint.setText(jev_url)
        tab.backend.setCurrentText("Локально")
        assert (tab.model.text(), tab.endpoint.text()) == (model_id, server)
        tab.model.clear()
        tab.backend.setCurrentText("Jev")
        assert (tab.model.text(), tab.endpoint.text()) == ("", jev_url)
        tab.backend.setCurrentText("Локально")
        assert (tab.model.text(), tab.endpoint.text()) == ("", server)
        tab.limit.setValue(1)
        tab.levels.setText("1,5")
        tab.warmup.setValue(0)
        loop = QEventLoop()
        requests = []

        def gui_reply(request):
            requests.append((request.method, str(request.url)))
            assert "Authorization" not in request.headers
            if request.method == "GET":
                return httpx.Response(200, json={"data": [{"id": model_id}]})
            body = json.loads(request.content)
            assert body["model"] == model_id
            assert body["questions"]["route"] == {"type": "choice", **prompt}
            return httpx.Response(200, json={"answers": {"route": {"choice": "greeting", "confidence": 0.9}},
                                             "usage": {"input_tokens": 42}})

        def gui_client(**kwargs):
            return original_client(transport=httpx.MockTransport(gui_reply), **kwargs)

        with patch("core.router_benchmark.httpx.AsyncClient", gui_client):
            tab.start.click()
            tab.worker.finished.connect(loop.quit)
            QTimer.singleShot(10000, loop.quit)
            loop.exec()
        assert tab.report and tab.report["prompt"] == prompt, tab.output.toPlainText()
        assert requests == [("GET", f"{server}/v1/models"), ("POST", f"{server}/v1/systemone"),
                            ("POST", f"{server}/v1/systemone")]
        assert tab.report["model"] == model_id and tab.report["endpoint"] == f"{server}/v1/systemone"
        assert tab.report["quantization"] == "Q8_0"
        assert tab.save.isEnabled() and tab.report["runs"][0]["accuracy"] == 1
        assert tab.report["runs"][0]["input_tokens"] == 42
        assert tab.pages.currentWidget() is tab.history and tab.history.table.rowCount() == 2
        report = tab.report
        decision_runs.save(report)
        assert len(decision_runs.list_summaries()) == 1
        assert db.list_runs() == []
        tab.model.setText(model_id)
        tab.quantization.setText("Q4_K_M")
        tab.dataset.setText("D:/datasets/decision.jsonl")
        tab.strategy.setCurrentText("last_n")
        tab.last_n.setValue(3)
        tab.backend.setCurrentText("Jev")
        tab.key.setText("gui-test-key")
        tab.save_settings()
        assert "test-key" not in Path(settings_path).read_text(encoding="utf-8")
        tab.close()
        reopened = RouterTab(QSettings(settings_path, QSettings.Format.IniFormat))
        assert reopened.backend.currentText() == "Jev" and reopened.endpoint.text() == jev_url
        assert reopened.key.text() == ("gui-test-key" if windows_credentials.AVAILABLE else "")
        assert reopened.quantization.text() == "Q4_K_M" and reopened.dataset.text() == "D:/datasets/decision.jsonl"
        assert reopened.strategy.currentText() == "last_n" and reopened.last_n.isEnabled() and reopened.last_n.value() == 3
        assert reopened.levels.text() == "1,5" and reopened.warmup.value() == 0 and reopened.limit.value() == 1
        assert reopened.preset.currentText() == "jev" and reopened.instructions.toPlainText() == prompt["instructions"]
        reopened.backend.setCurrentText("Локально")
        assert reopened.endpoint.text() == server and reopened.model.text() == model_id
        table = reopened.history.table
        assert table.rowCount() == 2
        assert {table.item(row, 4).text() for row in range(2)} == {"1", "5"}
        assert table.item(0, 1).text() == "llama.cpp" and table.item(0, 3).text() == "Q8_0"
        assert reopened.history.selected_report()[0] == report

        history = reopened.history
        comparison = deepcopy(report)
        comparison.update(run_id="comparison-sample", backend="typesafe", model="jev-latest")
        faster = report["runs"][0]["rps"] + 100
        comparison["runs"][0]["rps"] = faster
        assert history.add_report(comparison) and table.rowCount() == 4
        table.sortItems(4, Qt.SortOrder.AscendingOrder)
        selected = [row for row in range(table.rowCount()) if table.item(row, 4).text() == "1"]
        table.clearSelection()
        flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
        for row in selected:
            table.selectionModel().select(table.model().index(row, 0), flags)
        assert history.compare_button.isEnabled() and not history.delete_button.isEnabled()

        opened = []

        def verify_comparison(dialog):
            compared = dialog.findChild(QTableWidget)
            assert compared.rowCount() == len(HISTORY_COLUMNS) and compared.columnCount() == 3
            jev = next(column for column in (1, 2) if "jev-latest" in compared.horizontalHeaderItem(column).text())
            rate = compared.item(HISTORY_COLUMNS.index("Запросов/с"), jev)
            assert rate.data(Qt.ItemDataRole.DisplayRole) == round(faster, 3) and rate.font().bold()
            opened.append(True)
            return 0

        with patch.object(QDialog, "exec", verify_comparison):
            history.compare_button.click()
        assert opened == [True]
        row = next(index for index in selected if table.item(index, 2).text() == "jev-latest")
        table.clearSelection()
        table.selectRow(row)
        assert history.delete_button.isEnabled() and not history.compare_button.isEnabled()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            history.delete_button.click()
        assert table.rowCount() == 4
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            history.delete_button.click()
        assert table.rowCount() == 2 and len(decision_runs.list_summaries()) == 1
        assert history.selected_report()[0] == report
        reopened.close()
        app.processEvents()
    print("OK")


if __name__ == "__main__":
    main()
