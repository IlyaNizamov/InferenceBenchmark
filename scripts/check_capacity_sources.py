"""Проверка источников KV без GPU: uv run --no-sync --with fastapi scripts/check_capacity_sources.py."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from core.engine_info import read_engine_info
from core.environment import Environment
from service.app import create_app
from service.auth import HEADER_NAME
from service.config import ServiceSettings
from service.engine_log import LogRing
from service.sweep import EngineConfig, SweepJob, SweepRequest, SweepRow, SweepRunner


# Фактический формат вывода ggml-org/llama.cpp из issues/21801 и discussions/22749.
SHARED = "llama_kv_cache: size = 5296.00 MiB (84736 cells, 16 layers, 4/1 seqs), K (f16): 2648.00 MiB, V (f16): 2648.00 MiB"
SEPARATE = "llama_kv_cache: size = 47616.00 MiB (98304 cells, 62 layers, 2/2 seqs), K (f16): 23808.00 MiB, V (f16): 23808.00 MiB"


def check_ollama():
    model_info = {"general.architecture": "llama", "llama.block_count": 32,
                  "llama.attention.head_count_kv": 8, "llama.attention.key_length": 128,
                  "llama.attention.value_length": 64, "llama.context_length": 131072}

    def show(url, *, json, timeout):
        assert url.endswith("/api/show") and json == {"model": "example"}
        response = Mock()
        response.json.return_value = {"model_info": model_info}
        return response

    with patch("core.engine_info.requests.Session", autospec=True) as session:
        session.return_value.headers = {}
        session.return_value.get.side_effect = requests.HTTPError("unknown endpoint")
        session.return_value.post.side_effect = show
        info = read_engine_info("http://localhost:11434/v1", model="example")
        assert info.context_limit == 131072
        assert info.kv_cache.bytes_per_token == 32 * 8 * (128 + 64) * 2
        assert info.kv_cache.capacity_tokens is None and "/api/show" in info.kv_cache.source
        assert session.return_value.post.call_count == 1
        quantized = read_engine_info("http://localhost:11434/v1", model="example", kv_dtype="q8_0")
        assert quantized.kv_cache.bytes_per_token == 32 * 8 * (128 + 64) * 34 / 32
        assert quantized.kv_cache.dtype == "q8_0"
        model_info["llama.ssm.state_size"] = 256
        info = read_engine_info("http://localhost:11434/v1", model="example")
        assert info.kv_cache is None


async def check_service():
    ring = LogRing(capacity=1)
    previous = ring.append(SHARED)
    ring.append(SHARED.replace("5296.00", "5..00"))
    assert ring.placement().kv_cache["capacity_tokens"] == 84736
    ring.append(SEPARATE)
    ring.append("completed")
    assert ring.tail(1)[0].text == "completed"
    expected = ring.placement(previous.index).kv_cache
    assert expected["capacity_tokens"] == 98304 * 2
    assert expected["bytes_per_token"] == 47616 * 2**20 / (98304 * 2)
    assert expected["dtype"] == "f16" and expected["source"]
    # Два отдельных кэша в одном запуске (например, MTP) имеют разную геометрию.
    assert not ring.placement().kv_cache

    settings = ServiceSettings(engine_url="http://localhost:8045", model="example", token="capacity-test-key")
    app = create_app(settings)
    process = SimpleNamespace(log_index_at_start=previous.index, pid=1, alive=True)
    controller = SimpleNamespace(log=ring, process=process, owns_engine=True, config_id="example")
    app.state.engine = controller
    snapshot = Environment(engine_kind="llama.cpp")
    received = []

    def start(config, before, after):
        received.append(before())
        return SimpleNamespace(run_id="example", status="running")

    with (patch("service.app.collect_environment", return_value=snapshot),
          patch("service.app.PcieLinkWatcher"),
          patch.object(app.state.jobs, "start", start)):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://service",
                                     headers={HEADER_NAME: settings.token}) as client:
            env = await client.get("/env")
            assert env.status_code == 200, env.text
            assert env.json()["engine_kv_cache"] == expected
            run = await client.post("/run", json={"tests": ["concurrency"]})
            assert run.status_code == 202, run.text
            assert received[-1]["engine_kv_cache"] == expected
            snapshot.engine_kind = "vLLM"
            env = await client.get("/env")
            assert not env.json()["engine_kv_cache"]

    snapshot.engine_kind = "llama.cpp"
    config = EngineConfig(id="example", args=[])
    request = SweepRequest(configs=[config.id], tests=["concurrency"], confirm_restart=True)
    row = SweepRow(config_id=config.id)
    job = SweepJob("test", request, [config])
    with (patch("service.sweep.collect_environment", return_value=snapshot),
          patch("service.sweep.run_benchmark_safe", return_value=(Mock(flat_metrics=lambda: {}), "")) as benchmark):
        SweepRunner(controller, settings)._measure(job, config, row)
    assert row.environment["engine_kv_cache"] == expected
    assert benchmark.call_args.args[2]["engine_kv_cache"] == expected


if __name__ == "__main__":
    check_ollama()
    asyncio.run(check_service())
    print("OK: Ollama /api/show, llama.cpp streams, /env, /run, sweep")
