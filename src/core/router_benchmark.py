"""Один прогон размеченных диалогов на каждом уровне параллельности."""

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import httpx

from core.environment import parse_quantization, quantization_from_name
from core.metrics import Stats
from core.routing import (DEFAULT_DATASET, PRESETS, STRATEGIES, load_cases,
                          route_request, validate_prompt)


BACKENDS = {
    "vllm": ("frida-decisions", "http://127.0.0.1:8001/pooling"),
    "llama.cpp": ("", "http://127.0.0.1:8080/v1/systemone"),
    "vllm-sr": ("", "http://127.0.0.1:8899/v1/systemone"),
    "typesafe": ("jev-latest", "https://api.typesafe.ai/v1/systemone"),
    "torch": ("ai-forever/FRIDA-Decisions", ""),
    "onnx": ("ai-forever/FRIDA-Decisions", ""),
    "chat": ("", "http://127.0.0.1:8000/v1/chat/completions"),
}
SYSTEMONE_LOCAL = ("llama.cpp", "vllm-sr")


@dataclass
class RouterConfig:
    backend: str
    model: str
    endpoint: str
    preset: str
    prompt: dict
    dataset: Path = DEFAULT_DATASET
    strategy: str = "full"
    last_n: int = 8
    levels: tuple[int, ...] = (1,)
    warmup: int = 10
    limit: int | None = None
    quantization: str = ""

    def validate(self):
        validate_prompt(self.prompt)
        if self.backend not in BACKENDS or (self.backend not in SYSTEMONE_LOCAL and not self.model.strip()):
            raise ValueError("Выберите бэкенд и укажите модель")
        if self.preset not in PRESETS or self.strategy not in STRATEGIES:
            raise ValueError("Неизвестный формат промпта или стратегия контекста")
        if BACKENDS[self.backend][1] and not self.request_url.startswith(("http://", "https://")):
            raise ValueError("Укажите полный HTTP(S) URL метода модели")
        if not self.levels or min(self.levels) < 1 or self.last_n < 1:
            raise ValueError("Параллельность и окно истории должны быть положительными")
        if self.warmup < 0 or (self.limit is not None and self.limit < 1):
            raise ValueError("Число прогревочных запросов ≥ 0, лимит реплик ≥ 1")

    @property
    def request_url(self) -> str:
        if self.backend not in SYSTEMONE_LOCAL:
            return self.endpoint
        try:
            url = httpx.URL(self.endpoint.strip())
        except httpx.InvalidURL as exc:
            raise ValueError("Укажите HTTP(S) адрес сервера Decision") from exc
        if url.scheme not in ("http", "https") or not url.host:
            raise ValueError("Укажите HTTP(S) адрес сервера Decision")
        path = url.path.rstrip("/")
        if not path.endswith(("/v1/systemone", "/v1/decisions")):
            path = f"{path}/systemone" if path.endswith("/v1") else f"{path}/v1/systemone"
        return str(url.copy_with(path=path, fragment=None))


def parse_levels(value: str) -> tuple[int, ...]:
    try:
        levels = tuple(int(x) for x in value.split(","))
        if min(levels) < 1:
            raise ValueError
        return levels
    except ValueError:
        raise ValueError("Укажите параллельность целыми числами через запятую, например 1,8,32") from None


def chat_payload(request, model):
    question = request["questions"]["route"]
    criteria = question["criteria"]

    def render(value):
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)

    options = "\n".join(f"- {key}: {render(value)}" for key, value in criteria.items())
    system = ("Ты — роутер диалогов интернет-магазина. " + question["instructions"]
              + "\n\nВетки:\n" + options + '\n\nОтветь JSON вида {"route": "<ветка>"} без пояснений.')
    schema = {"type": "object", "properties": {"route": {"type": "string", "enum": list(criteria)}},
              "required": ["route"]}
    return {"model": model, "messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": render(request["state"])}],
            "temperature": 0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "route", "schema": schema}}}


async def decision_json(client, method, url, **kwargs):
    try:
        response = await client.request(method, url, **kwargs)
    except httpx.RequestError as exc:
        detail = str(exc) or type(exc).__name__
        raise RuntimeError(f"Decision API {method} {url}: {detail}") from exc
    try:
        body = response.json()
    except ValueError:
        body = None
    if not response.is_success:
        error = body.get("error") if isinstance(body, dict) else None
        message = error.get("message") if isinstance(error, dict) else error
        detail = message or response.reason_phrase
        raise RuntimeError(f"Decision API {method} {url}: HTTP {response.status_code} · {detail}")
    if not isinstance(body, dict):
        raise ValueError(f"Decision API {method} {url}: ожидался JSON-объект")
    return body


async def local_model(client, endpoint, backend, requested):
    url = httpx.URL(endpoint)
    version_path = url.path.rsplit("/", 1)[0]
    suffix = "/systemone/models" if backend == "vllm-sr" else "/models"
    models_url = url.copy_with(path=version_path + suffix)
    try:
        body = await decision_json(client, "GET", models_url, timeout=2 if requested else 10)
    except (RuntimeError, ValueError):
        if requested:
            return backend, requested, ""
        raise

    if isinstance(body.get("data"), list) and (body["data"] or not isinstance(body.get("models"), list)):
        entries, field = body["data"], "id"
    elif isinstance(body.get("models"), list):
        entries, field = body["models"], "name"
        backend = "vllm-sr"
    elif requested:
        return backend, requested, ""
    else:
        raise ValueError(f"Decision API {models_url}: ожидался список моделей в поле data или models")

    models = {entry[field]: entry for entry in entries if isinstance(entry, dict)
              and isinstance(entry.get(field), str) and entry[field].strip()}
    if requested:
        info = models.get(requested, {})
        if backend == "vllm-sr" and models and not info:
            raise ValueError(f"Модель {requested!r} отсутствует на сервере. Доступны: {', '.join(models)}")
        model = requested
    elif len(models) == 1:
        model, info = next(iter(models.items()))
    else:
        choices = ", ".join(models) or "список пуст"
        raise ValueError(f"Укажите модель явно · {models_url} · {choices}")
    meta = info.get("meta")
    quantization = parse_quantization(meta.get("ftype")) if isinstance(meta, dict) else ""
    return backend, model, quantization


@asynccontextmanager
async def open_judge(cfg, api_key):
    if cfg.backend in ("torch", "onnx"):
        try:
            from frida_decisions import AsyncJudge
        except ImportError as exc:
            raise RuntimeError(f"Локальный бэкенд требует пакета frida-decisions[{cfg.backend}]") from exc
        options = {"device": "cuda"} if cfg.backend == "torch" else {"threads": 8}
        judge = AsyncJudge.from_pretrained(cfg.model, backend=cfg.backend, max_batch=32,
                                           state_max=512, **options)
        try:
            yield judge.judge, cfg.model, "", cfg.backend
        finally:
            await judge.close()
        return

    if cfg.backend == "typesafe":
        api_key = api_key or os.getenv("TYPESAFE_API_KEY")
        if not api_key:
            raise ValueError("Для TypeSafe введите ключ API или задайте TYPESAFE_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    limits = httpx.Limits(max_connections=max(cfg.levels), max_keepalive_connections=max(cfg.levels))
    timeout = httpx.Timeout(60, connect=5) if cfg.backend in SYSTEMONE_LOCAL else 60
    async with httpx.AsyncClient(headers=headers, timeout=timeout, limits=limits) as client:
        if cfg.backend in SYSTEMONE_LOCAL:
            endpoint = cfg.request_url
            backend, model, quantization = await local_model(client, endpoint, cfg.backend, cfg.model.strip())

            async def judge_decision(request):
                return await decision_json(client, "POST", endpoint, json={"model": model, **request})

            yield judge_decision, model, quantization, backend
            return

        async def judge(request):
            if cfg.backend == "chat":
                payload = chat_payload(request, cfg.model)
            elif cfg.backend == "vllm":
                payload = {"model": cfg.model, "data": request}
            else:
                payload = {"model": cfg.model, **request}
            for attempt in range(6):
                response = await client.post(cfg.endpoint, json=payload)
                if cfg.backend != "typesafe" or response.status_code not in (429, 529) or attempt == 5:
                    break
                await asyncio.sleep(0.5 * 2**attempt)
            response.raise_for_status()
            body = response.json()
            if cfg.backend == "chat":
                choice = json.loads(body["choices"][0]["message"]["content"])["route"]
                return {"answers": {"route": {"choice": choice}}, "usage": body.get("usage", {})}
            return body["data"] if cfg.backend == "vllm" else body
        yield judge, cfg.model, "", cfg.backend


def summary(rows, wall):
    ok = [r for r in rows if r["error"] is None]
    stats = Stats.of([r["latency_ms"] for r in ok])
    correct = sum(r["correct"] for r in ok)
    confusion = {}
    tokens = []
    truncations = []
    confidences = []
    for row in ok:
        counts = confusion.setdefault(row["expected"], {})
        counts[row["predicted"]] = counts.get(row["predicted"], 0) + 1
        usage = row["usage"]
        count = usage.get("input_tokens", usage.get("prompt_tokens"))
        if isinstance(count, int):
            tokens.append(count)
        if "state_truncated" in usage:
            truncations.append(bool(usage["state_truncated"]))
        confidence = row.get("confidence")
        if type(confidence) in (int, float) and 0 <= confidence <= 1:
            confidences.append(confidence)
    return {"requests": len(rows), "successful": len(ok), "errors": len(rows) - len(ok),
            "correct": correct, "accuracy": correct / len(ok) if ok else None,
            "wall_s": wall, "rps": len(ok) / wall if wall else 0,
            "latency_ms": {"min": stats.minimum, "mean": stats.mean, "p50": stats.median,
                           "p95": stats.p95, "max": stats.maximum} if ok else None,
            "input_tokens": sum(tokens) if ok and len(tokens) == len(ok) else None,
            "truncated": sum(truncations) if ok and len(truncations) == len(ok) else None,
            "mean_confidence": sum(confidences) / len(confidences) if confidences else None,
            "confusion": confusion, "items": rows}


async def predict(judge, request):
    response = await judge(request)
    answer = response["answers"]["route"]
    if answer["choice"] not in request["questions"]["route"]["criteria"]:
        raise ValueError(f"Неизвестная ветка в ответе: {answer['choice']!r}")
    usage = response.get("usage") or {}
    if not isinstance(usage, dict):
        raise ValueError("Поле usage в ответе должно быть объектом")
    return answer, usage


async def measure_level(judge, inputs, level, cancelled):
    # У каждого исполнителя один запрос в полёте. Выдача следующего индекса
    # идёт в одном event loop, сохранение по индексу удерживает порядок датасета.
    pending = iter(enumerate(inputs))
    rows = [None] * len(inputs)

    async def worker():
        for index, (case, request) in pending:
            if cancelled():
                return
            row = dict(id=case.id, expected=case.expected, drift=case.drift,
                       predicted=None, correct=None, error=None)
            start = time.perf_counter()
            try:
                answer, usage = await predict(judge, request)
                row.update(predicted=answer["choice"], correct=case.expected == answer["choice"],
                           confidence=answer.get("confidence"), usage=usage)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            row["latency_ms"] = (time.perf_counter() - start) * 1000
            rows[index] = row

    start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(min(level, len(inputs)))))
    if cancelled():
        raise InterruptedError("Прогон остановлен")
    return {"concurrency": level, **summary(rows, time.perf_counter() - start)}


async def benchmark(cfg: RouterConfig, api_key=None, progress=lambda message: None,
                    cancelled=lambda: False):
    cfg.validate()
    cases, digest = load_cases(cfg.dataset, cfg.prompt["criteria"])
    cases = cases[:cfg.limit]
    inputs = [(case, route_request(case, cfg.prompt, cfg.preset, cfg.strategy, cfg.last_n))
              for case in cases]
    levels = []
    started_at = datetime.now(timezone.utc).isoformat()
    progress("Подготовка модели и прогрев…")
    started = time.perf_counter()
    async with open_judge(cfg, api_key) as (judge, model, detected_quantization, backend):
        for _, request in inputs[:cfg.warmup]:
            if cancelled():
                raise InterruptedError("Прогон остановлен")
            await predict(judge, request)
        startup_s = time.perf_counter() - started
        for level in cfg.levels:
            progress(f"Параллельность {level} · {len(inputs)} реплик")
            levels.append(await measure_level(judge, inputs, level, cancelled))

    quantization = detected_quantization or quantization_from_name(model) or cfg.quantization.strip()
    return {"run_id": uuid4().hex, "started_at": started_at, "backend": backend, "model": model,
            "quantization": quantization,
            "endpoint": cfg.request_url, "preset": cfg.preset, "prompt": cfg.prompt,
            "strategy": cfg.strategy, "last_n": cfg.last_n, "dataset": cfg.dataset.name,
            "dataset_sha256": digest, "warmup": min(len(inputs), cfg.warmup),
            "startup_s": startup_s, "runs": levels}


def format_level(run):
    latency = run["latency_ms"]
    score = "—" if run["accuracy"] is None else f"{run['accuracy']:.1%}"
    percentiles = "—" if not latency else f"{latency['p50']:.1f} / {latency['p95']:.1f} мс"
    line = (f"{run['concurrency']} одновр. · точность {score} ({run['correct']}/{run['successful']})"
            f" · ошибок {run['errors']} · {run['rps']:.1f} запр/с · p50 / p95 {percentiles}")
    if run["errors"]:
        line += "\n" + next(r["error"] for r in run["items"] if r["error"])
    return line


def write_report(path, result):
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
