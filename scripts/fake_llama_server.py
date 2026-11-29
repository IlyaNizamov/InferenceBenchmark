"""
Поддельный движок инференса: полигон для перебора конфигураций

Перебор конфигураций перезапускает процесс движка, читает его stdout и решает
по логу, засчитывать ли замер. Проверять это на живом GPU-сервере нельзя:
там работает боевой llama.cpp, и ронять его ради проверки лестницы сигналов
никто не будет. Поэтому здесь стоит заглушка на одной стандартной библиотеке,
которая умеет притворяться и исправной сборкой, и четырьмя видами сломанной.

Что она изображает:

- `/props`, `/v1/models` и `/v1/chat/completions` (потоком и без) — ровно те
  ответы, по которым сервис читает `n_ctx`, слоты и меряет скорость;
- строки лога `llama-server`: `n_slots`, `n_ctx_slot`, `slot print_timing`
  с таймингом префилла и все предупреждения из таблицы плана 08;
- разницу конфигураций из ручного исследования: `--split-mode layer` быстрее
  на префилле, `--split-mode tensor` — на генерации.

Аргументы намеренно похожи на аргументы llama-server: заглушка запускается
тем же перебором и из того же белого списка, что и настоящий движок,
и незнакомые флаги молча пропускает — как и он.

    python scripts/fake_llama_server.py --host 127.0.0.1 --port 8000 \
        --ctx-size 262144 --parallel 1 --split-mode layer
"""

import argparse
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


# Скорости по режиму раскладки. Числа взяты из расстановки ручного
# исследования, а не с потолка: раскладка по слоям выигрывала на префилле
# и проигрывала на генерации. Абсолютные значения завышены нарочно —
# заглушка не должна тратить минуты на лестницу длин
SPEEDS = {
    "layer": {"prefill_tps": 20000.0, "gen_tps": 40.0},
    "tensor": {"prefill_tps": 12000.0, "gen_tps": 60.0},
    "row": {"prefill_tps": 9000.0, "gen_tps": 45.0},
}

# Постоянные накладные расходы запроса: без них лестница длин выродилась бы
# в прямую через ноль, а разностная методика проверяет как раз свободный член
OVERHEAD_S = 0.02

# Цена батча: каждый соседний запрос в работе удлиняет шаг генерации на 15%.
# Так ведёт себя настоящий движок, упёршийся в вычисления: суммарная скорость
# растёт медленнее числа запросов, а скорость каждого падает. Без этого
# лестница параллельности на заглушке была бы прямой без полки
BATCH_COST = 0.15

# Строки поломок из таблицы плана. Ключ — значение флага `--break`
BREAKAGE = {
    "oom": "ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory",
    "pipeline": ("llama_context: compute buffer allocation failed, retrying "
                 "without pipeline parallelism"),
    "cpu-sampling": ("llama_context: backend sampling not supported with "
                     "SPLIT_MODE_TENSOR; using CPU"),
    "fit": "llama_model_load: failed to fit params to free device memory",
    "load-error": "llama_model_load: error loading model: unable to allocate backend buffer",
}


def log(text: str) -> None:
    """Строка в stdout немедленно: перебор читает трубу построчно"""
    print(text, flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    """Аргументы заглушки; незнакомые флаги пропускаются, как у llama-server"""
    parser = argparse.ArgumentParser(prog="fake-llama-server", add_help=False)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("-m", "--model", default="fake/Qwen3.8-27B-GGUF:UD-Q8_K_XL")
    parser.add_argument("--ctx-size", type=int, default=262144)
    # Слоты: именно этот флаг в исследовании оказался выставлен в 4 вместо 1,
    # и замер пришлось выбросить
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--split-mode", default="layer",
                        choices=sorted(SPEEDS))
    parser.add_argument("--break", dest="breakage", default="",
                        choices=[""] + sorted(BREAKAGE),
                        help="какую поломку изобразить в логе")
    parser.add_argument("--startup-delay-s", type=float, default=0.3,
                        help="сколько «загружать модель» до готовности")
    # Зависший процесс: не реагирует на мягкий сигнал и обязан быть добит
    # жёстким. Без этого VRAM не освободится, и следующая конфигурация
    # упадёт с OOM не по своей вине
    parser.add_argument("--ignore-signals", action="store_true")
    parser.add_argument("--build", default="b10446")
    # Изобразить vLLM: слотов в `/props` нет (там 404), зато `/metrics` отдаёт
    # очередь, справку о KV-кэше и счётчики спекуляции — ровно так ведёт себя
    # живой vLLM на 10.10.1.32. Нужно, чтобы лестница параллельности узнавала
    # слоты по очереди движка без GPU-сервера
    parser.add_argument("--vllm-metrics", action="store_true")
    known, unknown = parser.parse_known_args(argv)
    if unknown:
        log(f"main: незнакомые аргументы пропущены: {' '.join(unknown)}")
    return known


class State:
    """Общее состояние заглушки: как отвечать и с какой скоростью"""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.slots = max(1, args.parallel)
        # llama.cpp делит контекст между слотами и в `/props` показывает уже
        # поделённый: именно так четыре слота превращают 262144 в 65536
        self.ctx_per_slot = args.ctx_size // self.slots
        speeds = SPEEDS[args.split_mode]
        self.prefill_tps = speeds["prefill_tps"]
        self.gen_tps = speeds["gen_tps"]
        self.task = 0
        self._lock = threading.Lock()
        # Слоты: в работе не больше `--parallel` запросов, остальные ждут
        # в очереди, как у llama-server. Счётчик активных задаёт цену шага
        self.slot_gate = threading.BoundedSemaphore(self.slots)
        self.active = 0
        self.waiting = 0

    def step_s(self) -> float:
        """Время одного шага генерации при текущем числе запросов в работе"""
        return (1.0 + BATCH_COST * max(0, self.active - 1)) / self.gen_tps

    def next_task(self) -> int:
        """Номер задачи: он печатается в строках лога, как у llama-server"""
        with self._lock:
            self.task += 1
            return self.task


def tokens_of(messages) -> int:
    """
    Грубая оценка длины промпта в токенах

    Заглушке точность не нужна: важно, чтобы число росло вместе с длиной
    промпта — на этом строится лестница длин и проверка префилла.
    """
    chars = 0
    for message in messages or []:
        content = message.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    chars += len(str(part.get("text") or ""))
    return max(1, chars // 4)


class Handler(BaseHTTPRequestHandler):
    """Минимальный OpenAI-совместимый сервер поверх стандартной библиотеки"""

    protocol_version = "HTTP/1.1"
    state: State = None  # проставляется при запуске

    def log_message(self, fmt, *args):
        """Свой формат: строки должны быть похожи на лог llama-server"""
        log("srv  log_server_r: " + (fmt % args))

    # --- Ответы --------------------------------------------------------------

    def _json(self, payload, status: int = 200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        # Только латиница: заголовки HTTP кодируются latin-1, и кириллица
        # в них роняет обработчик — те же грабли, что с токеном в проекте
        self.send_header("Server", f"llama.cpp/{self.state.args.build}-fake")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 — имя задано BaseHTTPRequestHandler
        path = self.path.split("?", 1)[0]
        state = self.state
        if path == "/props" and state.args.vllm_metrics:
            self._json({"detail": "Not Found"}, status=404)
        elif path == "/props":
            self._json({
                "model_alias": state.args.model,
                "model_path": state.args.model,
                "build_info": state.args.build,
                "total_slots": state.slots,
                "chat_template_kwargs": {},
                "default_generation_settings": {"n_ctx": state.ctx_per_slot},
            })
        elif path == "/v1/models":
            self._json({"object": "list", "data": [{
                "id": state.args.model, "object": "model",
                "meta": {"n_ctx": state.ctx_per_slot},
            }]})
        elif path == "/health":
            self._json({"status": "ok"})
        elif path == "/metrics" and state.args.vllm_metrics:
            self._plain(self._vllm_metrics())
        elif path == "/metrics":
            # Проверенная сборка отдаёт здесь 501, и тесты обязаны это переживать
            self._json({"error": "metrics disabled"}, status=501)
        else:
            self._json({"error": "not found"}, status=404)

    def _vllm_metrics(self) -> str:
        """Метрики в формате vLLM — только те строки, что читает бенчмарк"""
        state = self.state
        labels = f'engine="0",model_name="{state.args.model}"'
        return "\n".join([
            "# HELP vllm:num_requests_running Number of requests in model execution batches.",
            "# TYPE vllm:num_requests_running gauge",
            f"vllm:num_requests_running{{{labels}}} {float(state.active)}",
            f"vllm:num_requests_waiting{{{labels}}} {float(state.waiting)}",
            ('vllm:cache_config_info{block_size="16",cache_dtype="fp8",'
             'enable_prefix_caching="True",engine="0",'
             f'kv_cache_max_concurrency="{state.slots * 0.75}",'
             f'kv_cache_size_tokens="{state.ctx_per_slot * state.slots}"}} 1.0'),
            f"vllm:spec_decode_num_drafts_total{{{labels}}} 0.0",
            f"vllm:spec_decode_num_draft_tokens_total{{{labels}}} 0.0",
            f"vllm:spec_decode_num_accepted_tokens_total{{{labels}}} 0.0",
            "",
        ])

    def _plain(self, body: str):
        """Ответ текстом Prometheus"""
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._json({"error": "not found"}, status=404)
            return

        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._json({"error": "bad json"}, status=400)
            return

        state = self.state
        task = state.next_task()

        with state._lock:
            state.waiting += 1
        with state.slot_gate:
            with state._lock:
                state.waiting -= 1
                state.active += 1
            try:
                self._process(task, body)
            finally:
                with state._lock:
                    state.active -= 1

    def _process(self, task: int, body):
        """Запрос, получивший слот: префилл, затем генерация"""
        state = self.state
        prompt_tokens = tokens_of(body.get("messages"))
        max_tokens = int(body.get("max_tokens") or 64)

        log(f"slot launch_slot_: id  0 | task {task} | processing task")
        # Движок в своих таймингах показывает только чтение промпта, без
        # постановки в очередь и разбора запроса. Разностная методика префилла
        # вычитает ту же постоянную составляющую — иначе сравнивать расчётное
        # число с логом было бы нельзя
        prompt_s = prompt_tokens / state.prefill_tps
        time.sleep(OVERHEAD_S + prompt_s)
        log(f"slot update_slots: id  0 | task {task} | prompt done, "
            f"n_past = {prompt_tokens}")

        if body.get("stream"):
            self._stream(task, prompt_tokens, prompt_s, max_tokens)
        else:
            self._complete(task, prompt_tokens, prompt_s, max_tokens)

    # --- Генерация -----------------------------------------------------------

    def _timings(self, prompt_tokens: int, prompt_s: float, completion: int,
                 decode_s: float):
        """Собственные тайминги движка — их читает `core.streaming`"""
        return {
            "prompt_n": prompt_tokens,
            "prompt_ms": prompt_s * 1000.0,
            "predicted_n": completion,
            "predicted_ms": decode_s * 1000.0,
        }

    def _print_timing(self, task: int, prompt_tokens: int, prompt_s: float):
        """
        Строка `slot print_timing` — независимая проверка расчётного префилла

        Ровно её ищет перебор в вырезке лога: число посчитано движком у себя,
        без сети и без клиента, и сравнивается с наклоном прямой на лестнице.
        """
        prompt_ms = prompt_s * 1000.0
        per_token = prompt_ms / max(1, prompt_tokens)
        tps = prompt_tokens / prompt_s if prompt_s > 0 else 0.0
        log(f"slot print_timing: id  0 | task {task} | prompt eval time = "
            f"{prompt_ms:8.2f} ms / {prompt_tokens:6d} tokens "
            f"({per_token:8.2f} ms per token, {tps:8.2f} tokens per second)")

    def _text(self, count: int) -> str:
        """Ответ заглушки: слова считаются токенами один к одному"""
        return " ".join(f"токен{i}" for i in range(count))

    def _complete(self, task: int, prompt_tokens: int, prompt_s: float,
                  max_tokens: int):
        """Обычный ответ: его ждут замеры через langchain"""
        completion = max(1, min(max_tokens, 24))
        decode_s = completion / self.state.gen_tps
        time.sleep(decode_s)
        self._print_timing(task, prompt_tokens, prompt_s)
        self._json({
            "id": f"chatcmpl-{task}",
            "object": "chat.completion",
            "model": self.state.args.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": self._text(completion)},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion,
                "total_tokens": prompt_tokens + completion,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            "timings": self._timings(prompt_tokens, prompt_s, completion, decode_s),
        })

    def _stream(self, task: int, prompt_tokens: int, prompt_s: float,
                max_tokens: int):
        """Потоковый ответ: по нему меряются TTFT, префилл и генерация"""
        completion = max(1, min(max_tokens, 24))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        started = time.perf_counter()
        for index in range(completion):
            chunk = {
                "id": f"chatcmpl-{task}",
                "object": "chat.completion.chunk",
                "model": self.state.args.model,
                "choices": [{"index": 0, "delta": {"content": f"токен{index} "}}],
            }
            self._send_event(chunk)
            time.sleep(self.state.step_s())
        decode_s = time.perf_counter() - started

        self._send_event({
            "id": f"chatcmpl-{task}",
            "object": "chat.completion.chunk",
            "model": self.state.args.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion,
                "total_tokens": prompt_tokens + completion,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            "timings": self._timings(prompt_tokens, prompt_s, completion, decode_s),
        })
        self._raw(b"data: [DONE]\n\n")
        self._raw(b"")
        self._print_timing(task, prompt_tokens, prompt_s)

    def _send_event(self, payload):
        """Одно событие SSE куском chunked-ответа"""
        self._raw(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                  .encode("utf-8"))

    def _raw(self, payload: bytes):
        """Кусок chunked-ответа; пустой кусок закрывает поток"""
        try:
            self.wfile.write(f"{len(payload):X}\r\n".encode("ascii"))
            self.wfile.write(payload)
            self.wfile.write(b"\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            # Клиент ушёл, не дочитав, — для замеров это норма
            pass


def print_startup(state: State) -> None:
    """Строки запуска — те самые, по которым сервис судит о сборке"""
    args = state.args
    log(f"build: 6291 ({args.build}) with cc (GCC) 13.2.0 for x86_64-linux-gnu")
    log(f"llama_model_loader: loaded meta data from {args.model}")
    log(f"llama_context: n_ctx = {args.ctx_size}, split mode = {args.split_mode}")

    if args.breakage:
        log(BREAKAGE[args.breakage])
    if args.breakage == "load-error":
        # Движок, не загрузивший модель, не слушает порт: сервис обязан
        # понять это по смерти процесса, а не ждать полный таймаут готовности
        log("main: exiting due to model loading error")
        raise SystemExit(1)

    time.sleep(max(0.0, args.startup_delay_s))
    log(f"srv    init: initializing slots, n_slots = {state.slots}")
    for slot in range(state.slots):
        log(f"slot         init: id {slot:2d} | task -1 | "
            f"new slot n_ctx_slot = {state.ctx_per_slot}")
    log(f"main: server is listening on http://{args.host}:{args.port} "
        "- starting the main loop")


def install_signal_traps() -> None:
    """
    Изображает зависший движок: мягкие сигналы игнорируются

    Настоящий llama-server так себя не ведёт, но зависший на выгрузке весов
    процесс — ведёт, и лестница остановки существует ровно ради него.
    """
    def ignore(signum, frame):
        log(f"main: получен сигнал {signum}, игнорирую — процесс завис")

    signal.signal(signal.SIGINT, ignore)
    if os.name == "nt":
        signal.signal(signal.SIGBREAK, ignore)
    else:
        signal.signal(signal.SIGTERM, ignore)


def main(argv=None) -> int:
    """Поднимает заглушку и держит её до сигнала"""
    args = parse_args(argv)
    state = State(args)
    Handler.state = state

    if args.ignore_signals:
        install_signal_traps()

    print_startup(state)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("main: остановка по Ctrl+C")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
