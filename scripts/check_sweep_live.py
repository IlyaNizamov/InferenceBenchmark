"""
Проверка перебора конфигураций живьём — на заглушке движка, а не на GPU

Здесь поднимается настоящий сервис, к нему ходят настоящие HTTP-запросы,
а вместо llama-server перебор запускает `scripts/fake_llama_server.py`.
Заглушка нужна не для удобства: на GPU-сервере крутится боевой движок,
и перезапускать его ради проверки лестницы сигналов нельзя.

Что проверяется:

1. Без `--allow-engine-control` эндпоинтов перебора нет: `/sweep/configs`
   отвечает 404, и в схеме OpenAPI их тоже нет. С флагом — есть.
2. С `--engine-log-file` сервис читает лог движка, поднятого руками:
   раскладка весов по картам и ОЗУ снимается с чужого процесса, а право
   его запускать при этом не появляется. Обнуление файла при перезапуске
   движка переживается — иначе лог замолчал бы навсегда.
3. Перебор из четырёх конфигураций: две исправные, одна поднимается
   с четырьмя слотами вместо одного, одна не стартует вовсе. В таблицу
   попадают только исправные, остальные помечены с причинами.
4. Зависшая конфигурация, игнорирующая мягкий сигнал, добивается
   эскалацией — иначе она не отдала бы VRAM.

Зависимости сервиса (FastAPI, uvicorn) живут в PEP 723-заголовке
`service/serve.py`, поэтому сервис поднимается через `uv run`, а этот скрипт
обходится тем, что есть в `.venv`:

    .venv/Scripts/python.exe scripts/check_sweep_live.py
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import requests  # noqa: E402

HEADER = "X-Benchmark-Token"
# Токен уезжает в заголовок, а заголовки кодируются latin-1: кириллица в нём
# роняет requests ещё до запроса — грабли, на которые в проекте уже наступали
TOKEN = "sweep-live-check-token-2026"

MODEL = "fake/Qwen3.8-27B-GGUF:UD-Q8_K_XL"
CTX = 262144


def free_port() -> int:
    """Свободный порт: два прогона проверки не должны драться за один"""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def kill_tree(pid: int) -> None:
    """Убивает процесс вместе с потомками: `uv run` — это обёртка над python"""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                       capture_output=True)
    else:
        import signal
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


class Service:
    """Сервис, поднятый через `uv run`, и запросы к нему"""

    def __init__(self, port: int, engine_port: int, extra_args=()):
        self.port = port
        self.engine_port = engine_port
        self.extra_args = list(extra_args)
        self.process = None

    def start(self):
        env = dict(os.environ)
        env["BENCHMARK_TOKEN"] = TOKEN
        env["PYTHONIOENCODING"] = "utf-8"
        command = [
            "uv", "run", str(ROOT / "service" / "serve.py"),
            "--port", str(self.port),
            "--engine", f"http://127.0.0.1:{self.engine_port}/v1",
            # Имя модели задаётся руками: движка ещё нет, спросить его не у кого —
            # перебор поднимет движок сам
            "--model", MODEL,
            "--log-level", "warning",
            *self.extra_args,
        ]
        extra = {}
        if os.name == "nt":
            extra["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            extra["start_new_session"] = True
        self.process = subprocess.Popen(command, env=env, cwd=str(ROOT), **extra)
        self.wait_ready()

    def wait_ready(self, timeout: float = 90.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                resp = self.get("/health")
                if resp.status_code == 200:
                    return
            except requests.RequestException:
                pass
            if self.process.poll() is not None:
                raise SystemExit(f"сервис не поднялся, код {self.process.returncode}")
            time.sleep(0.5)
        raise SystemExit("сервис не ответил на /health за отведённое время")

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def get(self, path: str, **kwargs):
        return requests.get(self.url(path), headers={HEADER: TOKEN}, timeout=30,
                            **kwargs)

    def post(self, path: str, payload):
        return requests.post(self.url(path), headers={HEADER: TOKEN},
                             json=payload, timeout=30)

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            kill_tree(self.process.pid)
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass


def write_whitelist(folder: str, engine_port: int) -> str:
    """
    Белый список для заглушки: те же поля, что были бы у настоящего движка

    Двоичный файл здесь — интерпретатор, а первый общий аргумент — заглушка.
    Для сервиса это ничем не отличается от `llama-server`: он запускает
    список аргументов из файла и никогда не собирает его из запроса.
    """
    path = os.path.join(folder, "engine_configs.yaml")
    body = {
        "engine": "llama.cpp",
        "binary": str(Path(sys.executable).resolve()),
        "common_args": [
            str(ROOT / "scripts" / "fake_llama_server.py"),
            "--host", "127.0.0.1",
            "--port", str(engine_port),
            "-m", MODEL,
            "--ctx-size", str(CTX),
        ],
        "expect": {"n_slots": 1, "n_ctx": CTX},
        "baseline": "layer-ub512",
        "log_dir": os.path.join(folder, "logs"),
        "log_lines": 500,
        "ready_timeout_s": 30,
        "stop_grace_s": 2,
        # На машине с дисплеем сотни мегабайт VRAM держит рабочий стол:
        # с боевыми значениями проверка ждала бы освобождения впустую
        "vram_free_mb": 60000,
        "vram_timeout_s": 5,
        "configs": [
            {"id": "layer-ub512", "title": "«по слоям, ubatch 512»",
             "args": ["--split-mode", "layer", "--ubatch-size", "512"]},
            {"id": "tensor-ub1024", "title": "«по тензорам, ubatch 1024»",
             "args": ["--split-mode", "tensor", "--ubatch-size", "1024"]},
            {"id": "four-slots", "title": "«сломанный скрипт запуска: 4 слота»",
             "args": ["--split-mode", "layer", "--parallel", "4"]},
            {"id": "wont-start", "title": "«модель не загружается»",
             "args": ["--split-mode", "layer", "--break", "load-error"]},
            {"id": "hung", "title": "«зависает на остановке»",
             "args": ["--split-mode", "layer", "--ignore-signals"]},
        ],
    }
    import yaml
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(body, f, allow_unicode=True, sort_keys=False)
    if os.name == "posix":
        os.chmod(path, 0o600)
    return path


def head(title: str):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def run_sweep(service: Service, configs, tests, extra=None) -> dict:
    """Запускает перебор и ждёт его конца, показывая прогресс"""
    payload = {
        "configs": configs,
        "tests": tests,
        "runs": 1,
        "parallel": 2,
        "long_tokens": 32,
        "expected_context": CTX,
        "confirm_restart": True,
    }
    payload.update(extra or {})
    started = service.post("/sweep", payload)
    print(f"POST /sweep → {started.status_code} "
          f"{json.dumps(started.json(), ensure_ascii=False)}")
    started.raise_for_status()
    sweep_id = started.json()["sweep_id"]

    seen = 0
    while True:
        state = service.get(f"/sweep/{sweep_id}", params={"after": seen}).json()
        for event in state.get("progress") or []:
            seen = event["index"]
            print(f"  [{event['time']}] {event['message']}")
        if state["status"] != "running":
            return state
        time.sleep(1.0)


def show_table(state: dict):
    """Печатает сводную таблицу так, как её прочитал бы человек"""
    summary = state["summary"]
    keys = [metric["key"] for metric in summary["metrics"]]
    titles = {metric["key"]: metric["title"] for metric in summary["metrics"]}

    print()
    print("Сводная таблица (только валидные конфигурации):")
    width = max([len(entry["config_id"]) for entry in summary["rows"]] or [12])
    header = "  " + "конфигурация".ljust(width) + "".join(
        f" | {titles[key][:26]:>26}" for key in keys)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for entry in summary["rows"]:
        cells = []
        for key in keys:
            value = entry["values"].get(key)
            cells.append(f" | {value:>26.2f}" if isinstance(value, (int, float))
                         else f" | {'—':>26}")
        print("  " + entry["config_id"].ljust(width) + "".join(cells))
    print()
    for key in keys:
        if key in summary["best"]:
            print(f"  Лучшая по «{titles[key]}»: {summary['best'][key]}")

    print()
    print("Невалидные конфигурации:")
    for entry in summary["invalid"]:
        print(f"  {entry['config_id']}:")
        for reason in entry["reasons"]:
            print(f"      — {reason}")

    print()
    print("Подробности по строкам:")
    for row in state["rows"]:
        print(f"  {row['config_id']}: валидна={row['valid']}, "
              f"статус={row['status'] or '—'}, аргументы={row['args']}")
        print(f"      движок: {json.dumps(row['engine'], ensure_ascii=False)}")
        if row["warnings"]:
            for warning in row["warnings"]:
                mark = "БЛОКИРУЕТ" if warning["blocking"] else "справочно"
                print(f"      лог [{mark}] {warning['kind']}: {warning['line']}")
        if row["prompt_eval"]:
            print(f"      prompt eval time из лога: {len(row['prompt_eval'])} строк, "
                  f"медиана {row['prompt_eval_tps']:.0f} ток/сек "
                  f"(расчётный префилл "
                  f"{row['metrics'].get('prefill_tps') or row['dropped_metrics'].get('prefill_tps')})")
        if row["dropped_metrics"]:
            print(f"      отброшенные числа: "
                  f"{json.dumps({k: v for k, v in row['dropped_metrics'].items() if v is not None}, ensure_ascii=False)}")
        if row["stop_report"]:
            print(f"      остановка предыдущего движка: "
                  f"{row['stop_report']['steps']}, VRAM: {row['stop_report']['vram_note']}")
        print(f"      вырезка лога за прогон: {len(row['log_excerpt'])} строк, "
              f"первая — {row['log_excerpt'][0][:70] if row['log_excerpt'] else '—'}")


def engine_pid(service: Service):
    """Номер процесса движка, если его поднял сервис"""
    resp = service.get("/engine/log", params={"lines": 1})
    if resp.status_code != 200:
        return None
    return resp.json().get("pid")


def write_engine_log(path: str, lines, truncate: bool = False) -> None:
    """
    Пишет строки в файл лога так же, как это делает движок

    Дозапись с немедленным сбросом: `common_log` в llama.cpp делает `fflush`
    на каждой строке, и сервис обязан видеть их сразу, а не после закрытия
    файла. Режим `truncate` — это перезапуск движка: файл открывается
    заново через `fopen(path, "w")` и обнуляется.
    """
    with open(path, "w" if truncate else "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
        f.flush()


def wait_placement(service: Service, want_hybrid: bool = True,
                   timeout: float = 20.0) -> dict:
    """
    Ждёт, пока сервис дочитает файл и соберёт раскладку

    Тейлер опрашивает файл раз в секунду, поэтому ожидание тут обязательно:
    сразу после записи раскладки ещё нет, и это не поломка.
    """
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        resp = service.get("/engine/placement")
        if resp.status_code == 200:
            last = resp.json()
            if last.get("known") and last.get("hybrid") is want_hybrid:
                return last
        time.sleep(0.5)
    raise SystemExit(f"сервис не собрал раскладку за отведённое время: {last}")


def main() -> int:
    if shutil.which("uv") is None:
        print("uv не найден: сервис поднимается только им — зависимости "
              "объявлены в PEP 723-заголовке serve.py")
        return 2

    folder = tempfile.mkdtemp(prefix="sweep-check-")
    engine_port = free_port()
    configs_path = write_whitelist(folder, engine_port)
    print(f"Белый список: {configs_path}")
    print(f"Движок (заглушка) будет слушать 127.0.0.1:{engine_port}")

    # --- 1. Без флага ---------------------------------------------------------
    head("1. Сервис БЕЗ --allow-engine-control: эндпоинтов перебора нет")
    plain = Service(free_port(), engine_port)
    plain.start()
    try:
        # Скорость ОЗУ меряется при старте, до приёма запросов: к моменту,
        # когда сервис ответил на /health, число уже должно быть
        health = plain.get("/health").json()
        bandwidth = health.get("memory_bandwidth") or {}
        print(f"GET /health → скорость ОЗУ: {bandwidth.get('title') or 'не измерена'}")
        assert bandwidth.get("copy_gbps"), \
            "сервис обязан померить память при старте, а не при первом прогоне"
        assert bandwidth["threads"] * bandwidth["buffer_mb"] * 2 <= 4096, \
            "замер не имеет права занять больше бюджета: рядом стоит движок"
        print("Вывод: замер сделан один раз при старте и поедет в каждый прогон")

        resp = plain.get("/sweep/configs")
        print(f"GET /sweep/configs → {resp.status_code} {resp.text.strip()[:120]}")
        assert resp.status_code == 404, resp.status_code

        for path in ("/engine/log", "/engine/warnings"):
            other = plain.get(path)
            print(f"GET {path} → {other.status_code} {other.text.strip()[:80]}")
            assert other.status_code == 404, other.status_code

        schema = plain.get("/openapi.json").json()
        paths = sorted(schema["paths"])
        print(f"GET /openapi.json → пути: {paths}")
        assert not any(path.startswith("/sweep") or path.startswith("/engine")
                       for path in paths), paths
        print("Вывод: без флага эндпоинты не «отвечают 403», а отсутствуют "
              "и в схеме, и по своим путям")
    finally:
        plain.stop()

    # --- 2. Лог движка, поднятого руками --------------------------------------
    head("2. Сервис С --engine-log-file: движок поднят руками, лог из файла")
    log_path = os.path.join(folder, "engine.log")
    tailing = Service(free_port(), engine_port, ["--engine-log-file", log_path])
    tailing.start()
    try:
        schema = tailing.get("/openapi.json").json()
        paths = sorted(schema["paths"])
        print(f"GET /openapi.json → пути: {paths}")
        assert "/engine/placement" in paths and "/engine/log" in paths, paths
        assert not any(path.startswith("/sweep") for path in paths), paths
        print("Вывод: чтение лога появилось, право запускать движок — нет: "
              "это разные ключи и разные права")

        health = tailing.get("/health").json()
        print(f"GET /health → источники лога: {health['engine_log']}")
        assert health["engine_log"] == ["file"], health["engine_log"]

        resp = tailing.get("/engine/placement")
        print(f"GET /engine/placement (файла ещё нет) → {resp.status_code} "
              f"{json.dumps(resp.json()['detail'], ensure_ascii=False)[:160]}")
        assert resp.status_code == 409, resp.status_code

        # Ровно то, что печатает llama-server при загрузке гибридного MoE:
        # `-ngl 999` вместе с переносом экспертов в ОЗУ
        write_engine_log(log_path, [
            "build: 10446 (abc1234) with cc (GCC) 15.2.0 for x86_64-linux-gnu",
            "load_tensors: offloading 48 repeating layers to GPU",
            "load_tensors: offloaded 49/49 layers to GPU",
            "load_tensors:        CUDA0 model buffer size =  9216.00 MiB",
            "load_tensors:   CPU_Mapped model buffer size = 27648.00 MiB",
            "srv    init: initializing slots, n_slots = 4",
        ])
        placement = wait_placement(tailing)
        print(f"GET /engine/placement → {json.dumps(placement, ensure_ascii=False)}")
        assert placement["layers_offloaded"] == 49, placement
        assert placement["hybrid"] is True, placement
        assert abs(placement["gpu_share"] - 0.25) < 1e-6, placement
        print("Вывод: " + placement["summary"])

        warnings = tailing.get("/engine/warnings").json()
        kinds = [w["kind"] for w in warnings["blocking"]]
        print(f"GET /engine/warnings → блокирующие: {kinds}")
        assert kinds == ["slots"], warnings
        print("Вывод: четыре слота вместо одного видны сервису и у чужого "
              "движка — по тому же логу")

        head("3. Движок перезапустили: файл лога обнулён")
        # `llama.cpp` открывает файл лога через `fopen(path, "w")`: перезапуск
        # движка стирает файл, и тейлер обязан это пережить
        write_engine_log(log_path, [
            "load_tensors: offloaded 49/49 layers to GPU",
            "load_tensors:        CUDA0 model buffer size = 36864.00 MiB",
            "load_tensors:   CPU_Mapped model buffer size =   210.00 MiB",
            "srv    init: initializing slots, n_slots = 1",
        ], truncate=True)
        placement = wait_placement(tailing, want_hybrid=False)
        print(f"GET /engine/placement → {json.dumps(placement, ensure_ascii=False)}")
        assert placement["hybrid"] is False, placement
        assert placement["buffers_mb"]["CUDA0"] == 36864.0, placement
        warnings = tailing.get("/engine/warnings").json()
        assert warnings["blocking"] == [], warnings
        print("Вывод: обнулённый файл прочитан заново, раскладка и "
              "предупреждения взяты от нового запуска, а не от прошлого")
    finally:
        tailing.stop()

    # --- 4. С флагом ----------------------------------------------------------
    head("4. Сервис С --allow-engine-control: эндпоинты есть")
    service = Service(free_port(), engine_port,
                      ["--allow-engine-control", "--engine-configs", configs_path])
    service.start()
    try:
        schema = service.get("/openapi.json").json()
        paths = sorted(schema["paths"])
        print(f"GET /openapi.json → пути: {paths}")
        assert "/sweep/configs" in paths and "/engine/log" in paths, paths

        resp = service.get("/sweep/configs")
        listed = resp.json()
        print(f"GET /sweep/configs → {resp.status_code}, движок {listed['engine']}, "
              f"исходная «{listed['baseline']}»")
        for config in listed["configs"]:
            print(f"    {config['id']}: {config['title']} {config['args']}")

        head("5. Движок поднят не сервисом: лога нет")
        resp = service.get("/engine/log")
        print(f"GET /engine/log → {resp.status_code} "
              f"{json.dumps(resp.json(), ensure_ascii=False)}")
        assert resp.status_code == 409, resp.status_code
        resp = service.get("/engine/warnings")
        print(f"GET /engine/warnings → {resp.status_code} "
              f"{json.dumps(resp.json(), ensure_ascii=False)}")
        assert resp.status_code == 409, resp.status_code

        head("6. Идентификатор не из белого списка и аргументы в теле запроса")
        resp = service.post("/sweep", {"configs": ["my-own-config"],
                                       "tests": ["seq_no_so"],
                                       "confirm_restart": True})
        print(f"POST /sweep (идентификатора нет в белом списке) → "
              f"{resp.status_code} {json.dumps(resp.json(), ensure_ascii=False)}")
        assert resp.status_code == 404, resp.status_code

        resp = service.post("/sweep", {"configs": ["своя-конфигурация"],
                                       "tests": ["seq_no_so"],
                                       "confirm_restart": True})
        print(f"POST /sweep (идентификатор чужим алфавитом) → "
              f"{resp.status_code} "
              f"{json.dumps(resp.json(), ensure_ascii=False)[:220]}")
        assert resp.status_code == 422, resp.status_code

        resp = service.post("/sweep", {
            "configs": ["layer-ub512"], "tests": ["seq_no_so"],
            "confirm_restart": True,
            "args": ["--split-mode", "tensor"],
            "binary": "/bin/sh",
        })
        print(f"POST /sweep (с аргументами и путём) → {resp.status_code} "
              f"{json.dumps(resp.json(), ensure_ascii=False)[:260]}")
        assert resp.status_code == 422, resp.status_code

        head("7. Перебор четырёх конфигураций")
        state = run_sweep(service,
                          ["layer-ub512", "tensor-ub1024", "four-slots", "wont-start"],
                          ["seq_no_so", "latency"])
        show_table(state)
        print()
        print(f"Статус перебора: {state['status']}, "
              f"откат: «{state['restored']}» — {state['restore_note']}")

        head("8. Лог движка после перебора: движок поднят сервисом")
        resp = service.get("/engine/log", params={"lines": 8})
        log = resp.json()
        print(f"GET /engine/log → {resp.status_code}, конфигурация "
              f"«{log['config_id']}», pid {log['pid']}, строк всего "
              f"{log['total_lines']}, файл {log['file']}")
        for line in log["lines"]:
            print(f"    {line['text']}")
        warnings = service.get("/engine/warnings").json()
        print("GET /engine/warnings → "
              f"{json.dumps(warnings, ensure_ascii=False)[:300]}")

        head("9. Зависшая конфигурация: остановка с эскалацией сигнала")
        state = run_sweep(service, ["hung", "layer-ub512"], ["seq_no_so"])
        for row in state["rows"]:
            print(f"  {row['config_id']}: остановка предыдущего движка — "
                  f"{row['stop_report'].get('steps')}")
        print(f"  откат: «{state['restored']}» — {state['restore_note']}")

        pid = engine_pid(service)
    finally:
        pid = None
        try:
            pid = engine_pid(service)
        except requests.RequestException:
            pass
        service.stop()
        if pid:
            # Движок сервис намеренно не убивает при остановке: на боевом
            # сервере он обязан пережить перезапуск сервиса. Проверке же
            # оставлять его незачем
            print(f"\nЗаглушка движка (pid {pid}) остановлена проверкой")
            kill_tree(pid)
        shutil.rmtree(folder, ignore_errors=True)

    print()
    print("Живая проверка перебора пройдена")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
