"""
Живая проверка страницы отчёта: настоящий браузер, настоящий скрипт

Арифметику отчёта проверяет `check_report_math.py`, но она смотрит на строку
разметки. Опечатка в клиентском скрипте строкой не ловится вовсе: страница
открывается, разделы на месте, а вместо живых графиков молча остаются
картинки — и заметить это можно только глазами или так, как здесь.

Скрипт поднимает Chrome без окна, открывает в нём отчёт из прогона-образца
и разговаривает с браузером по протоколу отладки: наводит курсор на кривую,
жмёт легенду, переключает ось и тему, сортирует таблицу и ловит любое
исключение со страницы. Диалог по протоколу ведёт `check_report_live.mjs` —
клиента WebSocket в зависимостях приложения нет, а в Node он встроенный.

Нужны Chrome (или Edge) и Node. Ни движка инференса, ни сети наружу —
страница открывается файлом с диска.

    .venv/Scripts/python.exe scripts/check_report_live.py
"""

import argparse
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))

from report.model import build_comparison_report, build_report  # noqa: E402
from report.webpage import render_page  # noqa: E402
from sample_run import SAMPLE, SAMPLE_B  # noqa: E402


BROWSERS = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def find_browser() -> Path:
    """Chrome или Edge — всё равно какой, лишь бы понимал протокол отладки"""
    for path in BROWSERS:
        if path.exists():
            return path
    for name in ("chrome", "msedge", "chromium"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise SystemExit("Chrome или Edge не найден: живую проверку запускать нечем")


def free_port() -> int:
    """Свободный порт под протокол отладки: 9222 может быть уже занят"""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_ready(port: int, process, timeout: float = 20.0):
    """
    Ждёт, пока браузер поднимет протокол отладки

    Порт выделен на IPv4 loopback. Запрос идёт туда же, без разрешения localhost через IPv6.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() not in (None, 0):
            raise RuntimeError(f"Браузер завершился до открытия порта, код {process.returncode}")
        try:
            with urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1):
                return
        except (URLError, OSError):
            time.sleep(0.3)
    raise RuntimeError("Браузер не поднял протокол отладки за отведённое время")


def main() -> int:
    if not shutil.which("node"):
        raise SystemExit("Node не найден: диалог по протоколу вести нечем")

    parser = argparse.ArgumentParser(description="Проверка страницы отчёта в Chrome/Chromium или Edge")
    parser.add_argument("--browser", type=Path, help="Путь к двоичному файлу браузера")
    browser = parser.parse_args().browser or find_browser()
    port = free_port()
    temp = Path(tempfile.mkdtemp(prefix="benchmark-report-live-"))
    page = temp / "report.html"

    # На полке двум батчам соответствует одна суммарная скорость, но разная
    # задержка. Подсказка должна дать прочитать обе точки, включая очередь.
    capacity = {"status": "ok", "details": {"curve": [
        {"concurrency": 1, "attempted": 2, "aggregate_tps": 101.0,
         "itl_p95": 0.01, "ttft_p95": 0.1},
        {"concurrency": 2, "attempted": 4, "aggregate_tps": 202.0,
         "itl_p95": 0.02, "ttft_p95": 0.1},
        {"concurrency": 4, "attempted": 8, "aggregate_tps": 202.0,
         "itl_p95": 0.0403, "ttft_p95": 1.2, "over_slots": True},
    ]}}
    sample = {**SAMPLE, "tests": {**SAMPLE["tests"], "concurrency": capacity}}
    report = build_report(sample, params={"description": "живая проверка"})
    page.write_text(render_page(report, footer="живая проверка"),
                    encoding="utf-8")

    # Вторая страница — сводный отчёт. Разметку ему рисует тот же
    # `render_page`, но данные другие: столбики подписаны прогонами, а на
    # одном графике лежит по кривой на прогон. Опечатки в скрипте это не
    # ловит, зато ловит расхождение спеки графика с тем, что скрипт умеет
    # читать — а спека у сравнения собирается своим кодом
    compare = temp / "compare.html"
    summary = build_comparison_report([
        {"label": "Qwen3-30B llama.cpp", "data": SAMPLE,
         "params": {"description": "база"}, "metrics": {}, "hardware": None},
        {"label": "Llama3-70B vLLM", "data": SAMPLE_B,
         "params": {"description": "вторая машина"}, "metrics": {},
         "hardware": None},
    ])
    compare.write_text(render_page(summary, footer="живая проверка"),
                       encoding="utf-8")
    # Без сброса буфера строка вылезет после вывода Node: у дочернего процесса
    # свой поток, и порядок сообщений перепутается
    print(f"Страницы собраны: отчёт "
          f"{len(page.read_text(encoding='utf-8')) // 1024} КБ, сравнение "
          f"{len(compare.read_text(encoding='utf-8')) // 1024} КБ; "
          f"{browser.name} без окна на порту {port}", flush=True)

    browser_log = temp / "browser.log"
    with browser_log.open("wb") as errors:
        process = subprocess.Popen([
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--enable-logging=stderr",
            "--no-first-run",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={temp / 'profile'}",
            "--window-size=1400,1000",
            page.as_uri(),
        ], stdout=subprocess.DEVNULL, stderr=errors)

    try:
        try:
            wait_ready(port, process)
        except RuntimeError as exc:
            diagnostic = browser_log.read_text(encoding="utf-8", errors="replace")
            raise SystemExit(f"{exc}\n{diagnostic[-1500:]}") from exc
        talk = subprocess.run(
            ["node", str(Path(__file__).resolve().parent / "check_report_live.mjs"),
             str(port), page.name, compare.name],
            text=True, encoding="utf-8", errors="replace")
        return talk.returncode
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
