"""
Сквозная проверка входа через браузер на локальном docker-стенде School25.

НЕ часть автоматических self-check скриптов проекта (сеть, реальный порт,
внешний браузер) — запускается вручную во время разработки/ревью фичи входа.
Использует настоящий `app.oauth.run_loopback_authorization` в фоновом потоке;
браузерную часть (логин + «Разрешить»/«Отказать») ведёт playwright-cli отдельным
процессом — эта программа только печатает URL, который нужно открыть, и ждёт
колбэка на настоящем локальном сервере.

Запуск (один прогон = одна роль):
    .venv\\Scripts\\python.exe scripts\\check_auth_e2e_docker.py start --role=user
    .venv\\Scripts\\python.exe scripts\\check_auth_e2e_docker.py start --role=admin
    .venv\\Scripts\\python.exe scripts\\check_auth_e2e_docker.py start --role=user --deny

Пишет `scripts/.e2e_state/<run_id>.json` с промежуточным `authorize_url` (как
только он готов) и финальным результатом (`AuthResult` или ошибку). Внешний
драйвер (playwright-cli) читает `authorize_url` из файла, ведёт браузер, а этот
процесс сам блокируется в ожидании колбэка на локальном сервере — ровно так же,
как это делает настоящее приложение.
"""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from app import oauth  # noqa: E402

STATE_DIR = Path(__file__).resolve().parent / ".e2e_state"
STATE_DIR.mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["start"])
    parser.add_argument("--role", required=True)
    parser.add_argument("--site", default="http://localhost:13005")
    parser.add_argument("--api", default="http://localhost:18005")
    parser.add_argument("--timeout", type=float, default=90.0)
    args = parser.parse_args()

    run_id = f"{args.role}-{int(time.time())}"
    state_file = STATE_DIR / f"{run_id}.json"

    state = {"run_id": run_id, "role": args.role, "status": "starting"}
    state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    captured_url = {}

    def fake_open(url):
        captured_url["url"] = url
        state["status"] = "waiting_for_browser"
        state["authorize_url"] = url
        state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"AUTHORIZE_URL={url}", flush=True)

    oauth.webbrowser.open = fake_open

    try:
        result = oauth.run_loopback_authorization(
            site_base_url=args.site,
            api_base_url=args.api,
            timeout=args.timeout,
        )
        state["status"] = "ok"
        state["access"] = result.access
        state["refresh"] = result.refresh
        state["expires_at"] = result.expires_at
    except oauth.AuthError as e:
        state["status"] = "error"
        state["error"] = str(e)
    finally:
        state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(state, ensure_ascii=False))


if __name__ == "__main__":
    main()
