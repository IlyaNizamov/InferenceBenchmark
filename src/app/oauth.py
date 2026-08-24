"""
Вход в аккаунт nizamov.school через браузер, без пароля в приложении

Портал закрыл создание записей от анонимов, и приложению нужен токен. Просить
пароль в настольном окне нельзя: пароль от сайта в чужом поле ввода — это ровно
то, чего пользователь делать не должен, а хранить его потом было бы негде.

Поэтому здесь тот же обмен, которым пользуются `gh auth login`, Docker Desktop
и JetBrains Toolbox: приложение поднимает сервер на `127.0.0.1` со случайным
портом, открывает системный браузер на странице подтверждения, а сайт после
нажатия «Разрешить» возвращает браузер на этот самый порт с одноразовым кодом.
Код без `code_verifier` бесполезен (PKCE, S256), а `code_verifier` не покидает
память процесса — поэтому светящийся в адресной строке код ничего не даёт тому,
кто его подсмотрит.

Qt здесь нет намеренно, как и в `app.transport`: обмен обязан проверяться без
поднятого окна. Поток и сигналы живут в `app.worker`.
"""

import base64
import hashlib
import hmac
import http.server
import logging
import secrets
import time
import webbrowser
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import requests

logger = logging.getLogger(__name__)


# Адрес сайта и адрес API — параметры с боевыми значениями по умолчанию,
# а не константы: локальная проверка на docker-стенде ходит на другие порты.
# Значение продублировано с `storage.portal.BASE_API_URL`
# ("https://nizamov.school/inference_benchmark/") намеренно: там свой префикс
# пути, а здесь нужен только origin, и связывать эти два модуля импортом
# ради одной строки — заводить лишнюю зависимость снизу вверх
DEFAULT_SITE_BASE_URL = "https://nizamov.school"
DEFAULT_API_BASE_URL = "https://nizamov.school"

# Имя приложения в списке разрешённых на бэкенде (DEVICEAUTH_ALLOWED_CLIENTS)
DEFAULT_CLIENT_ID = "inference-benchmark"

# Сколько ждём человека в браузере: подтверждение занимает секунды, но между
# ними у него может быть ещё и вход на сайт с вводом пароля
DEFAULT_TIMEOUT = 300.0

# Короткие служебные запросы: если сайт не отвечает, узнать это надо сразу
HTTP_TIMEOUT = 10.0

# Пути обмена на бэкенде
START_PATH = "/api/deviceauth/start/"
EXCHANGE_PATH = "/api/deviceauth/exchange/"


class AuthError(Exception):
    """Вход не состоялся: текст пригоден для показа человеку как есть"""


@dataclass(frozen=True)
class AuthResult:
    """Пара токенов и момент, после которого доступ надо обновлять"""

    access: str
    refresh: str
    # Абсолютное время (`time.time()`), а не остаток: остаток протухает сам,
    # пока лежит в настройках между запусками приложения
    expires_at: float

    @property
    def is_expired(self) -> bool:
        return time.time() >= self.expires_at


def generate_pkce_pair() -> Tuple[str, str]:
    """
    Секрет обмена и его отпечаток

    `code_verifier` остаётся в памяти процесса, `code_challenge` уезжает на
    сервер. Совпадение проверяет сервер, поэтому перехваченный код без секрета
    не обменивается ни на что.
    """
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return verifier, challenge


# Страницы, которые человек увидит в браузере вместо белого экрана: другого
# способа сказать ему «возвращайтесь в приложение» у нас нет
_PAGE_TEMPLATE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>{title}</title></head>
<body style="font-family: system-ui, sans-serif; background: #282a36; color: #f8f8f2;
             display: flex; align-items: center; justify-content: center; height: 100vh;">
<div style="text-align: center;"><h1 style="font-size: 20px;">{title}</h1>
<p style="color: #6272a4;">{text}</p></div></body></html>
"""

PAGE_OK = _PAGE_TEMPLATE.format(
    title="Можно закрыть окно и вернуться в приложение.",
    text="LLM Benchmark GUI получил доступ к вашему аккаунту nizamov.school.",
)

PAGE_DENIED = _PAGE_TEMPLATE.format(
    title="Доступ отменён.",
    text="Можно закрыть окно: приложение осталось без доступа к порталу.",
)


class _LoopbackCallbackHandler(http.server.BaseHTTPRequestHandler):
    """Один-единственный ответ браузера: код, `state` и признак отказа"""

    def do_GET(self):  # noqa: N802 — имя задано базовым классом
        query = parse_qs(urlparse(self.path).query)
        captured = {
            "code": (query.get("code") or [""])[0],
            "state": (query.get("state") or [""])[0],
            "error": (query.get("error") or [""])[0],
        }
        self.server.callback = captured

        body = (PAGE_DENIED if captured["error"] else PAGE_OK).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        """Журнал доступа HTTP в консоли приложения не нужен никому"""


def _post(url: str, payload: Dict, what: str) -> Dict:
    """
    Один POST к сайту с разбором отказа в понятный текст

    Голая трассировка `requests` не отвечает на единственный вопрос человека:
    сайт лежит, интернета нет или сервер не принял запрос.
    """
    try:
        response = requests.post(url, json=payload, timeout=HTTP_TIMEOUT)
    except requests.RequestException as e:
        raise AuthError(
            f"{what}: сайт {url} не ответил. Проверьте связь с интернетом. ({e})"
        ) from e

    if response.status_code >= 400:
        detail = ""
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            detail = str(body.get("detail") or body)
        elif body is not None:
            detail = str(body)
        else:
            detail = (getattr(response, "text", "") or "")[:200]
        raise AuthError(f"{what}: сайт ответил {response.status_code}. {detail}".strip())

    try:
        data = response.json()
    except ValueError as e:
        raise AuthError(f"{what}: сайт ответил не в JSON") from e

    if not isinstance(data, dict):
        raise AuthError(f"{what}: сайт ответил не тем, чего ждали: {data!r}")
    return data


def run_loopback_authorization(
    site_base_url: str = DEFAULT_SITE_BASE_URL,
    api_base_url: str = DEFAULT_API_BASE_URL,
    client_id: str = DEFAULT_CLIENT_ID,
    timeout: float = DEFAULT_TIMEOUT,
    progress: Optional[Callable[[str], None]] = None,
) -> AuthResult:
    """
    Весь вход целиком: браузер, подтверждение человеком, обмен кода на токены

    Функция блокирующая — она ждёт человека в браузере. Вызывать её из потока
    интерфейса нельзя, для этого есть `app.worker.AuthWorker`.

    Raises:
        AuthError: отказ сайта, отказ человека, подменённый ответ или молчание
    """
    site = (site_base_url or "").strip().rstrip("/")
    api = (api_base_url or "").strip().rstrip("/")

    def say(message: str):
        if progress:
            progress(message)

    # Порт 0 — операционная система выдаёт свободный сама. Прибивать номер
    # гвоздями нельзя: он может быть занят чем угодно, а вторая копия
    # приложения тогда не вошла бы вовсе
    server = http.server.HTTPServer(("127.0.0.1", 0), _LoopbackCallbackHandler)
    server.callback = None
    try:
        port = server.server_address[1]
        redirect_uri = f"http://127.0.0.1:{port}/callback"

        verifier, challenge = generate_pkce_pair()
        state = secrets.token_urlsafe(24)

        say("Запрашиваю разрешение у сайта...")
        started = _post(
            f"{api}{START_PATH}",
            {
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_challenge": challenge,
                "state": state,
            },
            "Не удалось начать вход",
        )
        request_id = started.get("request_id")
        if not request_id:
            raise AuthError("Сайт не вернул номер запроса на вход")

        url = f"{site}/auth/authorize-app?request_id={request_id}"
        say("Открываю браузер: подтвердите вход на сайте")
        logger.info("Открываю страницу подтверждения входа: %s", url)
        webbrowser.open(url)

        # Один запрос или тишина до таймаута. Всё, что придёт после, некому
        # будет разобрать — сервер закрывается сразу же
        server.timeout = timeout
        server.handle_request()

        callback = getattr(server, "callback", None)
        if not callback:
            raise AuthError(
                "Время ожидания авторизации истекло. Подтвердить вход надо "
                "в открывшемся окне браузера — если оно не открылось, "
                "проверьте браузер по умолчанию и попробуйте ещё раз"
            )

        # Проверка `state` — единственная защита от чужого ответа, подсунутого
        # на тот же порт. Сравнение постоянным временем и в байтах: на строках
        # `compare_digest` для не-ASCII падает, на эти грабли в проекте уже
        # наступали в сервисе
        if not hmac.compare_digest(
            (callback.get("state") or "").encode("utf-8"), state.encode("utf-8")
        ):
            raise AuthError(
                "Ответ браузера не совпал с запросом (state). Вход отменён: "
                "так выглядит и чужой ответ на наш порт, и открытая в браузере "
                "старая вкладка подтверждения"
            )

        error = callback.get("error") or ""
        if error == "access_denied":
            raise AuthError("Доступ отклонён: на сайте нажата кнопка «Отказать»")
        if error:
            raise AuthError(f"Сайт отказал во входе: {error}")

        code = callback.get("code") or ""
        if not code:
            raise AuthError("Браузер вернулся без кода — вход не состоялся")

        say("Меняю код на токен доступа...")
        tokens = _post(
            f"{api}{EXCHANGE_PATH}",
            {"code": code, "code_verifier": verifier},
            "Не удалось обменять код на токен",
        )

        access = tokens.get("access") or ""
        refresh = tokens.get("refresh") or ""
        if not access or not refresh:
            raise AuthError("Сайт не вернул токены доступа")

        try:
            lifetime = float(tokens.get("lifetime") or 0)
        except (TypeError, ValueError):
            lifetime = 0.0

        say("Вход выполнен")
        return AuthResult(
            access=access, refresh=refresh, expires_at=time.time() + lifetime
        )
    finally:
        # Порт освобождается всегда: иначе вторая попытка входа после отказа
        # оставляла бы за собой висящий сокет
        server.server_close()
