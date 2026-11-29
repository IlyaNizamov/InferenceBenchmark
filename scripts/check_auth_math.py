"""
Самопроверка входа в аккаунт портала — без браузера и без сети

Проверяется то, что глазами не отсматривается и что стоит дорого: сходится ли
пара PKCE, доходит ли ответ браузера до локального сервера настоящим HTTP-
запросом, ловится ли подменённый `state`, отличается ли отказ человека от
молчания и уходит ли токен в заголовок с повтором после 401.

Браузер не открывается: `webbrowser.open` подменён на функцию, которая в
отдельном потоке сама стучится на выданный loopback-порт. Соединение при этом
настоящее, через сокет, — иначе разбор HTTP в `_LoopbackCallbackHandler`
остался бы непроверенным. Сеть подменена целиком: `requests.post` отвечает
заготовками и попутно считает PKCE так же, как это делает бэкенд. Тем же
способом проверяется правка уже созданной записи портала: метод, адрес,
повтор после 401 и разбор отказов — 403, 404, 405 и 400. Клиент
портала на urllib (`PortalClient`) проверяется отдельно и тем же способом:
`urlopen` подменяется, а заголовки и повтор читаются из перехваченных запросов.

    .venv/Scripts/python.exe scripts/check_auth_math.py
"""

import base64
import hashlib
import socket
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import requests  # noqa: E402

import app.oauth as oauth  # noqa: E402
from app.oauth import (  # noqa: E402
    AuthError,
    AuthResult,
    generate_pkce_pair,
    run_loopback_authorization,
)
import storage.portal as portal_module  # noqa: E402
from storage.portal import ApiDataManager, PortalClient, PortalError  # noqa: E402


checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


# --- Заглушка сети ------------------------------------------------------------
#
# Подменяется сам `requests.post`, а не модуль: разбор по адресу позволяет одной
# заглушкой обслужить и обмен кодом, и отправку записи на портал — а заодно
# доказать, что в оба места уходит ровно то, что ожидается

SITE = "http://site.test"
API = "http://api.test"
PORTAL = "http://portal.test/api/"

REQUEST_ID = "3fa85f64-5717-4562-b3fc-2c963f66afa6"
EXCHANGE_CODE = "code-vydannyy-portalom"
ACCESS_TOKEN = "access.token.vydannyy"
REFRESH_TOKEN = "refresh.token.vydannyy"
TOKEN_LIFETIME = 3600

real_post = requests.post

# Все POST-запросы, которые «ушли в сеть»: адрес, тело, заголовки
posts = []
# Адреса, «открытые в браузере»
opened = []
# Сырые ответы локального сервера — по ним видно, что человек увидит в окне
callback_responses = []
# Потоки «браузера»: ответ сервера они дочитывают уже после того, как обмен
# завершился, и без ожидания их страница попадала бы в следующий случай
browser_threads = []


class _FakeResponse:
    """Ответ сервера ровно в том объёме, в котором его читает клиент"""

    def __init__(self, status_code: int, payload=None, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text or (str(payload) if payload is not None else "")

    def json(self):
        if self._payload is None:
            raise ValueError("ответ не в JSON")
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


# Как отвечает портал на создание записи: первый ответ подменяется проверкой
portal_replies = []


def _fake_request(method, url, json=None, timeout=None, headers=None, **kwargs):
    """Ответы за бэкенд: старт, обмен кода на токены, запись и правка на портале"""
    posts.append({"method": str(method).upper(), "url": url, "json": json,
                  "headers": dict(headers or {})})

    if url.endswith("/api/deviceauth/start/"):
        return _FakeResponse(201, {"request_id": REQUEST_ID, "expires_in": 600})

    if url.endswith("/api/deviceauth/exchange/"):
        # PKCE считается так же, как на бэкенде: иначе проверка доказывала бы
        # только то, что клиент отправил хоть что-то
        verifier = (json or {}).get("code_verifier") or ""
        digest = hashlib.sha256(verifier.encode()).digest()
        challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
        started = next(p["json"] for p in posts if p["url"].endswith("/start/"))
        if (json or {}).get("code") != EXCHANGE_CODE:
            return _FakeResponse(400, {"detail": "код не найден"})
        if challenge != started["code_challenge"]:
            return _FakeResponse(400, {"detail": "code_verifier не подошёл"})
        return _FakeResponse(200, {
            "access": ACCESS_TOKEN,
            "refresh": REFRESH_TOKEN,
            "lifetime": TOKEN_LIFETIME,
        })

    if url.startswith(PORTAL):
        if portal_replies:
            return portal_replies.pop(0)
        return _FakeResponse(201, {"id": 777})

    raise AssertionError(f"проверка не имеет права ходить сюда: {url}")


def _fake_post(url, json=None, timeout=None, headers=None, **kwargs):
    """Тот же ответ глаголом создания: `app.oauth` ходит прямым `requests.post`"""
    return _fake_request("POST", url, json=json, timeout=timeout,
                         headers=headers, **kwargs)


# Клиент портала ходит одним `requests.request` — и создание записи, и её
# правка. Подменяется он же: подмени мы только `post`, обновление записи ушло
# бы в настоящую сеть
requests.request = _fake_request
requests.post = _fake_post


def _send_callback(redirect_uri: str, params: dict):
    """
    Ответ браузера настоящим HTTP-запросом на выданный loopback-порт

    Отдельным потоком: сервер в основном потоке ещё не начал разбирать запрос,
    и чтение ответа в том же потоке заклинило бы проверку намертво.
    """
    parsed = urlparse(redirect_uri)
    path = f"{parsed.path}?{urlencode(params)}"
    request = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {parsed.netloc}\r\n"
        "Connection: close\r\n\r\n"
    ).encode("utf-8")
    try:
        with socket.create_connection((parsed.hostname, parsed.port), timeout=10) as sock:
            sock.sendall(request)
            chunks = []
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                chunks.append(chunk)
        callback_responses.append(b"".join(chunks))
    except OSError as e:  # noqa: BLE001 — поток проверки не имеет права умереть молча
        callback_responses.append(f"ОТКАЗ СОКЕТА: {e}".encode("utf-8"))


def browser_answering(**params):
    """Подставка `webbrowser.open`: «человек» отвечает заданными параметрами"""

    def opener(url):
        opened.append(url)
        started = next(p["json"] for p in posts if p["url"].endswith("/start/"))
        answer = dict(params)
        # `state` берётся из того, что клиент отправил на старте: подменять
        # его должна только та проверка, которая именно это и проверяет
        answer.setdefault("state", started["state"])
        thread = threading.Thread(
            target=_send_callback,
            args=(started["redirect_uri"], answer),
            daemon=True,
        )
        browser_threads.append(thread)
        thread.start()
        return True

    return opener


def silent_browser(url):
    """Подставка для проверки таймаута: браузер открылся и ничего не ответил"""
    opened.append(url)
    return True


def wait_for_browser():
    """
    Дожидается «браузера» и отдаёт страницу, которую он получил

    Ответ сервера поток дочитывает уже после того, как обмен в основном потоке
    завершился: без ожидания страница попадала бы в следующий случай, а не
    в свой — ровно эта гонка тут один раз и случилась.
    """
    for thread in browser_threads:
        thread.join(timeout=5)
    return callback_responses[0].decode("utf-8", "replace") if callback_responses else ""


def reset():
    """Чистое состояние перед очередным случаем"""
    for thread in browser_threads:
        thread.join(timeout=5)
    browser_threads.clear()
    posts.clear()
    opened.clear()
    callback_responses.clear()
    portal_replies.clear()


# --- Пара PKCE ----------------------------------------------------------------

print("Пара PKCE")

verifier, challenge = generate_pkce_pair()
assert len(verifier) >= 43, len(verifier)
assert "=" not in challenge, challenge
expected = base64.urlsafe_b64encode(
    hashlib.sha256(verifier.encode()).digest()
).rstrip(b"=").decode()
assert challenge == expected, (challenge, expected)
ok("code_challenge — это base64url(sha256(verifier)) без выравнивания")

assert generate_pkce_pair()[0] != verifier, "verifier обязан быть случайным"
ok("verifier каждый раз новый")


# --- Разрешение --------------------------------------------------------------

print()
print("Человек разрешил доступ")

reset()
oauth.webbrowser.open = browser_answering(code=EXCHANGE_CODE)
result = run_loopback_authorization(
    site_base_url=SITE, api_base_url=API, client_id="inference-benchmark", timeout=10
)

assert isinstance(result, AuthResult), result
assert result.access == ACCESS_TOKEN, result
assert result.refresh == REFRESH_TOKEN, result
assert result.expires_at > time.time() + TOKEN_LIFETIME - 60, result.expires_at
ok("возвращены токены и срок их жизни")

assert opened == [f"{SITE}/auth/authorize-app?request_id={REQUEST_ID}"], opened
ok("браузер открыт на странице подтверждения с номером запроса")

started = posts[0]["json"]
assert posts[0]["url"] == f"{API}/api/deviceauth/start/", posts[0]["url"]
assert started["client_id"] == "inference-benchmark", started
assert urlparse(started["redirect_uri"]).hostname == "127.0.0.1", started
assert urlparse(started["redirect_uri"]).port > 0, started
ok("на старте уехали client_id и loopback-адрес с занятым портом")

exchanged = posts[1]["json"]
assert posts[1]["url"] == f"{API}/api/deviceauth/exchange/", posts[1]["url"]
assert exchanged["code"] == EXCHANGE_CODE, exchanged
assert exchanged["code_verifier"] != started["code_challenge"], \
    "в обмен уходит verifier, а не challenge — иначе PKCE бессмысленно"
ok("обмен пошёл с тем же кодом и с verifier, которого браузер не видел")

answer = wait_for_browser()
assert answer.startswith("HTTP/1.0 200") or answer.startswith("HTTP/1.1 200"), answer[:40]
assert "Можно закрыть окно" in answer, answer
ok("браузеру отдана страница «можно закрыть окно»")


# --- Подменённый state --------------------------------------------------------

print()
print("Ответ пришёл с чужим state")

reset()
oauth.webbrowser.open = browser_answering(code=EXCHANGE_CODE, state="chuzhoy-state")
try:
    run_loopback_authorization(site_base_url=SITE, api_base_url=API, timeout=10)
except AuthError as e:
    assert "state" in str(e).lower(), str(e)
else:
    raise AssertionError("подменённый state обязан ронять вход, а не проходить молча")
ok("несовпадение state — отказ с объяснением")

assert not [p for p in posts if p["url"].endswith("/exchange/")], posts
ok("обмен на токены после подмены state не запускался")


# --- Отказ человека -----------------------------------------------------------

print()
print("Человек нажал «Отказать»")

reset()
oauth.webbrowser.open = browser_answering(error="access_denied")
try:
    run_loopback_authorization(site_base_url=SITE, api_base_url=API, timeout=10)
except AuthError as e:
    assert "отклон" in str(e).lower(), str(e)
else:
    raise AssertionError("отказ обязан дойти до приложения")
ok("отказ в браузере объяснён словами, а не таймаутом")

assert not [p for p in posts if p["url"].endswith("/exchange/")], posts
ok("после отказа обмен не запускался: обменивать нечего")

answer = wait_for_browser()
assert "HTTP" in answer.split("\r\n")[0], answer[:40]
assert "тмен" in answer or "ткло" in answer, answer
ok("браузеру и при отказе отдана страница, а не оборванное соединение")


# --- Молчание -----------------------------------------------------------------

print()
print("Браузер открылся и ничего не ответил")

reset()
oauth.webbrowser.open = silent_browser
began = time.time()
try:
    run_loopback_authorization(site_base_url=SITE, api_base_url=API, timeout=0.5)
except AuthError as e:
    assert "истек" in str(e).lower(), str(e)
else:
    raise AssertionError("молчание обязано закончиться понятным отказом")
spent = time.time() - began
assert spent < 10, spent
ok(f"ожидание оборвалось по таймауту за {spent:.1f} с и объяснено словами")

assert opened and len(posts) == 1, (opened, posts)
ok("до обмена дело не дошло: обменивать нечего")


# --- Токен в заголовке портала ------------------------------------------------

print()
print("Токен в заголовке и повтор после 401")

reset()
token = [ACCESS_TOKEN]
refreshed = []


def _refresh():
    """Обновление токена: столько же, сколько делает окно после 401"""
    refreshed.append(True)
    token[0] = "access.token.obnovlyonnyy"
    return token[0]


manager = ApiDataManager(token_provider=lambda: token[0], refresh_callback=_refresh)
manager.BASE_URL = PORTAL

assert manager.is_authenticated, "токен есть — значит авторизованы"
created = manager.create_entry("model-names/", {"name": "Qwen3"})
assert created == {"id": 777}, created
assert posts[-1]["headers"].get("Authorization") == f"Bearer {ACCESS_TOKEN}", posts[-1]
ok("запись на портал уехала с заголовком Authorization")

reset()
token[0] = ACCESS_TOKEN
refreshed.clear()
portal_replies.append(_FakeResponse(401, {"detail": "нет авторизации"}))
created = manager.create_id("model-names/", {"name": "Qwen3"})
assert created == 777, created
assert refreshed == [True], refreshed
assert len(posts) == 2, posts
assert posts[0]["headers"]["Authorization"] == f"Bearer {ACCESS_TOKEN}", posts[0]
assert posts[1]["headers"]["Authorization"] == "Bearer access.token.obnovlyonnyy", posts[1]
ok("после 401 токен обновлён и запрос повторён ровно один раз")

reset()
refreshed.clear()
portal_replies.extend([_FakeResponse(401, {"detail": "нет"}), _FakeResponse(401, {"detail": "нет"})])
created = manager.create_entry("model-names/", {"name": "Qwen3"})
assert created is None, created
assert len(posts) == 2, "повтор ровно один: иначе цикл на протухшем токене"
ok("второй 401 подряд отказ, а не бесконечный круг")

reset()
manager_without = ApiDataManager()
manager_without.BASE_URL = PORTAL
assert not manager_without.is_authenticated
manager_without.create_entry("model-names/", {"name": "Qwen3"})
assert "Authorization" not in posts[-1]["headers"], posts[-1]
ok("без токена заголовок не подставляется вовсе — чтение портала осталось открытым")

reset()
manager_broken = ApiDataManager(token_provider=lambda: "токен-кириллицей")
manager_broken.BASE_URL = PORTAL
manager_broken.create_entry("model-names/", {"name": "Qwen3"})
assert "Authorization" not in posts[-1]["headers"], posts[-1]
ok("токен вне латиницы в заголовок не попал: http.client такое не передаёт")


# --- Обновление уже созданной записи ------------------------------------------
#
# Прогон, перезамеренный после отправки, обновляет свою карточку на портале,
# а не заводит вторую: у него сохранён её номер. Отказы портала здесь разные
# по смыслу, и все они обязаны доезжать до человека объяснением, а не пустотой

print()
print("Обновление записи на портале")

reset()
token[0] = ACCESS_TOKEN
portal_replies.append(_FakeResponse(200, {"id": 42, "description": "пересняли"}))
updated = manager.update_id("results/", 42, {"description": "пересняли"})
assert updated == 42, updated
assert posts[-1]["method"] == "PATCH", posts[-1]
assert posts[-1]["url"] == PORTAL + "results/42/", posts[-1]["url"]
assert posts[-1]["headers"].get("Authorization") == f"Bearer {ACCESS_TOKEN}"
ok("обновление ушло методом PATCH по адресу записи и с токеном")

reset()
refreshed.clear()
token[0] = ACCESS_TOKEN
portal_replies.extend([_FakeResponse(401, {"detail": "протух"}),
                       _FakeResponse(200, {"id": 42})])
updated = manager.update_id("results/", 42, {"description": "пересняли"})
assert updated == 42, updated
assert refreshed == [True] and len(posts) == 2, (refreshed, posts)
assert [p["method"] for p in posts] == ["PATCH", "PATCH"], posts
ok("после 401 токен обновлён и правка повторена ровно один раз")

# Портал, не давший править запись, обязан объяснить это словами: обойти
# отказ приложением нельзя, а молчаливый None читался бы как «не принял тело»
reset()
refreshed.clear()
portal_replies.extend([_FakeResponse(403, {"detail": "нельзя"}),
                       _FakeResponse(403, {"detail": "нельзя"})])
try:
    manager.update_id("results/", 42, {"description": "пересняли"})
except PortalError as e:
    assert "не разрешил" in str(e) and "42" in str(e), str(e)
    ok("запрет на правку объяснён словами и с номером записи")
else:
    raise AssertionError("отказ портала обязан доехать до человека")

reset()
portal_replies.append(_FakeResponse(404, {"detail": "нет такой"}))
try:
    manager.update_id("results/", 42, {"description": "пересняли"})
except PortalError as e:
    assert "удалили" in str(e) or "нет" in str(e), str(e)
    ok("исчезнувшая на портале запись отличена от отказа в правке")
else:
    raise AssertionError("404 — это не молчание, а объяснимая причина")

reset()
portal_replies.append(_FakeResponse(405, {"detail": "метод не разрешён"}))
try:
    manager.update_id("results/", 42, {"description": "пересняли"})
except PortalError as e:
    assert "не умеет обновлять" in str(e), str(e)
    ok("портал старой версии опознан по 405, а не выдан за поломку сети")
else:
    raise AssertionError("405 означает, что правки у API нет вовсе")

# 400 — единственный отказ, который лечится повтором с урезанным телом:
# ровно так же, как при создании записи. Поэтому он и отдаётся None
reset()
portal_replies.append(_FakeResponse(400, {"detail": "поле не знаю"}))
assert manager.update_entry("results/", 42, {"context_curve": []}) is None
ok("отказ по телу отдан пустым ответом — его лечит повтор без новых полей")



# --- Тот же токен у клиента на urllib -----------------------------------------
#
# `PortalClient` пока никем не используется — он для сервиса на GPU-сервере, —
# и оставить его без авторизации значило бы подложить грабли тому, кто его
# подключит. Запросы там на голом urllib, поэтому проверяются отдельно

print()
print("Клиент на urllib: тот же токен и тот же повтор")

opens = []
# Ответы urlopen по порядку: либо код HTTP, либо готовый ответ
urlopen_replies = []


class _FakeUrlopenResponse:
    """Ответ urlopen ровно в том объёме, в котором его читает клиент"""

    def __init__(self, payload: bytes, status: int = 201):
        self._payload = payload
        self.status = status

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _fake_urlopen(request, *args, **kwargs):
    opens.append({
        "url": request.full_url,
        # urllib приводит имена заголовков к Capitalized-виду
        "headers": dict(request.headers),
        "data": request.data,
    })
    code = urlopen_replies.pop(0) if urlopen_replies else 201
    if code >= 400:
        raise portal_module.HTTPError(request.full_url, code, "отказ", {}, None)
    return _FakeUrlopenResponse(b'{"id": 512}', status=code)


portal_module.urlopen = _fake_urlopen

client_token = ["access.token.servisa"]
client_refreshed = []


def _client_refresh():
    client_refreshed.append(True)
    client_token[0] = "access.token.servisa.obnovlyonnyy"
    return client_token[0]


client = PortalClient(base_url=PORTAL, token_provider=lambda: client_token[0],
                      refresh_callback=_client_refresh)

created = client._create_api_entry("model-names/", {"name": "Qwen3"})
assert created == 512, created
assert opens[-1]["headers"].get("Authorization") == f"Bearer {client_token[0]}", opens[-1]
ok("клиент на urllib подставил токен в заголовок записи")

opens.clear()
client_refreshed.clear()
urlopen_replies.append(401)
assert client.send_payload({"description": "прогон"}) is True
assert client_refreshed == [True], client_refreshed
assert len(opens) == 2, opens
assert opens[1]["headers"]["Authorization"] == "Bearer access.token.servisa.obnovlyonnyy", opens[1]
ok("после 401 клиент обновил токен и повторил отправку результатов")

opens.clear()
client_refreshed.clear()
urlopen_replies.extend([401, 401])
assert client.send_payload({"description": "прогон"}) is False
assert len(opens) == 2, "повтор ровно один и здесь"
ok("второй 401 подряд — отказ, а не круг")

opens.clear()
anonymous = PortalClient(base_url=PORTAL)
anonymous._fetch_api_data("model-names/")
assert "Authorization" not in opens[-1]["headers"], opens[-1]
ok("чтение справочников осталось без токена")


requests.post = real_post

print()
print(f"Все проверки пройдены: {checks}")
