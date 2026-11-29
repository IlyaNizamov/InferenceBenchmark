"""
Самопроверка сервиса замеров: схема конфига, доступ, задания и окружение

Ни сети, ни движка, ни GPU для этого не нужно. Проверяется ровно то, что
можно проверить без них и что дороже всего чинить постфактум: какой конфиг
сервис принимает от постороннего, кого пускает, как ведёт себя при втором
прогоне и что делает на машине без `nvidia-smi`.

Отдельная ценность у `environment_mismatch`: сервер с четырьмя слотами
вместо одного уже испортил один замер в исследовании, а воспроизводить эту
ситуацию живым движком ради проверки незачем — расхождение считается
чистой функцией по трём числам.

FastAPI здесь не нужен: вся проверяемая логика живёт в модулях, которые
про HTTP не знают. Скрипт запускается напрямую:

    .venv/Scripts/python.exe scripts/check_service_math.py
"""

import sys
import threading
import time
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from pydantic import ValidationError  # noqa: E402

from core.context import MODE_LOCAL  # noqa: E402
from core.environment import (  # noqa: E402
    SOURCE_ENGINE,
    SOURCE_USER,
    Environment,
    GpuCard,
    apply_facts,
    cards_from_rows,
    engine_facts,
    environment_mismatch,
    host_port,
    is_local_host,
    model_mismatch,
    normalize_model_name,
    parse_number,
    parse_quantization,
    parse_smi_csv,
    quantization_from_command,
    quantization_from_name,
    read_engine_command,
    read_gpus,
    read_usage,
)
import core.environment as environment_module  # noqa: E402
from service.auth import (  # noqa: E402
    MIN_TOKEN_LENGTH,
    TokenError,
    load_token,
    token_ok,
    validate_token,
)
from service.config import (  # noqa: E402
    SELECTABLE_TESTS,
    ModelFacts,
    RunRequest,
    ServiceSettings,
    build_run_config,
    health_payload,
)
import service.jobs as jobs_module  # noqa: E402
from service.jobs import (  # noqa: E402
    STATUS_CANCELLED,
    STATUS_DONE,
    JobManager,
    RunBusy,
)


checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


def rejected(payload: dict) -> str:
    """Пробует собрать запрос и возвращает текст отказа; принят — исключение"""
    try:
        RunRequest(**payload)
    except ValidationError as e:
        return str(e)
    raise AssertionError(f"конфиг обязан был быть отвергнут: {payload}")


print("Схема конфига прогона")

request = RunRequest(tests=["latency", "seq_no_so"])
assert request.tests == [test for test in SELECTABLE_TESTS
                         if test in {"latency", "seq_no_so"}], request.tests
assert request.runs == 3 and request.parallel == 10, "значения по умолчанию поехали"
ok(f"набор тестов принят и разложен в порядке реестра: {request.tests}")

message = rejected({"tests": ["latency", "мой_тест"]})
assert "мой_тест" in message, message
ok("неизвестный идентификатор теста отвергнут с перечислением допустимых")

# Префилл считается внутри латентности и своего запуска не имеет: включать
# его отдельно нельзя, иначе порядок запросов к движку изменится
message = rejected({"tests": ["prefill"]})
assert "prefill" in message, message
ok("тест без собственного запуска (префилл) снаружи не включается")

assert rejected({"tests": []}), "пустой набор тестов принимать нельзя"
ok("пустой набор тестов отвергнут")

for field, value in (("runs", 0), ("runs", 11), ("parallel", 0), ("parallel", 65),
                     ("long_tokens", 8), ("long_tokens", 100000),
                     ("context_budget_s", 10), ("context_budget_s", 99999),
                     ("expected_context", 1), ("expected_context", 10 ** 9)):
    rejected({"tests": ["latency"], field: value})
ok("числа вне границ отвергнуты по всем полям: runs, parallel, long_tokens, "
   "context_budget_s, expected_context")

# Главное, ради чего схема вообще существует: наружу нельзя отдать ни путь,
# ни команду, ни адрес — сервис не должен становиться чужими руками
for evil in ("/etc/passwd", "../../etc/shadow", "model; rm -rf /",
             "model && curl http://зло/", "C:\\Windows\\System32\\cmd.exe",
             "$(whoami)", "model\nX-Injected: 1"):
    rejected({"tests": ["latency"], "model": evil})
ok("путь, команда, подстановка оболочки и перевод строки в имени модели отвергнуты")

for evil in ("../run", "run id", "run;id", "a" * 65):
    rejected({"tests": ["latency"], "run_id": evil})
ok("идентификатор прогона принимается только узким алфавитом")

# Адрес движка задаётся при запуске сервиса. Клиент, приславший свой,
# получает отказ, а не тихо подменённую цель замера
message = rejected({"tests": ["latency"], "base_url": "http://10.0.0.1:8000/v1"})
assert "base_url" in message, message
message = rejected({"tests": ["latency"], "launch": "vllm serve --port 9"})
assert "launch" in message, message
ok("незнакомые поля (адрес движка, строка запуска) отвергнуты, а не проглочены")

good = RunRequest(tests=["latency"], model="unsloth/Qwen3.8-27B-GGUF:UD-Q8_K_XL",
                  run_id="20260816-101500", runs=1, parallel=1,
                  long_tokens=64, expected_context=262144)
settings = ServiceSettings(engine_url="http://127.0.0.1:8000/v1",
                           model="по умолчанию", inference="llama.cpp",
                           token="x" * MIN_TOKEN_LENGTH)
config = build_run_config(good, settings)
assert config.measure_mode == MODE_LOCAL, config.measure_mode
assert config.base_url == settings.engine_url, "адрес движка обязан быть служебным"
assert config.model == "unsloth/Qwen3.8-27B-GGUF:UD-Q8_K_XL"
assert config.tests["latency"] is True and config.tests["quality"] is False, config.tests
assert set(config.tests) >= set(SELECTABLE_TESTS), "флаги обязаны покрыть весь реестр"
ok(f"конфиг развёрнут: measure_mode «{config.measure_mode}», адрес движка служебный, "
   f"выключенные тесты проставлены явно")


print("Токен доступа")

try:
    load_token(environ={})
except TokenError as e:
    assert "BENCHMARK_TOKEN" in str(e), str(e)
    ok("без переменной окружения токен не собирается — сервис не стартует")
else:
    raise AssertionError("пустой токен обязан ронять запуск")

try:
    validate_token("короткий")
except TokenError as e:
    assert str(MIN_TOKEN_LENGTH) in str(e), str(e)
    ok(f"токен короче {MIN_TOKEN_LENGTH} символов отвергнут")
else:
    raise AssertionError("короткий токен обязан быть отвергнут")

secret = "s3cret-token-for-checks"
assert load_token(environ={"BENCHMARK_TOKEN": f"  {secret}  "}) == secret
ok("токен из переменной окружения читается и обрезается по краям")

assert token_ok(secret, secret) is True
assert token_ok("другой-токен-подлиннее", secret) is False
assert token_ok(None, secret) is False and token_ok("", secret) is False
assert token_ok(secret, "") is False, "пустой ожидаемый токен не пускает никого"
ok("сверка токена: совпадение, расхождение, пустое значение и отсутствие заголовка")


print("Один прогон за раз")


class FakeResult:
    """Заглушка результата: заданию нужны только `to_dict` и `environment`"""

    def __init__(self):
        self.environment = {}

    def to_dict(self):
        return {"run_id": "заглушка", "measure_mode": MODE_LOCAL}


release = threading.Event()
started = threading.Event()


def fake_run(config, progress=None, environment=None):
    """Вместо настоящего прогона: сообщает о старте и ждёт разрешения"""
    if progress:
        progress("прогон начался")
    started.set()
    release.wait(5)
    if progress:
        # Через этот же колбэк приходит остановка: своего механизма
        # прерывания у прогона нет
        progress("прогон продолжается")
    return FakeResult(), ""


original_run = jobs_module.run_benchmark_safe
jobs_module.run_benchmark_safe = fake_run
try:
    manager = JobManager()
    first = manager.start(build_run_config(RunRequest(tests=["latency"]), settings))
    assert started.wait(5), "поток прогона не стартовал"
    assert manager.busy, "менеджер обязан считать себя занятым"

    try:
        manager.start(build_run_config(RunRequest(tests=["latency"]), settings))
    except RunBusy as busy:
        assert busy.run_id == first.run_id, (busy.run_id, first.run_id)
        ok(f"второй прогон при занятости отвергнут с идентификатором текущего "
           f"({busy.run_id}) — это и есть 409")
    else:
        raise AssertionError("второй прогон обязан был получить отказ")

    events = first.events_since(0)
    assert events and events[0]["message"] == "прогон начался", events
    assert events[0]["index"] == 1, "нумерация событий начинается с единицы"
    assert first.events_since(1) == [], "после последнего номера событий больше нет"
    ok("прогресс копится с номерами: подписчик после обрыва дочитывает с нужного")

    release.set()
    deadline = time.time() + 5
    while manager.busy and time.time() < deadline:
        time.sleep(0.01)
    assert first.status == STATUS_DONE, first.status
    assert manager.get(first.run_id) is first, "завершённый прогон обязан остаться в истории"
    ok(f"по окончании статус «{first.status}», результат доступен по идентификатору")

    # Освободившийся сервис принимает следующий прогон: занятость снимается
    # завершением, а не таймером
    release.clear()
    started.clear()
    second = manager.start(build_run_config(RunRequest(tests=["latency"]), settings))
    assert started.wait(5)
    assert second.run_id != first.run_id, "идентификаторы прогонов обязаны различаться"

    second.cancel()
    release.set()
    deadline = time.time() + 5
    while manager.busy and time.time() < deadline:
        time.sleep(0.01)
    assert second.status == STATUS_CANCELLED, second.status
    ok(f"остановка срабатывает на ближайшем сообщении о прогрессе: «{second.status}»")

    unknown = manager.get("такого-прогона-нет")
    assert unknown is None, "неизвестный идентификатор обязан давать пусто, а не чужой прогон"
    ok("неизвестный идентификатор прогона не находится — это 404")
finally:
    jobs_module.run_benchmark_safe = original_run


print()
print("«/health» отвечает, не дожидаясь движка")


class SilentEngine:
    """
    Движок, который соединение принял и замолчал

    Ровно тот случай, ради которого факты о модели уехали в память: отказ
    в соединении виден сразу, а молчание — только по таймауту, и таймауты
    трёх справочных запросов подряд складываются в полминуты.
    """

    def __init__(self, answer=None):
        self.answer = answer or {}
        self.calls = 0
        self.release = threading.Event()
        self.entered = threading.Event()

    def __call__(self):
        self.calls += 1
        self.entered.set()
        # Столько же, сколько сложатся таймауты `/props`, `/v1/models`
        # и `/api/show` на молчащем адресе
        self.release.wait(30)
        return self.answer


def waited(call) -> float:
    """Сколько секунд занял вызов"""
    started = time.monotonic()
    call()
    return time.monotonic() - started


def settled(facts: ModelFacts, timeout: float = 5.0) -> bool:
    """Ждёт, пока фоновая попытка договорит; сам обработчик так не делает"""
    deadline = time.time() + timeout
    while facts.refreshing and time.time() < deadline:
        time.sleep(0.01)
    return not facts.refreshing


# Движок ответил при старте сервиса: второй раз спрашивать его незачем,
# и `/health` обязан обойтись памятью
silent = SilentEngine()
known = ModelFacts(model="Qwen3-32B-Q4_K_M", quantization="Q4_K_M",
                   reader=silent)
spent = waited(known.snapshot)
assert known.snapshot() == {"model": "Qwen3-32B-Q4_K_M",
                            "quantization": "Q4_K_M"}, known.snapshot()
assert silent.calls == 0, "снятое при старте нельзя перечитывать у движка"
assert spent < 0.5, spent
ok(f"факты, снятые при старте, отдаются из памяти за {spent * 1000:.3f} мс "
   f"и движок об этом не спрашивают")

settings_health = ServiceSettings(engine_url="http://127.0.0.1:8000/v1",
                                  model="Qwen3-32B", engine_model="Qwen3-32B-Q4_K_M",
                                  quantization="Q4_K_M", inference="llama.cpp",
                                  token="x" * MIN_TOKEN_LENGTH)
payload = health_payload(settings_health, ModelFacts(
    settings_health.engine_model, settings_health.quantization).snapshot())
assert payload["model"] == "Qwen3-32B", payload["model"]
assert payload["engine_model"] == "Qwen3-32B-Q4_K_M", payload["engine_model"]
assert payload["quantization"] == "Q4_K_M", payload["quantization"]
ok("«/health» отдаёт то же квантование, что сервис снял при старте: поле "
   "настроек стало источником, а не мёртвым")

# Главное: движок молчит, а ответ всё равно собран и собран мгновенно
silent = SilentEngine()
mute = ModelFacts(reader=silent)
spent = waited(mute.snapshot)
assert spent < 0.5, f"«/health» ждал движок {spent:.1f} с — это и есть та ошибка"
assert silent.entered.wait(2), "попытка спросить движок обязана уйти в фоновый поток"
assert mute.snapshot() == {}, "чего движок не сказал, того в ответе быть не должно"
ok(f"движок молчит — снимок фактов пуст и получен за {spent * 1000:.3f} мс, "
   f"ожидание ушло в фоновый поток")

current = "20260817-101500"
payload = health_payload(settings_health, mute.snapshot(), busy=True,
                         current_run_id=current, memory_bandwidth=None)
assert payload["status"] == "ok", payload
assert payload["engine_model"] == "" and payload["quantization"] == "", payload
assert payload["busy"] is True and payload["current_run_id"] == current, payload
assert payload["version"] and payload["methodology_version"], payload
assert payload["engine_url"] == settings_health.engine_url, payload
assert payload["memory_bandwidth"] is None, payload
ok("без фактов о модели ответ не отказ, а тот же ответ с пустыми полями: "
   "жив сервис, молчит движок")

# Пока фоновая попытка висит, второй такой же не заводится: иначе частый
# опрос `/health` наплодил бы поток на каждый запрос
before = silent.calls
for _ in range(5):
    assert waited(mute.snapshot) < 0.5
assert silent.calls == before, (silent.calls, before)
ok(f"повторные запросы висящую попытку не множат: обращений к движку "
   f"по-прежнему {silent.calls}")

# И неудача не запоминается навсегда: движок поднялся — факты появились
silent.answer = {"model": "Qwen3-32B-Q4_K_M", "quantization": "Q4_K_M"}
silent.release.set()
assert settled(mute), "фоновая попытка обязана завершиться"
assert mute.snapshot() == silent.answer, mute.snapshot()
ok("движок ответил на фоновую попытку — факты появились без перезапуска сервиса")

# Отрицательный кэш: движок промолчал — повторяем, но не на каждый запрос
quiet = SilentEngine(answer={})
quiet.release.set()
patient = ModelFacts(reader=quiet, retry_s=60.0)
patient.snapshot()
assert settled(patient) and not patient.known
for _ in range(5):
    patient.snapshot()
assert quiet.calls == 1, quiet.calls
ok(f"пустой ответ движка запомнен на минуту: попыток {quiet.calls}, а не по одной "
   f"на каждый запрос «/health»")

impatient = ModelFacts(reader=quiet, retry_s=0.0)
impatient.snapshot()
assert settled(impatient)
impatient.snapshot()
assert settled(impatient)
assert quiet.calls >= 3, quiet.calls
ok("по истечении паузы попытка повторяется: молчание движка не запоминается навсегда")

# Молчание после ответа известного не отменяет: движок сказал один раз,
# и забывать это из-за неудачного второго запроса нельзя
remembered = ModelFacts(model="Qwen3-32B-Q4_K_M")
remembered.remember("", "")
assert remembered.snapshot() == {"model": "Qwen3-32B-Q4_K_M"}, remembered.snapshot()
remembered.remember(quantization="Q4_K_M")
assert remembered.snapshot()["quantization"] == "Q4_K_M"
ok("пустой ответ не затирает уже известное, а непустой дополняет")


print()
print("Расхождение окружения с заявленным")

assert environment_mismatch(slots=1, context_limit=262144,
                            expected_context=262144) == []
ok("один слот и совпавший контекст расхождением не считаются")

# Тот самый случай из исследования: сломанный скрипт запуска убрал --ctx-size
# и поднял четыре слота вместо одного, а замер выдал 2087.70 t/s
four_slots = environment_mismatch(slots=4, context_limit=65536,
                                  expected_context=262144)
assert len(four_slots) == 2, four_slots
assert "4 слотами" in four_slots[0], four_slots[0]
assert "65536" in four_slots[1] and "262144" in four_slots[1], four_slots[1]
ok(f"четыре слота и урезанный контекст дают два расхождения: {four_slots[0][:44]}…")

assert environment_mismatch(slots=2, context_limit=None, expected_context=None), \
    "лишние слоты — расхождение и без заявленного контекста"
assert environment_mismatch(slots=None, context_limit=None,
                            expected_context=262144), \
    "непрочитанный потолок при заявленном — тоже повод пометить прогон"
assert environment_mismatch(slots=None, context_limit=None,
                            expected_context=None) == [], \
    "ничего не известно и ничего не заявлено — помечать нечего"
assert environment_mismatch(slots=1, context_limit=524288,
                            expected_context=262144) == [], \
    "контекст больше заявленного расхождением не является"
ok("частичные данные разбираются без ложных срабатываний")


print()
print("Факты о модели: квантование, имя, приоритет над ручным вводом")

# `model_ftype` приезжает и строкой, и числовым кодом — сборки llama.cpp
# расходятся в этом между версиями
assert parse_quantization("Q4_K_M") == "Q4_K_M"
assert parse_quantization("MOSTLY_Q4_K_M") == "Q4_K_M"
assert parse_quantization("mostly Q5_K_M - Medium") == "Q5_K_M"
assert parse_quantization(15) == "Q4_K_M", parse_quantization(15)
assert parse_quantization("15") == "Q4_K_M"
assert parse_quantization(32) == "BF16" and parse_quantization(18) == "Q6_K"
assert parse_quantization(1) == "F16" and parse_quantization(0) == "F32"
ok("квантование из model_ftype: строка, строка с приставкой и числовой код")

assert parse_quantization(999) == "", "неизвестный код обязан давать пусто"
assert parse_quantization(None) == "" and parse_quantization(True) == ""
assert parse_quantization("") == "" and parse_quantization("не квантование") == ""
ok("неизвестный код и мусор дают пусто, а не выдуманное обозначение")

# Имя файла GGUF — единственный источник, когда своего поля движок не отдаёт
assert quantization_from_name("qwen3-32b-instruct-Q4_K_M.gguf") == "Q4_K_M"
assert quantization_from_name("/models/gpt-oss-20b-MXFP4.gguf") == "MXFP4"
assert quantization_from_name("unsloth/Qwen3.8-27B-GGUF:UD-Q8_K_XL") == "Q8_K_XL"
assert quantization_from_name("Meta-Llama-3-70B-IQ3_XS.gguf") == "IQ3_XS"
ok("квантование вынимается из имени весов: Q4_K_M, MXFP4, UD-Q8_K_XL, IQ3_XS")

# «Qwen3» начинается с той же буквы, что и «Q4_K_M», и без требования цифры
# после «Q» модель Qwen превратилась бы в схему квантования
assert quantization_from_name("Qwen3-32B") == "", quantization_from_name("Qwen3-32B")
assert quantization_from_name("mistral-large") == ""
ok("имя без квантования его и не даёт: «Qwen3-32B» схемой не становится")

# Версия движка из заголовка `Server`: у llama.cpp там имя сборки, у vLLM
# и SGLang — веб-слой, на котором они написаны. «uvicorn» уже уезжал в поле
# версии движка и попадал в историю вместо настоящего номера
assert environment_module.engine_version_from_header("llama.cpp") == "llama.cpp"
assert environment_module.engine_version_from_header("llama.cpp/b10446") == "llama.cpp/b10446"
assert environment_module.engine_version_from_header("uvicorn") == ""
assert environment_module.engine_version_from_header(" Uvicorn ") == ""
assert environment_module.engine_version_from_header("nginx/1.25.3") == ""
assert environment_module.engine_version_from_header("") == ""
ok("заголовок Server: имя движка остаётся, «uvicorn» и «nginx» отбрасываются")

# Движок узнаётся по тому, какой путь ответил: у каждого он свой. Раньше тип
# движка выбирался руками, и «vLLM» в истории значило лишь то, что человек
# не забыл переключить список
asked = []


def fake_probe(answers):
    """Заглушка справочного запроса: сети в самопроверке нет"""
    def _get_json(url, api_key="local", body=None):
        path = "/" + url.split("://", 1)[-1].split("/", 1)[1]
        asked.append(path)
        return answers.get(path)
    return _get_json


original_get_json = environment_module._get_json
original_header = environment_module.read_engine_server_header
try:
    environment_module.read_engine_server_header = lambda base_url: ""

    environment_module._get_json = fake_probe({"/version": {"version": "0.27.1"}})
    assert environment_module.read_engine_identity("http://host:8000/v1") == \
        ("vLLM", "0.27.1"), environment_module.read_engine_identity("http://host:8000/v1")
    ok("vLLM опознан по своему `/version`: движок и версия одним опросом")

    asked.clear()
    environment_module._get_json = fake_probe(
        {"/get_server_info": {"sglang_version": "0.4.1"}})
    assert environment_module.read_engine_identity("http://host:30000") == \
        ("SGLang", "0.4.1")
    assert asked[0] == "/api/version", asked
    ok("SGLang опознан по `/get_server_info`: однозначные пути спрашиваются первыми")

    environment_module._get_json = fake_probe({"/api/version": {"version": "0.5.7"}})
    assert environment_module.read_engine_identity("http://host:11434") == \
        ("Ollama", "0.5.7")

    # llama.cpp узнаётся по самому факту ответа `/props`: у остальных этого
    # пути нет вовсе, и версия приходит оттуда же
    environment_module._get_json = fake_probe({})
    assert environment_module.read_engine_identity(
        "http://host:8000/v1", props={"build_info": "b10446"}) == ("llama.cpp", "b10446")
    ok("llama.cpp и Ollama опознаются своими путями: `/props` и `/api/version`")

    assert environment_module.read_engine_identity("http://host:8000/v1") == ("", ""), \
        "молчащий движок не повод выдумывать ни движок, ни версию"
finally:
    environment_module._get_json = original_get_json
    environment_module.read_engine_server_header = original_header
ok("движок, не ответивший ни на один путь, остаётся неопознанным, а не угаданным")

# Живость движка: один дешёвый запрос вместо получаса стука в мёртвый порт.
# Ответ любой, даже 404, означает живой процесс на порту — беда только отказ
# соединения и таймаут
class FakeResponse:
    """Ответ, которому от нас нужен только сам факт своего существования"""

    status_code = 404


original_requests_get = environment_module.requests.get
try:
    environment_module.requests.get = lambda url, **kw: FakeResponse()
    assert environment_module.engine_alive("http://host:8000/v1") is True

    def refuse(url, **kw):
        raise environment_module.requests.RequestException("connection refused")

    environment_module.requests.get = refuse
    assert environment_module.engine_alive("http://host:8000/v1") is False
finally:
    environment_module.requests.get = original_requests_get
ok("живость движка: любой ответ считается жизнью, отказ соединения — смертью")

# Командная строка — последний довод и самый надёжный источник: она снята
# с самого процесса. Порядок проверки важен, `sglang.launch_server` запускается
# питоном, в пути которого может встретиться и слово vllm
assert environment_module.engine_kind_from_command(
    "vllm serve /models/Qwen3-32B --port 8000") == "vLLM"
assert environment_module.engine_kind_from_command(
    "python -m vllm.entrypoints.openai.api_server --model x") == "vLLM"
assert environment_module.engine_kind_from_command(
    "/venv/bin/python -m sglang.launch_server --model-path x") == "SGLang"
assert environment_module.engine_kind_from_command(
    "/usr/bin/llama-server -m model.gguf --ctx-size 262144") == "llama.cpp"
assert environment_module.engine_kind_from_command("ollama serve") == "Ollama"
assert environment_module.engine_kind_from_command("") == ""
assert environment_module.engine_kind_from_command("/opt/bin/serve --port 8000") == ""
ok("движок читается из командной строки запуска: vllm, sglang, llama-server, ollama")

assert quantization_from_command(
    "vllm serve /models/Qwen3-32B --quantization awq --port 8000") == "AWQ"
assert quantization_from_command("python -m sglang.launch_server -q gptq") == "GPTQ"
assert quantization_from_command("llama-server -m model.gguf --ctx-size 262144") == ""
ok("квантование читается из флагов запуска движка: --quantization, -q")

# Мягкое сравнение имён: одну модель называют по-разному, и придираться
# к записи нельзя — иначе предупреждения перестанут читать
assert normalize_model_name("qwen3-32b-instruct-q4_k_m.gguf") == "qwen332binstruct"
assert model_mismatch("Qwen3-32B", "qwen3-32b") == "", "регистр расхождением не считается"
assert model_mismatch("Qwen3_32B", "qwen3-32b") == "", "разделители тоже"
assert model_mismatch("Qwen3-32B", "/models/qwen3-32b-instruct-q4_k_m.gguf") == "", \
    "путь, расширение и суффикс квантования к имени модели не относятся"
ok("мягкое сравнение имён: регистр, разделители и суффикс квантования прощаются")

conflict = model_mismatch("Qwen3-32B", "Llama-3-70B-Instruct")
assert conflict and "Qwen3-32B" in conflict and "Llama-3-70B-Instruct" in conflict, conflict
ok(f"явное расхождение названо словами: {conflict[:60]}…")

# Оно же — частью общего списка расхождений: читателю таблицы всё равно,
# чем именно прогон испорчен, ему важно, что испорчен
wrong_model = environment_mismatch(slots=1, context_limit=262144,
                                   expected_context=262144,
                                   declared_model="Qwen3-32B",
                                   actual_model="Llama-3-70B")
assert len(wrong_model) == 1 and "Llama-3-70B" in wrong_model[0], wrong_model
assert environment_mismatch(slots=1, context_limit=262144, expected_context=262144,
                            declared_model="Qwen3-32B", actual_model="") == [], \
    "движок не назвал модель — сравнивать не с чем, и это не расхождение"
ok("расхождение модели попадает в общий список окружения")

# Факты: словарь только из того, что удалось снять
full = Environment(
    engine_model="Qwen3-32B-Q4_K_M", engine_quantization="Q4_K_M",
    engine_version="b10446", engine_kind="llama.cpp",
    engine_command="llama-server -m model.gguf",
    engine_context_limit=262144,
    gpus=[GpuCard(index=0, name="NVIDIA RTX 6000 Ada Generation"),
          GpuCard(index=1, name="NVIDIA RTX 6000 Ada Generation")],
)
facts = engine_facts(full)
assert facts["model"] == "Qwen3-32B-Q4_K_M" and facts["quantization"] == "Q4_K_M"
assert facts["engine"] == "llama.cpp"
assert facts["engine_version"] == "b10446"
assert facts["launch"] == "llama-server -m model.gguf"
assert facts["gpu_count"] == 2 and len(facts["gpu_models"]) == 2
assert facts["context_limit"] == 262144
ok(f"engine_facts собирает снятое замером: {', '.join(sorted(facts))}")

empty = engine_facts(Environment())
assert empty == {}, empty
partial = engine_facts(Environment(engine_model="Qwen3-32B",
                                   engine_version="неизвестно"))
assert partial == {"model": "Qwen3-32B"}, partial
ok("ключа, который снять не удалось, в фактах нет вовсе: ни пустой строки, "
   "ни «неизвестно»")

# Замер по сети: карты принадлежат рабочему столу, а не серверу с движком,
# и подставлять их как факт о движке нельзя
remote = engine_facts(Environment(engine_model="Qwen3-32B", engine_local=False,
                                  engine_command="что-то местное",
                                  gpus=[GpuCard(index=0, name="NVIDIA GeForce RTX 3060")]))
assert "gpu_models" not in remote and "launch" not in remote, remote
assert remote["model"] == "Qwen3-32B", remote
ok("движок на другой машине: местные карты и командная строка фактами не считаются")

# Главное правило: факт бьёт ручной ввод, а поле без факта остаётся ручным
manual = {
    "model": "Qwen3 32B (кажется)",
    "quantization": "",
    "inference_version": "b10000",
    "launch_args": "как-то так --ctx-size 262144",
    "gpu_models": ["RTX 6000"],
    "gpu_count": 1,
    "description": "мой прогон",
}
merged = apply_facts(manual, {"model": "Qwen3-32B-Q4_K_M", "quantization": "Q4_K_M",
                              "engine": "vLLM", "engine_version": "b10446"})
assert merged["model"] == "Qwen3-32B-Q4_K_M", merged["model"]
assert merged["quantization"] == "Q4_K_M"
assert merged["inference_version"] == "b10446"
assert merged["inference"] == "vLLM", merged["inference"]
assert merged["sources"]["model"] == SOURCE_ENGINE
assert merged["sources"]["quantization"] == SOURCE_ENGINE
assert merged["sources"]["inference"] == SOURCE_ENGINE
assert merged["sources"]["inference_version"] == SOURCE_ENGINE
ok("факт перекрывает ручной ввод и помечается «engine»: опознанный движок тоже")

assert merged["launch_args"] == "как-то так --ctx-size 262144", merged["launch_args"]
assert merged["gpu_models"] == ["RTX 6000"] and merged["gpu_count"] == 1
assert merged["sources"]["launch_args"] == SOURCE_USER
assert merged["sources"]["gpu_models"] == SOURCE_USER
assert merged["sources"]["gpu_count"] == SOURCE_USER
ok("поле без факта остаётся ручным и помечается «user»")

assert manual["model"] == "Qwen3 32B (кажется)", "исходный словарь трогать нельзя"
assert "sources" not in manual, "пометки обязаны лечь в новый словарь"
assert merged["description"] == "мой прогон", "чужие поля шапки обязаны уцелеть"
ok("apply_facts возвращает новый словарь, не портя исходный")

nothing = apply_facts({"model": "", "gpu_models": [], "gpu_count": 0}, {})
assert nothing["sources"] == {}, nothing["sources"]
ok("пустое поле без факта источника не получает: помечать нечего")


print()
print("Старый прогон из истории читается без пометок")

from runner.result import RunResult  # noqa: E402

old = {
    "run_id": "20260101-120000",
    "started_at": "2026-01-01T12:00:00",
    "finished_at": "2026-01-01T12:30:00",
    "measure_mode": "network",
    "target": {"inference": "llama.cpp", "model": "Qwen3-32B",
               "gpu_count": 2, "launch_args": "llama-server"},
    "tests": {"latency": {"status": "ok", "metrics": {"ttft_median": 0.42}}},
}
restored = RunResult.from_dict(old)
assert restored.target["model"] == "Qwen3-32B", restored.target
assert restored.target["quantization"] == "", "недостающее квантование — пустая строка"
assert restored.target["sources"] == {}, restored.target["sources"]
assert restored.source_of("model") == "", "источник старого прогона неизвестен"
assert restored.flat_metrics()["ttft_median"] == 0.42, "метрики обязаны уцелеть"
ok("прогон, сохранённый до появления пометок, читается и не теряет метрик")

fresh = RunResult.from_dict({
    "run_id": "20260817-101500", "started_at": "", "finished_at": "",
    "target": {"model": "Qwen3-32B-Q4_K_M", "quantization": "Q4_K_M",
               "sources": {"model": SOURCE_ENGINE, "launch_args": SOURCE_USER}},
    "tests": {},
})
assert fresh.source_of("model") == SOURCE_ENGINE
assert fresh.source_of("launch_args") == SOURCE_USER
assert fresh.source_of("description") == "", "непомеченное поле — пустой источник"
ok("свежий прогон доносит пометки источников до читателя")


print()
print("Мягкая деградация сбора окружения")

static_rows = parse_smi_csv(
    "0, NVIDIA RTX 6000 Ada Generation, 580.65.06, 49140\n"
    "1, NVIDIA RTX 6000 Ada Generation, 580.65.06, 49140\n",
    ("index", "name", "driver_version", "memory.total"),
)
assert len(static_rows) == 2, static_rows
usage_rows = parse_smi_csv(
    "0, 45210, 97, 291.44, 300.00, 71, 0x0000000000000000\n"
    "1, [N/A], [N/A], [Not Supported], 300.00, 68, 0x0000000000000004\n",
    ("index", "memory.used", "utilization.gpu", "power.draw", "power.limit",
     "temperature.gpu", "clocks_throttle_reasons.active"),
)
cards = cards_from_rows(static_rows, usage_rows)
assert cards[0].name.startswith("NVIDIA") and cards[0].memory_total_mb == 49140
assert cards[0].utilization_pct == 97 and cards[0].power_w == 291.44
assert cards[1].memory_used_mb is None and cards[1].power_w is None, \
    "«[N/A]» обязано становиться пустым полем, а не нулём"
assert cards[1].temperature_c == 68, "отказ одного поля не должен уносить соседние"
assert cards[1].throttle == "0x0000000000000004", "причина троттлинга обязана дойти"
ok("вывод nvidia-smi разобран, неподдерживаемые поля пусты, соседние целы")

assert parse_smi_csv("0, карта\n", ("index", "name", "driver_version")) == [], \
    "строка с другим числом колонок обязана отбрасываться целиком"
ok("строка со сдвигом колонок отброшена, а не разобрана наполовину")

assert parse_number("300.00 W") == 300.0 and parse_number("[N/A]") is None
assert parse_number("") is None and parse_number("не число") is None
ok("числа из ячеек разбираются, мусор даёт пусто")

# Машина без карт: сбор обязан вернуть пустой список и объяснить, почему
original_command = environment_module._run
environment_module._run = lambda command, timeout=10.0: None
try:
    cards, driver, note = read_gpus()
    assert cards == [] and driver == "", (cards, driver)
    assert "nvidia-smi" in note, note
    assert read_usage() == [], "снимок нагрузки без nvidia-smi обязан быть пустым"
    ok(f"без nvidia-smi прогон не падает: {note}")
finally:
    environment_module._run = original_command

assert host_port("http://127.0.0.1:8000/v1") == ("127.0.0.1", 8000)
assert host_port("http://10.10.1.32:8000/v1") == ("10.10.1.32", 8000)
assert host_port("https://example.org/v1") == ("example.org", 443)
ok("хост и порт движка разбираются из адреса, порт по схеме подставляется")

assert is_local_host("127.0.0.1") and is_local_host("localhost") and is_local_host("::1")
ok("петлевые адреса опознаются без обращения к сети")

command, note = read_engine_command("http://198.51.100.7:8000/v1")
assert command == "" and "не на этой машине" in note, (command, note)
ok(f"движок на другой машине: командная строка пуста и объяснено почему")

command, note = read_engine_command("http://127.0.0.1")
assert command == "", command
ok("на локальном адресе без движка командная строка пуста, исключения нет")


print()
print("Скорость ОЗУ: замер при старте и подстановка в каждый прогон")

import core.memory_bench as memory_bench_module  # noqa: E402
from core.memory_bench import (  # noqa: E402
    DEFAULT_BUFFER_MB,
    TOTAL_BUDGET_MB,
    MemoryBandwidth,
    _budget_mb,
    _run_round,
    measure_memory_bandwidth,
)
from service.serve import ANY_HOST, LOOPBACK_HOST, parse_args  # noqa: E402

# Умолчание прослушки решает, виден ли сервис из сети. Сместится оно молча —
# и либо порт закроется у всех, кто уже ходит к серверу, либо, наоборот,
# откроется там, где его закрывали ключом. Проверка сторожевая: она про
# договорённость с документацией, а не про поведение uvicorn
args = parse_args(["--engine", "http://127.0.0.1:8000/v1"])
assert args.host == ANY_HOST, args.host
settings_host = ServiceSettings(engine_url="http://127.0.0.1:8000/v1",
                                model="m").host
assert settings_host == ANY_HOST, settings_host
ok(f"по умолчанию сервис слушает {ANY_HOST}: он для того и стоит на машине "
   f"с картами, чтобы к нему ходили с рабочей")

args = parse_args(["--engine", "http://127.0.0.1:8000/v1",
                   "--host", LOOPBACK_HOST])
assert args.host == LOOPBACK_HOST, args.host
ok(f"прослушка уводится на петлю явным ключом --host {LOOPBACK_HOST}")

assert ServiceSettings(engine_url="http://127.0.0.1:8000/v1",
                       model="m").memory_bench is True, \
    "замер памяти обязан идти по умолчанию: о машине он рассказывает больше, " \
    "чем строка «64 ГБ DDR4»"
ok("замер скорости ОЗУ включён по умолчанию")

args = parse_args(["--engine", "http://127.0.0.1:8000/v1"])
assert args.memory_bench is True, args
args = parse_args(["--engine", "http://127.0.0.1:8000/v1", "--no-memory-bench"])
assert args.memory_bench is False, args
ok("ключ --no-memory-bench отключает замер, по умолчанию он включён")

measured = MemoryBandwidth(copy_gbps=42.7, read_gbps=51.2, write_gbps=38.4,
                           threads=8, buffer_mb=256, repeats=3)
env = Environment().with_memory_bandwidth(measured)
assert env.hardware.memory.bandwidth is measured
snapshot = env.to_dict()
assert snapshot["hardware"]["memory"]["bandwidth"]["copy_gbps"] == 42.7, snapshot
ok("замер, снятый при старте, доезжает до паспорта машины в схеме прогона")

# Второй прогон получает то же число: память за время работы сервиса
# не меняется, и перемерять её перед каждым замером означало бы нагружать
# машину ровно тогда, когда на ней меряют движок
again = Environment().with_memory_bandwidth(measured).to_dict()
assert again["hardware"]["memory"]["bandwidth"] == \
    snapshot["hardware"]["memory"]["bandwidth"]
ok("во всех прогонах сервиса лежит один и тот же замер, снятый при старте")

assert Environment().with_memory_bandwidth(None).hardware.memory.bandwidth is None
ok("не состоявшийся замер оставляет поле пустым, а не роняет сбор окружения")

# Буферов два на поток, и занять всю память машины замер права не имеет:
# рядом стоит движок с весами модели. Бюджет задан явно: по умолчанию он
# считается от свободной памяти, и проверка зависела бы от того, сколько её
# в момент прогона
budget = measure_memory_bandwidth(buffer_mb=DEFAULT_BUFFER_MB, repeats=1,
                                  threads=64, budget_mb=TOTAL_BUDGET_MB)
allowed = TOTAL_BUDGET_MB // (2 * DEFAULT_BUFFER_MB)
assert budget.threads == allowed, (budget.threads, allowed)
assert budget.threads * budget.buffer_mb * 2 <= TOTAL_BUDGET_MB
ok(f"потоки урезаны под явный бюджет памяти: {budget.threads} по "
   f"{budget.buffer_mb} МБ вместо 64 — это "
   f"{budget.threads * budget.buffer_mb * 2} МБ из {TOTAL_BUDGET_MB} МБ")

# Бюджет по умолчанию — доля свободной памяти, но не меньше прежней
# константы: на маленькой машине поведение остаётся тем же, на серверной
# с восемью каналами восемь потоков полосу не выбирают
assert _budget_mb() >= TOTAL_BUDGET_MB, _budget_mb()
default = measure_memory_bandwidth(buffer_mb=DEFAULT_BUFFER_MB, repeats=1,
                                   threads=64)
assert default.threads >= allowed, (default.threads, allowed)
ok(f"бюджет по умолчанию не ниже {TOTAL_BUDGET_MB} МБ: {_budget_mb()} МБ, "
   f"{default.threads} поток(ов) вместо {allowed}")

# Упавшая задача не вешает вызывающий поток: барьеры снимаются, наружу
# уходит RuntimeError с причиной. Замер зовётся при старте сервиса, так что
# вечное ожидание здесь было бы зависанием старта
started = time.time()
try:
    _run_round([lambda: (_ for _ in ()).throw(ValueError("буфер уехал")),
                lambda: None])
    raise AssertionError("сорванный раунд обязан подняться исключением")
except RuntimeError as e:
    reason = str(e)
    assert "буфер уехал" in reason, reason
assert time.time() - started < 30, "раунд с падающей задачей завис"
after = measure_memory_bandwidth(buffer_mb=16, repeats=1, threads=2)
assert not after.error and after.copy_gbps, after
ok(f"падение внутри раунда не вешает замер: {reason[:60]}…, "
   f"следующий замер прошёл")

# Сорванный раунд доезжает до вызывающего полем `error`, а не исключением:
# сервис снимает замер при старте, и падать из-за него он не должен
original_round = memory_bench_module._run_round
memory_bench_module._run_round = \
    lambda jobs: (_ for _ in ()).throw(RuntimeError("раунд сорван: нет памяти"))
try:
    broken = measure_memory_bandwidth(buffer_mb=16, repeats=1, threads=2)
finally:
    memory_bench_module._run_round = original_round
assert broken.error and "раунд сорван" in broken.error, broken
assert not broken.known and broken.copy_gbps is None, broken
assert broken.read_gbps is None and broken.write_gbps is None, broken
assert Environment().with_memory_bandwidth(broken).to_dict()  # сбор не падает
ok(f"неудавшийся замер объяснён и оставил метрики пустыми: {broken.error}")


print()
print(f"Все проверки пройдены: {checks}")
