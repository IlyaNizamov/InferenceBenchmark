"""
Самопроверка профиля сэмплирования без движка инференса

Проверяется всё, чем профиль отличается от прежней константы: незаданное
значение не уходит в тело запроса вовсе, заданное уходит, `seed` шлётся
всегда, `top_k` попадает в тело обоими путями (полем — движкам, которые его
понимают, и через `extra_body` — клиенту langchain), а прочитанные у движка
значения разбираются из всех трёх форматов, в которых их отдают.

Отдельно проверяется тело, которое реально уходит движку: клиент langchain
подменяется заглушкой, и по записанным телам видно и совпадение с SSE-клиентом,
и откат на минимальный набор полей, когда движок ответил 400 на неизвестное
поле. По промежуточным словарям тестера этого не проверить — они подставляются
привязкой, и проверка по ним проверяла бы саму себя.

Смысл в том, что «не задано» и «ноль» — разные вещи, и перепутать их стоит
дорого. Ноль температуры — это жадное декодирование, которое часть моделей
прямо запрещает: под грамматикой Structured Output оно уводит ответ
в бесконечный повтор, и проверка исправности сборки объявляет поломкой
исправную сборку. Не заданная температура — это температура из настроек
модели, то есть та, с которой её выпускали.

Сети и движка проверке не нужно: ответы справочных запросов подменяются.

    .venv/Scripts/python.exe scripts/check_sampling_math.py
"""

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path

import requests
from langchain_openai import ChatOpenAI

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.context import RunConfig, RunContext  # noqa: E402
from core.engine_info import EngineProbe  # noqa: E402
from core.prompts import TEST_CASES, json_schema_format  # noqa: E402
from core.quality import QualityTester  # noqa: E402
from core.registry import (  # noqa: E402
    STATUS_FAILED,
    STATUS_OK,
    STATUS_SKIPPED,
    STATUS_UNRELIABLE,
    TESTS_BY_ID,
)
from core.sampling import (  # noqa: E402
    DEFAULT_SEED,
    SamplingProfile,
    engine_defaults,
    from_engine,
    greedy,
)
from core.streaming import StreamClient, StreamOptions  # noqa: E402
from core import throughput  # noqa: E402
from core.throughput import (  # noqa: E402
    GENERATION_MAX_TOKENS,
    WARMUP_MAX_TOKENS,
    ThroughputTester,
    measured_speeds,
)
from runner.run import _outcome_for  # noqa: E402

checks = 0


def ok(message: str):
    global checks
    checks += 1
    print(f"  OK  {message}")


MESSAGES = [{"role": "user", "content": "вопрос"}]


def body(client: StreamClient, **kwargs) -> dict:
    """Тело запроса, которое клиент собрал бы для движка"""
    return client.build_body(MESSAGES, StreamOptions(max_tokens=64, **kwargs))


print("Незаданное значение не уходит в тело запроса")

default = body(StreamClient("http://движок/v1", "модель"))
for field in ("temperature", "top_p", "top_k"):
    assert field not in default, \
        f"«{field}» не задан — движок обязан применить своё значение, а не наше"
assert default["seed"] == DEFAULT_SEED, \
    "зерно шлётся всегда: на нём держится воспроизводимость при любой температуре"
assert default["max_tokens"] == 64
ok("профиль по умолчанию: полей сэмплирования нет, зерно на месте")

# Ноль — это значение, а не пустота: он обязан уехать в тело
zero = body(StreamClient("http://движок/v1", "модель", sampling=greedy()))
assert zero["temperature"] == 0.0, \
    "ноль температуры — осмысленный режим, и молча пропасть он не должен"
assert zero["top_p"] == 1.0
ok("жадное декодирование задаётся явно и доезжает до тела запроса нулём")

read = body(StreamClient("http://движок/v1", "модель",
                         sampling=from_engine(1.0, 0.95, 20, "/props")))
assert (read["temperature"], read["top_p"], read["top_k"]) == (1.0, 0.95, 20), read
ok("прочитанные у движка значения уезжают в тело все три")

# Профиль запроса важнее профиля клиента: тест, которому нужен свой режим,
# обязан уметь его задать, не заводя второго клиента
client = StreamClient("http://движок/v1", "модель",
                      sampling=from_engine(1.0, 0.95, 20, "/props"))
override = body(client, sampling=greedy())
assert override["temperature"] == 0.0 and "top_k" not in override, override
assert body(client)["temperature"] == 1.0, "профиль клиента обязан уцелеть"
ok("профиль запроса перекрывает профиль клиента и не портит его")


print("Описание профиля для отчёта и базы")

assert not engine_defaults().explicit
assert from_engine(1.0, None, None, "/props").explicit, \
    "прочитано хоть одно значение — профиль уже не пустой"
assert "не прочитаны" in engine_defaults().describe(), engine_defaults().describe()

text = from_engine(1.0, 0.95, 20, "/props → params").describe()
assert "temperature 1" in text and "top_p 0.95" in text and "top_k 20" in text, text
assert "/props" in text, "источник обязан быть в описании: без него нечего перепроверять"
# Дробная часть не должна тянуть хвост нулей: в шапке отчёта это мусор
assert "1.0000" not in text and "0.9500" not in text, text
ok(f"описание профиля читается человеком: «{text}»")


print("Разбор ответов движка")

# llama.cpp прячет значения на уровень глубже, в `params`
props_new = {"default_generation_settings": {
    "n_ctx": 4096,
    "params": {"temperature": 0.8, "top_p": 0.95, "top_k": 40, "n_predict": -1},
}}
found = EngineProbe._sampling_from_mapping(props_new["default_generation_settings"]["params"])
assert found == {"temperature": 0.8, "top_p": 0.95, "top_k": 40}, found
assert "n_predict" not in found, "берём только то, за чем пришли"
ok("llama.cpp: значения разобраны из default_generation_settings.params")

# Ollama отдаёт параметры Modelfile текстом, и одно имя встречается дважды
lines = EngineProbe._sampling_from_lines(
    'stop "<|im_start|>"\nstop "<|im_end|>"\ntemperature 0.6\ntop_k 20\ntop_p 0.95\n')
assert lines == {"temperature": 0.6, "top_k": 20, "top_p": 0.95}, lines
ok("Ollama: значения разобраны из построчного формата, лишние строки не мешают")

# Мусор в значении не должен превращаться в число
assert EngineProbe._sampling_from_lines("temperature ноль\ntop_k -5\n") == {}, \
    "нечисловое значение и отрицательный top_k — это не настройки, а мусор"
assert EngineProbe._sampling_from_mapping({"temperature": True}) == {}, \
    "bool — подкласс int, и True превратился бы в температуру 1.0"
assert EngineProbe._sampling_from_mapping({"temperature": -1}) == {}, \
    "отрицательная температура — признак того, что поле означает другое"
assert EngineProbe._sampling_from_mapping({"temperature": 0}) == {"temperature": 0.0}, \
    "ноль — законное значение, и терять его нельзя"
ok("мусор в полях движка отбрасывается, а ноль сохраняется")


print("Опрос движка целиком")


class FakeResponse:
    """Ответ движка, какой ждёт `EngineProbe`"""

    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        if self.payload is None:
            raise requests.HTTPError("404 Not Found")

    def json(self):
        return self.payload


class FakeSession:
    """
    Сессия-заглушка вместо requests

    Подменяется именно сессия, а не методы `EngineProbe`: кэш ответов живёт
    внутри них, и заглушка на уровне выше проверяла бы саму себя.
    """

    def __init__(self, answers):
        self.answers = answers
        self.requests = []
        self.headers = {}

    def get(self, url, timeout=None):
        return self._answer(url)

    def post(self, url, json=None, timeout=None):
        return self._answer(url)

    def _answer(self, url):
        path = url.replace("http://движок", "")
        self.requests.append(path)
        if path not in self.answers:
            return FakeResponse(None)
        return FakeResponse(self.answers[path])

    def close(self):
        pass


class FakeProbe(EngineProbe):
    """Опрос с подменёнными ответами: сети и движка проверке не нужно"""

    def __init__(self, answers):
        super().__init__("http://движок/v1", model="модель")
        self.session = FakeSession(answers)

    @property
    def requests(self):
        return self.session.requests


# llama.cpp: и потолок, и настройки лежат в одном документе
probe = FakeProbe({"/props": {"default_generation_settings": {
    "n_ctx": 8192, "params": {"temperature": 0.8, "top_p": 0.95, "top_k": 40}}}})
info = probe.read()
assert info.context_limit == 8192
assert (info.sampling.temperature, info.sampling.top_p, info.sampling.top_k) == (0.8, 0.95, 40)
assert "/props" in info.sampling.source, info.sampling.source
ok(f"llama.cpp: за один обход прочитаны и потолок, и сэмплирование ({info.sampling.source})")

# vLLM настроек не отдаёт вовсе — и это обычный случай, а не сбой
probe = FakeProbe({"/v1/models": {"data": [{"id": "модель", "max_model_len": 131072}]}})
info = probe.read()
assert info.context_limit == 131072, "потолок обязан прочитаться и без настроек"
assert not info.sampling.explicit, \
    "выдумывать значения нельзя: движок применит свои, из настроек модели"
assert info.sampling.seed == DEFAULT_SEED
ok("vLLM: потолок прочитан, сэмплирование осталось за движком — это не сбой")

# Ollama: настройки в одном ответе с потолком, оба формата разом
probe = FakeProbe({"/api/show": {
    "model_info": {"qwen3.context_length": 40960},
    "parameters": "temperature 0.6\ntop_k 20\ntop_p 0.95\n"}})
info = probe.read()
assert info.context_limit == 40960
assert (info.sampling.temperature, info.sampling.top_k) == (0.6, 20)
ok("Ollama: потолок и настройки разобраны из одного ответа /api/show")

# Один и тот же документ не должен запрашиваться дважды: настройки читаются
# до потолка, и без кэша `/props` дёргался бы на каждый проход
probe = FakeProbe({"/props": {"default_generation_settings": {
    "n_ctx": 8192, "params": {"temperature": 0.8}}}})
probe.read()
assert probe.requests.count("/props") == 1, probe.requests
ok("справочный документ запрашивается один раз на прогон, а не на каждый проход")


print("Клиент langchain собирает те же настройки")

plain = ThroughputTester("vllm", "модель", "http://движок/v1")
params = plain.llm._default_params
for field in ("temperature", "top_p"):
    assert params.get(field) is None, \
        f"«{field}» без профиля не задаётся: значение подставит движок"
assert "top_k" not in params["extra_body"], params["extra_body"]
assert params["seed"] == DEFAULT_SEED
ok("langchain без профиля не навязывает движку ни температуру, ни top_p")

tuned = ThroughputTester("vllm", "модель", "http://движок/v1",
                         sampling=from_engine(1.0, 0.95, 20, "/props"))
params = tuned.llm._default_params
assert params["temperature"] == 1.0 and params["top_p"] == 0.95, params
# `top_k` нет в схеме OpenAI, и langchain кладёт такие поля только сюда
assert params["extra_body"]["top_k"] == 20, params
ok("langchain: top_k уезжает через extra_body, остальное обычными полями")

ollama = ThroughputTester("ollama", "модель", "http://движок",
                          sampling=from_engine(0.6, 0.95, 20, "/api/show"))
assert (ollama.llm.temperature, ollama.llm.top_p, ollama.llm.top_k) == (0.6, 0.95, 20)
assert ollama.llm.seed == DEFAULT_SEED
ok("у ChatOllama top_k — обычный параметр, и обходной путь ему не нужен")


print("Профиль без зерна")

# Движку, который на `seed` падает, зерно не шлётся — но остальное шлётся
no_seed = SamplingProfile(temperature=0.7, seed=None, source="вручную")
sent = body(StreamClient("http://движок/v1", "модель", sampling=no_seed))
assert "seed" not in sent and sent["temperature"] == 0.7, sent
ok("зерно можно снять, не теряя остальных настроек")


print()
print("Тело измерительного запроса скорости совпадает с телом SSE-клиента")

# Три расхождения между клиентами закрывались по одному и по одной причине:
# отчёт показывает скорость и латентность рядом как одно измерение, а мерились
# они разными запросами. Проверяется здесь именно тело запроса — на живом
# движке разницу видно только по числам, и списать её было бы не на что.
#
# Тело снимается перехватом на месте клиента движка: только там видно, что
# действительно уезжает по сети. Промежуточные словари тестера (`extra_body`,
# `ollama_options`) для этого не годятся — они подставляются привязкой, и
# проверка по ним проверяла бы саму себя.

# Ответ, какого langchain ждёт от клиента openai
CHAT_COMPLETION = {
    "id": "1", "object": "chat.completion", "created": 0, "model": "модель",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "ответ"}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
}
# Тот же ответ, но движок не сказал, сколько токенов выдал. Замер по нему
# не состоялся, хотя ошибки не было
MUTE_COMPLETION = {**CHAT_COMPLETION, "usage": None}

# Ответ родного клиента Ollama приходит потоком словарей
OLLAMA_CHUNK = {
    "model": "модель", "created_at": "", "done": True, "done_reason": "stop",
    "message": {"role": "assistant", "content": "ответ"},
    "prompt_eval_count": 10, "eval_count": 20,
}


def engine_error(status, field: str):
    """Отказ движка так, как его доносит клиент: кодом ответа и текстом"""
    if status is None:
        # Ошибка без кода ответа: сеть, таймаут, разбор — что угодно, кроме
        # заявления движка «такого поля я не знаю»
        return RuntimeError("движок отвалился")
    error = RuntimeError(f"Error code: {status} - поле «{field}» не поддержано")
    error.status_code = status
    return error


class Raw:
    """Обёртка ответа, какую возвращает `with_raw_response`"""

    def __init__(self, payload):
        self.payload = payload

    def parse(self):
        return self.payload


class FakeEngine:
    """
    Движок-заглушка на месте клиента openai: записывает тело и отвечает

    Args:
        rejects: поля, на которых движок отвечает 400 — так изображается
            сборка, не знающая необязательного поля
        schema_status: чем движок отвечает на `response_format`; None —
            принимает схему, число — код отказа, "silent" — отказ без кода
        mute: отвечать без `usage` — замер не состоялся, хотя ошибки не было
    """

    def __init__(self, rejects=(), schema_status=None, mute=False):
        self.rejects = tuple(rejects)
        self.schema_status = schema_status
        self.mute = mute
        self.bodies = []

    @property
    def with_raw_response(self):
        return self

    def create(self, **payload):
        # `extra_body` в теле запроса не выделен: клиент openai вливает его
        # в JSON, и движок видит поля вперемешку с остальными
        body = dict(payload)
        body.update(body.pop("extra_body", None) or {})
        self.bodies.append(body)

        for name in self.rejects:
            if name in body:
                raise engine_error(400, name)
        if self.schema_status is not None and "response_format" in body:
            status = None if self.schema_status == "silent" else self.schema_status
            raise engine_error(status, "response_format")
        return Raw(MUTE_COMPLETION if self.mute else CHAT_COMPLETION)

    @property
    def body(self) -> dict:
        """Тело последнего запроса; пусто — значит запрос до движка не дошёл"""
        assert self.bodies, "запрос до движка не дошёл"
        return self.bodies[-1]

    @property
    def schema_bodies(self) -> list:
        """Тела запросов, ушедших со строгой схемой"""
        return [body for body in self.bodies if "response_format" in body]


class FakeOllama:
    """То же для родного клиента Ollama: тело у неё своей формы"""

    def __init__(self, rejects=()):
        self.rejects = tuple(rejects)
        self.bodies = []

    def chat(self, **params):
        self.bodies.append(params)
        for name in self.rejects:
            if params.get(name) is not None:
                raise engine_error(400, name)
        return iter([OLLAMA_CHUNK])

    @property
    def body(self) -> dict:
        assert self.bodies, "запрос до движка не дошёл"
        return self.bodies[-1]


@contextmanager
def wired(engine):
    """
    Клиенты langchain, смотрящие в заглушку вместо сети

    Подменяется фабрика клиента, а не готовый клиент: откат на минимальное
    тело пересобирает клиента заново, и заглушка обязана пережить пересборку.
    """
    real_openai, real_ollama = throughput.ChatOpenAI, throughput.ChatOllama

    def openai_factory(**params):
        llm = real_openai(**params)
        llm.client = engine
        return llm

    def ollama_factory(**params):
        llm = real_ollama(**params)
        llm._client = engine
        return llm

    throughput.ChatOpenAI = openai_factory
    throughput.ChatOllama = ollama_factory
    try:
        yield engine
    finally:
        throughput.ChatOpenAI = real_openai
        throughput.ChatOllama = real_ollama


engine = FakeEngine()
with wired(engine):
    speed = ThroughputTester("vllm", "модель", "http://движок/v1")
    speed.warmup()
    warm_body = engine.body
    speed.single_request(TEST_CASES[0])
    plain_body = engine.body
    speed.single_request(TEST_CASES[0], use_structured_output=True)
    schema_body = engine.body

stream = body(StreamClient("http://движок/v1", "модель"))

assert plain_body["max_tokens"] == GENERATION_MAX_TOKENS, plain_body
# Именно `max_tokens`, а не `max_completion_tokens`: langchain переименовывает
# поле клиента, а старые сборки llama.cpp этого имени не знают — потолок
# молча не применился бы, и доля префилла в скорости зависела бы от того,
# сколько модель решила написать
assert "max_completion_tokens" not in plain_body, plain_body
assert stream["max_tokens"], "у SSE-клиента потолок обязателен по методике"
ok(f"потолок ответа задан обоим клиентам одним именем: max_tokens "
   f"{GENERATION_MAX_TOKENS}")

# И переименование не выдумано: клиент, которому потолок задан своим полем,
# шлёт движку другое имя. Ради этого потолок и уезжает через `extra_body`
renamed = FakeEngine()
naive = ChatOpenAI(base_url="http://движок/v1", api_key="local", model="модель",
                   max_tokens=GENERATION_MAX_TOKENS)
naive.client = renamed
naive.invoke("вопрос")
assert "max_completion_tokens" in renamed.body and "max_tokens" not in renamed.body, \
    "langchain перестал переименовывать поле — обходной путь можно упрощать"
ok("поле max_tokens клиента langchain переименовывает в max_completion_tokens: "
   "обход через extra_body не выдумка")

assert plain_body["chat_template_kwargs"] == {"enable_thinking": False}, plain_body
assert stream["chat_template_kwargs"] == plain_body["chat_template_kwargs"], stream
ok("рассуждения выключены обоими клиентами одним и тем же полем")

assert plain_body["seed"] == stream["seed"] == DEFAULT_SEED, plain_body
ok("зерно уходит обоим клиентам одно и то же")

# Прогрев — не замер, и потолок у него свой, ниже измерительного. Тело при
# этом обязано остаться тем же: привязка заменяет `extra_body` целиком, и
# потерять в ней выключенные рассуждения проще всего
assert warm_body["max_tokens"] == WARMUP_MAX_TOKENS, warm_body
assert WARMUP_MAX_TOKENS < GENERATION_MAX_TOKENS
assert warm_body["chat_template_kwargs"] == {"enable_thinking": False}, warm_body
assert warm_body["seed"] == DEFAULT_SEED, warm_body
ok("прогрев уходит тем же телом, что и замер, только с меньшим потолком")


print()
print("Принуждение формата: строгая схема, а не свободный JSON")

fmt = schema_body["response_format"]
assert fmt["type"] == "json_schema", fmt
assert fmt["json_schema"]["strict"] is True, fmt
assert fmt["json_schema"]["schema"] == TEST_CASES[0].schema.model_json_schema()
# То же тело, которым принуждает формат проверка исправности сборки: пока
# сборщиков было два, «с SO» означало в двух тестах разные режимы
assert fmt == QualityTester.response_format(TEST_CASES[0].schema), fmt
ok("тесты скорости и проверка сборки шлют одно и то же response_format")

# Остальные поля тела при этом не теряются: привязка заменяет extra_body
for field in ("max_tokens", "chat_template_kwargs", "seed"):
    assert field in schema_body, field
ok("запрос со схемой сохраняет потолок, зерно и выключенные рассуждения")

# Свободного JSON в теле больше нет вовсе: он и был тем «более лёгким
# режимом», который уезжал в колонку под видом цены строгого формата
assert fmt != {"type": "json_object"}
ok("режим json_object в тестах скорости не используется")

ollama_engine = FakeOllama()
with wired(ollama_engine):
    ollama_speed = ThroughputTester("ollama", "модель", "http://движок")
    ollama_speed.warmup()
    ollama_warm = ollama_engine.body
    ollama_speed.single_request(TEST_CASES[0])
    ollama_plain = ollama_engine.body
    ollama_speed.single_request(TEST_CASES[0], use_structured_output=True)
    ollama_schema = ollama_engine.body

assert ollama_plain["options"]["num_predict"] == GENERATION_MAX_TOKENS, ollama_plain
assert ollama_plain["think"] is False, \
    "Ollama включает рассуждения сама, если поля нет: замер уехал бы с ними"
assert ollama_schema["format"] == TEST_CASES[0].schema.model_json_schema(), \
    "у Ollama строгая схема — это поле format родного API"
# `bind(num_predict=...)` кладёт имя в корень запроса, а `ollama.Client.chat`
# такого аргумента не знает: прогрев падал бы на TypeError. Потолок прогрева
# живёт внутри `options`, и остальные настройки в нём обязаны уцелеть
assert ollama_warm["options"]["num_predict"] == WARMUP_MAX_TOKENS, ollama_warm
assert ollama_warm["options"]["seed"] == DEFAULT_SEED, ollama_warm
ok("Ollama: потолок в options и у замера, и у прогрева, рассуждения выключены, "
   "схема в format")


print()
print("Движок отклонил необязательное поле")

# `docs/00-determinism.md`: движок, ругнувшийся на неизвестное поле, получает
# повтор без всех необязательных полей сразу. У SSE-клиента этот откат был
# с самого начала, у langchain — не было вовсе, и прогон умирал на прогреве:
# вместе с ним пропадали латентность, префилл, кэш и траектория, которым
# тот же движок отвечает нормально
picky = FakeEngine(rejects=("chat_template_kwargs",))
with wired(picky):
    stubborn = ThroughputTester("vllm", "модель", "http://движок/v1")
    stubborn.warmup()
    after = stubborn.run_sequential(num_runs=3)
    after_schema = stubborn.run_sequential(num_runs=2, use_structured_output=True)

first, second = picky.bodies[0], picky.bodies[1]
assert "chat_template_kwargs" in first, first
assert "chat_template_kwargs" not in second, second
assert "seed" not in second, "откат роняет все необязательные поля сразу, а не по одному"
assert second["max_tokens"] == WARMUP_MAX_TOKENS, \
    "потолок ответа остаётся: он обязателен по методике и у SSE-клиента тоже"
ok("прогрев пережил отказ: повтор ушёл без необязательных полей, потолок остался")

assert after["attempted"] == 3 and after["failed"] == 0, after
assert after["avg_speed"] is not None
assert after["determinism_guaranteed"] is False, \
    "запросы ушли без seed: молча деградировать нельзя"
ok("после отката замер продолжается, но помечен как несопоставимый с остальными")

# Главное: отказ на неизвестном поле нельзя выдавать за неподдержку схемы —
# 400 пришёл на другое поле, и ложный диагноз уехал бы в отчёт и в базу
assert not after_schema["schema_rejected"], after_schema
assert after_schema["failed"] == 0, after_schema
assert picky.schema_bodies, "запрос со схемой обязан был уйти"
assert "chat_template_kwargs" not in picky.schema_bodies[0], picky.schema_bodies[0]
ok("тест «с SO» после отката меряется и схему невиновной не объявляет")


print()
print("Движок не принял строгую схему")

rejecting = FakeEngine(schema_status=400)
with wired(rejecting):
    schema_less = ThroughputTester("vllm", "модель", "http://движок/v1")
    # Прогрев доказывает, что тело без схемы движок принимает: без этого факта
    # отказ на запросе со схемой не объясняется схемой
    schema_less.warmup()
    result = schema_less.run_sequential(num_runs=3, use_structured_output=True)
    parallel = asyncio.run(schema_less.run_parallel(num_parallel=4,
                                                    use_structured_output=True))
    plain = schema_less.run_sequential(num_runs=2)

assert len(rejecting.schema_bodies) == 1, \
    "отказ детерминирован: остальные замеры серии повторили бы его впустую"
assert result["schema_rejected"], result
assert "400" in result["schema_rejected"], result["schema_rejected"]
assert result["avg_speed"] == 0.0, result
ok("серия со схемой обрывается на первом отказе: " + result["schema_rejected"][:60] + "…")

# Второй тест «с SO» на том же клиенте не делает ни одного запроса
assert len(rejecting.schema_bodies) == 1, "движок уже отказал: спрашивать второй раз незачем"
assert parallel["schema_rejected"] and parallel["throughput"] == 0.0, parallel
ok("параллельный тест со схемой не гонится повторно, причина та же")

# Отказ по схеме не роняет необязательные поля: замеры без схемы продолжают
# уходить с зерном, и сравнивать их с другими прогонами по-прежнему можно
assert plain["failed"] == 0 and plain["determinism_guaranteed"] is True, plain
assert rejecting.body["seed"] == DEFAULT_SEED, rejecting.body
ok("отказ схеме не стоил прогону ни зерна, ни остальных полей тела")

# А вот без доказательства обратного причину называть нельзя: движок, который
# отвечает 400 и на схему, и на что-то ещё, мог отказать по любому поводу
unknown = FakeEngine(schema_status=400)
with wired(unknown):
    blind = ThroughputTester("vllm", "модель", "http://движок/v1")
    blind_result = blind.run_sequential(num_runs=2, use_structured_output=True)
assert not blind_result["schema_rejected"], blind_result
assert blind_result["failed"] == blind_result["attempted"] == 2, blind_result
ok("400 со схемой, пока тело без схемы не проверено, неподдержкой схемы "
   "не объявляется: причина неизвестна")

# Отказ по схеме не должен объявляться при обычном сбое: 500 — это поломка
# движка, а не «не умею», и списывать её на неподдержку нельзя
broken = FakeEngine(schema_status=500)
with wired(broken):
    tester = ThroughputTester("vllm", "модель", "http://движок/v1")
    tester.warmup()
    result = tester.run_sequential(num_runs=2, use_structured_output=True)
assert not result["schema_rejected"], result
assert result["attempted"] == 2 and result["failed"] == 2, result
ok("пятисотая — это сбой замера, а не свойство движка: серия не обрывается")

silent = FakeEngine(schema_status="silent")
with wired(silent):
    tester = ThroughputTester("vllm", "модель", "http://движок/v1")
    tester.warmup()
    result = tester.run_sequential(num_runs=2, use_structured_output=True)
assert not result["schema_rejected"], result
ok("ошибка без кода ответа тоже не выдаётся за отсутствие поддержки схемы")


print()
print("Статус замера скорости по числу дошедших запросов")


class Series:
    """Тестер с заранее известным исходом серии"""

    def __init__(self, **result):
        self.result = result

    def run_sequential(self, num_runs=3, use_structured_output=False):
        return self.result


def speed_status(**result):
    """Итог, который получит тест «последовательный с SO» на таком исходе"""
    config = RunConfig(inference="vLLM", model="модель",
                       base_url="http://127.0.0.1:9/v1", tests={"seq_so": True})
    context = RunContext(config)
    context._throughput = Series(**result)
    return _outcome_for(TESTS_BY_ID["seq_so"], context, {})


full = speed_status(avg_speed=42.0, attempted=3, failed=0, schema_rejected="")
assert full.status == STATUS_OK and full.metrics == {"seq_so": 42.0}, full
ok("все запросы дошли — статус ok, метрика на месте")

partial = speed_status(avg_speed=42.0, attempted=3, failed=1, schema_rejected="")
assert partial.status == STATUS_UNRELIABLE, partial
assert partial.metrics == {"seq_so": 42.0} and "1 из 3" in partial.reason, partial
ok("часть запросов не дошла — «недостоверно» с числом потерь: " + partial.reason)

dead = speed_status(avg_speed=0.0, attempted=3, failed=3, schema_rejected="")
assert dead.status == STATUS_FAILED and not dead.metrics, dead
ok("не дошло ни одного — сбой замера, а не ноль в колонке")

skipped = speed_status(avg_speed=0.0, attempted=0, failed=0,
                       schema_rejected="движок ответил 400 на запрос со схемой")
assert skipped.status == STATUS_SKIPPED, skipped
assert not skipped.metrics, "число, снятое другим механизмом, в колонку не кладём"
assert skipped.reason == "движок ответил 400 на запрос со схемой", skipped
ok("движок не принял схему — пропуск с причиной и пустая колонка")


print()
print("Ответ без токенов — это не нулевая скорость, а не состоявшийся замер")

# Движок вправе ответить без `usage`: langchain оставит `usage_metadata`
# пустым, замер вернётся с пустым `error` и нулевой скоростью. Фильтр по
# одному `error` пускал такой ноль в среднюю, и тест, не измеривший ничего,
# получал «ok» с честной на вид цифрой
mute = FakeEngine(mute=True)
with wired(mute):
    quiet = ThroughputTester("vllm", "модель", "http://движок/v1")
    quiet.warmup()
    nothing = quiet.run_sequential(num_runs=3)
    crowded = asyncio.run(quiet.run_parallel(num_parallel=4,
                                             use_structured_output=False))

assert len(mute.bodies) >= 4, "запросы обязаны были уйти: молчит движок, а не тест"
assert nothing["attempted"] == 3 and nothing["failed"] == 3, nothing
assert nothing["avg_speed"] == 0.0, nothing
assert speed_status(**nothing).status == STATUS_FAILED, speed_status(**nothing)
ok("замер без токенов ответа считается не дошедшим: три из трёх, статус failed")

assert crowded["failed"] == crowded["attempted"] == 4, crowded
assert crowded["throughput"] == 0.0, crowded
ok("в параллельном прогоне такие запросы тоже не попадают в среднюю")

# И обратное: ответ с токенами по-прежнему считается замером
assert measured_speeds([{"error": "", "output_tokens": 20, "tokens_per_second": 5.0},
                        {"error": "", "output_tokens": 0, "tokens_per_second": 0.0},
                        {"error": "сбой", "output_tokens": 30,
                         "tokens_per_second": 7.0}]) == [5.0], \
    "в среднюю идёт только дошедший запрос, выдавший хоть один токен"
ok("в среднюю идут замеры с ответом, а не все без ошибки")


print()
print(f"Все проверки пройдены: {checks}")
