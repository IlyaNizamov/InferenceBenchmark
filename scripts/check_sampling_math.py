"""
Самопроверка профиля сэмплирования без движка инференса

Проверяется всё, чем профиль отличается от прежней константы: незаданное
значение не уходит в тело запроса вовсе, заданное уходит, `seed` шлётся
всегда, `top_k` попадает в тело обоими путями (полем — движкам, которые его
понимают, и через `extra_body` — клиенту langchain), а прочитанные у движка
значения разбираются из всех трёх форматов, в которых их отдают.

Смысл в том, что «не задано» и «ноль» — разные вещи, и перепутать их стоит
дорого. Ноль температуры — это жадное декодирование, которое часть моделей
прямо запрещает: под грамматикой Structured Output оно уводит ответ
в бесконечный повтор, и проверка исправности сборки объявляет поломкой
исправную сборку. Не заданная температура — это температура из настроек
модели, то есть та, с которой её выпускали.

Сети и движка проверке не нужно: ответы справочных запросов подменяются.

    .venv/Scripts/python.exe scripts/check_sampling_math.py
"""

import sys
from pathlib import Path

import requests

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.engine_info import EngineProbe  # noqa: E402
from core.sampling import (  # noqa: E402
    DEFAULT_SEED,
    SamplingProfile,
    engine_defaults,
    from_engine,
    greedy,
)
from core.streaming import StreamClient, StreamOptions  # noqa: E402
from core.throughput import ThroughputTester  # noqa: E402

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
for field in ("temperature", "top_p", "extra_body"):
    assert params.get(field) is None, \
        f"«{field}» без профиля не задаётся: значение подставит движок"
assert params["seed"] == DEFAULT_SEED
ok("langchain без профиля не навязывает движку ни температуру, ни top_p")

tuned = ThroughputTester("vllm", "модель", "http://движок/v1",
                         sampling=from_engine(1.0, 0.95, 20, "/props"))
params = tuned.llm._default_params
assert params["temperature"] == 1.0 and params["top_p"] == 0.95, params
# `top_k` нет в схеме OpenAI, и langchain кладёт такие поля только сюда
assert params["extra_body"] == {"top_k": 20}, params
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
print(f"Все проверки пройдены: {checks}")
