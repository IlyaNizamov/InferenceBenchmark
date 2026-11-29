"""
Стриминговый клиент к OpenAI-совместимому движку инференса

Замеры латентности и кэша префикса читают из потока то, чего в langchain нет:
`reasoning_content` и `cached_tokens`. При разборе дельты langchain-openai
переносит в чанк только `content`, `function_call` и `tool_calls`
(`_convert_delta_to_message_chunk`), поэтому у reasoning-модели поток выглядит
пустым до конца размышлений — TTFT по нему измерить нельзя.

Потолок токенов здесь обязателен, и дело не только в сопоставимости замеров.
Запрос, догенерировавший до конца контекста, роняет SGLang со спекулятивным
декодированием: буфер индексов драфта выделен ровно на `context_length`, а
пишется в него на `speculative_num_steps` больше — `used 32769 > capacity
32768` в spec_utils, падают оба ранга разом. Баг апстримный и от длины
контекста не зависит: при 8192 обрыв случится на 8190-м токене. Поэтому тест
не подходит к этой границе: каждый запрос ограничен десятками токенов, а не
тысячами.

Детерминизм держит фиксированный `seed`, а не нулевая температура.
С версии методики 3 сэмплирование задаёт движок: профиль приходит готовым
(`core/sampling.py`), и поле, которого в нём нет, в тело запроса не кладётся
вовсе — жадное декодирование под грамматикой уводит часть моделей
в бесконечный повтор. Два прогона на одной сборке при общем зерне обязаны
дать одни и те же числа — без этого сравнивать конфигурации нечем. Движок,
отклонивший необязательные поля, получает повтор без них, и если вместе
с ними ушло зерно, результат помечается `determinism_guaranteed = False`:
такие строки несопоставимы с остальными, и знать об этом должен читатель
таблицы, а не только автор кода.
"""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import requests

from core.metrics import percentile
from core.sampling import DEFAULT_SEED as _DEFAULT_SEED
from core.sampling import SamplingProfile, engine_defaults

logger = logging.getLogger(__name__)


# Сообщение, после которого продолжать серию замеров бессмысленно
NETWORK_ERRORS = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)

# Зерно генератора для всех измерительных запросов. Само число произвольно,
# значение имеет только его неизменность: два прогона на одной сборке движка
# обязаны выбрать одни и те же токены, иначе метриками нельзя сравнивать
# конфигурации.
# Зерно живёт в `core.sampling` вместе с профилем; здесь оставлено имя,
# потому что на него ссылается `runner.run` при записи детерминизма прогона
DEFAULT_SEED = _DEFAULT_SEED


@dataclass
class StreamResult:
    """Итог одного стримингового запроса"""

    total: float
    ttft: Optional[float] = None
    # Время до первого видимого токена: у reasoning-модели ответ начинается
    # после блока размышлений, и эти два числа расходятся в разы
    ttft_visible: Optional[float] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: Optional[int] = None
    chunks: int = 0
    visible_chunks: int = 0
    reasoning_chunks: int = 0
    # Видимый текст ответа целиком. Замерам скорости он не нужен, но тесты,
    # которые проверяют содержимое ответа (поиск иголки в стоге), без него
    # обошлись бы только вторым разбором того же потока. Рассуждения сюда
    # не попадают: проверяется ответ, а не ход мысли
    text: str = ""
    # Вызовы инструментов, собранные из дельт: у каждого имя и аргументы
    # строкой JSON. Замерам скорости они не нужны, но проверка исправности
    # сборки без них не отличит «модель вызвала инструмент» от «модель
    # написала про него текстом»
    tool_calls: List[Dict] = field(default_factory=list)
    finish_reason: Optional[str] = None
    error: str = ""
    # Сервер оборвал связь или не отвечает — остальные замеры серии не поедут
    network_error: bool = False
    # Движок не принял seed, и запрос ушёл без него: ответы между прогонами
    # могут разойтись, а такие строки нельзя класть в одну таблицу с обычными
    determinism_guaranteed: bool = True
    # Собственные тайминги движка из финального чанка (у llama.cpp объект
    # `timings`). Справочная величина: у vLLM и SGLang их нет
    server_prompt_n: Optional[int] = None
    server_prompt_ms: Optional[float] = None
    # Метка времени каждого чанка с рассуждением, текстом или вызовом
    # инструмента — секунды от начала запроса, ровно там, где растёт `chunks`.
    # Из них считается время между токенами (ITL) внутри ответа. Сами метки
    # в детали теста не кладутся: на потолке ответа их тысячи, нужны только
    # перцентили
    token_times: List[float] = field(default_factory=list)

    @property
    def itl(self) -> List[float]:
        """
        Интервалы между соседними чанками, секунды

        Первый интервал — от начала запроса до первого чанка — это TTFT,
        а не ITL, поэтому отсчёт идёт со второй метки. Чанк не обязательно
        токен: vLLM под нагрузкой склеивает несколько, и тогда интервал
        длиннее потокенного — см. `tokens_per_chunk`
        """
        times = self.token_times
        return [later - earlier for earlier, later in zip(times, times[1:])]

    @property
    def tokens_per_chunk(self) -> Optional[float]:
        """Выходных токенов на чанк; заметно больше единицы — ITL «по чанкам»"""
        if not self.chunks or not self.completion_tokens:
            return None
        return self.completion_tokens / self.chunks

    def itl_percentile(self, p: float) -> Optional[float]:
        """Перцентиль ITL в секундах; None, если интервалов нет вовсе"""
        intervals = self.itl
        if not intervals:
            return None
        return percentile(intervals, p)

    @property
    def server_prefill_tps(self) -> Optional[float]:
        """Скорость префилла по данным самого движка, если он их прислал"""
        if not self.server_prompt_n or not self.server_prompt_ms:
            return None
        return self.server_prompt_n / (self.server_prompt_ms / 1000.0)

    @property
    def ok(self) -> bool:
        """Запрос дошёл до конца и что-то сгенерировал"""
        return not self.error and self.completion_tokens > 0

    @property
    def truncated(self) -> bool:
        """Ответ упёрся в потолок токенов — для замеров это норма, а не сбой"""
        return self.finish_reason == "length"


@dataclass
class StreamOptions:
    """Что послать движку помимо промпта"""

    max_tokens: int
    # Профиль сэмплирования этого запроса. None — взять профиль клиента,
    # общий на весь прогон; так и делают все тесты. Переопределять его
    # поштучно осмысленно ровно в одном случае — когда тест по своей сути
    # требует другого режима выбора токена, и тогда это видно в его коде
    sampling: Optional[SamplingProfile] = None
    # Рассуждения удлиняют ответ непредсказуемо и сдвигают первый видимый
    # токен на минуты; для замеров prefill их отключают
    disable_thinking: bool = True
    extra: Dict = field(default_factory=dict)


class StreamClient:
    """
    Один SSE-запрос к /v1/chat/completions с разбором тайминга и usage

    Клиент держит состояние совместимости: если движок не понял
    `chat_template_kwargs`, поле больше не отправляется до конца прогона.
    """

    def __init__(self, base_url: str, model: str, api_key: str = "local",
                 timeout: float = 180.0,
                 sampling: Optional[SamplingProfile] = None):
        # Профиль один на клиента, а клиент один на прогон: замеры, ушедшие
        # с разными настройками выбора токена, нельзя класть в одну таблицу.
        # По умолчанию значения не задаются вовсе — их подставит движок
        self.sampling = sampling or engine_defaults()
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            # У Ollama в настройках стоит корень (http://localhost:11434), а
            # OpenAI-совместимый путь живёт в /v1
            self.base_url += "/v1"
        self.model = model
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        })
        # Часть движков ругается на неизвестные поля в теле — тогда шлём
        # минимальный набор
        self._minimal_body = False

    @property
    def root_url(self) -> str:
        """Корень сервера: /metrics живёт рядом с /v1, а не внутри него"""
        return self.base_url.rsplit("/v1", 1)[0]

    def build_body(self, messages: List[Dict], options: StreamOptions) -> Dict:
        """
        Тело запроса с обязательным потолком токенов

        Необязательные поля — сэмплирование, `seed`, `chat_template_kwargs` —
        собраны в один блок намеренно: движок, ругнувшийся на любое из них,
        получит повтор без всех сразу, а не бесконечную серию проб по одному
        полю. Сюда же уехала и `temperature`: раньше она стояла в обязательной
        части нулём, и отказаться от жадного декодирования было нельзя даже
        на модели, которая от него уходит в бесконечный повтор.
        """
        sampling = options.sampling or self.sampling
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": options.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        body.update(options.extra)
        if not self._minimal_body:
            body.update(sampling.body_fields())
            if sampling.seed is not None:
                body["seed"] = sampling.seed
            if options.disable_thinking:
                body["chat_template_kwargs"] = {"enable_thinking": False}
        return body

    def chat(self, messages: List[Dict], options: StreamOptions,
             label: str = "") -> StreamResult:
        """
        Стриминговый запрос с замером TTFT

        Args:
            messages: сообщения в формате OpenAI
            options: потолок токенов и режим рассуждений
            label: имя сценария для логов

        Returns:
            StreamResult; при ошибке в нём заполнены error и network_error
        """
        url = f"{self.base_url}/chat/completions"
        start = time.perf_counter()

        try:
            return self._stream(url, messages, options, start)
        except NETWORK_ERRORS as e:
            total = time.perf_counter() - start
            logger.error("Обрыв связи со стримом (%s): %s: %s",
                         label or "без имени", type(e).__name__, e)
            return StreamResult(total=total, error=f"{type(e).__name__}: {e}",
                                network_error=True)
        except requests.RequestException as e:
            total = time.perf_counter() - start
            logger.error("Ошибка при стриминговом запросе (%s): %s: %s",
                         label or "без имени", type(e).__name__, e)
            return StreamResult(total=total, error=f"{type(e).__name__}: {e}")

    def _stream(self, url: str, messages: List[Dict], options: StreamOptions,
                start: float) -> StreamResult:
        """Разбор SSE-потока; исключения ловит вызывающий chat()"""
        result = StreamResult(total=0.0)

        with self.session.post(url, json=self.build_body(messages, options),
                               stream=True, timeout=self.timeout) as resp:
            if resp.status_code == 400 and not self._minimal_body:
                # Движок не понял необязательные поля — повторяем без них
                self._minimal_body = True
                resp.close()
                logger.warning("Движок отклонил необязательные поля тела (сэмплирование, "
                               "seed, chat_template_kwargs), повтор без них: рассуждения "
                               "останутся включёнными, сэмплирование останется за движком, "
                               "детерминизм не гарантирован")
                return self._stream(url, messages, options, start)
            resp.raise_for_status()

            # SSE всегда UTF-8, но заголовок `text/event-stream` приходит без
            # charset, и requests для `text/*` берёт ISO-8859-1 по умолчанию.
            # Без этой строки русский ответ доезжал сюда как «Ð\x9fÐ°Ñ\x80Ð¸Ð¶»:
            # на замерах скорости это не сказывалось, а проверка содержимого
            # ответа по такому тексту невозможна
            resp.encoding = "utf-8"

            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    continue
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                self._read_usage(obj, result)
                self._read_choices(obj, result, start)

        result.total = time.perf_counter() - start
        if not result.completion_tokens:
            # Движок не прислал usage — считаем чанки: один чанк ≈ один токен
            result.completion_tokens = result.chunks
        # Запрос ушёл усечённым, а seed просили — предупредить обязаны:
        # молча деградировать нельзя, иначе в таблице окажутся несравнимые строки
        seed = (options.sampling or self.sampling).seed
        result.determinism_guaranteed = not (self._minimal_body and seed is not None)
        return result

    @staticmethod
    def _read_usage(obj: Dict, result: StreamResult):
        """Токены промпта и ответа, попадание в кэш префикса и тайминги движка"""
        usage = obj.get("usage")
        if usage:
            result.prompt_tokens = usage.get("prompt_tokens") or result.prompt_tokens
            result.completion_tokens = usage.get("completion_tokens") or result.completion_tokens
            details = usage.get("prompt_tokens_details") or {}
            if details.get("cached_tokens") is not None:
                result.cached_tokens = details["cached_tokens"]

        # llama.cpp кладёт собственный замер префилла в объект `timings`
        # финального чанка. Наличие поля проверяем, а не предполагаем:
        # у vLLM и SGLang его нет, и обращение вслепую уронило бы разбор
        timings = obj.get("timings") or (usage or {}).get("timings")
        if isinstance(timings, dict):
            prompt_n = timings.get("prompt_n")
            prompt_ms = timings.get("prompt_ms")
            if isinstance(prompt_n, (int, float)) and prompt_n > 0:
                result.server_prompt_n = int(prompt_n)
            if isinstance(prompt_ms, (int, float)) and prompt_ms > 0:
                result.server_prompt_ms = float(prompt_ms)

    @staticmethod
    def _read_choices(obj: Dict, result: StreamResult, start: float):
        """Тайминг первого токена; рассуждения считаются наравне с ответом"""
        for choice in obj.get("choices", []):
            delta = choice.get("delta") or {}
            # reasoning_content — SGLang, vLLM и DeepSeek; reasoning — часть сборок
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            content = delta.get("content")
            tools = StreamClient._read_tool_calls(delta, result)

            if reasoning:
                result.reasoning_chunks += 1
            if content:
                result.visible_chunks += 1
                result.text += content
                if result.ttft_visible is None:
                    result.ttft_visible = time.perf_counter() - start

            if reasoning or content or tools:
                now = time.perf_counter() - start
                result.chunks += 1
                result.token_times.append(now)
                if result.ttft is None:
                    result.ttft = now

            if choice.get("finish_reason"):
                result.finish_reason = choice["finish_reason"]

    @staticmethod
    def _read_tool_calls(delta: Dict, result: StreamResult) -> bool:
        """
        Склеивает вызов инструмента из дельт потока

        Имя приходит одним куском, а аргументы — по токенам, поэтому они
        накапливаются строкой и разбираются уже вызывающим: движок вправе
        прислать невалидный JSON, и это как раз тот случай, ради которого
        проверка исправности сборки и существует.

        Returns:
            пришёл ли в этой дельте кусок вызова — по нему считается чанк
        """
        deltas = delta.get("tool_calls")
        if not isinstance(deltas, list) or not deltas:
            return False

        for item in deltas:
            if not isinstance(item, dict):
                continue
            index = item.get("index") or 0
            while len(result.tool_calls) <= index:
                result.tool_calls.append({"id": "", "name": "", "arguments": ""})
            call = result.tool_calls[index]
            if item.get("id"):
                call["id"] = item["id"]
            function = item.get("function") or {}
            if function.get("name"):
                call["name"] = function["name"]
            if function.get("arguments"):
                call["arguments"] += function["arguments"]
        return True

    def get_metrics(self) -> Optional[str]:
        """Текст /metrics или None, если движок его не отдаёт"""
        try:
            resp = self.session.get(f"{self.root_url}/metrics", timeout=10.0)
            resp.raise_for_status()
        except requests.RequestException:
            return None
        return resp.text

    def close(self):
        """Закрывает HTTP-сессию"""
        self.session.close()
