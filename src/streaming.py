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
"""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import requests

logger = logging.getLogger(__name__)


# Сообщение, после которого продолжать серию замеров бессмысленно
NETWORK_ERRORS = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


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
    finish_reason: Optional[str] = None
    error: str = ""
    # Сервер оборвал связь или не отвечает — остальные замеры серии не поедут
    network_error: bool = False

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
    temperature: float = 0.1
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
                 timeout: float = 180.0):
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
        """Тело запроса с обязательным потолком токенов"""
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": options.temperature,
            "max_tokens": options.max_tokens,
            "stream_options": {"include_usage": True},
        }
        body.update(options.extra)
        if options.disable_thinking and not self._minimal_body:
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
                # Движок не понял chat_template_kwargs — повторяем без них
                self._minimal_body = True
                resp.close()
                logger.info("Движок отклонил chat_template_kwargs, повтор без них "
                            "(рассуждения останутся включёнными)")
                return self._stream(url, messages, options, start)
            resp.raise_for_status()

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
        return result

    @staticmethod
    def _read_usage(obj: Dict, result: StreamResult):
        """Токены промпта и ответа плюс попадание в кэш префикса"""
        usage = obj.get("usage")
        if not usage:
            return
        result.prompt_tokens = usage.get("prompt_tokens") or result.prompt_tokens
        result.completion_tokens = usage.get("completion_tokens") or result.completion_tokens
        details = usage.get("prompt_tokens_details") or {}
        if details.get("cached_tokens") is not None:
            result.cached_tokens = details["cached_tokens"]

    @staticmethod
    def _read_choices(obj: Dict, result: StreamResult, start: float):
        """Тайминг первого токена; рассуждения считаются наравне с ответом"""
        for choice in obj.get("choices", []):
            delta = choice.get("delta") or {}
            # reasoning_content — SGLang, vLLM и DeepSeek; reasoning — часть сборок
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            content = delta.get("content")

            if reasoning:
                result.reasoning_chunks += 1
            if content:
                result.visible_chunks += 1
                if result.ttft_visible is None:
                    result.ttft_visible = time.perf_counter() - start

            if reasoning or content:
                result.chunks += 1
                if result.ttft is None:
                    result.ttft = time.perf_counter() - start

            if choice.get("finish_reason"):
                result.finish_reason = choice["finish_reason"]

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
