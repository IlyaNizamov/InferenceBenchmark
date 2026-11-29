"""
Факты о движке из его `/metrics`: KV-кэш, спекулятивный декодинг, очередь

vLLM почти ничего не рассказывает о себе через JSON — ни слотов, ни типа
KV-кэша, ни спекуляции. Зато всё это лежит в метриках Prometheus, и они
отвечают по тому же HTTP, что и сам API. Проверено живьём на vLLM
с `nvidia/Qwen3.6-35B-A3B-NVFP4` (10.10.1.32, октябрь 2026):

- `vllm:cache_config_info` — метрика-справка со значением 1.0, у которой
  смысл в метках: `cache_dtype="fp8"`, `kv_cache_size_tokens="406833"`,
  `kv_cache_max_concurrency="3.10"` (запросов на полный контекст),
  `enable_prefix_caching="True"`, `block_size`;
- `vllm:spec_decode_num_drafts_total`, `…_num_draft_tokens_total`,
  `…_num_accepted_tokens_total` — счётчики спекуляции. Они копятся за всю
  жизнь сервера, поэтому доля принятых на своих запросах считается
  по разности двух снимков (`SpecDecodeFacts.since`);
- `vllm:num_requests_running` и `vllm:num_requests_waiting` — сколько
  запросов в работе и сколько в очереди прямо сейчас. Слотов vLLM
  не объявляет, но под нагрузкой показывает их сам: на батче 8 в работе
  было 4, ещё 4 ждали.

SGLang отдаёт очередь под своими именами (`sglang:num_running_reqs`,
`sglang:num_queue_reqs`); KV-кэша и спекуляции у него здесь не читаем —
живьём не проверено. llama.cpp `/metrics` по умолчанию не включает (501),
его факты лежат в логе движка.

Модуль — чистый разбор текста: сеть только в `read_metrics`. Чего нет
в тексте, то остаётся None: «не сказано» не равно «выключено».
"""

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

# Короткий таймаут: метрики опрашиваются во время ступени лестницы, и
# медленный ответ задержал бы следующий опрос, а не замер
METRICS_TIMEOUT = 5.0

# Строка Prometheus: имя, необязательные метки в фигурных скобках, значение.
# Метка внутри значения может содержать запятую (`kv_cache_dtype_skip_layers="[]"`),
# поэтому метки разбираются отдельным выражением, а не делением по запятым
_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(.*)\})?\s+([-+0-9.eEinfINa]+)\s*$")
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


Sample = Tuple[str, Dict[str, str], float]


def parse_prometheus(text: str) -> List[Sample]:
    """Все выборки текста Prometheus: (имя, метки, значение); комментарии мимо"""
    samples: List[Sample] = []
    for line in (text or "").splitlines():
        if not line or line.startswith("#"):
            continue
        match = _LINE.match(line.strip())
        if not match:
            continue
        name, _, labels_text, raw = match.groups()
        try:
            value = float(raw)
        except ValueError:
            continue
        labels = dict(_LABEL.findall(labels_text or ""))
        samples.append((name, labels, value))
    return samples


def _first(samples: List[Sample], name: str) -> Optional[Sample]:
    return next((s for s in samples if s[0] == name), None)


def _total(samples: List[Sample], name: str) -> Optional[float]:
    """Сумма по всем выборкам имени (у vLLM с несколькими движками их несколько)"""
    values = [s[2] for s in samples if s[0] == name]
    return sum(values) if values else None


def _int_label(labels: Dict[str, str], key: str) -> Optional[int]:
    try:
        number = int(float(labels.get(key, "")))
    except ValueError:
        return None
    return number if number > 0 else None


def _float_label(labels: Dict[str, str], key: str) -> Optional[float]:
    try:
        number = float(labels.get(key, ""))
    except ValueError:
        return None
    return number if number > 0 else None


def _bool_label(labels: Dict[str, str], key: str) -> Optional[bool]:
    value = labels.get(key)
    if value in ("True", "true"):
        return True
    if value in ("False", "false"):
        return False
    return None


@dataclass
class KvCacheFacts:
    """KV-кэш так, как его описал сам движок"""

    # Тип элементов кэша: `fp8`, `auto` (= как у весов модели), `fp16`…
    dtype: str = ""
    # Сколько токенов кэша поместилось в память карт — общий бюджет на все
    # одновременные запросы
    capacity_tokens: Optional[int] = None
    # Сколько запросов на полный контекст влезает одновременно — посчитано
    # самим движком из бюджета и `max_model_len`
    max_concurrency: Optional[float] = None
    block_size: Optional[int] = None
    prefix_caching: Optional[bool] = None
    source: str = ""
    # По размеру выделенного кэша либо по геометрии внимания и типу элементов.
    bytes_per_token: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "dtype": self.dtype,
            "capacity_tokens": self.capacity_tokens,
            "max_concurrency": self.max_concurrency,
            "block_size": self.block_size,
            "prefix_caching": self.prefix_caching,
            "source": self.source,
            "bytes_per_token": self.bytes_per_token,
        }


def ollama_kv_facts(show: Dict, dtype: str = "") -> Optional[KvCacheFacts]:
    """Размер классического KV для одного токена; /api/show не знает бюджета сервера."""
    info = show.get("model_info")
    if not isinstance(info, dict):
        return None
    arch = info.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        return None
    if any(".ssm." in key or "lora_rank" in key or "sliding_window" in key for key in info):
        return None
    def dimension(key):
        value = info.get(f"{arch}.{key}")
        return value if type(value) is int and value > 0 else None
    layers = dimension("block_count")
    heads = dimension("attention.head_count_kv")
    key_size = dimension("attention.key_length")
    value_size = dimension("attention.value_length")
    if key_size is None:
        width = dimension("embedding_length")
        all_heads = dimension("attention.head_count")
        if width and all_heads and width % all_heads == 0:
            key_size = width // all_heads
    value_size = value_size or key_size
    kind = dtype.lower() or "f16"
    # GGML хранит масштаб рядом с каждым блоком из 32 значений.
    block = {"f16": (1, 2), "q8_0": (32, 34), "q4_0": (32, 18)}.get(kind)
    if not (layers and heads and key_size and value_size and block):
        return None
    elements, size = block
    if key_size % elements or value_size % elements:
        return None
    return KvCacheFacts(dtype=dtype, bytes_per_token=layers * heads * (key_size + value_size) * size / elements,
                        source="/api/show → model_info, " + (kind if dtype else "оценка при f16"))


def kv_cache_facts(samples: List[Sample]) -> Optional[KvCacheFacts]:
    """KV-кэш из `vllm:cache_config_info`; метрики нет — None"""
    info = _first(samples, "vllm:cache_config_info")
    if info is None:
        return None
    labels = info[1]
    return KvCacheFacts(
        dtype=labels.get("cache_dtype", ""),
        capacity_tokens=_int_label(labels, "kv_cache_size_tokens"),
        max_concurrency=_float_label(labels, "kv_cache_max_concurrency"),
        block_size=_int_label(labels, "block_size"),
        prefix_caching=_bool_label(labels, "enable_prefix_caching"),
        source="/metrics → vllm:cache_config_info",
    )


@dataclass
class SpecDecodeFacts:
    """Счётчики спекулятивного декодинга — накопленные или разность снимков"""

    drafts: float = 0.0
    draft_tokens: float = 0.0
    accepted_tokens: float = 0.0

    @property
    def draft_length(self) -> Optional[float]:
        """Сколько токенов предлагает черновик за раз"""
        return self.draft_tokens / self.drafts if self.drafts else None

    @property
    def acceptance(self) -> Optional[float]:
        """Доля принятых токенов черновика, от 0 до 1"""
        return self.accepted_tokens / self.draft_tokens if self.draft_tokens else None

    @property
    def tokens_per_step(self) -> Optional[float]:
        """
        Токенов на один проход основной модели: принятые плюс её собственный

        Ровно столько токенов приходит в одном чанке потока — отсюда «ITL
        по чанкам» у vLLM: живьём 2.94 токена на шаг и 2.9 токена на чанк
        """
        return 1.0 + self.accepted_tokens / self.drafts if self.drafts else None

    def since(self, before: "SpecDecodeFacts") -> "SpecDecodeFacts":
        """Разность со снимком до замера: спекуляция на своих запросах"""
        return SpecDecodeFacts(
            drafts=self.drafts - before.drafts,
            draft_tokens=self.draft_tokens - before.draft_tokens,
            accepted_tokens=self.accepted_tokens - before.accepted_tokens,
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "drafts": self.drafts,
            "draft_tokens": self.draft_tokens,
            "accepted_tokens": self.accepted_tokens,
            "draft_length": self.draft_length,
            "acceptance": self.acceptance,
            "tokens_per_step": self.tokens_per_step,
        }


def spec_decode_facts(samples: List[Sample]) -> Optional[SpecDecodeFacts]:
    """
    Спекуляция из счётчиков `vllm:spec_decode_*`; счётчиков нет — None

    Счётчики есть — спекуляция включена, даже если черновиков ещё не было
    (сервер только что поднят): тогда длина черновика неизвестна, а факт
    включения известен
    """
    drafts = _total(samples, "vllm:spec_decode_num_drafts_total")
    if drafts is None:
        return None
    return SpecDecodeFacts(
        drafts=drafts,
        draft_tokens=_total(samples, "vllm:spec_decode_num_draft_tokens_total") or 0.0,
        accepted_tokens=_total(samples, "vllm:spec_decode_num_accepted_tokens_total") or 0.0,
    )


# Имена счётчиков очереди: (в работе, ждут)
QUEUE_GAUGES = (
    ("vllm:num_requests_running", "vllm:num_requests_waiting"),
    ("sglang:num_running_reqs", "sglang:num_queue_reqs"),
)


def queue_sample(samples: List[Sample]) -> Optional[Tuple[int, int]]:
    """Сколько запросов в работе и сколько ждут; движок не говорит — None"""
    for running_name, waiting_name in QUEUE_GAUGES:
        running = _total(samples, running_name)
        waiting = _total(samples, waiting_name)
        if running is not None and waiting is not None:
            return int(running), int(waiting)
    return None


def metrics_url(base_url: str) -> str:
    """`/metrics` живёт в корне сервера, рядом с `/v1`, а не внутри"""
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[: -len("/v1")]
    return url + "/metrics"


def read_metrics(base_url: str, api_key: str = "local",
                 session: Optional[requests.Session] = None,
                 timeout: float = METRICS_TIMEOUT) -> Optional[List[Sample]]:
    """
    Снимок `/metrics`; не отвечает или отвечает не тем — None

    Исключений наружу не выпускает: метрики — справка, без них замер идёт
    по-прежнему, только без фактов, которых иначе не узнать
    """
    try:
        if session is not None:
            # Ключ у сессии уже в заголовках — так её заводит `EngineProbe`
            resp = session.get(metrics_url(base_url), timeout=timeout)
        else:
            resp = requests.get(metrics_url(base_url), timeout=timeout,
                                headers={"Authorization": f"Bearer {api_key}"})
        # llama.cpp без `--metrics` отвечает 501 — это «метрик нет», а не сбой
        resp.raise_for_status()
        text = resp.text
    except requests.RequestException as e:
        logger.debug("/metrics не ответил: %s", e)
        return None
    samples = parse_prometheus(text)
    return samples or None
