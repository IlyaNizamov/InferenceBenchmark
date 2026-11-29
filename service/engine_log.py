"""
Лог движка: кольцевой буфер, разбор предупреждений, раскладка весов и вырезка

Наружу по HTTP движок отдаёт лишь `/props`, `/slots` и `/metrics` — причём
`/metrics` в проверенной сборке отключён и отвечает 501. Всё решающее в ручном
исследовании нашлось не там, а в логе: замер «2087.70 t/s» был отброшен по
строке `n_slots = 4`, которой в ответах API не видно вовсе, и там же — и
только там — написано, сколько весов уехало в ОЗУ.

Источников лога два, и оба сводятся к одному кольцевому буферу. Когда движок
запускает сам сервис (перебор конфигураций), его stdout принадлежит сервису
и лог достаётся даром. Когда движок поднят руками — а так он поднят чаще, —
stdout чужого процесса не перехватить, и остаётся попросить движок писать
лог в файл (`llama-server --log-file ФАЙЛ`), а файл дочитывать: этим занят
`LogTail`. Разбор строк от источника не зависит вовсе.

Буфер ограничен намеренно. Движок под нагрузкой пишет строку на каждый
запрос, и за час перебора набегают сотни тысяч строк — держать их в памяти
сервиса, который живёт на той же машине, что и модель на 27 миллиардов
параметров, нельзя. В памяти лежит хвост, на диске — начало: строки запуска
ценнее строк середины прогона, потому что именно по ним видно, с какими
флагами поднялась сборка.

Ни FastAPI, ни subprocess здесь нет: разбор — чистые функции над строками,
и самопроверка `scripts/check_sweep_math.py` гоняет их без сети и без движка.
Дочитывание файла проверяется там же, на временном файле: движок для этого
не нужен, а усечение лога при его перезапуске надо уметь пережить заранее.
"""

import logging
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Сколько строк держать в памяти. Хвоста в две тысячи строк хватает,
# чтобы увидеть весь запуск и последние запросы прогона
DEFAULT_CAPACITY = 2000

# Как часто дочитывать файл лога чужого движка. Секунда — это задержка
# появления строки в ответе сервиса, и меньше её делать незачем: лог читают
# люди и перебор, а не измеритель задержек
DEFAULT_TAIL_POLL_S = 1.0

# Потолок файла лога. Дальше запись прекращается, а не начинается сначала:
# в этом файле ценны первые строки — с какими флагами поднялась сборка,
# что она сказала про раскладку по картам и про пайплайн
DEFAULT_FILE_LIMIT_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class WarningPattern:
    """
    Одна строка из таблицы известных предупреждений

    `blocking` означает «числа этой конфигурации в сводную таблицу не идут».
    У строк про слоты он условный: `n_slots = 1` — это норма, а `n_slots = 4`
    и есть та самая поломка, из-за которой замер пришлось выбросить.
    """

    kind: str
    pattern: re.Pattern
    meaning: str
    blocking: bool = True
    # Числовое значение из строки, если в шаблоне есть группа: слоты и контекст
    # слота нужны не только как факт, но и как число для сверки с ожидаемым
    numeric: bool = False


# Порядок важен: строка сверяется с шаблонами до первого совпадения, и самые
# тяжёлые случаи (движок не стартовал, память не выделилась) стоят выше —
# в них попадаются подстроки более мягких сообщений
WARNING_PATTERNS: Sequence[WarningPattern] = (
    WarningPattern(
        kind="model_load_error",
        pattern=re.compile(r"error\s+loading\s+model", re.IGNORECASE),
        meaning="движок не стартовал вовсе: модель не загрузилась",
    ),
    WarningPattern(
        kind="cuda_oom",
        pattern=re.compile(r"cudaMalloc\s+failed:\s*out\s+of\s+memory", re.IGNORECASE),
        meaning="конфигурация не влезла в память карты",
    ),
    WarningPattern(
        kind="device_fit",
        pattern=re.compile(r"failed\s+to\s+fit\s+params\s+to\s+free\s+device\s+memory",
                           re.IGNORECASE),
        meaning="авто-подбор раскладки по картам не сработал",
    ),
    WarningPattern(
        kind="pipeline_parallelism",
        pattern=re.compile(
            r"compute\s+buffer\s+allocation\s+failed,\s*retrying\s+without\s+"
            r"pipeline\s+parallelism", re.IGNORECASE),
        meaning=("конвейер отвалился: числа несравнимы с прогоном, "
                 "где pipeline parallelism работал"),
    ),
    WarningPattern(
        kind="cpu_sampling",
        pattern=re.compile(
            r"backend\s+sampling\s+not\s+supported\s+with\s+SPLIT_MODE_TENSOR;?\s*"
            r"using\s+CPU", re.IGNORECASE),
        meaning="сэмплер уехал на CPU: генерация считается не там, где ожидалось",
    ),
    WarningPattern(
        kind="slots",
        pattern=re.compile(r"\bn_slots\s*=\s*(\d+)"),
        meaning=("сервер поднялся с несколькими слотами: заявленный контекст "
                 "делится между ними, и замер идёт не на том контексте"),
        # Сама по себе строка не поломка: `n_slots = 1` пишет любой здоровый
        # запуск. Блокирующей её делает значение, и решает это `_slots_blocking`
        blocking=False,
        numeric=True,
    ),
    WarningPattern(
        kind="ctx_slot",
        pattern=re.compile(r"\bn_ctx_slot\s*=\s*(\d+)"),
        meaning="контекст одного слота — с ним сверяется заявленный в конфигурации",
        blocking=False,
        numeric=True,
    ),
)

# Управляющие последовательности цвета. Движок красит вывод, когда его
# запустили из терминала (`--log-colors auto`), и те же самые байты уезжают
# в файл лога: `common_log` печатает запись дважды одними и теми же цветами.
# Без вычистки шаблоны разбора не сходились бы на цветных строках, а в ответе
# сервиса лежал бы мусор вперемешку с текстом
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# Строки таймингов запроса. Независимая проверка расчётного префилла: число
# приходит из самого движка, а не из поля `timings` ответа API, и посчитано
# оно на стороне сервера без сети и без клиента
PROMPT_EVAL_RE = re.compile(
    r"prompt\s+eval\s+time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens"
    r"(?:.*?([\d.]+)\s*tokens\s+per\s+second)?",
    re.IGNORECASE)


@dataclass
class LogLine:
    """Одна строка лога с номером и моментом появления"""

    index: int
    # Настенное время: вырезка лога за прогон режется по нему же, а прогон
    # знает только своё начало и конец в том же исчислении
    time: float
    text: str

    def to_dict(self) -> Dict[str, object]:
        return {"index": self.index, "time": self.time, "text": self.text}


@dataclass
class EngineWarning:
    """Найденное в логе предупреждение из таблицы плана"""

    kind: str
    meaning: str
    line: str
    index: int
    time: float
    blocking: bool
    value: Optional[int] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "meaning": self.meaning,
            "line": self.line,
            "index": self.index,
            "time": self.time,
            "blocking": self.blocking,
            "value": self.value,
        }


@dataclass
class PromptEval:
    """Тайминг префилла одного запроса по данным самого движка"""

    prompt_ms: float
    tokens: int
    # Токенов в секунду. Движок печатает своё число, но если строка урезана,
    # оно считается из первых двух полей — они есть всегда
    tps: float

    def to_dict(self) -> Dict[str, object]:
        return {"prompt_ms": self.prompt_ms, "tokens": self.tokens, "tps": self.tps}


def _slots_blocking(kind: str, value: Optional[int]) -> bool:
    """
    Делает ли значение строку про слоты поломкой

    Один слот — норма любого замера. Больше одного — та самая причина, по
    которой в исследовании был отброшен замер «2087.70 t/s»: контекст поделён
    между слотами, и мерялось не то, что заявлено.
    """
    return kind == "slots" and value is not None and value > 1


def _warning_from(spec: WarningPattern, match, text: str, index: int,
                  moment: float) -> EngineWarning:
    """Собирает находку по сработавшему шаблону"""
    value: Optional[int] = None
    if spec.numeric and match.groups():
        try:
            value = int(match.group(1))
        except (TypeError, ValueError):
            value = None
    return EngineWarning(
        kind=spec.kind,
        meaning=spec.meaning,
        line=text.strip(),
        index=index,
        time=moment,
        blocking=spec.blocking or _slots_blocking(spec.kind, value),
        value=value,
    )


def parse_warnings(text: str, index: int = 0,
                   moment: float = 0.0) -> List[EngineWarning]:
    """
    Все находки в одной строке лога: поломка и числа-факты

    Поломка берётся одна, первая по таблице: шаблоны отсортированы от тяжёлых
    к мягким, и в тяжёлых попадаются подстроки мягких — две записи об одном
    и том же событии были бы не полнотой, а двоением.

    Числа-факты (`n_slots`, `n_ctx_slot`) собираются все и независимо от
    поломки. Это не педантизм: в сборке b10669 обе величины llama.cpp печатает
    одной строкой — `initializing, n_slots = 1, n_ctx_slot = 262144` — и
    правило «одна строка, одна находка» потеряло бы вторую из них молча.
    Раньше строки были разными, и разойтись формат может снова.
    """
    failure: Optional[EngineWarning] = None
    facts: List[EngineWarning] = []
    for spec in WARNING_PATTERNS:
        match = spec.pattern.search(text)
        if not match:
            continue
        found = _warning_from(spec, match, text, index, moment)
        if spec.numeric:
            facts.append(found)
        elif failure is None:
            failure = found
    return ([failure] if failure is not None else []) + facts


def parse_warning(text: str, index: int = 0,
                  moment: float = 0.0) -> Optional[EngineWarning]:
    """
    Первая находка в строке или None, если строка обычная

    Поломка идёт впереди фактов: когда движок в одной строке и упал, и назвал
    число, важнее падение.
    """
    found = parse_warnings(text, index, moment)
    return found[0] if found else None


def parse_prompt_eval(text: str) -> Optional[PromptEval]:
    """
    Тайминг префилла из строки `slot print_timing`

    Скорость берётся из самой строки, если движок её напечатал: у него другое
    округление, и пересчитывать чужое число значило бы получить третье.
    """
    match = PROMPT_EVAL_RE.search(text)
    if not match:
        return None
    try:
        prompt_ms = float(match.group(1))
        tokens = int(match.group(2))
    except (TypeError, ValueError):
        return None
    if prompt_ms <= 0 or tokens <= 0:
        return None
    printed = match.group(3)
    if printed:
        try:
            tps = float(printed)
        except ValueError:
            tps = tokens / (prompt_ms / 1000.0)
    else:
        tps = tokens / (prompt_ms / 1000.0)
    return PromptEval(prompt_ms=prompt_ms, tokens=tokens, tps=tps)


def prompt_evals(lines: Sequence[LogLine]) -> List[PromptEval]:
    """Все тайминги префилла из куска лога, в порядке появления"""
    found = []
    for line in lines:
        parsed = parse_prompt_eval(line.text)
        if parsed is not None:
            found.append(parsed)
    return found


# --- Раскладка весов по устройствам -------------------------------------------
#
# Главное, чего не видно по HTTP: сколько слоёв движок отдал картам и сколько
# весов осталось в ОЗУ. `/props` об этом не говорит ни слова, а для MoE вопрос
# решающий — гибридный запуск (`--n-cpu-moe`, `--override-tensor`) держит
# эксперты в ОЗУ, и скорость генерации упирается уже в память хоста.
#
# Считать раскладку по числу слоёв нельзя. Строку `offloaded N/M layers` печатает
# `llama-model.cpp` по значению `-ngl`, а типовой запуск MoE — это `-ngl 999`
# плюс перенос тензоров экспертов: слои числятся выгруженными все до одного,
# при том что большая часть весов лежит в ОЗУ. Поэтому берутся оба факта, и
# главный из них — размеры буферов по устройствам, а не число слоёв.
#
# Движок обязан быть запущен с `--verbosity 4` и выше. Это не совет, а условие:
# в сборках начиная с b10669 внутренние сообщения llama проходят через
# `common_get_verbosity`, где `GGML_LOG_LEVEL_INFO` отображается в `LOG_LEVEL_TRACE`
# (4), а порог по умолчанию — 3. На пороге 3 строки загрузки не доходят даже
# до файла лога, и раскладка останется пустой при исправном во всём остальном
# запуске. Построчный перенос тензоров — уровнем ниже, ему нужен порог 5.

# `load_tensors: offloaded 49/49 layers to GPU`
OFFLOAD_RE = re.compile(
    r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", re.IGNORECASE)

# `load_tensors:   CPU_Mapped model buffer size = 38912.00 MiB`. Имя буфера
# выровнено пробелами по ширине 12 — отсюда `\s+` перед ним
BUFFER_RE = re.compile(
    r"([A-Za-z0-9_]+)\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB",
    re.IGNORECASE)

# `tensor blk.3.ffn_up_exps.weight (168 MiB Q4_K) buffer type overridden to CPU`
# Строка отладочная, `LLAMA_LOG_DEBUG`, и требует `--verbosity 5`: отсутствие
# переносов в логе не означает, что их не было
OVERRIDE_RE = re.compile(
    r"tensor\s+(\S+)\s+\([^)]*\)\s+buffer\s+type\s+overridden\s+to\s+(\S+)",
    re.IGNORECASE)

# Сколько событий раскладки держать. Перенос тензоров печатается построчно,
# по строке на тензор, и за перебор из десятка конфигураций их набегают
# тысячи. Потолок здесь тот же по смыслу, что у кольцевого буфера строк
MAX_PLACEMENT_EVENTS = 20000

# Примеров перенесённых тензоров в ответе. Их сотни и они однотипны:
# `blk.0.ffn_up_exps.weight`, `blk.1.ffn_up_exps.weight` — важно число,
# а список нужен, только чтобы увидеть, какие именно тензоры уехали
PLACEMENT_EXAMPLES = 5

# Доля весов в ОЗУ, начиная с которой запуск считается гибридным. Ноль сюда
# не годится: буфер `CPU_Mapped` в несколько сотен мегабайт есть и у модели,
# целиком уехавшей на карту, — там лежат эмбеддинги и выход
HYBRID_HOST_SHARE = 0.02


def _is_host_buffer(name: str) -> bool:
    """
    Буфер живёт в ОЗУ хоста, а не в памяти карты

    `CUDA_Host` — это закреплённая память хоста, а не видеопамять: имя
    начинается с `CUDA`, но веса лежат в ОЗУ, и считать её картой значило бы
    ровно перевернуть ответ на вопрос, ради которого всё считается.
    """
    upper = (name or "").upper()
    return upper.startswith("CPU") or "HOST" in upper


@dataclass
class PlacementEvent:
    """Одна прочитанная строка о раскладке — с номером, чтобы делить запуски"""

    index: int
    kind: str
    # `offload`: сколько слоёв и из скольких; `buffer`: имя и размер в МиБ;
    # `override`: имя тензора и куда он уехал
    name: str = ""
    value: float = 0.0
    total: float = 0.0


@dataclass
class EnginePlacement:
    """Где лежат веса модели: слои, буферы по устройствам, перенос тензоров"""

    # Числа из строки `offloaded N/M layers to GPU`. None — движок её
    # не печатал: сборка без поддержки выгрузки либо строка не дошла
    layers_offloaded: Optional[int] = None
    layers_total: Optional[int] = None
    # Имя буфера → его размер в МиБ. Имена движка не переводятся: по ним
    # число ищется в логе глазами
    buffers_mb: Dict[str, float] = field(default_factory=dict)
    # Сколько тензоров переехало по `--override-tensor`/`--n-cpu-moe`
    overridden: int = 0
    overridden_examples: List[str] = field(default_factory=list)
    kv_cache: Dict[str, object] = field(default_factory=dict)

    @property
    def known(self) -> bool:
        """Прочитано хоть что-то: пустая раскладка — не ноль, а неизвестность"""
        return bool(self.buffers_mb) or self.layers_total is not None

    @property
    def device_mb(self) -> float:
        """Веса в памяти карт"""
        return sum(mb for name, mb in self.buffers_mb.items()
                   if not _is_host_buffer(name))

    @property
    def host_mb(self) -> float:
        """Веса в ОЗУ хоста — включая закреплённую память `CUDA_Host`"""
        return sum(mb for name, mb in self.buffers_mb.items()
                   if _is_host_buffer(name))

    @property
    def gpu_share(self) -> Optional[float]:
        """Доля весов на картах, 0..1; None — буферов в логе не было"""
        total = self.device_mb + self.host_mb
        return self.device_mb / total if total > 0 else None

    @property
    def hybrid(self) -> bool:
        """Часть весов осталась в ОЗУ — тот самый случай, ради которого всё это"""
        share = self.gpu_share
        return share is not None and (1.0 - share) > HYBRID_HOST_SHARE

    @property
    def summary(self) -> str:
        """Строка для человека; пустая, если читать было нечего"""
        if not self.known:
            return ""
        parts: List[str] = []
        if self.layers_total is not None:
            parts.append(f"слоёв на GPU {self.layers_offloaded}/{self.layers_total}")
        share = self.gpu_share
        if share is not None:
            parts.append(f"весов на картах {self.device_mb:.0f} МиБ "
                         f"({share * 100:.1f}%), в ОЗУ {self.host_mb:.0f} МиБ")
        if self.overridden:
            parts.append(f"тензоров перенесено {self.overridden}")
        text = "; ".join(parts)

        # Ровно та ловушка, из-за которой раскладку нельзя мерить слоями:
        # при `-ngl 999` строка про слои говорит «все на GPU» и тогда, когда
        # эксперты MoE держатся в ОЗУ
        if (self.hybrid and self.layers_total is not None
                and self.layers_offloaded == self.layers_total):
            text += (". Все слои числятся выгруженными, но часть весов лежит "
                     "в ОЗУ: разделение идёт по тензорам, а не по слоям — "
                     "так работают `--n-cpu-moe` и `--override-tensor`")
        return text

    def to_dict(self) -> Dict[str, object]:
        share = self.gpu_share
        return {
            "layers_offloaded": self.layers_offloaded,
            "layers_total": self.layers_total,
            "buffers_mb": dict(self.buffers_mb),
            "device_mb": round(self.device_mb, 2),
            "host_mb": round(self.host_mb, 2),
            "gpu_share": round(share, 4) if share is not None else None,
            "hybrid": self.hybrid,
            "overridden": self.overridden,
            "overridden_examples": list(self.overridden_examples),
            "known": self.known,
            "summary": self.summary,
            "kv_cache": dict(self.kv_cache),
        }

    def enrich(self, environment: Dict) -> Dict:
        if self.known:
            environment["engine_placement"] = self.to_dict()
        if self.kv_cache:
            environment["engine_kv_cache"] = dict(self.kv_cache)
        return environment


KV_SIZE_RE = re.compile(
    r"llama_kv_cache(?:_unified)?:\s*size\s*=\s*(\d+(?:\.\d+)?) MiB\s*"
    r"\(\s*(\d+) cells,\s*\d+ layers(?:,\s*\d+/(\d+) seqs)?\),"
    r"\s*K \((\w+)\):.*?\bV \((\w+)\):")


def parse_placement_line(text: str, index: int = 0) -> Optional[PlacementEvent]:
    """Разбирает строку лога о раскладке; обычная строка даёт None"""
    match = KV_SIZE_RE.search(text)
    if match:
        size, cells, streams, k, v = match.groups()
        tokens = int(cells) * int(streams or 1)
        if tokens and float(size) > 0:
            dtype = k if k == v else f"K {k}, V {v}"
            return PlacementEvent(index, "kv", dtype, float(size), tokens)
    match = OFFLOAD_RE.search(text)
    if match:
        return PlacementEvent(index=index, kind="offload",
                              value=float(match.group(1)),
                              total=float(match.group(2)))

    match = BUFFER_RE.search(text)
    if match:
        try:
            size = float(match.group(2))
        except ValueError:
            return None
        return PlacementEvent(index=index, kind="buffer",
                              name=match.group(1), value=size)

    match = OVERRIDE_RE.search(text)
    if match:
        return PlacementEvent(index=index, kind="override",
                              name=match.group(1), total=0.0)

    return None


def build_placement(events: Sequence[PlacementEvent]) -> EnginePlacement:
    """
    Собирает раскладку из событий одного запуска

    Повторы имени буфера складываются, а не перекрывают друг друга. Строка
    печатается не по устройству, а по каждому буферу (`llama-model.cpp`
    обходит `ctxs_bufs`), и у весов, разложенных по нескольким файлам GGUF,
    буферов с одним именем несколько. На настоящем запуске трёхчастной модели
    это две строки `CPU_Mapped` — 28110 и 15601 МиБ, — и перекрытие показало
    бы в ОЗУ 15601 вместо 43711, то есть занизило бы долю ОЗУ втрое.

    Запуски при этом не смешиваются: их разделяет `since_index` в `placement`,
    и сюда доходят события только одного из них.
    """
    placement = EnginePlacement()
    caches = []
    for event in events:
        if event.kind == "offload":
            placement.layers_offloaded = int(event.value)
            placement.layers_total = int(event.total)
        elif event.kind == "buffer":
            placement.buffers_mb[event.name] = (
                placement.buffers_mb.get(event.name, 0.0) + event.value)
        elif event.kind == "kv":
            caches.append(event)
        elif event.kind == "override":
            placement.overridden += 1
            if len(placement.overridden_examples) < PLACEMENT_EXAMPLES:
                placement.overridden_examples.append(event.name)
    # Отдельные кэши SWA и модели-черновика могут иметь разную геометрию.
    if len(caches) == 1:
        event = caches[0]
        placement.kv_cache = {"capacity_tokens": int(event.total), "dtype": event.name,
                              "bytes_per_token": event.value * 2**20 / event.total,
                              "source": "llama.cpp · журнал загрузки KV"}
    return placement


class LogRing:
    """
    Кольцевой буфер строк лога с зеркалом на диске

    Потокобезопасен: пишет в него читатель stdout движка, а читают
    обработчики HTTP-запросов и сам перебор конфигураций.
    """

    def __init__(self, capacity: int = DEFAULT_CAPACITY,
                 path: Optional[str] = None,
                 file_limit_bytes: int = DEFAULT_FILE_LIMIT_BYTES):
        self._lock = threading.Lock()
        self._lines: Deque[LogLine] = deque(maxlen=max(1, capacity))
        self._warnings: List[EngineWarning] = []
        # События раскладки лежат отдельно от строк: строки вытесняются
        # кольцевым буфером, а раскладка печатается при загрузке — то есть
        # ровно в том начале лога, которое вытесняется первым
        self._placement: List[PlacementEvent] = []
        self._next_index = 1
        self.capacity = max(1, capacity)
        self.path = path
        self.file_limit_bytes = file_limit_bytes
        self._written = 0
        self._file = None
        self._file_full = False
        if path:
            # Файл открывается на дозапись: перезапуск движка внутри одного
            # перебора не должен стирать лог предыдущей конфигурации
            self._file = open(path, "a", encoding="utf-8", errors="replace")

    # --- Запись --------------------------------------------------------------

    def append(self, text: str) -> LogLine:
        """Кладёт строку в буфер, на диск и разбирает её по таблицам"""
        text = ANSI_RE.sub("", (text or "").rstrip("\r\n"))
        moment = time.time()
        with self._lock:
            line = LogLine(index=self._next_index, time=moment, text=text)
            self._next_index += 1
            self._lines.append(line)
            self._warnings.extend(parse_warnings(text, line.index, moment))
            event = parse_placement_line(text, line.index)
            if event is not None:
                self._placement.append(event)
                if len(self._placement) > MAX_PLACEMENT_EVENTS:
                    # Режется начало: свежий запуск важнее давно прошедшего,
                    # а за перебор конфигураций событий набегает вдесятеро
                    # больше, чем нужно для ответа про текущий движок
                    del self._placement[:-MAX_PLACEMENT_EVENTS]
            self._write_file(line)
        return line

    def _write_file(self, line: LogLine) -> None:
        """Зеркалит строку в файл, пока файл не упёрся в потолок"""
        if self._file is None or self._file_full:
            return
        payload = f"{line.index}\t{line.text}\n"
        encoded = len(payload.encode("utf-8", "replace"))
        if self._written + encoded > self.file_limit_bytes:
            self._file.write(
                f"--- лог достиг потолка {self.file_limit_bytes} байт, дальше "
                "только кольцевой буфер в памяти ---\n")
            self._file.flush()
            self._file_full = True
            return
        self._file.write(payload)
        # Без сброса буфера файл окажется пустым ровно тогда, когда он нужен:
        # при разборе того, почему движок не поднялся
        self._file.flush()
        self._written += encoded

    def close(self) -> None:
        """Закрывает файл; буфер в памяти остаётся читаемым"""
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None

    # --- Чтение --------------------------------------------------------------

    @property
    def total(self) -> int:
        """Сколько строк прошло через буфер за всё время"""
        with self._lock:
            return self._next_index - 1

    def tail(self, count: int) -> List[LogLine]:
        """Последние строки; больше вместимости буфера взять неоткуда"""
        with self._lock:
            lines = list(self._lines)
        if count <= 0:
            return []
        return lines[-count:]

    def since(self, index: int) -> List[LogLine]:
        """Строки с номерами больше указанного — тем, кто читает лог подряд"""
        with self._lock:
            return [line for line in self._lines if line.index > index]

    def between(self, start: float, end: float) -> List[LogLine]:
        """
        Вырезка лога за отрезок времени — то, что уходит в результат прогона

        Границы включительные с обеих сторон: строка, напечатанная в ту же
        секунду, что и старт прогона, относится к нему.
        """
        with self._lock:
            return [line for line in self._lines if start <= line.time <= end]

    def warnings(self, since_index: int = 0) -> List[EngineWarning]:
        """Разобранные предупреждения; `since_index` отсекает чужой запуск"""
        with self._lock:
            return [w for w in self._warnings if w.index > since_index]

    def placement(self, since_index: int = 0) -> EnginePlacement:
        """
        Раскладка весов текущего запуска движка

        `since_index` здесь обязателен по смыслу: буферы предыдущей
        конфигурации перекрыли бы буферы текущей, и раскладка описывала бы
        запуск, которого уже нет.
        """
        with self._lock:
            events = [e for e in self._placement if e.index > since_index]
        return build_placement(events)


class LogTail:
    """
    Дочитывает файл лога движка, запущенного не сервисом

    Зачем. Всё решающее движок пишет при загрузке — раскладку весов, число
    слотов, контекст слота, — а по HTTP ничего этого не видно. Пока движок
    поднимает сам сервис, лог достаётся даром из его stdout. Но движок чаще
    поднят руками, и тогда единственный способ увидеть те же строки — попросить
    его писать лог в файл (`llama-server --log-file ФАЙЛ --log-colors off`)
    и дочитывать этот файл.

    Файла может не быть, и это не ошибка: обычный порядок — сервис подняли
    первым, движок поднимут следом. Тейлер ждёт появления файла молча.

    Усечение обязательно ловится. `llama.cpp` открывает файл лога через
    `fopen(path, "w")`, то есть каждый запуск движка обнуляет его. Тейлер,
    который помнит только позицию, после перезапуска движка замолчал бы
    навсегда — позиция больше размера, и новых строк «нет». Поэтому размер
    сверяется с позицией, а вместе с ним и пара «устройство, инод»: файл могли
    не обнулить, а подменить ротацией.

    Читает отдельный поток, пишут кольцевой буфер и обработчики HTTP —
    синхронизация лежит на самом `LogRing`. Ради самопроверки шаг чтения
    вынесен в `read_available`: он работает без потока и без движка.
    """

    def __init__(self, path: str, log: LogRing,
                 poll_s: float = DEFAULT_TAIL_POLL_S):
        self.path = path
        self.log = log
        self.poll_s = max(0.01, poll_s)
        # Номер последней строки буфера до начала текущего запуска движка.
        # Имя то же, что у `EngineProcess`: обработчики HTTP не должны знать,
        # чем именно добыт лог — процессом или файлом
        self.log_index_at_start: int = log.total
        # Сколько раз файл обнулялся под нами. Это и есть число перезапусков
        # движка, замеченных сервисом, — по нему видно, что лог не завис
        self.restarts: int = 0
        # Читали ли мы файл хоть раз: пока нет, честный ответ на запрос лога —
        # «движок ещё не писал», а не пустой список строк
        self.opened: bool = False
        self._pos: int = 0
        self._marker: Optional[Tuple[int, int]] = None
        self._partial: str = ""
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # --- Чтение --------------------------------------------------------------

    def _stat(self) -> Optional[os.stat_result]:
        """Состояние файла или None, если его ещё нет"""
        try:
            return os.stat(self.path)
        except OSError:
            return None

    def _restart(self, reason: str) -> None:
        """Сбрасывает позицию: движок перезапустился и начал файл заново"""
        self._pos = 0
        self._partial = ""
        self.log_index_at_start = self.log.total
        self.restarts += 1
        self.log.append(f"=== {reason}: лог движка начат заново ===")

    def read_available(self) -> int:
        """
        Дочитывает всё, что появилось в файле; возвращает число новых строк

        Незавершённая строка не отдаётся: движок пишет её по частям, и
        разобранная половина строки — это неверно разобранная строка.
        """
        state = self._stat()
        if state is None:
            return 0

        if self._marker is not None and (state.st_dev, state.st_ino) != self._marker:
            # Файл подменили целиком — ротацией или перезапуском с другим
            # путём, который затем переименовали на место
            self._restart("файл лога заменён")
        elif state.st_size < self._pos:
            # Тот самый `fopen(path, "w")` при старте движка
            self._restart("файл лога обнулён")

        self._marker = (state.st_dev, state.st_ino)
        if state.st_size == self._pos:
            return 0

        try:
            with open(self.path, "r", encoding="utf-8", errors="replace") as f:
                f.seek(self._pos)
                chunk = f.read()
                self._pos = f.tell()
        except OSError:
            # Файл могли удалить между `stat` и открытием: следующий заход
            # либо найдёт его на месте, либо честно подождёт появления
            return 0

        self.opened = True

        # Готовы только строки до последнего перевода строки; хвост после него
        # движок ещё дописывает, и разбирать его нельзя
        chunk = self._partial + chunk
        head, separator, tail = chunk.rpartition("\n")
        if not separator:
            self._partial = chunk
            return 0
        self._partial = tail

        count = 0
        for line in head.splitlines():
            self.log.append(line)
            count += 1
        return count

    # --- Поток ---------------------------------------------------------------

    def start(self) -> None:
        """Поднимает поток чтения; повторный вызов ничего не делает"""
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._follow, name="engine-log-tail",
                                        daemon=True)
        self._thread.start()

    def _follow(self) -> None:
        """Дочитывает файл, пока не попросят остановиться"""
        while not self._stop.is_set():
            try:
                self.read_available()
            except Exception:  # noqa: BLE001
                # Чтение лога не имеет права уронить сервис: без лога он
                # остаётся рабочим, а поток, умерший от одной кривой строки,
                # молчал бы до перезапуска
                logger.exception("Чтение файла лога %s сорвалось", self.path)
            self._stop.wait(self.poll_s)

    def stop(self) -> None:
        """Останавливает поток чтения и ждёт его завершения"""
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=self.poll_s * 4)
        self._thread = None

    # --- Состояние -----------------------------------------------------------

    @property
    def alive(self) -> bool:
        """Идёт ли чтение"""
        return self._thread is not None and self._thread.is_alive()

    def to_dict(self) -> Dict[str, object]:
        """Что сказать клиенту о самом источнике лога"""
        return {
            "path": self.path,
            "opened": self.opened,
            "restarts": self.restarts,
            "bytes_read": self._pos,
            "following": self.alive,
        }


def blocking_warnings(items: Sequence[EngineWarning]) -> List[EngineWarning]:
    """
    Предупреждения, из-за которых числа конфигурации в таблицу не идут

    Молча посчитанный прогон со сломанным запуском хуже отсутствующего:
    он выглядит как результат и попадает в сравнение наравне с честными.
    """
    return [w for w in items if w.blocking]


def warning_summary(items: Sequence[EngineWarning]) -> str:
    """Короткая строка о находках лога — для сообщений о ходе перебора"""
    if not items:
        return ""
    parts = []
    for warning in items:
        value = f" = {warning.value}" if warning.value is not None else ""
        parts.append(f"{warning.kind}{value}")
    return ", ".join(parts)
