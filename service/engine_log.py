"""
Лог движка: кольцевой буфер, разбор предупреждений и вырезка за прогон

Пока сервис только шлёт запросы уже запущенному движку, лога у него нет:
`llama-server` пишет в stdout, а наружу по HTTP выходят лишь `/props`,
`/slots` и `/metrics` — причём `/metrics` в проверенной сборке отключён
и отвечает 501. Как только движок запускает сам сервис, stdout принадлежит
ему, и лог достаётся даром. Это половина ценности перебора конфигураций:
всё решающее в ручном исследовании нашлось именно в логе, а не в ответах API.
Замер «2087.70 t/s» был отброшен по строке `n_slots = 4`, которой в ответах
движка не видно вовсе.

Буфер ограничен намеренно. Движок под нагрузкой пишет строку на каждый
запрос, и за час перебора набегают сотни тысяч строк — держать их в памяти
сервиса, который живёт на той же машине, что и модель на 27 миллиардов
параметров, нельзя. В памяти лежит хвост, на диске — начало: строки запуска
ценнее строк середины прогона, потому что именно по ним видно, с какими
флагами поднялась сборка.

Ни FastAPI, ни subprocess здесь нет: разбор — чистые функции над строками,
и самопроверка `scripts/check_sweep_math.py` гоняет их без сети и без движка.
"""

import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence

# Сколько строк держать в памяти. Хвоста в две тысячи строк хватает,
# чтобы увидеть весь запуск и последние запросы прогона
DEFAULT_CAPACITY = 2000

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


def parse_warning(text: str, index: int = 0, moment: float = 0.0) -> Optional[EngineWarning]:
    """
    Разбирает строку лога по таблице известных предупреждений

    Возвращает None для обычной строки. Строки про слоты и контекст слота
    возвращаются всегда — они нужны как числа для сверки с ожидаемым, — но
    блокирующими становятся только при негодном значении.
    """
    for spec in WARNING_PATTERNS:
        match = spec.pattern.search(text)
        if not match:
            continue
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
    return None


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
        """Кладёт строку в буфер, на диск и разбирает её по таблице"""
        text = (text or "").rstrip("\r\n")
        moment = time.time()
        with self._lock:
            line = LogLine(index=self._next_index, time=moment, text=text)
            self._next_index += 1
            self._lines.append(line)
            warning = parse_warning(text, line.index, moment)
            if warning is not None:
                self._warnings.append(warning)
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
