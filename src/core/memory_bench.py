"""
Скорость обмена с оперативной памятью — та самая цифра, что показывает AIDA

Зачем она в бенчмарке движка инференса. Как только модель перестаёт целиком
помещаться в VRAM, часть слоёв уезжает в ОЗУ, и скорость генерации упирается
уже не в карту, а в память хоста: каждый токен требует прочитать веса
выгруженных слоёв. Разница между одноканальной сборкой на 12 ГБ/с и
восьмиканальной на 90 ГБ/с в этом режиме решает всё, а по строке «64 ГБ
DDR4-3200» её не видно — она зависит от числа каналов, их заполнения и
того, включён ли XMP.

Как меряется. Три операции над буфером, заведомо большим последнего уровня
кэша: копирование (`memcpy`), запись (`memset`) и чтение (`memchr` по байту,
которого в буфере нет). Все три — вызовы libc, то есть настоящие
векторизованные примитивы, а не циклы интерпретатора: Python здесь только
засекает время и складывает результаты.

Знаменатель у всех трёх один — байты, прошедшие через контроллер памяти.
Для записи и чтения это размер буфера, для копирования вдвое больше: `memcpy`
переносит буфер, но контроллер при этом и читает источник, и пишет приёмник.
Так же считают AIDA и STREAM, поэтому цифры с ними сопоставимы. Делить
копирование на один размер буфера значит получить ровно половину — и
метрика начинает описывать способ счёта, а не железо.

Потоков несколько, и это не украшение: один поток на серверной плате
не выбирает и трети пропускной способности — контроллеров памяти там
несколько, и загрузить их можно только параллельно. Вызовы идут через
`CDLL`, который на время работы функции отпускает GIL, поэтому потоки
действительно работают одновременно.

Чего этот замер не делает: не меряет латентность памяти в наносекундах.
Честный замер латентности — это обход случайного связного списка, и на
интерпретаторе он померил бы интерпретатор. Пустая метрика честнее
неправильной.
"""

import ctypes
import ctypes.util
import logging
import platform
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


# Буфер на поток. Должен заведомо превышать кэш последнего уровня — иначе
# замерялась бы скорость кэша, а она к делу отношения не имеет. На серверных
# процессорах L3 доходит до 256–384 МБ, отсюда и размер
DEFAULT_BUFFER_MB = 256

# Нижняя граница бюджета памяти: столько замеру позволено занять на любой
# машине, даже когда свободной памяти почти нет. Ограничение обязательно:
# буферов два на поток, и шестнадцать потоков по 256 МБ — это восемь
# гигабайт, запрошенных у машины, на которой уже стоит движок с весами
# модели. Лишние потоки отбрасываются, а не уменьшается буфер: буфер меньше
# кэша сделал бы замер бессмысленным
TOTAL_BUDGET_MB = 4096

# Доля свободной памяти, которую замеру позволено занять сверх этой границы.
# Фиксированные четыре гигабайта отменяли ровно тот сценарий, ради которого
# замер сделан многопоточным: они дают потолок в восемь потоков при буфере
# 256 МБ, а на серверной плате с восемью каналами восемь потоков полосу
# не выбирают. У таких машин и памяти пропорционально больше, поэтому
# потолок считается от неё
BUDGET_SHARE = 0.25

# Повторов на операцию. Берётся лучший результат: шум здесь односторонний —
# соседний процесс, миграция потока между ядрами и прерывания могут только
# отнять пропускную способность, добавить её они не могут
DEFAULT_REPEATS = 3

# Сколько потоков брать по умолчанию, если не сказано иное. Больше числа
# ядер смысла нет, а на очень многоядерных машинах упор наступает раньше
DEFAULT_MAX_THREADS = 16

# Потолок ожидания на барьере раунда. Раунд — это один проход по буферу
# в несколько сотен мегабайт, то есть миллисекунды; пять минут здесь
# не бюджет времени, а страховка от вечного ожидания участника, который
# уже умер
BARRIER_TIMEOUT_S = 300.0


@dataclass
class MemoryBandwidth:
    """Пропускная способность памяти по трём операциям, ГБ/с"""

    copy_gbps: Optional[float] = None
    read_gbps: Optional[float] = None
    write_gbps: Optional[float] = None
    threads: int = 0
    buffer_mb: int = 0
    repeats: int = 0
    elapsed_s: float = 0.0
    error: str = ""
    # Как масштабируется с числом потоков: «1 поток → ГБ/с». Заполняется
    # только при разведке, и по ней видно, сколько каналов памяти работает
    scaling: Dict[int, float] = field(default_factory=dict)

    @property
    def known(self) -> bool:
        """Замер состоялся"""
        return self.copy_gbps is not None

    @property
    def title(self) -> str:
        """Строкой для интерфейса"""
        if not self.known:
            return ""
        parts = [f"копирование {self.copy_gbps:.1f}"]
        if self.read_gbps:
            parts.append(f"чтение {self.read_gbps:.1f}")
        if self.write_gbps:
            parts.append(f"запись {self.write_gbps:.1f}")
        return ", ".join(parts) + f" ГБ/с ({self.threads} пот.)"

    def to_dict(self) -> Dict[str, object]:
        return {
            "copy_gbps": self.copy_gbps,
            "read_gbps": self.read_gbps,
            "write_gbps": self.write_gbps,
            "threads": self.threads,
            "buffer_mb": self.buffer_mb,
            "repeats": self.repeats,
            "elapsed_s": self.elapsed_s,
            "scaling": {str(k): v for k, v in self.scaling.items()},
            "error": self.error,
            "title": self.title,
        }


def _libc() -> Optional[ctypes.CDLL]:
    """
    Библиотека с memcpy, memset и memchr

    Через `CDLL`, а не через `ctypes.memmove`: первый на время вызова
    отпускает GIL, второй — нет, и потоки выстроились бы в очередь,
    показав пропускную способность одного канала вместо всех.
    """
    try:
        if platform.system() == "Windows":
            return ctypes.CDLL("msvcrt")
        name = ctypes.util.find_library("c") or "libc.so.6"
        return ctypes.CDLL(name)
    except OSError as e:
        logger.warning("Библиотека C недоступна, замер памяти пропущен: %s", e)
        return None


def _prepare(lib: ctypes.CDLL):
    """Объявляет типы аргументов: без них ctypes ломает указатели на x64"""
    lib.memcpy.restype = ctypes.c_void_p
    lib.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.memset.restype = ctypes.c_void_p
    lib.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.memchr.restype = ctypes.c_void_p
    lib.memchr.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]


def _available_mb() -> Optional[int]:
    """
    Свободная память машины по `MemAvailable`, МБ

    Именно `MemAvailable`, а не `MemFree`: ядро считает в него и то, что
    занято кэшем страниц и будет отдано по первому требованию. Файла нет
    (машина не на Linux) или он нечитаем — возвращается `None`, и бюджет
    молча остаётся константой.
    """
    try:
        with open("/proc/meminfo", "r", encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _budget_mb() -> int:
    """Сколько памяти замеру позволено занять суммарно, МБ"""
    available = _available_mb()
    if not available:
        return TOTAL_BUDGET_MB
    # Не ниже прежней константы: на маленькой машине поведение прежнее
    return max(TOTAL_BUDGET_MB, int(available * BUDGET_SHARE))


def _run_round(workers: List[Callable[[], None]]) -> float:
    """
    Один синхронный раунд: все потоки стартуют вместе, время — по стене

    Синхронный старт обязателен: если потоки разъедутся, часть из них
    отработает в одиночку и покажет скорость, которой при полной нагрузке
    не бывает.

    Упавшая задача снимает оба барьера, и наружу уходит `RuntimeError`.
    Раньше исключение внутри рабочего потока уводило его мимо
    `finish.wait()`, и главный поток вставал навсегда — ждал участника,
    которого уже нет. Замер зовётся при старте сервиса, так что это было
    зависание старта, а не одного замера.
    """
    count = len(workers)
    start = threading.Barrier(count + 1, timeout=BARRIER_TIMEOUT_S)
    finish = threading.Barrier(count + 1, timeout=BARRIER_TIMEOUT_S)
    failures: List[BaseException] = []
    lock = threading.Lock()

    def wrapper(job: Callable[[], None]):
        try:
            start.wait()
        except threading.BrokenBarrierError:
            # Раунд сорван кем-то другим — выходим молча
            return
        try:
            job()
        except BaseException as e:  # причину поднимет главный поток
            with lock:
                failures.append(e)
            start.abort()
            finish.abort()
            return
        try:
            finish.wait()
        except threading.BrokenBarrierError:
            return

    threads = [threading.Thread(target=wrapper, args=(job,), daemon=True,
                                name="memory-bench")
               for job in workers]
    for thread in threads:
        thread.start()

    started = time.perf_counter()
    try:
        start.wait()
        finish.wait()
    except threading.BrokenBarrierError:
        for thread in threads:
            thread.join(timeout=5.0)
        with lock:
            reason = str(failures[0]) if failures else \
                f"участники не сошлись за {BARRIER_TIMEOUT_S:.0f} с"
        raise RuntimeError(f"раунд замера памяти сорван: {reason}")
    elapsed = time.perf_counter() - started

    for thread in threads:
        thread.join(timeout=5.0)
    return elapsed


def measure_memory_bandwidth(buffer_mb: int = DEFAULT_BUFFER_MB,
                             repeats: int = DEFAULT_REPEATS,
                             threads: Optional[int] = None,
                             progress: Optional[Callable[[str], None]] = None,
                             budget_mb: Optional[int] = None
                             ) -> MemoryBandwidth:
    """
    Меряет пропускную способность памяти

    Args:
        buffer_mb: размер буфера на поток. Меньше кэша последнего уровня
            брать нельзя — замерится кэш
        repeats: повторов на операцию, берётся лучший
        threads: сколько потоков; None — по числу ядер, но не больше
            `DEFAULT_MAX_THREADS`
        progress: колбэк для сообщений о ходе замера
        budget_mb: потолок памяти на весь замер. None — считается от
            свободной памяти машины, но не ниже `TOTAL_BUDGET_MB`. Явное
            значение уважается как есть: проверкам нужен потолок, не
            зависящий от того, сколько памяти свободно в момент прогона

    Returns:
        MemoryBandwidth; при любой беде поле `error` заполнено, а метрики
        остаются пустыми
    """
    def report(message: str):
        logger.info(message)
        if progress:
            progress(message)

    import os

    count = threads or min(DEFAULT_MAX_THREADS, os.cpu_count() or 1)
    count = max(1, int(count))

    # Замер идёт на машине, где уже стоит движок с весами модели: занять
    # столько памяти, сколько влезет, он права не имеет
    budget = _budget_mb() if budget_mb is None else max(1, int(budget_mb))
    affordable = max(1, int(budget // (2 * max(1, int(buffer_mb)))))
    if count > affordable:
        logger.info("Потоков замера памяти урезано с %d до %d: буферы по %d МБ "
                    "не должны занять больше %d МБ", count, affordable,
                    buffer_mb, budget)
        count = affordable

    result = MemoryBandwidth(threads=count, buffer_mb=int(buffer_mb),
                             repeats=int(repeats))

    lib = _libc()
    if lib is None:
        result.error = "библиотека C недоступна: замер памяти невозможен"
        return result

    try:
        _prepare(lib)
    except AttributeError as e:
        result.error = f"в библиотеке C нет нужных функций: {e}"
        return result

    size = int(buffer_mb) * 1024 * 1024
    started = time.perf_counter()

    try:
        # Буферы выделяются один раз на весь замер и сразу заполняются:
        # свежая страница от ядра ещё не подставлена в физическую память,
        # и первый проход мерил бы обработку page fault, а не память
        sources = []
        targets = []
        for _ in range(count):
            src = (ctypes.c_char * size)()
            dst = (ctypes.c_char * size)()
            ctypes.memset(src, 1, size)
            ctypes.memset(dst, 2, size)
            sources.append(ctypes.cast(src, ctypes.c_void_p))
            targets.append(ctypes.cast(dst, ctypes.c_void_p))
    except (MemoryError, OverflowError) as e:
        result.error = (f"не удалось выделить {buffer_mb} МБ на каждый из "
                        f"{count} потоков: {e}")
        return result

    report(f"Замер памяти: {count} поток(ов) по {buffer_mb} МБ, "
           f"{repeats} повтора на операцию")

    def best_gbps(make_job: Callable[[int], Callable[[], None]],
                  bytes_per_pass: int) -> Optional[float]:
        """Лучший из повторов: шум может только отнять скорость"""
        best: Optional[float] = None
        for _ in range(max(1, int(repeats))):
            jobs = [make_job(index) for index in range(count)]
            elapsed = _run_round(jobs)
            if elapsed <= 0:
                continue
            gbps = bytes_per_pass * count / elapsed / 1e9
            best = gbps if best is None else max(best, gbps)
        return best

    try:
        # У копирования знаменатель вдвое больше буфера: контроллер и читает
        # источник, и пишет приёмник. Делилось на один буфер — и копирование
        # выходило ровно вдвое медленнее чтения на машине, где они равны
        result.copy_gbps = best_gbps(
            lambda i: (lambda: lib.memcpy(targets[i], sources[i], size)),
            size * 2)
        result.write_gbps = best_gbps(
            lambda i: (lambda: lib.memset(targets[i], 0, size)), size)
        # Чтение: ищем байт, которого в буфере нет, — просматривается весь
        # буфер целиком. Заполнен он единицами, ищем ноль
        result.read_gbps = best_gbps(
            lambda i: (lambda: lib.memchr(sources[i], 0, size)), size)
    except RuntimeError as e:
        # Сорванный раунд не должен ронять сбор окружения: у остальных бед
        # в этом модуле поведение уже такое — пустые метрики и объяснение
        result.copy_gbps = None
        result.read_gbps = None
        result.write_gbps = None
        result.error = str(e)
        result.elapsed_s = time.perf_counter() - started
        logger.warning("Замер памяти не состоялся: %s", e)
        return result

    result.elapsed_s = time.perf_counter() - started
    report(f"Память: {result.title}")
    return result


def scan_thread_scaling(buffer_mb: int = 256, repeats: int = 2,
                        max_threads: Optional[int] = None,
                        progress: Optional[Callable[[str], None]] = None,
                        budget_mb: Optional[int] = None
                        ) -> MemoryBandwidth:
    """
    Тот же замер, но с разведкой по числу потоков

    Нужен, когда интересно не одно число, а форма кривой: на машине
    с восемью каналами копирование растёт до восьми потоков и дальше встаёт,
    а на одноканальной сборке упирается уже на втором. Итоговая метрика —
    пик по каждой операции отдельно: упираются они при разном числе потоков.
    """
    import os

    ceiling = max_threads or min(DEFAULT_MAX_THREADS, os.cpu_count() or 1)
    counts = []
    value = 1
    while value <= ceiling:
        counts.append(value)
        value *= 2
    if counts[-1] != ceiling:
        counts.append(ceiling)

    attempts: List[MemoryBandwidth] = []
    scaling: Dict[int, float] = {}
    for count in counts:
        attempt = measure_memory_bandwidth(buffer_mb=buffer_mb, repeats=repeats,
                                           threads=count, progress=progress,
                                           budget_mb=budget_mb)
        if attempt.error:
            return attempt
        # Ключ — сколько потоков работало на самом деле, а не сколько
        # запрошено: бюджет памяти мог урезать запрос, и точка «12 потоков»
        # оказывалась замером восьми, вдобавок затирая честную восьмёрку.
        # По этой кривой определяют число каналов памяти, врать ей нельзя
        if attempt.threads in scaling:
            logger.info("Точка на %d потоках уже снята: запрос на %d урезан "
                        "бюджетом памяти, повтор пропущен", attempt.threads,
                        count)
            continue
        scaling[attempt.threads] = attempt.copy_gbps or 0.0
        attempts.append(attempt)

    if not attempts:
        return MemoryBandwidth(error="замер памяти не дал ни одной точки")

    # Пик у каждой операции свой: копирование упирается раньше чтения, и
    # взятая целиком «лучшая по копированию» попытка занижала чтение.
    # Считаем максимум по всей развёртке отдельно для каждой метрики
    best_read = max((a.read_gbps or 0.0) for a in attempts)
    best_write = max((a.write_gbps or 0.0) for a in attempts)
    result = max(attempts, key=lambda a: a.copy_gbps or 0.0)
    result.read_gbps = best_read or None
    result.write_gbps = best_write or None
    # Поле `threads` остаётся числом потоков, лучшим для копирования: по нему
    # подписан заголовок в `title`. Чтение и запись могли упереться на другом
    # числе потоков — это не рассогласование, а разные пики
    result.scaling = scaling
    return result
