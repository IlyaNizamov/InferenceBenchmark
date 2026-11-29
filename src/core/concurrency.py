"""
Ёмкость реплики: лестница параллельности

Тесты № 3–5 снимают одну точку — волну из «Параллельных запросов». По одной
точке не видно, где кончается выигрыш от батча: суммарная скорость растёт,
пока карта упирается в перегон весов из памяти, и выходит на полку, когда
упирается в вычисления или в слоты движка. Здесь снимается кривая: на ступени
N ровно N запросов уходят одновременно, следующая ступень — после того, как
закончилась предыдущая.

Нагрузка закрытая, а не поток запросов в секунду: случайные моменты прихода
сделали бы число зависимым от того, как они легли. Переход к запросам
в секунду — формула (`батч ≈ RPS × время жизни запроса`), её считает
калькулятор, а не тест.

Время между токенами (ITL) снимается внутри ответа (`StreamResult.itl`),
перцентили — по всем интервалам всех ответов ступени: у одного ответа сотни
интервалов, и плохой p95 там означает рывки у каждого пользователя.

Лестница обрезается сверху тремя причинами — слотами движка, бюджетом
времени и полкой. Ступень сверх слотов делается одна и помечается: она
меряет очередь, а не батч, и в ёмкость не идёт никогда.
"""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import requests
from requests.adapters import HTTPAdapter

from core.engine_metrics import (
    SpecDecodeFacts,
    queue_sample,
    read_metrics,
    spec_decode_facts,
)

from core.metrics import median, percentile
from core.prompts import TEST_CASES
from core.sampling import SamplingProfile
from core.streaming import StreamClient, StreamOptions, StreamResult

logger = logging.getLogger(__name__)


# Ступени батча. Выше 64 на одной реплике потребительского железа не бывает
# ничего, кроме очереди, а время ступени растёт вместе с батчем
DEFAULT_LADDER: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
# Повторов каждой ступени. Агрегат — медиана волн (это время, а не точка
# регрессии), интервалы и TTFT собираются со всех волн вместе
REPEATS = 2
# Потолок ответа — тот же, что у тестов № 1–4. Было 256, и живой vLLM
# (Qwen3.6-35B-A3B-NVFP4, 290 ток/с на одного) успевал сгенерировать ответ
# целиком раньше, чем отдать первый чанк: весь поток приходил пачкой за одну
# миллисекунду, и ITL выходил нулевым. На 512 после пачки остаётся поток
# в реальном времени, по которому ITL и меряется
MAX_TOKENS = 512
# Бюджет времени на весь тест. Ступень, которая по оценке в остаток
# не укладывается, не запускается вовсе
DEFAULT_BUDGET_S = 15 * 60
# Порог ёмкости: p95 времени между токенами не больше 50 мс, то есть каждый
# пользователь видит не меньше 20 ток/сек. Человек читает 15–20 токенов
# в секунду; зафиксирован в методике, свой порог — в калькуляторе
ITL_THRESHOLD_S = 0.050
# Очередь: TTFT p95 ступени больше чем вдвое и больше чем на полсекунды
# выше, чем у нижней ступени. Так видна ступень сверх слотов у движка,
# который слотов не объявляет
QUEUE_TTFT_FACTOR = 2.0
QUEUE_TTFT_SLACK_S = 0.5
# Как часто опрашивать очередь движка во время волны. Чаще — лишняя
# нагрузка на его HTTP-слой, реже — короткая очередь проскочит между опросами
QUEUE_POLL_S = 0.25
# Полка: удвоение батча прибавило меньше 5% суммарной скорости, а ITL вырос
PLATEAU_GAIN = 0.05
# Больше стольких токенов на чанк — движок склеивает токены, и ITL снят
# по чанкам. Для сравнения с порогом интервал делится на это число
CHUNKED_TOKENS = 1.5
# Пачка: чанки, пришедшие с интервалом короче миллисекунды, отправлены
# не по мере генерации, а разом — движок или что-то по дороге копит поток.
# Склеенные движком токены пачкой не считаются: они приходят одним чанком,
# то есть одним интервалом. Ступень, где таких интервалов больше половины,
# время между токенами не измерила
BURST_GAP_S = 0.001
BURST_SHARE = 0.5


@dataclass
class ConcurrencyStep:
    """Одна ступень лестницы: N одновременных запросов, повторённых волнами"""

    concurrency: int
    over_slots: bool = False
    # Медиана по запросам: выходные токены / полное время запроса — формула
    # тестов № 1–4. Время после первого токена здесь не годится: если поток
    # пришёл пачкой, оно почти нулевое, и скорость выходит в тысячи ток/сек
    per_user_tps: Optional[float] = None
    # Медиана по волнам: все выходные токены волны / стена волны
    aggregate_tps: Optional[float] = None
    ttft_p50: Optional[float] = None
    ttft_p95: Optional[float] = None
    itl_p50: Optional[float] = None
    itl_p95: Optional[float] = None
    itl_p99: Optional[float] = None
    # Выходных токенов на чанк; больше `CHUNKED_TOKENS` — ITL по чанкам
    tokens_per_chunk: Optional[float] = None
    # Доля интервалов короче `BURST_GAP_S` — чанки, пришедшие пачкой
    burst_share: Optional[float] = None
    attempted: int = 0
    failed: int = 0
    # Стена одной волны, медиана: по ней оценивается следующая ступень
    wave_seconds: float = 0.0
    # Что показывали счётчики очереди движка во время ступени: наибольшее
    # число запросов в работе и в ожидании. None — движок их не отдаёт
    engine_running_max: Optional[int] = None
    engine_waiting_max: Optional[int] = None

    @property
    def complete(self) -> bool:
        """Все запросы ступени состоялись — только такая идёт в ёмкость"""
        return self.attempted > 0 and self.failed == 0

    @property
    def itl_by_chunks(self) -> bool:
        """Движок склеивал токены в чанки: ITL длиннее потокенного"""
        return bool(self.tokens_per_chunk and self.tokens_per_chunk > CHUNKED_TOKENS)

    @property
    def buffered(self) -> bool:
        """Поток пришёл пачкой: время между токенами на ступени не измерено"""
        return bool(self.burst_share and self.burst_share > BURST_SHARE)

    @property
    def itl_p95_per_token(self) -> Optional[float]:
        """
        p95 ITL в пересчёте на токен — то, что сравнивается с порогом

        None у ступени, пришедшей пачкой: её p95 близок к нулю не потому,
        что движок быстр, а потому, что интервалы не мерились
        """
        if self.itl_p95 is None or self.buffered:
            return None
        if self.itl_by_chunks:
            return self.itl_p95 / self.tokens_per_chunk
        return self.itl_p95

    def as_dict(self) -> Dict[str, object]:
        """Точка кривой для деталей теста"""
        return {
            "concurrency": self.concurrency,
            "over_slots": self.over_slots,
            "per_user_tps": self.per_user_tps,
            "aggregate_tps": self.aggregate_tps,
            "ttft_p50": self.ttft_p50,
            "ttft_p95": self.ttft_p95,
            "itl_p50": self.itl_p50,
            "itl_p95": self.itl_p95,
            "itl_p99": self.itl_p99,
            "itl_by_chunks": self.itl_by_chunks,
            "tokens_per_chunk": self.tokens_per_chunk,
            "burst_share": self.burst_share,
            "buffered": self.buffered,
            "attempted": self.attempted,
            "failed": self.failed,
            "wave_seconds": self.wave_seconds,
            "engine_running_max": self.engine_running_max,
            "engine_waiting_max": self.engine_waiting_max,
        }


@dataclass
class ConcurrencyResult:
    """Лестница целиком и то, почему она кончилась там, где кончилась"""

    ladder: Tuple[int, ...] = ()
    slots: Optional[int] = None
    steps: List[ConcurrencyStep] = field(default_factory=list)
    stopped_reason: str = ""
    error: str = ""
    # Движок ответил хотя бы на одну ступень
    available: bool = True
    determinism_guaranteed: bool = True
    # Спекулятивный декодинг на запросах этого теста — разность счётчиков
    # движка до и после. None — счётчиков нет
    spec_decode: Optional[SpecDecodeFacts] = None

    @property
    def observed_slots(self) -> Optional[int]:
        """
        Слоты, которые движок показал сам: сколько запросов было в работе,
        когда остальные уже ждали. vLLM их не объявляет, а под нагрузкой
        выдаёт — живьём 4 в работе и 4 в очереди на батче 8
        """
        seen = [s.engine_running_max for s in self.steps
                if s.engine_waiting_max and s.engine_running_max]
        return max(seen) if seen else None

    @property
    def capacity(self) -> Optional[int]:
        """
        Ёмкость при пороге ITL: наибольший батч, до которого все ступени
        снизу уложились в порог

        Счёт идёт снизу вверх и закрывается первой ступенью, нарушившей порог,
        дырой, ступенью сверх слотов или очередью (`queued`): шумная ступень 16,
        случайно прошедшая после проваленной 8, ёмкостью не считается. Ноль —
        даже одному пользователю медленнее порога. None — ни одна ступень
        не измерила ITL
        """
        return capacity_at(self.steps, ITL_THRESHOLD_S)

    @property
    def buffered_steps(self) -> List[int]:
        """Ступени, на которых поток пришёл пачкой"""
        return [s.concurrency for s in self.steps if s.buffered]

    @property
    def peak(self) -> Optional[ConcurrencyStep]:
        """
        Ступень с наибольшей суммарной скоростью, без ступени сверх слотов
        и без очереди

        Сервер с очередью выдаёт суммарно столько же или чуть больше, но
        каждый пользователь платит за это секундами ожидания первого символа.
        Пик на такой ступени — пропускная способность ценой, которую
        реплика на деле не держит
        """
        ordered = sorted(self.steps, key=lambda s: s.concurrency)
        baseline = next((s for s in ordered if s.complete), None)
        usable = [s for s in ordered
                  if s.complete and not s.over_slots and s.aggregate_tps
                  and not queued(s, baseline)]
        if not usable:
            return None
        return max(usable, key=lambda s: s.aggregate_tps)

    @property
    def user_drop(self) -> Optional[float]:
        """Падение скорости на пользователя от батча 1 к пиковому, %"""
        peak = self.peak
        first = next((s for s in self.steps if s.concurrency == 1 and s.complete), None)
        if not peak or not first or not first.per_user_tps or peak.per_user_tps is None:
            return None
        return (1.0 - peak.per_user_tps / first.per_user_tps) * 100.0


def request_marker(run_id: str, concurrency: int, wave: int, index: int) -> str:
    """
    Анти-кэш-маркер запроса лестницы

    Свой, а не `prefill.anti_cache_marker`: тот пишется «точка N повтор M»,
    и на том же прогоне совпал бы с маркером лестницы префилла. Детерминирован —
    тот же `run_id` повторяет прогон байт в байт
    """
    return (f"[прогон {run_id} параллельность {concurrency} волна {wave} "
            f"запрос {index}] ")


def queued(step: ConcurrencyStep, baseline: Optional[ConcurrencyStep]) -> bool:
    """
    Запросы ступени ждали в очереди: TTFT p95 вырос больше чем вдвое
    и больше чем на `QUEUE_TTFT_SLACK_S` против нижней ступени

    vLLM и SGLang слотов не объявляют, и ступень сверх их предела иначе
    не опознать: живой vLLM держал ITL на 14 мс до батча 16, а TTFT p95 рос
    1.02 → 3.26 → 7.15 с — половина запросов стояла в очереди. Прибавка
    в секундах нужна, чтобы рост 0.04 → 0.09 с на быстрой сборке очередью
    не считался. Рост TTFT от префилла соседей сюда тоже попадает — и это
    честно: пользователь ждёт первого символа одинаково, по любой из причин
    """
    # Движок сам сказал, что запросы ждали, — это прямое наблюдение,
    # и оно важнее догадки по TTFT
    if step.engine_waiting_max:
        return True
    if baseline is None or baseline is step:
        return False
    if baseline.ttft_p95 is None or step.ttft_p95 is None:
        return False
    return (step.ttft_p95 > baseline.ttft_p95 * QUEUE_TTFT_FACTOR
            and step.ttft_p95 - baseline.ttft_p95 > QUEUE_TTFT_SLACK_S)


# Во что упёрся счёт ёмкости. Калькулятору это важнее самого числа:
# упор в слоты лечится строкой запуска, упор в ITL — картами
STOP_ITL = "itl"
STOP_TTFT = "ttft"
STOP_SLOTS = "slots"      # ступень сверх объявленных слотов
STOP_QUEUE = "queue"      # очередь, которую движок показал сам или по TTFT
STOP_HOLE = "hole"        # ступень не состоялась целиком
STOP_END = "end"          # кривая кончилась раньше, чем порог: ёмкость — нижняя граница


@dataclass
class CapacityWalk:
    """Итог обхода кривой: ёмкость, на какой ступени остановились и почему"""

    capacity: Optional[int] = None
    # Последняя ступень, уложившаяся в пороги, — по ней калькулятор считает
    # время жизни запроса
    step: Optional[ConcurrencyStep] = None
    stop: str = STOP_END
    stopped_at: Optional[ConcurrencyStep] = None


def walk_capacity(steps: Sequence[ConcurrencyStep], itl_limit_s: float,
                  ttft_limit_s: Optional[float] = None) -> CapacityWalk:
    """
    Обход кривой снизу вверх до первой ступени, нарушившей пороги

    Одно правило на метрику теста и на калькулятор — два правила одного
    счёта разошлись бы. Ступень, пришедшая пачкой, не измерила ITL
    и пропускается, не закрывая счёта: пачкой приходит ответ быстрой сборки,
    и раз ITL растёт с батчем, ступень ниже прошедшей заведомо прошла бы тоже.
    TTFT у неё при этом измерен честно и проверяется. Ни одной измеренной
    ступени — ёмкость None, а не ноль: ноль значит «медленнее порога даже один»
    """
    ordered = sorted(steps, key=lambda s: s.concurrency)
    baseline = next((s for s in ordered if s.complete), None)
    walk = CapacityWalk()
    for step in ordered:
        if step.over_slots:
            walk.stop, walk.stopped_at = STOP_SLOTS, step
            return walk
        if not step.complete:
            walk.stop, walk.stopped_at = STOP_HOLE, step
            return walk
        if queued(step, baseline):
            walk.stop, walk.stopped_at = STOP_QUEUE, step
            return walk
        if ttft_limit_s is not None and step.ttft_p95 is None:
            walk.stop, walk.stopped_at = STOP_HOLE, step
            return walk
        if (ttft_limit_s is not None and step.ttft_p95 is not None
                and step.ttft_p95 > ttft_limit_s):
            walk.stop, walk.stopped_at = STOP_TTFT, step
            walk.capacity = walk.capacity or 0
            return walk
        if step.buffered:
            continue
        itl = step.itl_p95_per_token
        if itl is None:
            walk.stop, walk.stopped_at = STOP_HOLE, step
            return walk
        if itl > itl_limit_s:
            walk.stop, walk.stopped_at = STOP_ITL, step
            walk.capacity = walk.capacity or 0
            return walk
        walk.capacity, walk.step = step.concurrency, step
    return walk


def capacity_at(steps: Sequence[ConcurrencyStep], threshold_s: float) -> Optional[int]:
    """Ёмкость кривой при пороге ITL — метрика теста; правило в `walk_capacity`"""
    return walk_capacity(steps, threshold_s).capacity


def clip_ladder(ladder: Sequence[int], slots: Optional[int]) -> Tuple[Tuple[int, ...], Optional[int]]:
    """
    Обрезает лестницу по числу слотов движка

    Ступени до слотов идут как есть, число слотов само становится ступенью
    (иначе ёмкость шести слотов мерилась бы по четырём), и одна ступень сверх —
    следующая по лестнице. Возвращает лестницу и первую ступень сверх слотов.
    Слоты неизвестны — лестница целиком, обрезают бюджет и полка
    """
    base = tuple(sorted(set(ladder)))
    if not slots:
        return base, None
    inside = [n for n in base if n < slots] + [slots]
    above = next((n for n in base if n > slots), None)
    if above is None:
        return tuple(inside), None
    return tuple(inside) + (above,), above


def estimate_step_seconds(previous: ConcurrencyStep, target: int,
                          repeats: int = REPEATS) -> float:
    """
    Оценка длительности ступени по предыдущей

    С худшего края: стена волны растёт пропорционально батчу (так бывает,
    когда карта упёрлась в вычисления). Пока она в памяти, волна почти
    не дорожает, и оценка завышена — тест лучше недоберёт ступень, чем
    вылезет за бюджет на полчаса
    """
    scale = target / max(1, previous.concurrency)
    return previous.wave_seconds * scale * repeats


def plateau_reached(previous: ConcurrencyStep, current: ConcurrencyStep) -> bool:
    """Удвоение батча почти не прибавило суммарной скорости, а ITL вырос"""
    if not previous.aggregate_tps or not current.aggregate_tps:
        return False
    if previous.itl_p95 is None or current.itl_p95 is None:
        return False
    gain = current.aggregate_tps / previous.aggregate_tps - 1.0
    return gain < PLATEAU_GAIN and current.itl_p95 > previous.itl_p95


def summarize_step(concurrency: int, waves: Sequence[Tuple[float, Sequence[StreamResult]]],
                   over_slots: bool = False) -> ConcurrencyStep:
    """
    Сводит волны одной ступени в точку кривой

    Чистая арифметика над результатами — проверяется без сети.
    Не состоявшийся запрос в агрегат не идёт ни нулём, ни как-либо ещё
    """
    step = ConcurrencyStep(concurrency=concurrency, over_slots=over_slots)
    aggregates: List[float] = []
    walls: List[float] = []
    per_user: List[float] = []
    ttfts: List[float] = []
    intervals: List[float] = []
    tokens = chunks = 0

    for wall, results in waves:
        walls.append(wall)
        step.attempted += len(results)
        good = [r for r in results if r.ok and r.ttft is not None]
        step.failed += len(results) - len(good)
        if good and wall > 0:
            aggregates.append(sum(r.completion_tokens for r in good) / wall)
        for result in good:
            ttfts.append(result.ttft)
            intervals.extend(result.itl)
            tokens += result.completion_tokens
            chunks += result.chunks
            if result.total > 0:
                per_user.append(result.completion_tokens / result.total)

    step.wave_seconds = median(walls) if walls else 0.0
    step.aggregate_tps = median(aggregates) if aggregates else None
    step.per_user_tps = median(per_user) if per_user else None
    if ttfts:
        step.ttft_p50 = percentile(ttfts, 0.50)
        step.ttft_p95 = percentile(ttfts, 0.95)
    if intervals:
        step.itl_p50 = percentile(intervals, 0.50)
        step.itl_p95 = percentile(intervals, 0.95)
        step.itl_p99 = percentile(intervals, 0.99)
        step.burst_share = sum(1 for i in intervals if i < BURST_GAP_S) / len(intervals)
    if chunks:
        step.tokens_per_chunk = tokens / chunks
    return step


class QueueWatcher:
    """
    Опрашивает очередь движка в фоне, пока идёт волна

    Свой сеанс HTTP, а не клиента потока: пул клиента занят запросами волны,
    и опрос вставал бы в очередь за ними. Движок без счётчиков очереди
    выключает наблюдателя после первого же пустого ответа — опрашивать
    молчащий `/metrics` всю лестницу незачем
    """

    def __init__(self, base_url: str, api_key: str = "local"):
        self.base_url = base_url
        self.api_key = api_key
        self.session = requests.Session()
        self.supported: Optional[bool] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.running_max: Optional[int] = None
        self.waiting_max: Optional[int] = None

    def sample(self) -> Optional[Tuple[int, int]]:
        samples = read_metrics(self.base_url, self.api_key, session=self.session,
                               timeout=2.0)
        found = queue_sample(samples) if samples else None
        if self.supported is None:
            self.supported = found is not None
        return found

    def _loop(self):
        while not self._stop.is_set():
            found = self.sample()
            if found is None:
                if not self.supported:
                    return
            else:
                running, waiting = found
                self.running_max = max(self.running_max or 0, running)
                self.waiting_max = max(self.waiting_max or 0, waiting)
            self._stop.wait(QUEUE_POLL_S)

    def start(self):
        """Начинает опрос; движок, уже признанный немым, не опрашивается"""
        self.running_max = self.waiting_max = None
        if self.supported is False:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> Tuple[Optional[int], Optional[int]]:
        """Останавливает опрос и отдаёт наибольшие (в работе, ждут)"""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        return self.running_max, self.waiting_max

    def close(self):
        self.stop()
        self.session.close()


class ConcurrencyTester:
    """Гоняет лестницу параллельности одним клиентом на весь тест"""

    def __init__(self, base_url: str, model: str, api_key: str = "local",
                 timeout: float = 600.0, client: Optional[StreamClient] = None,
                 sampling: Optional[SamplingProfile] = None,
                 max_concurrency: int = max(DEFAULT_LADDER),
                 watcher: Optional[QueueWatcher] = None):
        self.client = client or StreamClient(base_url, model, api_key, timeout,
                                             sampling=sampling)
        self._own_client = client is None
        self.base_url = base_url
        self.api_key = api_key
        # Без клиента-заглушки очередь опрашивается у настоящего движка;
        # проверкам наблюдатель подставляется готовым или не нужен вовсе
        self.watcher = watcher or (QueueWatcher(base_url, api_key)
                                   if client is None else None)
        # Пул соединений requests по умолчанию — десять. На ступени 64
        # остальные соединения открывались бы заново и выбрасывались после
        # запроса, а в лог сыпалось бы «Connection pool is full»
        session = getattr(self.client, "session", None)
        if session is not None:
            adapter = HTTPAdapter(pool_connections=4, pool_maxsize=max_concurrency)
            session.mount("http://", adapter)
            session.mount("https://", adapter)

    def _request(self, run_id: str, concurrency: int, wave: int,
                 index: int) -> StreamResult:
        """Один запрос волны: сценарий по кругу, свой анти-кэш-маркер"""
        case = TEST_CASES[index % len(TEST_CASES)]
        # Маркер различает ступень, волну и место в волне: иначе запросы
        # волны делили бы префилл из кэша, и суммарная скорость оказалась бы
        # выше той, что бывает на живом трафике
        marker = request_marker(run_id, concurrency, wave, index)
        return self.client.chat(
            [{"role": "user", "content": marker + case.prompt}],
            StreamOptions(max_tokens=MAX_TOKENS),
            label=f"параллельность {concurrency}, волна {wave + 1}, запрос {index + 1}",
        )

    def _wave(self, run_id: str, concurrency: int,
              wave: int) -> Tuple[float, List[StreamResult]]:
        """N запросов одновременно; стена — от отправки первого до конца последнего"""
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(self._request, run_id, concurrency, wave, i)
                       for i in range(concurrency)]
            results = [f.result() for f in futures]
        return time.perf_counter() - start, results

    def run(self, run_id: str,
            slots: Optional[int] = None,
            ladder: Sequence[int] = DEFAULT_LADDER,
            budget_s: float = DEFAULT_BUDGET_S,
            repeats: int = REPEATS,
            progress: Optional[Callable[[str], None]] = None) -> ConcurrencyResult:
        """
        Прогоняет лестницу параллельности

        Args:
            run_id: идентификатор прогона; из него собираются анти-кэш-маркеры
            slots: число слотов движка, если известно
            budget_s: бюджет времени на весь тест
        """
        def report(message: str):
            logger.info(message)
            if progress:
                progress(message)

        clipped, above = clip_ladder(ladder, slots)
        result = ConcurrencyResult(ladder=clipped, slots=slots)
        if slots is None:
            report("Число слотов движка неизвестно: лестницу ограничат бюджет "
                   "и полка, ступени сверх слотов не опознаются")
        started = time.perf_counter()
        spec_before = self._spec_snapshot()

        for concurrency in clipped:
            previous = result.steps[-1] if result.steps else None
            if previous is not None:
                left = budget_s - (time.perf_counter() - started)
                estimate = estimate_step_seconds(previous, concurrency, repeats)
                if estimate > left:
                    result.stopped_reason = (
                        f"ступень {concurrency} не уложится в бюджет: оценка "
                        f"{estimate:.0f} с, осталось {max(0.0, left):.0f} с")
                    report(f"Лестница остановлена — {result.stopped_reason}")
                    break

            over = concurrency == above
            report(f"Параллельность {concurrency}"
                   + (" (сверх слотов движка — меряется очередь)" if over else "")
                   + f": {repeats} волны по {concurrency} запросов")
            if self.watcher:
                self.watcher.start()
            try:
                waves = [self._wave(run_id, concurrency, wave)
                         for wave in range(repeats)]
            finally:
                running, waiting = self.watcher.stop() if self.watcher else (None, None)
            all_results = [r for _, wave_results in waves for r in wave_results]
            if any(not r.determinism_guaranteed for r in all_results):
                result.determinism_guaranteed = False

            network = next((r for r in all_results if r.network_error), None)
            if network is not None:
                result.error = network.error
                result.stopped_reason = f"обрыв связи с движком на ступени {concurrency}"
                result.available = bool(result.steps)
                report(f"Лестница остановлена — {result.stopped_reason}: {network.error}")
                break

            step = summarize_step(concurrency, waves, over_slots=over)
            step.engine_running_max, step.engine_waiting_max = running, waiting
            result.steps.append(step)
            report(_step_line(step))

            if not step.complete:
                first_error = next((r.error for r in all_results if r.error), "")
                result.stopped_reason = (
                    f"на ступени {concurrency} не состоялись {step.failed} "
                    f"из {step.attempted} запросов")
                if first_error:
                    result.error = first_error
                report(f"Лестница остановлена — {result.stopped_reason}")
                break
            if over:
                result.stopped_reason = (
                    f"ступень {concurrency} — сверх {slots} слотов движка")
                break
            baseline = next((s for s in result.steps if s.complete), None)
            if queued(step, baseline):
                # Движок, не объявивший слоты, показал их сам: дальше
                # лестница мерила бы длину очереди, а не батч
                if step.engine_waiting_max:
                    result.stopped_reason = (
                        f"очередь на ступени {concurrency}: по счётчикам движка "
                        f"в работе {step.engine_running_max}, ждали "
                        f"{step.engine_waiting_max}")
                else:
                    result.stopped_reason = (
                        f"очередь на ступени {concurrency}: TTFT p95 "
                        f"{step.ttft_p95:.2f} с против {baseline.ttft_p95:.2f} с "
                        f"на ступени {baseline.concurrency}")
                report(f"Лестница остановлена — {result.stopped_reason}")
                break
            if previous is not None and plateau_reached(previous, step):
                result.stopped_reason = (
                    f"полка: батч {concurrency} прибавил меньше "
                    f"{PLATEAU_GAIN:.0%} суммарной скорости к батчу "
                    f"{previous.concurrency}, а ITL вырос")
                report(f"Лестница остановлена — {result.stopped_reason}")
                break

        else:
            result.stopped_reason = f"лестница пройдена до ступени {clipped[-1]}"

        spec_after = self._spec_snapshot()
        if spec_before is not None and spec_after is not None:
            result.spec_decode = spec_after.since(spec_before)
            if result.spec_decode.drafts:
                report(f"Спекулятивный декодинг на запросах теста: черновик "
                       f"{result.spec_decode.draft_length:.1f} ток., принято "
                       f"{result.spec_decode.acceptance:.0%}, "
                       f"{result.spec_decode.tokens_per_step:.2f} ток. на шаг")

        if not result.steps and not result.error:
            result.available = False
        return result

    def _spec_snapshot(self) -> Optional[SpecDecodeFacts]:
        """Счётчики спекуляции сейчас; без наблюдателя или без счётчиков — None"""
        if self.watcher is None or self.watcher.supported is False:
            return None
        samples = read_metrics(self.base_url, self.api_key,
                               session=self.watcher.session)
        return spec_decode_facts(samples) if samples else None

    def close(self):
        if self._own_client:
            self.client.close()
        if self.watcher:
            self.watcher.close()


def _fmt(value: Optional[float], digits: int = 1) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _step_line(step: ConcurrencyStep) -> str:
    """Строка прогресса: что получилось на ступени"""
    itl = _fmt(None if step.itl_p95 is None else step.itl_p95 * 1000)
    chunked = " (по чанкам)" if step.itl_by_chunks else ""
    if step.buffered:
        chunked = f" (не измерен: {step.burst_share:.0%} чанков пришли пачкой)"
    line = (f"  батч {step.concurrency}: суммарно {_fmt(step.aggregate_tps)} ток/с, "
            f"на пользователя {_fmt(step.per_user_tps)} ток/с, "
            f"ITL p95 {itl} мс{chunked}, TTFT p95 {_fmt(step.ttft_p95, 2)} с")
    if step.engine_running_max is not None:
        line += (f"; у движка в работе до {step.engine_running_max}, "
                 f"ждали до {step.engine_waiting_max}")
    if step.failed:
        line += f"; не состоялись {step.failed} из {step.attempted}"
    return line


def curve(result: ConcurrencyResult) -> List[Dict[str, object]]:
    """Кривая целиком — в детали теста; в CSV ей не место"""
    ordered = sorted(result.steps, key=lambda s: s.concurrency)
    baseline = next((s for s in ordered if s.complete), None)
    return [{**step.as_dict(), "queued": queued(step, baseline)} for step in ordered]
