"""
Замер скорости префилла — обработки входного промпта движком инференса

Раньше префилл считали как `prompt_tokens / TTFT`, и это давало заниженное
в разы число. В TTFT кроме собственно префилла сидят HTTP-запрос, постановка
в слот, токенизация, генерация первого токена и флаш SSE-чанка. На замерах
llama.cpp постоянная составляющая занимала 86% измеренного времени: короткий
промпт, где префиллить нечего, всё равно отвечал через 1.04 с.

Поэтому меряется не отношение, а скорость роста. Время до первого токена
линейно по длине промпта:

    t(N) = a + N / s

где `a` — постоянные накладные расходы в секундах, `s` — скорость префилла
в токенах в секунду. Замеры идут по лестнице длин, коэффициенты находятся
методом наименьших квадратов. Наклон прямой даёт префилл, свободный член —
накладные, и они становятся отдельной полезной метрикой: «сколько стоит
дотянуться до движка» — это то, что чувствует пользователь на коротком
запросе.

Двухточечная разность — частный случай той же формулы, но лестница лучше:
коэффициент детерминации `R²` сразу показывает, был ли замер осмысленным.
Если точки на прямую не легли, число не публикуется вовсе. Пустая метрика
честнее неправильной.

Все прогоны холодные: в начало каждого промпта ставится анти-кэш-маркер,
собранный из `run_id`, номера точки и номера повтора. Не `uuid4()` — прогон
с тем же `run_id` обязан повториться байт в байт (см. `docs/00-determinism.md`).
Маркер именно в начале: KV-кэш переиспользует общее начало промпта, и маркер
в конце ничего бы не расхолодил.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from core.metrics import linear_fit
from core.sampling import SamplingProfile
from core.streaming import StreamClient, StreamOptions, StreamResult

logger = logging.getLogger(__name__)


# Наполнитель промпта. Текст осмысленный и однородный: на бессмысленном наборе
# символов токенизатор ведёт себя иначе, чем на реальном запросе, и длина
# в токенах перестаёт быть предсказуемой.
FILLER = (
    "Складской терминал принимает поставку, кладовщик сверяет накладную "
    "с фактическим количеством коробок и заносит расхождения в журнал. "
)

# Сколько токенов даёт один повтор наполнителя. Оценка грубая и служит только
# для набора нужной длины: фактическое число токенов всё равно берётся из
# `usage.prompt_tokens`, потому что авторитетен здесь токенизатор движка,
# а не наша арифметика по символам. Оценка сознательно завышена: ошибка вверх
# укоротит промпт, ошибка вниз может вынести верхнюю точку за контекст.
FILLER_TOKENS = 40

# Базовая лестница длин. Нижняя точка — типичный системный промпт, верхняя
# уже сопоставима с историей длинного диалога; на таком размахе постоянные
# накладные расходы перестают маскировать наклон.
DEFAULT_LADDER = (512, 2048, 8192, 16384)

# Повторов на каждой точке. Из них берётся минимум, а не медиана: шум здесь
# односторонний — очередь, сборка мусора и сетевой джиттер только добавляют
# время, вычесть его они не могут (см. `docs/00-determinism.md`).
DEFAULT_REPEATS = 3

# Ответ не нужен вовсе, меряется только приход первого токена
PREFILL_MAX_TOKENS = 8

# Верхняя точка лестницы не должна съесть больше четверти известного контекста:
# ближе к границе движок начинает вытеснять KV и мерить будет уже не префилл
CONTEXT_SHARE = 0.25

# Порог достоверности
MIN_POINTS = 3
MIN_R2 = 0.95
# Меньший размах времени по точкам сравним с джиттером сети, и наклон в нём
# тонет — на таких данных получится случайное число, а не скорость префилла
MIN_TIME_SPREAD = 0.15
# Расхождение с собственными таймингами движка, после которого стоит
# насторожиться. Расчёт всё равно остаётся основным: он работает везде,
# а `timings` отдаёт только llama.cpp
SERVER_MISMATCH = 0.15


def anti_cache_marker(run_id: str, point_index: int, repeat_index: int) -> str:
    """
    Уникальное начало промпта, делающее холодным весь последующий префикс

    Детерминировано по построению: тот же `run_id` даёт те же маркеры, и прогон
    воспроизводится целиком.
    """
    return f"[прогон {run_id} точка {point_index} повтор {repeat_index}] "


def build_prompt(target_tokens: int, marker: str) -> str:
    """Промпт примерно заданной длины: маркер, наполнитель, короткое задание"""
    repeats = max(1, round(target_tokens / FILLER_TOKENS))
    return marker + FILLER * repeats + "\n\nОтветь одним словом: принято."


def clip_ladder(ladder: Sequence[int],
                context_limit: Optional[int] = None) -> Tuple[int, ...]:
    """
    Обрезает лестницу по известному потолку контекста

    Потолок необязателен: механика его чтения появится отдельно, а до тех пор
    лестница идёт как есть. Если потолок известен, точки выше четверти контекста
    заменяются одной точкой ровно на этой отметке — выше замер перестаёт быть
    замером префилла.
    """
    ordered = sorted(set(int(n) for n in ladder if n > 0))
    if not ordered:
        return ()
    if not context_limit:
        return tuple(ordered)

    cap = int(context_limit * CONTEXT_SHARE)
    kept = [n for n in ordered if n <= cap]
    if not kept:
        # Контекст настолько мал, что не помещается даже нижняя точка
        return (cap,) if cap > 0 else ()
    if len(kept) < len(ordered) and cap > kept[-1]:
        kept.append(cap)
    return tuple(kept)


def segment_tps(previous_tokens: int, previous_ttft: Optional[float],
                tokens: int, ttft: Optional[float]) -> Optional[float]:
    """
    Скорость чтения входа на отрезке между двумя точками лестницы

    Считается как `(N₂ − N₁) / (t₂ − t₁)`: постоянная составляющая запроса
    сидит в обоих временах одинаково и вычитается сама. Поточечное `N / t`
    вместо этого делило бы на время, в котором накладные расходы занимают
    большую часть на короткой ступени и почти ничего на длинной, — и кривая
    получала бы горб на коротком промпте, за которым не видно настоящей
    деградации.

    У первой ступени отрезка нет, и её скорость остаётся пустой.
    """
    if previous_ttft is None or ttft is None:
        return None
    delta_tokens = tokens - previous_tokens
    delta_time = ttft - previous_ttft
    if delta_tokens <= 0 or delta_time <= 0:
        # Точки совпали по длине или время не выросло — отрезок ничего не мерит
        return None
    return delta_tokens / delta_time


@dataclass
class PrefillPoint:
    """Одна точка лестницы: сколько токенов ушло на вход и за сколько"""

    target_tokens: int
    # Фактическая длина по данным движка — она и идёт в регрессию
    prompt_tokens: int
    # Минимум по серии повторов
    ttft: float
    # Все удачные замеры серии: по ним видно, насколько точка шумная
    samples: List[float] = field(default_factory=list)
    # Ноль или None означает, что анти-кэш-маркер сработал
    cached_tokens: Optional[int] = None
    server_prompt_n: Optional[int] = None
    server_prompt_ms: Optional[float] = None
    # Скорость чтения входа на отрезке от предыдущей ступени. Величина
    # справочная: сводная метрика префилла по-прежнему считается наклоном
    # по всем точкам сразу, а это — форма кривой между ними. Заполняется
    # в `fill_segments`, у нижней ступени остаётся пустой
    segment_tps: Optional[float] = None

    @property
    def cache_polluted(self) -> bool:
        """Движок всё же переиспользовал KV — точка испорчена кэшем"""
        return bool(self.cached_tokens)

    @property
    def server_prefill_ratio(self) -> Optional[float]:
        """
        Отношение `prompt_n / prompt_ms` по данным движка — только для диагностики

        Складывать такие отношения в среднее нельзя: внутри каждого сидит
        собственная постоянная составляющая движка, и величина растёт с длиной
        промпта. На замере llama.cpp она шла 1031 → 1602 → 2061 → 2150 ток/сек
        от 476 к 13974 токенам, хотя предельная скорость всё это время была
        около 2250. Это ровно та ошибка, против которой написан модуль,
        поэтому в сводку идёт наклон (см. `evaluate_points`), а не среднее.
        """
        if not self.server_prompt_n or not self.server_prompt_ms:
            return None
        return self.server_prompt_n / (self.server_prompt_ms / 1000.0)


@dataclass
class PrefillResult:
    """Итог замера префилла по всем точкам лестницы"""

    points: List[PrefillPoint] = field(default_factory=list)
    # None — метрика не публикуется, причина в `reason`
    prefill_tps: Optional[float] = None
    overhead_s: Optional[float] = None
    r_squared: Optional[float] = None
    reliable: bool = False
    reason: str = ""
    # Справочные величины по собственным таймингам движка: тот же наклон,
    # посчитанный по его `prompt_ms`. Разность `overhead_s - server_overhead_s`
    # показывает, сколько к задержке добавляет клиент — сеть, HTTP и первый токен
    server_prefill_tps: Optional[float] = None
    server_overhead_s: Optional[float] = None
    determinism_guaranteed: bool = True
    error: str = ""
    # False — движок упал или недоступен; пустая метрика тогда говорит
    # о связи, а не о скорости префилла
    available: bool = True

    @property
    def cache_polluted(self) -> bool:
        """Хотя бы одна точка попала в кэш префикса — минимум по серии занижен"""
        return any(p.cache_polluted for p in self.points)


def fill_segments(points: Sequence[PrefillPoint]):
    """
    Проставляет каждой ступени скорость чтения входа на отрезке от предыдущей

    Соседи ищутся по фактической длине входа, а не по порядку замера: целевая
    длина лестницы и то, что насчитал токенизатор движка, совпадают не всегда,
    а отрезок имеет смысл только между соседями по оси.
    """
    previous: Optional[PrefillPoint] = None
    for point in sorted(points, key=lambda p: p.prompt_tokens):
        point.segment_tps = (
            segment_tps(previous.prompt_tokens, previous.ttft,
                        point.prompt_tokens, point.ttft)
            if previous is not None else None
        )
        previous = point


def evaluate_points(points: Sequence[PrefillPoint]) -> PrefillResult:
    """
    Считает префилл и накладные по набору точек и решает, публиковать ли их

    Чистая функция без сети: вся арифметика методики живёт здесь, чтобы её
    можно было проверить без движка инференса.
    """
    # Скорость на отрезках проставляется до всех проверок достоверности:
    # сводный наклон публикуется не всегда, а форма кривой по ступеням
    # нужна и на замере, который в метрику не пошёл — по ней и видно, чем
    # он плох
    fill_segments(points)
    result = PrefillResult(points=list(points))

    if len(points) < MIN_POINTS:
        result.reason = (
            f"точек всего {len(points)}, а нужно не меньше {MIN_POINTS}: "
            "прямую строить не на чем"
        )
        return result

    xs = [float(p.prompt_tokens) for p in points]
    ys = [float(p.ttft) for p in points]

    fit = linear_fit(xs, ys)
    if fit is None:
        result.reason = "все точки пришлись на одну длину промпта, наклон не определён"
        return result

    slope, intercept, r2 = fit
    result.r_squared = r2

    if slope <= 0:
        result.reason = (
            "время до первого токена не растёт с длиной промпта — "
            "замер бессмысленный (наклон отрицательный)"
        )
        return result

    if r2 < MIN_R2:
        result.reason = (
            f"точки не легли на прямую: R² = {r2:.3f} при пороге {MIN_R2}"
        )
        return result

    spread = max(ys) - min(ys)
    if spread < MIN_TIME_SPREAD:
        result.reason = (
            f"разброс времени по точкам {spread:.3f} с меньше порога "
            f"{MIN_TIME_SPREAD} с — сигнал тонет в шуме, промпты слишком короткие"
        )
        return result

    result.prefill_tps = 1.0 / slope
    result.overhead_s = intercept
    result.reliable = True

    # Тайминги движка обрабатываются той же регрессией, что и время клиента:
    # наклон против наклона. Среднее поточечных отношений здесь дало бы
    # 1711 ток/сек против расчётных 2190 и ложное расхождение в 22%, тогда как
    # наклоны сходятся до 2.5% (2246 против 2190 на замере llama.cpp)
    timed = [p for p in points if p.server_prompt_n and p.server_prompt_ms]
    if len(timed) >= MIN_POINTS:
        server_fit = linear_fit([float(p.server_prompt_n) for p in timed],
                                [p.server_prompt_ms / 1000.0 for p in timed])
        if server_fit and server_fit[0] > 0:
            result.server_prefill_tps = 1.0 / server_fit[0]
            result.server_overhead_s = server_fit[1]

    return result


class PrefillTester:
    """Гоняет лестницу длин промпта и восстанавливает скорость префилла по наклону"""

    def __init__(self, base_url: str, model: str, api_key: str = "local",
                 timeout: float = 180.0, client: Optional[StreamClient] = None,
                 sampling: Optional[SamplingProfile] = None):
        # Клиент можно передать снаружи: держать состояние совместимости
        # (движок отклонил seed) лучше одно на весь прогон
        self.client = client or StreamClient(base_url, model, api_key, timeout,
                                             sampling=sampling)
        self.base_url = self.client.base_url
        self._own_client = client is None

    def _ask(self, prompt: str, label: str) -> StreamResult:
        """Один запрос: длинный вход, восьмитокенный выход"""
        return self.client.chat(
            [{"role": "user", "content": prompt}],
            StreamOptions(max_tokens=PREFILL_MAX_TOKENS),
            label=label,
        )

    def run(self, run_id: str,
            ladder: Sequence[int] = DEFAULT_LADDER,
            repeats: int = DEFAULT_REPEATS,
            context_limit: Optional[int] = None,
            progress: Optional[Callable[[str], None]] = None) -> PrefillResult:
        """
        Прогоняет лестницу длин и считает префилл

        Args:
            run_id: идентификатор прогона; из него собираются анти-кэш-маркеры
            ladder: целевые длины промпта в токенах
            repeats: повторов на точку, из них берётся минимум TTFT
            context_limit: известный потолок контекста, если он есть
            progress: колбэк для сообщений о ходе теста
        """
        def report(message: str):
            logger.info(message)
            if progress:
                progress(message)

        steps = clip_ladder(ladder, context_limit)
        if not steps:
            return PrefillResult(reason="лестница длин пустая", error="пустая лестница")

        total_requests = len(steps) * repeats + 1
        report(
            f"Замер префилла: {len(steps)} точек по {repeats} прогона "
            f"({', '.join(str(n) for n in steps)} ток.), всего {total_requests} запросов. "
            "Длинные промпты идут заметно дольше коротких — тест не быстрый."
        )

        # Прогрев: первый запрос процесса платит за CUDA-графы, и без него
        # первая точка лестницы получила бы чужие накладные расходы
        warmup = self._ask(
            anti_cache_marker(run_id, 0, 0) + FILLER + "\n\nОтветь одним словом: принято.",
            label="префилл, прогрев",
        )
        if warmup.error:
            logger.warning("Замер префилла недоступен на %s: %s", self.base_url, warmup.error)
            return PrefillResult(reason="движок не ответил на прогревочный запрос",
                                 error=warmup.error, available=not warmup.network_error)

        started = time.perf_counter()
        points: List[PrefillPoint] = []
        determinism = warmup.determinism_guaranteed

        for point_index, target in enumerate(steps, start=1):
            samples: List[float] = []
            prompt_tokens = 0
            cached_tokens: Optional[int] = None
            server_n: Optional[int] = None
            server_ms: Optional[float] = None

            for repeat_index in range(1, repeats + 1):
                marker = anti_cache_marker(run_id, point_index, repeat_index)
                result = self._ask(build_prompt(target, marker),
                                   label=f"префилл {target} ток. #{repeat_index}")
                determinism = determinism and result.determinism_guaranteed

                if result.network_error:
                    # Движок перестал отвечать: остальные точки только повторят обрыв
                    logger.error("Замер префилла прерван: движок перестал отвечать (%s)",
                                 result.error)
                    partial = evaluate_points(points)
                    partial.error = result.error
                    partial.available = False
                    partial.determinism_guaranteed = determinism
                    return partial

                if result.error:
                    logger.warning("Точка %d ток., прогон %d: %s",
                                   target, repeat_index, result.error)
                    continue
                if result.ttft is None:
                    logger.warning("Точка %d ток., прогон %d: движок не прислал ни одного токена",
                                   target, repeat_index)
                    continue
                if not result.prompt_tokens:
                    # Без usage длина входа неизвестна, а оценивать её по
                    # символам нельзя: у каждого токенизатора она своя
                    logger.warning("Точка %d ток.: движок не прислал usage, точка отброшена",
                                   target)
                    continue

                samples.append(result.ttft)
                prompt_tokens = result.prompt_tokens
                if result.cached_tokens is not None:
                    cached_tokens = max(cached_tokens or 0, result.cached_tokens)
                if result.server_prompt_n:
                    server_n = result.server_prompt_n
                    server_ms = result.server_prompt_ms

            if not samples:
                report(f"Точка {target} ток. отброшена: ни один прогон не состоялся")
                continue

            point = PrefillPoint(
                target_tokens=target,
                prompt_tokens=prompt_tokens,
                ttft=min(samples),
                samples=samples,
                cached_tokens=cached_tokens,
                server_prompt_n=server_n,
                server_prompt_ms=server_ms,
            )
            points.append(point)

            if point.cache_polluted:
                logger.warning("Точка %d ток.: движок сообщил %d кэшированных токенов — "
                               "анти-кэш-маркер не сработал, минимум по серии занижен",
                               target, point.cached_tokens)

            # Скорость отрезка проставляется сразу, а не только в сводке:
            # лестница идёт минутами, и по ней видно, где чтение входа
            # начинает проседать, ещё до конца замера
            fill_segments(points)
            segment = (f", чтение входа на отрезке {point.segment_tps:.0f} ток/сек"
                       if point.segment_tps else "")
            report(f"Префилл, точка {point.prompt_tokens} ток.: TTFT минимум "
                   f"{point.ttft:.3f} с по {len(samples)} прогонам{segment}")

        result = evaluate_points(points)
        result.determinism_guaranteed = determinism
        elapsed = time.perf_counter() - started

        if result.reliable:
            report(f"Префилл {result.prefill_tps:.0f} ток/сек, накладные "
                   f"{result.overhead_s:.3f} с, R² {result.r_squared:.3f} "
                   f"(замер занял {elapsed:.0f} с)")
            self._compare_with_server(result, report)
        else:
            report(f"Префилл не измерен: {result.reason}. Метрика останется пустой — "
                   "пустая честнее неправильной")

        if not determinism:
            logger.warning("Движок не принял seed: детерминизм не гарантирован, "
                           "строку нельзя сравнивать с прогонами, где seed прошёл")

        return result

    @staticmethod
    def _compare_with_server(result: PrefillResult, report: Callable[[str], None]):
        """Сверка с собственными таймингами движка, если он их отдаёт"""
        if not result.server_prefill_tps or not result.prefill_tps:
            return
        diff = abs(result.server_prefill_tps - result.prefill_tps) / result.prefill_tps
        if diff > SERVER_MISMATCH:
            logger.warning("Расчётный префилл %.0f ток/сек расходится с таймингами движка "
                           "%.0f ток/сек на %.0f%%. Основной остаётся расчётная величина: "
                           "она работает на всех движках",
                           result.prefill_tps, result.server_prefill_tps, diff * 100)
        else:
            report(f"Движок подтверждает: собственные тайминги дают "
                   f"{result.server_prefill_tps:.0f} ток/сек")

        if result.server_overhead_s is not None and result.overhead_s is not None:
            # Постоянная составляющая делится на две части, и знать их порознь
            # полезно: серверную лечат настройками движка, клиентскую — сетью
            client_share = result.overhead_s - result.server_overhead_s
            report(f"Постоянные накладные {result.overhead_s:.3f} с: "
                   f"{result.server_overhead_s:.3f} с внутри движка, "
                   f"{client_share:.3f} с на сеть, HTTP и первый токен")

    def close(self):
        """Закрывает HTTP-сессию, если клиент создавали здесь"""
        if self._own_client:
            self.client.close()
