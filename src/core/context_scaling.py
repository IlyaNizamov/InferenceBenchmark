"""
Деградация по длине контекста: во что превращаются заявленные токены

«Максимальный контекст» распадается на три разных вопроса, и мерить надо
не то, что кажется.

Сколько влезает — не измеряется, а читается (`core/engine_info.py`). Потолок
задан флагом запуска движка, и искать его пробами вредно: запрос за границей
роняет сборку, а остаток прогона уходит в мёртвый порт.

Как падает скорость с длиной — вот это замер, и самый полезный из трёх.
Он показывает, что заявленные 262144 токена превращаются в неприемлемое
ожидание задолго до потолка.

С какой длины модель перестаёт находить информацию — поиск иголки в стоге
(`core/haystack.py`), детерминированный и без судьи.

Второе и третье меряются одним проходом: тот же запрос на длину N даёт
и тайминги, и ответ «нашлась ли иголка». Три прогона на точку, которых
требует методика TTFT, — это и есть три глубины иголки; второй серии
запросов тест не делает, потому что и так идёт минутами.

Скорость префилла на точке считается по разности с соседней:
`(N₂ − N₁) / (t₂ − t₁)`, и постоянная составляющая сокращается сама.
Поточечная формула плана 01 `s(N) = N / (t(N) − a)` здесь не годится:
`a` снято лестницей префилла на запросах другой формы и для этого теста
занижено, отчего кривая получала горб на коротком контексте и прятала
за ним настоящую деградацию. У первой точки отрезка нет — её скорость
остаётся пустой.

Лестница останавливается на первой упавшей точке. Дальше будет только хуже,
а движок мог и не пережить запрос; продолжать значит молотить в мёртвый порт.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from core.haystack import (
    NEEDLE_DEPTHS,
    QUESTION,
    build_haystack,
    needle_found,
)
from core.prefill import anti_cache_marker
from core.sampling import SamplingProfile
from core.streaming import StreamClient, StreamOptions, StreamResult

logger = logging.getLogger(__name__)


# Базовая лестница длин. Нижняя точка — обычный рабочий промпт, верхняя уже
# требует минут только на обработку входа. Выше идёт удвоение, но только если
# потолок контекста это позволяет
DEFAULT_LADDER: Tuple[int, ...] = (1024, 4096, 16384, 65536, 131072)

# Точки выше этой доли потолка отбрасываются: под ответ нужно оставить место,
# а движок у самой границы начинает вытеснять KV и мерить будет уже не то
CONTEXT_SHARE = 0.9

# Ответ на вопрос об иголке — это код и, в худшем случае, короткая фраза
# вокруг него. Больше не нужно, а длинный ответ удлинял бы и без того долгий тест
NEEDLE_MAX_TOKENS = 64

# Замер декодирования: сотня токенов придёт не одним чанком, и знаменатель
# «время после первого токена» станет осмысленным
DECODE_MAX_TOKENS = 100

# Бюджет времени на весь тест. Двадцать минут — это примерно лестница
# до 131072 токенов на движке, отдающем 2000 ток/сек префилла
DEFAULT_BUDGET_S = 20 * 60

# Вопрос замера декодирования. Нужен ответ длиной ровно в потолок токенов,
# поэтому спрашивается пересказ, а не код: на коде движок остановится
# после семи символов и мерить скорость выдачи будет не на чем
DECODE_QUESTION = ("Перескажи своими словами, что происходило на складе "
                   "по записям выше. Пиши сплошным текстом, подробно.")

# Минимальные условия, при которых знаменатель декодирования не случаен —
# те же, что в `core/latency.py`: ответ, пришедший двумя кусками, даёт
# бессмысленные тысячи токенов в секунду
MIN_DECODE_CHUNKS = 3
MIN_DECODE_TIME = 0.05


def extend_ladder(ladder: Sequence[int],
                  context_limit: Optional[int] = None) -> Tuple[int, ...]:
    """
    Достраивает лестницу удвоением, пока хватает контекста

    Базовая лестница кончается на 131072, но сборки с контекстом в четверть
    миллиона токенов уже обычны, и верхняя точка обязана до них доставать.

    Укороченную лестницу тест не достраивает: её задают, когда хотят замерить
    меньше, а не больше, — и молча вернуть длинную было бы прямо против
    просьбы вызывающего.
    """
    steps = sorted(set(int(n) for n in ladder if n > 0))
    if not steps or not context_limit or steps[-1] < DEFAULT_LADDER[-1]:
        return tuple(steps)

    cap = int(context_limit * CONTEXT_SHARE)
    top = steps[-1]
    while top * 2 <= cap:
        top *= 2
        steps.append(top)
    return tuple(steps)


def clip_ladder(ladder: Sequence[int],
                context_limit: Optional[int] = None) -> Tuple[int, ...]:
    """
    Обрезает лестницу по прочитанному потолку контекста

    Потолок необязателен: движок, у которого его не удалось прочитать,
    получает лестницу как есть, а границу тогда ставит бюджет времени.
    Гадать о потолке нельзя — заниженная догадка обрежет замер, завышенная
    отправит запрос за границу контекста.
    """
    steps = extend_ladder(ladder, context_limit)
    if not steps or not context_limit:
        return steps

    cap = int(context_limit * CONTEXT_SHARE)
    kept = tuple(n for n in steps if n <= cap)
    if kept:
        return kept
    # Контекст меньше нижней точки лестницы: мерить всё равно есть что,
    # но только на том, что помещается
    return (cap,) if cap > 0 else ()


@dataclass
class NeedleProbe:
    """Один запрос точки: тайминг плюс вердикт по иголке"""

    depth: float
    # Фактическая доля токенов до иголки: иголка встаёт между абзацами,
    # и в целевую долю точно не попасть
    actual_depth: float
    found: bool
    ttft: Optional[float] = None
    prompt_tokens: int = 0
    # Ответ обрезан: в деталях он нужен для разбора промаха, а не целиком
    answer: str = ""
    error: str = ""


@dataclass
class ContextPoint:
    """Одна длина лестницы: сколько заняло и что модель на ней помнит"""

    target_tokens: int
    # Фактическая длина по данным движка — она и идёт во все формулы
    prompt_tokens: int
    probes: List[NeedleProbe] = field(default_factory=list)
    # Минимум по трём глубинам: шум односторонний, очередь и джиттер могут
    # только добавить время (см. `docs/00-determinism.md`)
    ttft: Optional[float] = None
    prefill_tps: Optional[float] = None
    decode_tps: Optional[float] = None
    elapsed_s: float = 0.0

    @property
    def found_count(self) -> int:
        """На скольких глубинах иголка нашлась"""
        return sum(1 for p in self.probes if p.found)

    @property
    def all_found(self) -> bool:
        """Контекст подтверждён на этой длине: иголка найдена на всех глубинах"""
        return bool(self.probes) and all(p.found for p in self.probes)


@dataclass
class ContextScalingResult:
    """Итог теста: кривые по длинам плюс четыре сводные величины"""

    points: List[ContextPoint] = field(default_factory=list)
    # Прочитано у движка; None — прочитать не удалось, и это честный ответ
    context_declared: Optional[int] = None
    context_source: str = ""
    ladder: Tuple[int, ...] = ()
    # Почему лестница кончилась раньше времени — текстом для пользователя
    stopped_reason: str = ""
    determinism_guaranteed: bool = True
    error: str = ""
    # False — движок перестал отвечать; пустые метрики тогда говорят о связи,
    # а не о деградации контекста
    available: bool = True

    @property
    def context_verified(self) -> Optional[int]:
        """Наибольшая длина, на которой иголка нашлась на всех трёх глубинах"""
        lengths = [p.prompt_tokens for p in self.points if p.all_found]
        return max(lengths) if lengths else None

    @property
    def prefill_falloff(self) -> Optional[float]:
        """Во сколько раз префилл на последней успешной точке хуже первой"""
        return _falloff([p.prefill_tps for p in self.points])

    @property
    def decode_falloff(self) -> Optional[float]:
        """То же для скорости выдачи токенов"""
        return _falloff([p.decode_tps for p in self.points])


def _falloff(values: Sequence[Optional[float]]) -> Optional[float]:
    """
    Отношение первого замера к последнему: во сколько раз стало хуже

    Меньше единицы — значит с длиной стало быстрее. Такое бывает (движок
    прогревается, батч склеивается удачнее), и подменять результат единицей
    нельзя: это скрыло бы аномалию замера.
    """
    measured = [v for v in values if v]
    if len(measured) < 2:
        return None
    return measured[0] / measured[-1]


def segment_prefill_tps(previous: "ContextPoint",
                        current: "ContextPoint") -> Optional[float]:
    """
    Предельная скорость префилла на отрезке между соседними точками

    Считается как `(N₂ − N₁) / (t₂ − t₁)`, и постоянная составляющая здесь
    сокращается сама. Это важнее, чем кажется: `a` из лестницы префилла снято
    на запросах другой формы (одно сообщение, потолок 8 токенов вместо двух
    сообщений и 64), и для этого теста занижено на 0.25–0.45 с. Поточечная
    формула `N / (t − a)` наследовала эту ошибку и на живом llama.cpp давала
    горб 1309 → 2007 → 1297 ток/сек, где падение на длинном контексте
    маскировалось погрешностью на коротком. Разность соседних точек на тех же
    данных даёт монотонное 2052 → 2091 → 1625 → 1049 — настоящую деградацию.

    У первой точки отрезка нет, поэтому её скорость остаётся пустой.
    """
    if previous.ttft is None or current.ttft is None:
        return None
    delta_tokens = current.prompt_tokens - previous.prompt_tokens
    delta_time = current.ttft - previous.ttft
    if delta_tokens <= 0 or delta_time <= 0:
        # Точки совпали по длине или время не выросло — отрезок ничего не мерит
        return None
    return delta_tokens / delta_time


def estimate_point_seconds(target: int, points: Sequence[ContextPoint],
                           overhead_s: Optional[float] = None,
                           prefill_tps: Optional[float] = None) -> Optional[float]:
    """
    Сколько займёт точка длины `target` — по уже пройденным точкам

    Оценка линейная по длине, потому что время точки почти целиком состоит
    из префилла, а он линеен. Пройденных точек нет — считаем по префиллу
    с лестницы длин; нет и его — оценить нечем, и точка запускается
    без проверки бюджета: отказаться от замера по выдуманному числу хуже,
    чем выйти за бюджет на одной точке.
    """
    measured = [p for p in points if p.prompt_tokens and p.elapsed_s > 0]
    if measured:
        last = measured[-1]
        return last.elapsed_s * target / last.prompt_tokens
    if prefill_tps and overhead_s is not None:
        # Три запроса на иголку плюс один на декодирование
        return 4 * (overhead_s + target / prefill_tps)
    return None


class ContextScalingTester:
    """Гоняет лестницу длин контекста, снимая тайминги и вердикты по иголке"""

    def __init__(self, base_url: str, model: str, api_key: str = "local",
                 timeout: float = 900.0, client: Optional[StreamClient] = None,
                 sampling: Optional[SamplingProfile] = None):
        """
        Args:
            timeout: минуты на запрос — это норма для этого теста: один только
                префилл 131072 токенов на 2000 ток/сек идёт больше минуты
        """
        self.client = client or StreamClient(base_url, model, api_key, timeout,
                                             sampling=sampling)
        self.base_url = getattr(self.client, "base_url", base_url)
        self._own_client = client is None

    def _ask(self, prompt: str, question: str, max_tokens: int,
             label: str) -> StreamResult:
        """
        Один запрос точки: стог первым сообщением, вопрос вторым

        Вопрос отдельным сообщением, а не хвостом стога: так он гарантированно
        стоит после всей выгрузки и не теряется внутри неё.
        """
        return self.client.chat(
            [
                {"role": "user", "content": prompt},
                {"role": "user", "content": question},
            ],
            StreamOptions(max_tokens=max_tokens),
            label=label,
        )

    def _probe_needle(self, run_id: str, point_index: int, depth_index: int,
                      target: int, depth: float) -> Tuple[NeedleProbe, StreamResult]:
        """Один замер: стог заданной длины с иголкой на заданной глубине"""
        # Маркер в самое начало промпта: KV-кэш переиспользует общее начало,
        # и без маркера вторая глубина мерила бы кэш от первой
        marker = anti_cache_marker(run_id, point_index, depth_index)
        haystack = build_haystack(target, depth, marker)

        result = self._ask(haystack.prompt, QUESTION, NEEDLE_MAX_TOKENS,
                           label=f"контекст {target} ток., глубина {depth:.0%}")

        probe = NeedleProbe(
            depth=depth,
            actual_depth=haystack.actual_depth,
            found=needle_found(result.text) if not result.error else False,
            ttft=result.ttft,
            prompt_tokens=result.prompt_tokens,
            answer=(result.text or "").strip()[:200],
            error=result.error,
        )
        return probe, result

    def _measure_decode(self, run_id: str, point_index: int,
                        target: int) -> Tuple[Optional[float], StreamResult]:
        """
        Скорость выдачи токенов на той же длине контекста

        Отдельный запрос со своим маркером: без него движок переиспользовал бы
        KV от замера иголки, и декодирование пошло бы с чужого старта. Кэш
        префикса портит этот замер сильнее, чем замер префилла.
        """
        marker = anti_cache_marker(run_id, point_index, 0)
        haystack = build_haystack(target, 0.5, marker)

        result = self._ask(haystack.prompt, DECODE_QUESTION, DECODE_MAX_TOKENS,
                           label=f"контекст {target} ток., декодирование")
        if result.error or result.ttft is None:
            return None, result

        decode_time = result.total - result.ttft
        if (result.chunks >= MIN_DECODE_CHUNKS and decode_time > MIN_DECODE_TIME
                and result.completion_tokens):
            return result.completion_tokens / decode_time, result
        return None, result

    def run(self, run_id: str,
            ladder: Sequence[int] = DEFAULT_LADDER,
            context_limit: Optional[int] = None,
            context_source: str = "",
            overhead_s: Optional[float] = None,
            prefill_tps: Optional[float] = None,
            budget_s: float = DEFAULT_BUDGET_S,
            depths: Sequence[float] = NEEDLE_DEPTHS,
            progress: Optional[Callable[[str], None]] = None) -> ContextScalingResult:
        """
        Прогоняет лестницу длин контекста

        Args:
            run_id: идентификатор прогона; из него собираются анти-кэш-маркеры
            ladder: целевые длины в токенах
            context_limit: прочитанный потолок контекста, если он известен
            context_source: откуда потолок прочитан — уходит в детали
            overhead_s: накладные расходы запроса с лестницы префилла
            prefill_tps: префилл оттуда же — нужен только для оценки времени
            budget_s: бюджет времени на весь тест
            depths: глубины иголки в долях длины контекста
            progress: колбэк для сообщений о ходе теста
        """
        def report(message: str):
            logger.info(message)
            if progress:
                progress(message)

        steps = clip_ladder(ladder, context_limit)
        result = ContextScalingResult(
            context_declared=context_limit,
            context_source=context_source,
            ladder=steps,
        )
        if not steps:
            result.stopped_reason = "лестница длин пустая"
            result.error = "пустая лестница"
            return result

        if context_limit:
            report(f"Потолок контекста прочитан у движка: {context_limit} ток. "
                   f"({context_source}). Лестница: "
                   f"{', '.join(str(n) for n in steps)} ток.")
        else:
            report("Потолок контекста прочитать не удалось: метрика останется пустой, "
                   f"лестница пойдёт по бюджету времени — "
                   f"{', '.join(str(n) for n in steps)} ток.")

        if overhead_s is None:
            report("Накладные расходы запроса неизвестны (лестница префилла "
                   "не гонялась): оценка времени до конца теста будет грубее. "
                   "На сам замер это не влияет — скорость считается по разности "
                   "соседних точек, и постоянная составляющая в ней сокращается")

        started = time.perf_counter()

        for point_index, target in enumerate(steps, start=1):
            elapsed = time.perf_counter() - started
            estimate = estimate_point_seconds(target, result.points,
                                              overhead_s, prefill_tps)
            if estimate is not None and elapsed + estimate > budget_s:
                result.stopped_reason = (
                    f"точка {target} ток. не укладывается в бюджет: на неё нужно "
                    f"около {_duration(estimate)}, а из {_duration(budget_s)} "
                    f"уже потрачено {_duration(elapsed)}"
                )
                report(f"Лестница остановлена — {result.stopped_reason}")
                break

            left = "" if estimate is None else f", ожидаемо около {_duration(estimate)}"
            report(f"Контекст, точка {target} ток. "
                   f"({point_index} из {len(steps)}){left}")

            point, failure, network = self._run_point(
                run_id, point_index, target, depths, overhead_s, result)

            if point is not None:
                # Скорость отрезка известна только когда есть с чем сравнивать,
                # поэтому заполняется после добавления точки, а не внутри замера
                if result.points:
                    point.prefill_tps = segment_prefill_tps(result.points[-1], point)
                result.points.append(point)
                # Про префилл говорим, только если его есть от чего считать:
                # «префилл — ток/сек» в строке прогресса читается как поломка,
                # хотя означает всего лишь неизвестные накладные расходы
                prefill_part = (f"префилл на отрезке {point.prefill_tps:.0f} ток/сек, "
                                if point.prefill_tps else "")
                report(
                    f"Контекст {point.prompt_tokens} ток.: "
                    f"TTFT {_fmt(point.ttft, 1)} с, " + prefill_part +
                    f"декодирование {_fmt(point.decode_tps, 1)} ток/сек, "
                    f"иголка найдена на {point.found_count} глубинах из "
                    f"{len(point.probes)} (замер занял {point.elapsed_s:.0f} с)"
                )

            if failure:
                result.stopped_reason = failure
                result.available = not network
                if network:
                    result.error = failure
                report(f"Лестница остановлена на {target} ток.: {failure}")
                break

        self._summarize(result, report)
        return result

    def _run_point(self, run_id: str, point_index: int, target: int,
                   depths: Sequence[float], overhead_s: Optional[float],
                   result: ContextScalingResult):
        """
        Замеряет одну точку лестницы

        Returns:
            (точка или None, причина остановки лестницы, был ли обрыв связи)
        """
        point_started = time.perf_counter()
        probes: List[NeedleProbe] = []
        ttfts: List[float] = []
        prompt_tokens = 0

        for depth_index, depth in enumerate(depths, start=1):
            probe, raw = self._probe_needle(run_id, point_index, depth_index,
                                            target, depth)
            result.determinism_guaranteed = (result.determinism_guaranteed
                                             and raw.determinism_guaranteed)
            probes.append(probe)

            if raw.network_error:
                logger.error("Тест контекста прерван: движок перестал отвечать (%s)",
                             raw.error)
                return None, f"движок перестал отвечать ({raw.error})", True
            if raw.error:
                # Движок ответил отказом — обычно длина не влезла. Дальше будет
                # только длиннее, продолжать нечего
                logger.warning("Точка %d ток.: движок ответил ошибкой: %s",
                               target, raw.error)
                return None, f"движок ответил ошибкой: {raw.error}", False
            if raw.ttft is None:
                return None, "движок не прислал ни одного токена", False

            ttfts.append(raw.ttft)
            prompt_tokens = raw.prompt_tokens or prompt_tokens

        decode_tps, decode_raw = self._measure_decode(run_id, point_index, target)
        result.determinism_guaranteed = (result.determinism_guaranteed
                                         and decode_raw.determinism_guaranteed)
        if decode_raw.network_error:
            return None, f"движок перестал отвечать ({decode_raw.error})", True

        ttft = min(ttfts) if ttfts else None
        point = ContextPoint(
            target_tokens=target,
            prompt_tokens=prompt_tokens,
            probes=probes,
            ttft=ttft,
            # Заполняется в `run()` после добавления: отрезок задают две точки
            prefill_tps=None,
            decode_tps=decode_tps,
            elapsed_s=time.perf_counter() - point_started,
        )
        return point, "", False

    @staticmethod
    def _summarize(result: ContextScalingResult, report: Callable[[str], None]):
        """Сводка теста словами: одних чисел в колонках для этого мало"""
        if not result.points:
            report("Тест длины контекста не дал ни одной точки")
            return

        verified = result.context_verified
        declared = result.context_declared

        # Лестница дошла до конца сама или её оборвали. Это решающее различие:
        # «подтверждено 15356 из 262144» звучит как потеря информации, хотя
        # на укороченной лестнице означает только, что дальше не проверяли
        exhausted = result.points[-1].all_found and not result.stopped_reason

        if verified is None:
            report("Иголка не нашлась ни на одной длине сразу на трёх глубинах. "
                   "На короткой точке это означает сломанный промпт, а не модель")
        elif exhausted:
            report(f"Подтверждённый контекст {verified} ток. — иголка найдена "
                   "на всех проверенных глубинах. Это верхняя точка лестницы, "
                   "а не предел модели: выше не проверяли")
        elif declared and verified < declared * CONTEXT_SHARE:
            report(f"Заявлено {declared} ток., подтверждено {verified} ток.: "
                   "контекст формально принимается, но информация из него "
                   "извлекается уже не вся")
        else:
            report(f"Подтверждённый контекст {verified} ток. — "
                   "иголка найдена на всех проверенных глубинах")

        if result.prefill_falloff:
            report(f"Префилл упал в {result.prefill_falloff:.2f} раза от первого "
                   f"отрезка лестницы к последнему, декодирование — "
                   f"в {_fmt(result.decode_falloff, 2)} раза")

    def close(self):
        """Закрывает HTTP-сессию, если клиент создавали здесь"""
        if self._own_client:
            self.client.close()


def _fmt(value: Optional[float], digits: int = 2) -> str:
    """Число или прочерк: часть замеров не состоится на любом движке"""
    return f"{value:.{digits}f}" if value is not None else "—"


def _duration(seconds: float) -> str:
    """
    Длительность словами

    Минуты с нулём после запятой на укороченном прогоне превращали сообщение
    в «нужно 0 мин, потрачено 0» — из такого нельзя понять ни причину
    остановки, ни насколько промахнулись
    """
    if seconds < 90:
        return f"{seconds:.0f} с"
    return f"{seconds / 60:.1f} мин"


def curves(result: ContextScalingResult) -> List[Dict[str, object]]:
    """
    Кривые по точкам для деталей результата

    В CSV им не место: там одна строка на прогон, а здесь пять чисел на точку.
    Зато в JSON-схеме результата по ним видно, где именно сломалось.
    """
    return [
        {
            "target_tokens": p.target_tokens,
            "prompt_tokens": p.prompt_tokens,
            "ttft_s": p.ttft,
            "prefill_tps": p.prefill_tps,
            "decode_tps": p.decode_tps,
            "elapsed_s": p.elapsed_s,
            "needle": [
                {
                    "depth": probe.depth,
                    "actual_depth": probe.actual_depth,
                    "found": probe.found,
                    "answer": probe.answer,
                }
                for probe in p.probes
            ],
        }
        for p in result.points
    ]
