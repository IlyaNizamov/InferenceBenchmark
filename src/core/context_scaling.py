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

Сравнимость прогонов держится на двух вещах. Первая — сетка длин: точки идут
степенями двойки и от потолка не зависят, поэтому стог на 16384 токена выходит
одной и той же длины у любого прогона, и прогоны с разным `--max-model-len`
сравниваются по общему началу лестницы поточечно. Вторая — нормировка падения
скорости на удвоение длины: отношение концов лестницы у прогонов с разным
потолком мерено на разной дистанции и сравнению не подлежит.

А вот подтверждённый контекст сравнивать между прогонами с разным потолком
нельзя вовсе: это верхняя точка лестницы, то есть свойство настройки запуска,
а не модели. Сравнивают его долю от заявленного — и кривые, а не одно число.
"""

import logging
import math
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

# Место, которое надо оставить в потолке под всё, что не стог: ответ модели
# (100 токенов на замер декодирования, 64 на иголку), сам вопрос отдельным
# сообщением, обёртка шаблона чата и погрешность оценки длины по символам.
#
# Раньше здесь стояла доля потолка — 0.9, — и она рушила сравнимость прогонов.
# Точка 65536 на движке с `--max-model-len 65536` физически влезает: стог
# недобирает до цели около 6%, то есть 61533 токена из 65536, плюс сотня
# на ответ. Доля выбрасывала её целиком, лестница обрывалась на 16384,
# верхние две трети контекста не мерились вовсе, а подтверждённый контекст
# падал с 61533 до 15370 — и выглядел это как приговор модели, хотя было
# артефактом отсечки. Запас в токенах такого не делает: он отсекает только
# то, что действительно не влезает.
TAIL_RESERVE_TOKENS = 256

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


def point_fits(target: int,
               context_limit: Optional[int] = None,
               token_ratio: Optional[float] = None) -> bool:
    """
    Влезает ли точка лестницы в потолок контекста

    Потолок неизвестен — влезает всё: границу тогда ставит бюджет времени,
    а гадать о потолке нельзя.

    Проверка двухступенчатая, и обе ступени нужны.

    `token_ratio is None` — расширение ещё не замерено, и точка проверяется
    по номиналу: цель просто не должна быть выше потолка. Запас под ответ здесь
    не вычитается намеренно. Стог собирается ровно под цель, а оценка длины
    по символам занижена (`CHARS_PER_TOKEN` в `core/haystack.py` подобран
    с запасом в эту сторону) — на живом Qwen3 стог выходит на 6% короче
    заказанного: 61533 токена вместо 65536. Требовать запас уже здесь значит
    выбросить точку 65536 на движке с потолком 65536, то есть ровно ту, ради
    которой лестница и строилась.

    `token_ratio` задан — это отношение реальной длины промпта к заказанной,
    замеренное на уже пройденных точках. Токенизатор, который рубит русский
    текст мельче, даст стог длиннее цели, и тогда точка, прошедшая по номиналу,
    уедет за потолок. Здесь и появляется запас под ответ: считаем ожидаемую
    длину стога и требуем, чтобы после неё в потолке осталось место.
    """
    if not context_limit:
        return True
    if token_ratio is None:
        return int(target) <= context_limit
    return round(int(target) * token_ratio) + TAIL_RESERVE_TOKENS <= context_limit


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

    top = steps[-1]
    while point_fits(top * 2, context_limit):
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

    Сетка длин при обрезке не меняется — только укорачивается. На этом держится
    сравнимость прогонов: точки одной цели дают одинаковую длину промпта
    в токенах, и прогоны с разным потолком сравниваются по общему началу
    лестницы. Точка «по самому потолку» появляется единственным исключением —
    когда не влезает даже нижняя ступень и мерить иначе нечего.
    """
    steps = extend_ladder(ladder, context_limit)
    if not steps or not context_limit:
        return steps

    # Запас под ответ здесь не вычитается — это делает прогон по замеренному
    # расширению стога. Иначе точка ровно по потолку выбрасывалась бы всегда
    kept = tuple(n for n in steps if point_fits(n, context_limit))
    if kept:
        return kept
    # Контекст меньше нижней точки лестницы: мерить всё равно есть что,
    # но только на том, что помещается. Точка выходит вне сетки степеней
    # двойки и сравнима лишь с прогонами того же потолка — на таком контексте
    # выбора нет
    room = context_limit - TAIL_RESERVE_TOKENS
    return (room,) if room > 0 else ()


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
    def token_ratio(self) -> Optional[float]:
        """
        Насколько реальный промпт длиннее заказанного — по пройденным точкам

        Берётся максимум, а не среднее: по этому числу решается, влезет ли
        следующая точка в потолок, и ошибаться тут надо в сторону осторожности.

        `None` — точек ещё нет, замерять расширение нечем. Подставлять единицу
        вместо этого нельзя: она отбросила бы нижнюю точку на движке, у которого
        потолок ровно по ней, — а другого замера там всё равно не будет.
        """
        ratios = [p.prompt_tokens / p.target_tokens for p in self.points
                  if p.target_tokens > 0 and p.prompt_tokens > 0]
        return max(ratios) if ratios else None

    @property
    def prefill_falloff_stats(self) -> Optional["Falloff"]:
        """Падение префилла вместе с отрезком, на котором оно замерено"""
        return _falloff(self.points, "prefill_tps")

    @property
    def prefill_falloff(self) -> Optional[float]:
        """Во сколько раз проседает префилл на каждое удвоение длины"""
        stats = self.prefill_falloff_stats
        return stats.ratio if stats else None

    @property
    def decode_falloff_stats(self) -> Optional["Falloff"]:
        """То же для скорости выдачи токенов"""
        return _falloff(self.points, "decode_tps")

    @property
    def decode_falloff(self) -> Optional[float]:
        """Во сколько раз проседает генерация на каждое удвоение длины"""
        stats = self.decode_falloff_stats
        return stats.ratio if stats else None


@dataclass
class Falloff:
    """
    Падение скорости с длиной, приведённое к удвоению контекста

    Отношение «первая точка к последней» само по себе несравнимо между
    прогонами: у него разные концы. Лестница до 131072 токенов проходит пять
    удвоений от 4096, обрезанная потолком 65536 — два, и 1.84 против 1.05
    читается как «стало лучше», хотя означает «мерено на разной дистанции».
    Поэтому в метрику идёт `ratio` — падение на одно удвоение длины, оно от
    длины лестницы не зависит, — а `raw` и `octaves` остаются в деталях: по ним
    видно, на чём считали, и из них при желании восстанавливается прежнее
    отношение концов.
    """

    # Во сколько раз хуже становится на каждое удвоение длины контекста
    ratio: float
    # Ненормированное отношение первой измеренной точки к последней
    raw: float
    # На сколько удвоений растянут отрезок замера
    octaves: float
    from_tokens: int
    to_tokens: int

    def as_dict(self) -> Dict[str, float]:
        """Для деталей прогона: отчёт показывает отрезок рядом с числом"""
        return {
            "ratio": self.ratio,
            "raw": self.raw,
            "octaves": self.octaves,
            "from_tokens": self.from_tokens,
            "to_tokens": self.to_tokens,
        }


def _falloff(points: Sequence["ContextPoint"], attr: str) -> Optional[Falloff]:
    """
    Падение метрики от первой измеренной точки к последней, на удвоение длины

    Меньше единицы — значит с длиной стало быстрее. Такое бывает (движок
    прогревается, батч склеивается удачнее, спекулятивное декодирование
    начинает угадывать чаще), и подменять результат единицей нельзя: это
    скрыло бы аномалию замера.
    """
    measured = [p for p in points if getattr(p, attr) and p.prompt_tokens > 0]
    if len(measured) < 2:
        return None
    first, last = measured[0], measured[-1]
    raw = getattr(first, attr) / getattr(last, attr)
    span = last.prompt_tokens / first.prompt_tokens
    if span <= 1:
        # Точки совпали по длине: приводить такое к удвоению нечем
        return None
    octaves = math.log2(span)
    return Falloff(ratio=raw ** (1 / octaves), raw=raw, octaves=octaves,
                   from_tokens=first.prompt_tokens, to_tokens=last.prompt_tokens)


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
            # Лестница обрезана по потолку заранее, но по номиналу: реальный
            # стог у чужого токенизатора выходит длиннее заказанного, и здесь
            # цель проверяется ещё раз — уже по замеренному расширению
            ratio = result.token_ratio
            if not point_fits(target, context_limit, ratio):
                # Единица на случай, когда точек ещё нет: лестница обрезана
                # по номиналу, так что сюда без замеров попасть нечем, но
                # падать на `None` в арифметике причины отказа тем более незачем
                predicted = round(target * (ratio or 1.0))
                result.stopped_reason = (
                    f"точка {target} ток. не влезает в потолок {context_limit} ток.: "
                    f"по пройденным точкам стог на неё выйдет около {predicted} ток., "
                    f"а под ответ надо оставить ещё {TAIL_RESERVE_TOKENS} ток."
                )
                report(f"Лестница остановлена — {result.stopped_reason}")
                break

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
        last = result.points[-1]
        top = result.ladder[-1] if result.ladder else 0

        # Лестница дошла до конца сама или её оборвали. Это решающее различие:
        # «подтверждено 15356 из 262144» звучит как потеря информации, хотя
        # на укороченной лестнице означает только, что дальше не проверяли
        exhausted = last.all_found and not result.stopped_reason

        # Доля от заявленного — единственное, чем подтверждённый контекст
        # сравнивается между прогонами с разным потолком: сами токены
        # сравнивать нельзя, это верхняя точка лестницы, а не предел модели
        share = (f" ({verified / declared:.0%} заявленного)"
                 if verified and declared else "")

        if verified is None:
            report("Иголка не нашлась ни на одной длине сразу на трёх глубинах. "
                   "На короткой точке это означает сломанный промпт, а не модель")
        elif not last.all_found:
            # Вот это и есть настоящее расхождение с заявленным: длину движок
            # принял, а информацию из неё модель уже не достала
            report(f"Подтверждено {verified} ток.{share}, но на {last.prompt_tokens} ток. "
                   f"иголка нашлась только на {last.found_count} глубинах "
                   f"из {len(last.probes)}: контекст формально принимается, "
                   "а информация из него извлекается уже не вся")
        elif exhausted and declared and not point_fits(top * 2, declared):
            report(f"Подтверждённый контекст {verified} ток.{share} — иголка "
                   "найдена на всех проверенных глубинах. Это верхняя точка "
                   "лестницы: следующее удвоение не влезает в потолок движка, "
                   "то есть предел здесь у настройки запуска, а не у модели")
        elif exhausted:
            report(f"Подтверждённый контекст {verified} ток.{share} — иголка найдена "
                   "на всех проверенных глубинах. Это верхняя точка лестницы, "
                   "а не предел модели: выше не проверяли")
        else:
            report(f"Подтверждённый контекст {verified} ток.{share} — иголка найдена "
                   "на всех проверенных глубинах; выше лестница не пошла "
                   f"({result.stopped_reason})")

        stats = result.prefill_falloff_stats
        if stats:
            decode = result.decode_falloff_stats
            report(f"На каждое удвоение длины префилл проседает "
                   f"в {stats.ratio:.2f} раза, декодирование — "
                   f"в {_fmt(decode.ratio if decode else None, 2)} раза "
                   f"(замерено на отрезке {stats.from_tokens} → "
                   f"{stats.to_tokens} ток., это {stats.octaves:.1f} удвоения; "
                   f"от конца к концу префилл упал в {stats.raw:.2f} раза)")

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


def falloff_details(result: ContextScalingResult) -> Dict[str, object]:
    """
    Как считалось падение скорости: отрезок замера и отношение концов

    В метрику уходит одно число — падение на удвоение длины, — и по нему
    не видно, на чём его считали. Отчёт обязан это показать: два прогона
    с одинаковым числом могли пройти два удвоения и пять.
    """
    return {
        name: stats.as_dict() if stats else None
        for name, stats in (("prefill", result.prefill_falloff_stats),
                            ("decode", result.decode_falloff_stats))
    }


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
