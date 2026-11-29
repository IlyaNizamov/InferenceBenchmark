"""
Калькулятор подбора оборудования: от терпения пользователя к числу реплик

Цепочка рассуждения взята из статьи В. Викулина «Внедрить LLM и не
разориться» (план 12), числа — из собственного замера:

    сколько пользователь готов ждать → допустимые TTFT и время между токенами
    кривая лестницы параллельности  → ёмкость реплики при этих порогах
    время жизни запроса              → запросов в секунду на реплику
    пиковая нагрузка × запас         → реплик, а с ними и карт

Ёмкость берётся только с измеренных ступеней — без интерполяции и без
экстраполяции. Интерполировать между батчем 4, уложившимся в пороги,
и батчем 8, где половина запросов стоит в очереди, нечего: посередине нет
ни одной точки, которую сборка держит. А кривая, кончившаяся раньше порога,
даёт нижнюю границу ёмкости, и калькулятор так и говорит.

Пороги — по p95: обещание «не дольше X» держится для 95% пользователей.
Время жизни запроса — медиана TTFT плюс токены на ITL p95 (почему p95,
а не медиана, — в `request_seconds`).

Модуль — чистая арифметика: Qt, сети и базы в нём нет.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from core.concurrency import (
    STOP_END,
    STOP_HOLE,
    STOP_ITL,
    STOP_QUEUE,
    STOP_SLOTS,
    STOP_TTFT,
    ConcurrencyStep,
    walk_capacity,
)

# Запас на пиковую нагрузку по умолчанию: пиковую нагрузку обычно прикидывают
# плохо, и статья советует умножать на полтора
DEFAULT_HEADROOM = 1.5

# Белый список полей публичной кривой. Диагностика и данные отдельных
# запросов могут дополняться в локальном результате независимо от портала.
STEP_FIELDS = (
    "concurrency", "over_slots", "per_user_tps", "aggregate_tps",
    "ttft_p50", "ttft_p95", "itl_p50", "itl_p95", "itl_p99",
    "tokens_per_chunk", "burst_share", "attempted", "failed", "wave_seconds",
    "engine_running_max", "engine_waiting_max",
)


@dataclass
class CapacityInput:
    """Что задаёт человек: терпение пользователя и нагрузка"""

    # Сколько пользователь готов ждать первого символа, с
    ttft_limit_s: float = 2.0
    # Сколько готов ждать ответа целиком, с. Задаётся либо оно, либо
    # минимальная скорость на пользователя — второе для стриминга, где
    # важно не время ответа, а успевает ли текст за чтением
    response_limit_s: Optional[float] = 15.0
    min_user_tps: Optional[float] = None
    # Типичный ответ, токены, и доля рассуждений сверх него: думающая модель
    # генерирует рассуждения теми же шагами, и пользователь их ждёт
    response_tokens: int = 300
    reasoning_share: float = 0.0
    # Типичный промпт, токены — только для проверки, влезает ли батч в KV-кэш
    prompt_tokens: int = 1000
    peak_rps: float = 1.0
    headroom: float = DEFAULT_HEADROOM
    # Цена реплики в час — необязательно; калькулятор цен не знает
    replica_price_hour: Optional[float] = None

    @property
    def generated_tokens(self) -> float:
        """Сколько токенов модель сгенерирует на запрос вместе с рассуждениями"""
        return self.response_tokens * (1.0 + max(0.0, self.reasoning_share))

    def itl_limit_s(self) -> Optional[float]:
        """
        Допустимое время между токенами

        Из времени ответа: (ответ − первый токен) / сгенерированные токены —
        формула «полное время = TTFT + токены × ITL». Из скорости: 1 / скорость.
        Задано и то и другое — берётся строже. Ответ короче ожидания первого
        символа — порога нет: такое обещание не держит ни одна сборка
        """
        limits = []
        if self.response_limit_s:
            budget = self.response_limit_s - self.ttft_limit_s
            if budget <= 0 or self.generated_tokens <= 0:
                return None
            limits.append(budget / self.generated_tokens)
        if self.min_user_tps:
            limits.append(1.0 / self.min_user_tps)
        return min(limits) if limits else None


@dataclass
class CapacityCurve:
    """Кривая лестницы из прогона и то, что о сборке известно рядом с ней"""

    steps: List[ConcurrencyStep] = field(default_factory=list)
    # Карт в реплике: из строки запуска (TP × PP). None — неизвестно
    replica_gpus: Optional[int] = None
    # Сколько токенов KV-кэша движок держит на все запросы сразу
    kv_capacity_tokens: Optional[int] = None
    slots: Optional[int] = None
    slots_source: str = ""
    observed_slots: Optional[int] = None
    label: str = ""

    def published(self) -> dict:
        return {
            "steps": [{key: getattr(step, key) for key in STEP_FIELDS} for step in self.steps],
            "replica_gpus": self.replica_gpus, "kv_capacity_tokens": self.kv_capacity_tokens,
            "slots": self.slots, "slots_source": self.slots_source, "observed_slots": self.observed_slots,
        }

    @classmethod
    def from_published(cls, data: dict) -> "CapacityCurve":
        """Восстанавливает опубликованный замер. Повреждённую кривую нельзя досчитывать по части точек."""
        if not isinstance(data, dict) or not isinstance(data.get("steps"), list) or not data["steps"]:
            raise ValueError("В результате нет ступеней нагрузки")
        steps = []
        levels = set()
        for point in data["steps"]:
            if not isinstance(point, dict):
                raise ValueError("Некорректный формат ступени")
            level = point.get("concurrency")
            if type(level) is not int or level < 1 or level in levels:
                raise ValueError("Некорректная параллельность ступени")
            levels.add(level)
            fields = {k: point[k] for k in STEP_FIELDS if k in point}
            for key, value in fields.items():
                if key == "over_slots":
                    valid = isinstance(value, bool)
                elif key in ("attempted", "failed"):
                    valid = type(value) is int and value >= 0
                else:
                    valid = value is None or (type(value) in (int, float) and math.isfinite(value) and value >= 0)
                if not valid:
                    raise ValueError(f"Недопустимое значение поля {key}")
            steps.append(ConcurrencyStep(**fields))
        counts = {key: data.get(key) for key in ("replica_gpus", "kv_capacity_tokens", "slots", "observed_slots")}
        if any(value is not None and (type(value) is not int or value < 1) for value in counts.values()):
            raise ValueError("Некорректные сведения о числе GPU, слотах или ёмкости KV-кэша")
        return cls(steps=steps, slots_source=str(data.get("slots_source") or ""), **counts)

    @classmethod
    def from_run(cls, run, label: str = "") -> Optional["CapacityCurve"]:
        """
        Кривая из результата прогона; лестницы в прогоне нет — None

        Принимает `RunResult` — свежий или поднятый из базы: детали теста
        там словари, и ступени собираются обратно по именам полей
        """
        outcome = (getattr(run, "tests", None) or {}).get("concurrency")
        if outcome is None:
            return None
        details = outcome.details or {}
        points = details.get("curve") or []
        if not points:
            return None
        names = set(ConcurrencyStep.__dataclass_fields__)
        steps = [point if isinstance(point, ConcurrencyStep)
                 else ConcurrencyStep(**{k: v for k, v in point.items() if k in names})
                 for point in points if isinstance(point, (ConcurrencyStep, dict))]

        environment = getattr(run, "environment", None) or {}
        target = getattr(run, "target", None) or {}
        kv = environment.get("engine_kv_cache") or {}
        launch = target.get("launch_facts") or {}
        return cls(
            steps=steps,
            replica_gpus=details.get("replica_gpus") or launch.get("replica_gpus"),
            kv_capacity_tokens=kv.get("capacity_tokens"),
            slots=details.get("slots"),
            slots_source=str(details.get("slots_source") or ""),
            observed_slots=details.get("observed_slots"),
            label=label,
        )


@dataclass
class CapacityPlan:
    """Ответ калькулятора"""

    itl_limit_s: Optional[float] = None
    ttft_limit_s: Optional[float] = None
    # Ёмкость реплики при порогах человека, запросов одновременно
    capacity: Optional[int] = None
    # Ёмкость — нижняя граница: кривая кончилась раньше, чем порог
    capacity_is_lower_bound: bool = False
    stop: str = STOP_END
    stopped_at: Optional[int] = None
    # Время жизни запроса и запросов в секунду на реплику
    request_seconds: Optional[float] = None
    replica_rps: Optional[float] = None
    replicas: Optional[int] = None
    gpus: Optional[int] = None
    cost_hour: Optional[float] = None
    # Ёмкость урезана памятью KV-кэша: столько запросов такой длины влезает
    kv_limited: Optional[int] = None
    # Что сказать человеку: одна строка вывода и пояснения к ней
    verdict: str = ""
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {key: getattr(self, key) for key in self.__dataclass_fields__}


def request_seconds(step: ConcurrencyStep, tokens: float) -> Optional[float]:
    """
    Время жизни запроса на ступени: медиана TTFT + токены × ITL p95 на токен

    ITL берётся p95, а не медиана, хотя для закона Литтла нужна средняя.
    Причина — пачка: у живого vLLM даже на ступени, где ITL измерен, около
    40% интервалов пришли разом, и медиана съезжает к нулю. p95 этого
    не боится, а при ровном потоке почти совпадает с медианой. Ошибка выходит
    в осторожную сторону: время жизни с запасом, реплик скорее больше

    Ступень, пришедшая пачкой, ITL не измерила — тогда время берётся
    из скорости на пользователя, снятой от начала запроса: она уже включает
    и ожидание первого символа, и генерацию
    """
    itl = None if step.buffered else step.itl_p95_per_token
    if itl is not None and step.ttft_p50 is not None:
        return step.ttft_p50 + tokens * itl
    if step.per_user_tps:
        return tokens / step.per_user_tps
    return None


def plan_capacity(curve: CapacityCurve, wish: CapacityInput) -> CapacityPlan:
    """Считает, сколько реплик нужно под нагрузку при заданном терпении"""
    plan = CapacityPlan(itl_limit_s=wish.itl_limit_s(), ttft_limit_s=wish.ttft_limit_s)
    if plan.itl_limit_s is None:
        plan.verdict = ("Порог не задан: время ответа не больше ожидания первого "
                        "символа — такое обещание не держит ни одна сборка")
        return plan

    walk = walk_capacity(curve.steps, plan.itl_limit_s, wish.ttft_limit_s)
    plan.capacity = walk.capacity
    plan.stop = walk.stop
    plan.stopped_at = walk.stopped_at.concurrency if walk.stopped_at else None
    plan.capacity_is_lower_bound = walk.stop == STOP_END and walk.capacity is not None

    if walk.capacity is None:
        plan.verdict = "Ёмкость неизвестна: до остановки лестницы нет ступени с подтверждёнными задержками."
        return plan
    if walk.capacity == 0 or walk.step is None:
        plan.capacity = 0
        why = ("ожидание первого символа" if walk.stop == STOP_TTFT
               else "время между токенами")
        if plan.stopped_at != 1:
            plan.verdict = (f"На батче {plan.stopped_at} превышен порог задержки. "
                            "На меньших батчах нет подтверждённого замера в заданных пределах.")
            plan.capacity = None
            return plan
        plan.verdict = (f"Даже один пользователь не укладывается в пороги: "
                        f"{why} у одиночного запроса выше допустимого. "
                        f"Добавление карт этого не лечит — нужна сборка быстрее "
                        f"или мягче пороги")
        return plan

    capacity = walk.capacity
    tokens_per_request = wish.prompt_tokens + wish.generated_tokens
    if curve.kv_capacity_tokens and tokens_per_request > 0:
        fits = int(curve.kv_capacity_tokens // tokens_per_request)
        if fits < capacity:
            plan.kv_limited = fits
            plan.capacity_is_lower_bound = False
            capacity = max(fits, 0)
            plan.notes.append(
                f"KV-кэш вмещает {curve.kv_capacity_tokens} токенов — запросов "
                f"по {tokens_per_request:.0f} токенов в нём поместится {fits}, "
                f"меньше замеренной ёмкости {walk.capacity}. Лечится квантованием "
                f"кэша или короче контекстом, а не второй картой")
            if capacity == 0:
                plan.capacity = 0
                plan.verdict = "Один запрос такой длины не помещается в KV-кэш"
                return plan
    plan.capacity = capacity

    seconds = request_seconds(walk.step, wish.generated_tokens)
    plan.request_seconds = seconds
    if not seconds:
        plan.verdict = "Время жизни запроса не посчитать: на ступени нет ни ITL, ни скорости"
        return plan
    plan.replica_rps = capacity / seconds
    plan.replicas = max(1, math.ceil(wish.peak_rps * wish.headroom / plan.replica_rps))
    if curve.replica_gpus:
        plan.gpus = plan.replicas * curve.replica_gpus
    if wish.replica_price_hour:
        plan.cost_hour = plan.replicas * wish.replica_price_hour

    plan.verdict = _verdict(plan, curve)
    plan.notes.extend(_stop_notes(plan, curve, walk.step))
    return plan


def _verdict(plan: CapacityPlan, curve: CapacityCurve) -> str:
    """Ответ одной строкой: сколько реплик и карт"""
    replicas = plan.replicas
    text = f"{replicas} {_plural(replicas, 'реплика', 'реплики', 'реплик')}"
    if curve.replica_gpus:
        gpus = plan.gpus
        text += (f" по {curve.replica_gpus} {_plural(curve.replica_gpus, 'карте', 'карты', 'карт')}"
                 f" — {gpus} {_plural(gpus, 'карта', 'карты', 'карт')}")
    text += (f": реплика держит {plan.capacity} одновременных "
             f"{_plural(plan.capacity, 'запрос', 'запроса', 'запросов')}, "
             f"{plan.replica_rps:.2f} запроса в секунду")
    if plan.capacity_is_lower_bound:
        text += " (не меньше — выше лестница не мерила, и реплик может хватить меньше)"
    return text


def _stop_notes(plan: CapacityPlan, curve: CapacityCurve,
                step: ConcurrencyStep) -> List[str]:
    """Во что упёрлась ёмкость и что с этим делать"""
    at = plan.stopped_at
    notes: List[str] = []
    if plan.stop == STOP_ITL:
        notes.append(f"Ёмкость упирается в скорость: на батче {at} время между "
                     f"токенами выше допустимых {plan.itl_limit_s * 1000:.0f} мс. "
                     f"Здесь помогают карты и сборка, а не настройки слотов")
    elif plan.stop == STOP_TTFT:
        notes.append(f"Ёмкость упирается в ожидание первого символа: на батче {at} "
                     f"оно выше порога. Помогают кэш префикса, короче промпт "
                     f"и быстрее префилл")
    elif plan.stop in (STOP_SLOTS, STOP_QUEUE):
        slots = curve.slots or curve.observed_slots
        source = (f" — источник: {curve.slots_source}"
                  if curve.slots and curve.slots_source else "")
        notes.append(f"Ёмкость упирается в слоты движка: на батче {at} "
                     f"запросы уже ждали в очереди"
                     + (f", движок держит {slots}{source}" if slots else "")
                     + ". Это настройка запуска, а не предел карт: прежде чем "
                       "покупать железо, поднимите слоты и перемерьте лестницу")
    elif plan.stop == STOP_HOLE:
        notes.append(f"На батче {at} не все запросы состоялись — дальше кривой нет")
    if not curve.replica_gpus:
        notes.append("Сколько карт в реплике, неизвестно: заполните «Параметры "
                     "запуска» (TP, PP) и перемерьте — иначе считаются только реплики")
    if step.buffered:
        notes.append("Время жизни запроса снято по скорости от начала запроса: "
                     "на этой ступени поток пришёл пачкой, и ITL не измерен")
    elif step.itl_by_chunks:
        notes.append(f"ITL снят по чанкам — по {step.tokens_per_chunk:.1f} токена "
                     f"в каждом (так бывает при спекулятивном декодинге) — "
                     f"и пересчитан на токен")
    return notes


def _plural(number: int, one: str, few: str, many: str) -> str:
    """Склонение по числу: 1 реплика, 2 реплики, 5 реплик"""
    number = abs(int(number))
    if number % 10 == 1 and number % 100 != 11:
        return one
    if 2 <= number % 10 <= 4 and not 12 <= number % 100 <= 14:
        return few
    return many
