"""
Статистика по серии замеров

Среднее по трём прогонам легко утаскивает один выброс (сетевая задержка,
подгрузка весов, соседняя нагрузка на GPU), поэтому основной цифрой везде
идёт медиана, а разброс показывают min/max и p95.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


def median(values: Sequence[float]) -> float:
    """Медиана — устойчивее среднего к одиночному выбросу"""
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def percentile(values: Sequence[float], p: float) -> float:
    """
    Перцентиль с линейной интерполяцией

    Args:
        values: набор значений
        p: доля от 0 до 1 (0.95 — это p95)
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = p * (len(ordered) - 1)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


@dataclass
class Stats:
    """Сводка по серии замеров одной величины"""

    median: float
    mean: float
    minimum: float
    maximum: float
    p95: float
    count: int

    @classmethod
    def of(cls, values: Sequence[float]) -> "Stats":
        """Считает сводку; пустой набор даёт нули, а не исключение"""
        clean = [v for v in values if v is not None]
        if not clean:
            return cls(0.0, 0.0, 0.0, 0.0, 0.0, 0)
        return cls(
            median=median(clean),
            mean=sum(clean) / len(clean),
            minimum=min(clean),
            maximum=max(clean),
            p95=percentile(clean, 0.95),
            count=len(clean),
        )

    def format(self, unit: str = "", digits: int = 2) -> str:
        """Строка вида «12.34 с (мин 11.00, макс 14.50, p95 14.20)»"""
        suffix = f" {unit}" if unit else ""
        return (
            f"{self.median:.{digits}f}{suffix} "
            f"(мин {self.minimum:.{digits}f}, макс {self.maximum:.{digits}f}, "
            f"p95 {self.p95:.{digits}f})"
        )


def safe_median(values: List[Optional[float]]) -> Optional[float]:
    """Медиана по значениям, где часть замеров могла не состояться (None)"""
    clean = [v for v in values if v is not None]
    return median(clean) if clean else None


def linear_fit(xs: Sequence[float],
               ys: Sequence[float]) -> Optional[Tuple[float, float, float]]:
    """
    Метод наименьших квадратов для прямой y = a + b·x

    Возвращает `(наклон, свободный член, R²)` либо None, если прямую построить
    не из чего: точек меньше двух или все x совпали.

    Нужен там, где величина измеряется не сама по себе, а как скорость роста:
    время до первого токена растёт с длиной промпта, и осмысленное число даёт
    именно наклон, а не отношение одного замера к другому. Свободный член при
    этом не мусор, а вторая полезная метрика — постоянные накладные расходы.

    `R²` показывает, легли ли точки на прямую. Если нет, модель «время линейно
    по длине» на этом движке не подтвердилась, и наклону верить нельзя —
    поэтому коэффициент возвращается вместе с результатом, а не прячется.
    """
    n = len(xs)
    if n < 2 or n != len(ys):
        return None

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n

    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx == 0:
        # Все замеры на одной длине: наклон не определён
        return None

    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x

    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    if ss_tot == 0:
        # Все y одинаковые: прямая горизонтальна и совпала с данными точно
        r2 = 1.0 if ss_res == 0 else 0.0
    else:
        r2 = 1.0 - ss_res / ss_tot

    return slope, intercept, r2
