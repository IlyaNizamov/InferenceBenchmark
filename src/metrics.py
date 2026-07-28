"""
Статистика по серии замеров

Среднее по трём прогонам легко утаскивает один выброс (сетевая задержка,
подгрузка весов, соседняя нагрузка на GPU), поэтому основной цифрой везде
идёт медиана, а разброс показывают min/max и p95.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence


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
