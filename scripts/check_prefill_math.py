"""
Самопроверка арифметики методики префилла

Живого движка инференса для этого не нужно: вся формула вынесена в чистые
функции (`metrics.linear_fit`, `prefill.evaluate_points`), и проверяются они
на синтетических данных с заранее известным ответом.

Pytest в окружении нет и ставить его ради четырёх проверок незачем — скрипт
запускается напрямую:

    .venv/Scripts/python.exe scripts/check_prefill_math.py
"""

import sys
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
# Текст упавшей проверки уходит в stderr — там та же беда с кодировкой
sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.metrics import linear_fit  # noqa: E402
from core.prefill import (  # noqa: E402
    MIN_R2,
    MIN_TIME_SPREAD,
    PrefillPoint,
    anti_cache_marker,
    build_prompt,
    clip_ladder,
    evaluate_points,
    fill_segments,
    segment_tps,
)


checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


def close(actual: float, expected: float, tolerance: float = 1e-6) -> bool:
    """Сравнение с допуском: считаем в плавающей точке, точного равенства нет"""
    return abs(actual - expected) <= tolerance * max(1.0, abs(expected))


def ladder(overhead: float, tps: float, lengths=(512, 2048, 8192, 16384)):
    """Синтетическая лестница по формуле t(N) = a + N / s"""
    return [
        PrefillPoint(target_tokens=n, prompt_tokens=n, ttft=overhead + n / tps,
                     samples=[overhead + n / tps])
        for n in lengths
    ]


print("Регрессия linear_fit")

fit = linear_fit([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0])
assert fit is not None, "точная прямая обязана дать результат"
slope, intercept, r2 = fit
assert close(slope, 2.0), f"наклон {slope}, ожидался 2.0"
assert close(intercept, 1.0), f"свободный член {intercept}, ожидался 1.0"
assert close(r2, 1.0), f"R² {r2}, на точных данных обязан быть 1.0"
ok("на точных данных наклон, свободный член и R² = 1 восстановлены")

assert linear_fit([1.0], [1.0]) is None, "одна точка прямой не задаёт"
assert linear_fit([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) is None, \
    "все x совпали — наклон не определён"
ok("вырожденные наборы дают None, а не деление на ноль")

noisy = linear_fit([1.0, 2.0, 3.0, 4.0], [1.0, 5.0, 2.0, 6.0])
assert noisy is not None and noisy[2] < 0.7, f"R² {noisy[2]} на шуме должен быть низким"
ok("на шумных данных R² падает")


print("Расчёт префилла на синтетической лестнице")

result = evaluate_points(ladder(overhead=0.9, tps=2000.0))
assert result.reliable, f"лестница обязана пройти проверку: {result.reason}"
assert close(result.prefill_tps, 2000.0, 1e-6), \
    f"префилл {result.prefill_tps}, ожидалось 2000"
assert close(result.overhead_s, 0.9, 1e-6), \
    f"накладные {result.overhead_s}, ожидалось 0.9"
assert close(result.r_squared, 1.0), f"R² {result.r_squared}, ожидалось 1.0"
ok("префилл 2000 ток/сек и накладные 0.9 с восстановлены точно")

# Та же лестница, но время меряется от нуля: свободный член обязан выйти нулевым,
# а старая формула prompt_tokens / TTFT дала бы здесь ровно тот же ответ —
# именно на этом вырожденном случае она и была верной
zero = evaluate_points(ladder(overhead=0.0, tps=1500.0))
assert zero.reliable and close(zero.prefill_tps, 1500.0, 1e-6), \
    f"префилл {zero.prefill_tps}, ожидалось 1500"
assert close(zero.overhead_s, 0.0, 1e-6) and abs(zero.overhead_s) < 1e-9, \
    f"накладные {zero.overhead_s}, ожидался ноль"
ok("при нулевых накладных расчёт совпадает со старой формулой")

# Проверка на реальных числах из плана: TTFT 1.043 с на 15 токенах и 1.211 с
# на 408 — старая формула объявляла это 337 ток/сек, наклон даёт ~2340
real = [
    PrefillPoint(target_tokens=15, prompt_tokens=15, ttft=1.043, samples=[1.043]),
    PrefillPoint(target_tokens=408, prompt_tokens=408, ttft=1.211, samples=[1.211]),
    PrefillPoint(target_tokens=801, prompt_tokens=801, ttft=1.379, samples=[1.379]),
]
real_result = evaluate_points(real)
assert real_result.reliable, f"замер с реальными числами отбракован: {real_result.reason}"
assert 2200 < real_result.prefill_tps < 2500, \
    f"префилл {real_result.prefill_tps}, ожидалось около 2340"
assert 330 < 408 / 1.211 < 345, "старая формула на тех же данных давала бы ~337"
ok(f"на данных из плана получается {real_result.prefill_tps:.0f} ток/сек "
   f"вместо 337 по старой формуле")


print("Критерии достоверности")

few = evaluate_points(ladder(overhead=0.9, tps=2000.0, lengths=(512, 2048)))
assert not few.reliable and "точек всего 2" in few.reason, few.reason
assert few.prefill_tps is None, "непроверенная метрика публиковаться не должна"
ok(f"мало точек: {few.reason}")

# Время падает с длиной промпта: движок отвечает не то, что мы меряем
falling = [
    PrefillPoint(target_tokens=n, prompt_tokens=n, ttft=t, samples=[t])
    for n, t in ((512, 2.0), (2048, 1.5), (8192, 1.0), (16384, 0.5))
]
negative = evaluate_points(falling)
assert not negative.reliable and "не растёт" in negative.reason, negative.reason
assert negative.prefill_tps is None
ok(f"отрицательный наклон: {negative.reason}")

# Точки скачут вокруг слабого тренда: прямой здесь нет
scattered = [
    PrefillPoint(target_tokens=n, prompt_tokens=n, ttft=t, samples=[t])
    for n, t in ((512, 1.0), (2048, 4.0), (8192, 1.5), (16384, 5.0))
]
low_r2 = evaluate_points(scattered)
assert not low_r2.reliable and "не легли на прямую" in low_r2.reason, low_r2.reason
assert low_r2.r_squared is not None and low_r2.r_squared < MIN_R2, \
    "R² обязан остаться в результате: он и объясняет отказ"
assert low_r2.prefill_tps is None
ok(f"низкий R²: {low_r2.reason}")

# Заведомо короткая лестница из критериев приёмки плана: точки на прямой,
# наклон положительный, но весь размах времени — миллисекунды
short = evaluate_points(ladder(overhead=1.0, tps=100000.0, lengths=(128, 192, 256)))
assert not short.reliable and "разброс времени" in short.reason, short.reason
assert short.prefill_tps is None, "на коротких промптах число публиковать нельзя"
assert (max(p.ttft for p in short.points)
        - min(p.ttft for p in short.points)) < MIN_TIME_SPREAD
ok(f"малый разброс времени: {short.reason}")


print("Скорость чтения входа по ступеням")

# Главное свойство отрезка: постоянные накладные расходы в него не попадают.
# Лестница с накладными в целую секунду и лестница без них обязаны дать
# одну и ту же скорость на каждой ступени
heavy = evaluate_points(ladder(overhead=1.0, tps=2000.0))
light = evaluate_points(ladder(overhead=0.0, tps=2000.0))
assert heavy.points[0].segment_tps is None, "у нижней ступени отрезка нет"
for point in heavy.points[1:]:
    assert close(point.segment_tps, 2000.0, 1e-6),         f"ступень {point.prompt_tokens}: {point.segment_tps}, ожидалось 2000"
assert [p.segment_tps for p in heavy.points] == [p.segment_tps for p in light.points],     "накладные расходы обязаны сокращаться на отрезке"
ok("скорость отрезка не зависит от накладных расходов запроса")

# Та же лестница поточечной формулой N / t: на ней и виден горб, ради которого
# отрезок и считается разностью. Числа тут не абстрактные — ровно так кривая
# врала на живом llama.cpp
pointwise = [p.prompt_tokens / p.ttft for p in heavy.points]
assert pointwise[0] < pointwise[-1] / 2,     f"поточечная формула обязана дать разброс: {pointwise}"
ok(f"поточечное N/t на тех же данных даёт {pointwise[0]:.0f}…{pointwise[-1]:.0f} "
   f"ток/сек вместо ровных 2000")

# Порядок точек в списке произволен: соседей ищем по длине входа, а не по
# порядку замера
shuffled = ladder(overhead=0.5, tps=3000.0)
shuffled = [shuffled[2], shuffled[0], shuffled[3], shuffled[1]]
fill_segments(shuffled)
by_tokens = {p.prompt_tokens: p.segment_tps for p in shuffled}
assert by_tokens[512] is None, "нижняя ступень остаётся без отрезка при любом порядке"
for tokens in (2048, 8192, 16384):
    assert close(by_tokens[tokens], 3000.0, 1e-6),         f"ступень {tokens}: {by_tokens[tokens]}, ожидалось 3000"
ok("соседи по отрезку ищутся по длине входа, а не по порядку в списке")

# Отрезок, который ничего не мерит: время не выросло или длина совпала
assert segment_tps(512, 1.0, 2048, 0.9) is None, "время не выросло — отрезка нет"
assert segment_tps(512, 1.0, 512, 1.5) is None, "длина не выросла — отрезка нет"
assert segment_tps(512, None, 2048, 1.5) is None, "без времени соседа отрезка нет"
assert close(segment_tps(476, 0.462, 1988, 1.148), 1512 / 0.686, 1e-9),     "формула отрезка — (N₂ − N₁) / (t₂ − t₁)"
ok("вырожденные отрезки дают None, а не деление на ноль")

# Замер, забракованный по достоверности, всё равно обязан отдать форму кривой:
# по ней и видно, чем он плох
scattered_points = [
    PrefillPoint(target_tokens=n, prompt_tokens=n, ttft=t, samples=[t])
    for n, t in ((512, 1.0), (2048, 4.0), (8192, 1.5), (16384, 5.0))
]
rejected = evaluate_points(scattered_points)
assert not rejected.reliable, "лестница обязана быть забракована"
assert any(p.segment_tps for p in rejected.points),     "ступени недостоверного замера обязаны сохранить скорость на отрезках"
ok("недостоверный замер сохраняет поступенчатую скорость")


print("Детерминизм анти-кэш-маркера")

first = anti_cache_marker("20260816-101500", 2, 3)
again = anti_cache_marker("20260816-101500", 2, 3)
assert first == again, "тот же прогон обязан дать тот же маркер"
assert first != anti_cache_marker("20260816-101500", 2, 4), "повторы должны различаться"
assert first != anti_cache_marker("20260816-101500", 3, 3), "точки должны различаться"
assert first != anti_cache_marker("20260816-101501", 2, 3), "прогоны должны различаться"
ok(f"маркер воспроизводим и уникален внутри прогона: {first.strip()}")

prompt = build_prompt(2048, first)
assert prompt.startswith(first), "маркер обязан стоять в самом начале промпта"
assert prompt == build_prompt(2048, first), "промпт обязан быть воспроизводим"
assert len(build_prompt(8192, first)) > len(prompt), "длина обязана расти с целью"
ok("промпт воспроизводим, маркер стоит первым, длина растёт с целевой")


print("Обрезка лестницы по контексту")

assert clip_ladder((512, 2048, 8192, 16384)) == (512, 2048, 8192, 16384), \
    "без известного контекста лестница идёт как есть"
assert clip_ladder((512, 2048, 8192, 16384), context_limit=32768) == (512, 2048, 8192), \
    "четверть от 32768 — это 8192, верхняя точка не помещается"
assert clip_ladder((512, 2048, 8192, 16384), context_limit=40960) == (512, 2048, 8192, 10240), \
    "верхняя точка обрезается до четверти контекста"
assert clip_ladder((512, 2048), context_limit=1024) == (256,), \
    "в крошечный контекст не влезает даже нижняя точка"
ok("лестница обрезается по четверти известного контекста")


print()
print(f"Все проверки пройдены: {checks}")
