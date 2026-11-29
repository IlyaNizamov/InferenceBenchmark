"""
Самопроверка калькулятора подбора оборудования

Сети, движка и базы не нужно: калькулятор — арифметика над кривой лестницы.
Кривые две: пример из статьи В. Викулина, по которому сверяется сама
формула, и живая кривая vLLM с 10.10.1.32 (Qwen3.6-35B-A3B-NVFP4, TP 2,
`--max-num-seqs 4`), на которой видно всё, что бывает в жизни: пачка
на нижних ступенях, ITL по чанкам и упор в слоты.

    .venv/Scripts/python.exe scripts/check_capacity_math.py
"""

import sys
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.capacity import (  # noqa: E402
    CapacityCurve,
    CapacityInput,
    plan_capacity,
    request_seconds,
)
from core.concurrency import (  # noqa: E402
    STOP_END,
    STOP_ITL,
    STOP_QUEUE,
    STOP_TTFT,
    ConcurrencyStep,
    walk_capacity,
)
from core.registry import TestOutcome  # noqa: E402
from runner.result import RunResult  # noqa: E402


checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


def close(actual: float, expected: float, tolerance: float = 1e-6) -> bool:
    """Сравнение с допуском: считаем в плавающей точке, точного равенства нет"""
    return abs(actual - expected) <= tolerance * max(1.0, abs(expected))


def step(n, itl_ms, ttft=0.2, per_user=None, **extra):
    """Ступень с ровным потоком: токен на чанк, все запросы состоялись"""
    return ConcurrencyStep(concurrency=n, itl_p50=itl_ms / 1000, itl_p95=itl_ms / 1000,
                           ttft_p50=ttft, ttft_p95=ttft, tokens_per_chunk=1.0,
                           attempted=n, per_user_tps=per_user, **extra)


print("Пример из статьи")

# Пользователь ждёт 5 секунд, ответ 300 токенов — значит, ITL около 16 мс
wish = CapacityInput(ttft_limit_s=0.2, response_limit_s=5.0, response_tokens=300,
                     peak_rps=5.0, headroom=1.0)
assert close(wish.itl_limit_s(), 4.8 / 300), wish.itl_limit_s()
ok("допустимый ITL = (5 с − TTFT) / 300 токенов = 16 мс")

article = CapacityCurve(steps=[step(1, 8), step(4, 10), step(16, 15), step(32, 22)],
                        replica_gpus=1)
plan = plan_capacity(article, wish)
assert plan.capacity == 16 and plan.stop == STOP_ITL and plan.stopped_at == 32, plan
assert close(plan.request_seconds, 0.2 + 300 * 0.015)
assert close(plan.replica_rps, 16 / 4.7)
assert plan.replicas == 2 and plan.gpus == 2, plan
assert "упирается в скорость" in plan.notes[0]
ok("ёмкость 16, запрос живёт 4.7 с, 3.4 запроса/с на реплику — 2 карты на 5 запросов/с")

# Закон Литтла из статьи: 5 запросов/с × 5 с жизни ≈ 25 в пачке
little = CapacityCurve(steps=[step(1, 15), step(32, 15)], replica_gpus=1)
plan = plan_capacity(little, CapacityInput(ttft_limit_s=0.2, response_limit_s=5.0,
                                           response_tokens=300, peak_rps=5.0,
                                           headroom=1.0))
assert plan.replicas == 1 and plan.capacity_is_lower_bound and plan.stop == STOP_END
assert "не меньше" in plan.verdict
ok("кривая кончилась раньше порога — ёмкость нижняя граница, и так и сказано")

assert plan_capacity(article, CapacityInput(peak_rps=5.0, headroom=1.5)).replicas >= 1
plan = plan_capacity(article, CapacityInput(ttft_limit_s=0.2, response_limit_s=5.0,
                                            response_tokens=300, peak_rps=5.0))
assert plan.replicas == 3, "запас ×1.5 по умолчанию: 7.5 / 3.4 → 3 реплики"
ok("запас на пик по умолчанию — ×1.5")


print("Живая кривая vLLM: пачка, чанки, слоты")

LIVE = [
    dict(concurrency=1, per_user_tps=302.86, aggregate_tps=302.77, ttft_p50=1.0223,
         ttft_p95=1.0309, itl_p50=0.0, itl_p95=0.0, tokens_per_chunk=3.0324,
         burst_share=0.9533, attempted=2, failed=0, engine_running_max=1,
         engine_waiting_max=0),
    dict(concurrency=2, per_user_tps=250.24, aggregate_tps=484.20, ttft_p50=1.0185,
         ttft_p95=1.0362, itl_p50=0.0, itl_p95=0.0107, tokens_per_chunk=3.1019,
         burst_share=0.7196, attempted=4, failed=0, engine_running_max=2,
         engine_waiting_max=0),
    dict(concurrency=4, per_user_tps=193.83, aggregate_tps=598.55, ttft_p50=1.0218,
         ttft_p95=1.0337, itl_p50=0.0087, itl_p95=0.0141, tokens_per_chunk=2.9184,
         burst_share=0.4178, attempted=8, failed=0, engine_running_max=4,
         engine_waiting_max=0),
    dict(concurrency=8, per_user_tps=133.54, aggregate_tps=665.43, ttft_p50=1.4375,
         ttft_p95=3.3515, itl_p50=0.0134, itl_p95=0.0144, tokens_per_chunk=2.9085,
         burst_share=0.2029, attempted=16, failed=0, engine_running_max=4,
         engine_waiting_max=4),
]
run = RunResult(
    run_id="live", started_at="", finished_at="",
    target={"launch_facts": {"replica_gpus": 2, "slots": 4}},
    environment={"engine_kv_cache": {"capacity_tokens": 406833}},
    tests={"concurrency": TestOutcome(status="ok", details={
        "curve": LIVE, "slots": 4, "slots_source": "строка запуска (--max-num-seqs)",
        "observed_slots": 4, "replica_gpus": 2})},
)
# Круговой путь через JSON — так прогон поднимается из базы
run = RunResult.from_dict(run.to_dict())
curve = CapacityCurve.from_run(run)
assert curve.replica_gpus == 2 and curve.kv_capacity_tokens == 406833
assert len(curve.steps) == 4 and curve.steps[0].buffered and curve.steps[2].itl_by_chunks
ok("кривая поднимается из результата прогона, в том числе после JSON")

plan = plan_capacity(curve, CapacityInput(ttft_limit_s=2.0, response_limit_s=15.0,
                                          response_tokens=300, peak_rps=5.0))
assert plan.capacity == 4 and plan.stop == STOP_QUEUE and plan.stopped_at == 8, plan
seconds = 1.0218 + 300 * 0.0141 / 2.9184
assert close(plan.request_seconds, seconds), plan.request_seconds
assert plan.replicas == 5 and plan.gpus == 10, plan
assert any("движок держит 4 — источник: строка запуска (--max-num-seqs)" in n for n in plan.notes)
assert "4 одновременных запроса," in plan.verdict, plan.verdict
assert any("по 2.9 токена" in n for n in plan.notes), plan.notes
assert any("поднимите слоты" in n for n in plan.notes)
assert "5 реплик по 2 карты — 10 карт" in plan.verdict, plan.verdict
ok("4 запроса на пару карт, 5 реплик — 10 карт; упор в слоты, а не в железо")

# Тот же замер, но пользователь нетерпелив к первому символу: TTFT у этой
# сборки около секунды уже на одиночном запросе
plan = plan_capacity(curve, CapacityInput(ttft_limit_s=0.8, response_limit_s=15.0,
                                          response_tokens=300, peak_rps=5.0))
assert plan.capacity == 0 and plan.stop == STOP_TTFT and plan.replicas is None
assert "Добавление карт этого не лечит" in plan.verdict
ok("TTFT 1 с при пороге 0.8 с — ни одной реплики не хватит, и это сказано")

# Пачка на нижних ступенях не мешает: ёмкость считается по измеренной
assert walk_capacity(curve.steps[:2], 0.050).capacity is None
assert walk_capacity(curve.steps[:3], 0.050).capacity == 4
ok("ступени-пачки пропускаются; без измеренных ёмкость неизвестна")


print("Память KV-кэша")

plan = plan_capacity(curve, CapacityInput(ttft_limit_s=2.0, response_limit_s=60.0,
                                          response_tokens=1000, prompt_tokens=131072,
                                          peak_rps=0.5))
assert plan.kv_limited == 3 and plan.capacity == 3, plan
assert any("KV-кэш вмещает 406833" in n for n in plan.notes)
ok("запросы на полный контекст: KV вмещает 3, а не 4 — сказано, чем лечится")


print("Пороги и края")

assert CapacityInput(ttft_limit_s=5.0, response_limit_s=4.0).itl_limit_s() is None
plan = plan_capacity(article, CapacityInput(ttft_limit_s=5.0, response_limit_s=4.0))
assert plan.replicas is None and "не держит ни одна сборка" in plan.verdict
ok("ответ короче ожидания первого символа — порога нет, реплик не считаем")

both = CapacityInput(ttft_limit_s=0.2, response_limit_s=60.0, min_user_tps=20.0,
                     response_tokens=300)
assert close(both.itl_limit_s(), 0.05), "из времени ответа и скорости — строже"
reasoning = CapacityInput(ttft_limit_s=1.0, response_limit_s=13.0, response_tokens=300,
                          reasoning_share=1.0)
assert close(reasoning.itl_limit_s(), 12.0 / 600), "рассуждения ждут теми же шагами"
ok("минимальная скорость и доля рассуждений ужесточают порог ITL")

plan = plan_capacity(article, CapacityInput(ttft_limit_s=0.2, response_limit_s=5.0,
                                            response_tokens=300, peak_rps=5.0,
                                            replica_price_hour=120.0))
assert close(plan.cost_hour, 3 * 120.0)
no_gpus = plan_capacity(CapacityCurve(steps=article.steps), CapacityInput(peak_rps=1.0))
assert no_gpus.gpus is None and any("Сколько карт в реплике" in n for n in no_gpus.notes)
ok("цена — по введённой цене реплики; без TP в строке запуска карты не считаются")

assert CapacityCurve.from_run(RunResult(run_id="x", started_at="", finished_at="")) is None
quick = step(4, 10)
quick.burst_share = 0.9
quick.per_user_tps = 100.0
assert close(request_seconds(quick, 300), 3.0), "пачка — время из скорости от начала запроса"
ok("прогон без лестницы — None; ступень-пачка считается по скорости на пользователя")


print()
print(f"Все проверки пройдены: {checks}")
