"""
Самопроверка того, что уезжает на портал из обеих лестниц, без сети

Портал рисует по этим кривым графики: «контекст — скорость» из лестницы длин
и «длина промпта — TTFT» из лестницы префилла. Проверяется ровно стык: что
берётся из деталей прогона, что отбрасывается по дороге и как выглядит прогон,
у которого теста не было.

Pytest в окружении нет — скрипт запускается напрямую:

    .venv/Scripts/python.exe scripts/check_portal_curves.py
"""

import sys
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.capacity import CapacityCurve, CapacityInput, plan_capacity  # noqa: E402
from core.prefill import PrefillPoint, PrefillResult  # noqa: E402
from core.registry import STATUS_OK, STATUS_UNRELIABLE, TestOutcome  # noqa: E402
from runner.result import RunResult, jsonable  # noqa: E402
from storage.portal import (  # noqa: E402
    EXTENDED_METRIC_FIELDS,
    capacity_curve_payload,
    context_curve_payload,
    extended_metrics_payload,
    prefill_curve_payload,
)

checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


def run_with(test_id: str, details: dict, status: str = STATUS_OK) -> RunResult:
    """Прогон с единственным тестом — ровно то, что читает сборка payload"""
    return RunResult(run_id="проверка", started_at="", finished_at="",
                     tests={test_id: TestOutcome(status=status, metrics={},
                                                 details=details)})


print("Лестница префилла")

# Точки в том виде, в каком их кладёт тест: датаклассы, а не словари. По дороге
# в JSON-схему прогона они разворачиваются `jsonable`, и сборка payload обязана
# работать с обеими формами — из свежего прогона и из поднятого базой
points = [
    PrefillPoint(target_tokens=512, prompt_tokens=476, ttft=0.462,
                 samples=[0.462, 0.488, 0.471], segment_tps=None),
    PrefillPoint(target_tokens=2048, prompt_tokens=1988, ttft=1.148,
                 samples=[1.161, 1.148, 1.203], segment_tps=2203.79),
    PrefillPoint(target_tokens=8192, prompt_tokens=8104, ttft=3.942,
                 samples=[3.942, 4.011], segment_tps=2188.98, cached_tokens=128),
]
result = PrefillResult(points=points)

fresh = prefill_curve_payload(run_with("prefill", {"points": result.points}))
assert fresh is not None and len(fresh) == 3, fresh
assert [p["prompt_tokens"] for p in fresh] == [476, 1988, 8104], fresh
assert set(fresh[0]) == {"target_tokens", "prompt_tokens", "ttft", "samples",
                         "segment_tps", "cached_tokens"}, fresh[0]
ok(f"на портал уходит {len(fresh)} ступеней: длина, TTFT, повторы, отрезок, кэш")

# Номера токенов и время с сервера движка в отчёте не рисуются и на портал
# не едут: там для них нет ни оси, ни колонки
assert "server_prompt_n" not in fresh[0] and "server_prompt_ms" not in fresh[0], fresh[0]
ok("служебные поля движка (server_prompt_*) на портал не уезжают")

assert fresh[0]["segment_tps"] is None, "у нижней ступени отрезка нет"
assert fresh[2]["cached_tokens"] == 128, "ступень с кэшем обязана доехать помеченной"
ok("пустой отрезок нижней ступени и пометка кэша сохраняются")

stored = prefill_curve_payload(run_with("prefill", jsonable({"points": result.points})))
assert stored == fresh, (stored, fresh)
ok("прогон, поднятый из истории (уже JSON), даёт тот же payload")

# Замер, не прошедший проверку достоверности, метрику не публикует — но форма
# кривой по ступеням нужна именно на нём: по ней и видно, чем он плох
unreliable = prefill_curve_payload(
    run_with("prefill", {"points": result.points}, status=STATUS_UNRELIABLE))
assert unreliable == fresh, unreliable
ok("недостоверный замер шлёт кривую: по ней и видно, почему он недостоверен")

assert prefill_curve_payload(None) is None, "прогона нет — слать нечего"
assert prefill_curve_payload(RunResult(run_id="x", started_at="", finished_at="")) is None
assert prefill_curve_payload(run_with("prefill", {"points": []})) is None, \
    "лестница без точек — это «не мерили», а не пустой список"
ok("прогон без лестницы префилла поля не добавляет")

assert "prefill_curve" in EXTENDED_METRIC_FIELDS, \
    "поле новое: старый портал ответит 400, и оно обязано отбрасываться с блоком"
ok("лестница префилла входит в блок новых полей")


print()
print("Лестница длин контекста")

curve = [
    {"target_tokens": 1024, "prompt_tokens": 1043, "ttft_s": 0.72,
     "prefill_tps": None, "decode_tps": 42.0,
     "needle": [{"depth": 0.1, "found": True, "actual_depth": 0.11,
                 "answer": "код 42, ответ модели целиком"}]},
]
sent = context_curve_payload(run_with("context_scaling", {"curves": curve}))
assert sent is not None and len(sent) == 1, sent
assert set(sent[0]["needle"][0]) == {"depth", "found"}, sent[0]["needle"]
ok("ответы модели остаются в локальной истории, на портал едет только «нашлась»")

assert context_curve_payload(run_with("prefill", {"points": result.points})) is None, \
    "лестницы не должны читать детали чужого теста"
assert prefill_curve_payload(run_with("context_scaling", {"curves": curve})) is None
ok("каждая лестница берёт свой тест и чужой не подхватывает")


print()
print("Лестница параллельности")

local = run_with("concurrency", {
    "replica_gpus": 2, "slots": 4, "slots_source": "движок", "observed_slots": 4,
    "curve": [{"concurrency": 1, "attempted": 2, "ttft_p50": .1, "ttft_p95": .2,
               "itl_p95": .03, "tokens_per_chunk": 2, "per_user_tps": 40,
               "aggregate_tps": 41, "private_message": "текст запроса"}],
    "error": "частный адрес сервера",
})
local.environment["engine_kv_cache"] = {"capacity_tokens": 4000}
on_wire = capacity_curve_payload(local)
assert on_wire["replica_gpus"] == 2 and on_wire["kv_capacity_tokens"] == 4000
assert on_wire["observed_slots"] == 4 and on_wire["slots_source"] == "движок"
assert "private_message" not in on_wire["steps"][0] and "error" not in on_wire
published = CapacityCurve.from_published(on_wire)
assert plan_capacity(published, CapacityInput()) == plan_capacity(CapacityCurve.from_run(local), CapacityInput())
assert not capacity_curve_payload(None)
assert "capacity_curve" in EXTENDED_METRIC_FIELDS
metrics = extended_metrics_payload({"capacity_at_itl": 0, "capacity_user_drop": 0.0})
assert metrics["capacity_at_itl"] == 0 and metrics["capacity_user_drop"] == 0.0
assert "capacity_peak_tps" not in metrics
ok("опубликованный замер даёт тот же подбор, включая нули и ограничения стенда")

print(f"Все проверки пройдены: {checks}")
