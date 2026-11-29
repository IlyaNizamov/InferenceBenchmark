"""
Самопроверка оркестрации прогона без сети и без движка

Проверяется решение «гнать тест или пропустить» — то, что раньше не было
покрыто ничем, хотя от него зависит, окажется ли в колонке число, прочерк
или задвоенный замер из соседней колонки.

Главный случай — параллельность 1. Один запрос за раз это и есть
последовательный прогон, и записывать его в колонку «параллельный» нельзя:
в таблице появились бы два одинаковых числа под разными заголовками, а
сравнивать их потом стали бы всерьёз. Пропуск обязан приходить с причиной:
пустая колонка без объяснения читается как сбой замера.

Ни одного запроса к движку здесь не делается: `RunContext` создаёт клиентов
лениво, а пропущенный тест до них не доходит. Проверка на этом и построена —
если решение о пропуске вдруг начнёт требовать сети, скрипт упадёт.

Pytest в окружении нет и ставить его ради двух десятков проверок незачем —
скрипт запускается напрямую:

    .venv/Scripts/python.exe scripts/check_runner_math.py
"""

import sys
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.agent_trajectory import REQUIRED_CONTEXT_TOKENS  # noqa: E402
from core.context import RunConfig, RunContext  # noqa: E402
from core.engine_info import EngineInfo  # noqa: E402
from core.registry import (  # noqa: E402
    STATUS_OK,
    STATUS_SKIPPED,
    TESTS,
    TESTS_BY_ID,
    TestOutcome,
)
from runner.run import _outcome_for  # noqa: E402


checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


def context(parallel: int = 10, context_limit=None, slots=None, **tests) -> RunContext:
    """
    Контекст прогона с заданной параллельностью и набором галочек

    Клиенты к движку создаются лениво, поэтому обращения к сети тут нет
    и быть не должно: тест, дошедший до запуска, уронил бы скрипт.

    Потолок контекста подставляется готовым по той же причине: решение
    о пропуске спрашивает его у движка, а справочный запрос здесь послать
    некому. None — движок о потолке промолчал.
    """
    config = RunConfig(
        inference="vLLM", model="Qwen3-32B", base_url="http://127.0.0.1:9/v1",
        parallel=parallel, tests=dict(tests),
    )
    run_context = RunContext(config)
    run_context._engine_info = EngineInfo(context_limit=context_limit, slots=slots,
                                          source="подставлено проверкой")
    return run_context


def outcome(test_id: str, ctx: RunContext, done=None) -> TestOutcome:
    """Решение по одному тесту реестра"""
    return _outcome_for(TESTS_BY_ID[test_id], ctx, done or {})


PARALLEL_TESTS = ("par_no_so", "par_so")


print("Параллельность 1: параллельные тесты не повторяют последовательный")

# Потолок контекста заведомо мал: в этом контексте обязаны сработать все
# причины пропуска сразу, и параллельные, и траекторная
alone = context(parallel=1, context_limit=8192, slots=1, seq_no_so=True, par_no_so=True,
                par_so=True, throughput=True, agent_trajectory=True, concurrency=True)

for test_id in PARALLEL_TESTS:
    result = outcome(test_id, alone)
    assert result.status == STATUS_SKIPPED, (test_id, result.status)
    assert "параллельность 1" in result.reason.lower(), (test_id, result.reason)
    assert not result.metrics, (test_id, result.metrics)
ok("выбранные параллельные тесты пропущены, метрик не дали: "
   + TESTS_BY_ID["par_no_so"].skip_reason(alone))

throughput = outcome("throughput", alone)
assert throughput.status == STATUS_SKIPPED, throughput.status
assert "параллельность 1" in throughput.reason.lower(), throughput.reason
ok("пропускная способность пропущена той же причиной: "
   + throughput.reason)

# Последовательный тест параллельность не отменяет. Проверяется решение,
# а не запуск: погнать его здесь значило бы постучаться в движок, которого нет
assert TESTS_BY_ID["seq_no_so"].skip_reason is None, \
    "последовательному тесту причина пропуска не нужна: он от параллельности не зависит"
assert alone.enabled("seq_no_so")
ok("последовательный тест при этом гоняется как обычно")


print()
print("Параллельность больше единицы: всё как раньше")

crowd = context(parallel=10, context_limit=131072, par_no_so=True, par_so=True,
                throughput=True, agent_trajectory=True)

for test_id in PARALLEL_TESTS:
    assert TESTS_BY_ID[test_id].skip_reason(crowd) == "", test_id
ok("при параллельности 10 причины пропуска нет ни у одного параллельного теста")

assert TESTS_BY_ID["throughput"].skip_reason(crowd) == ""
assert outcome("throughput", crowd).status == STATUS_OK
ok("пропускная способность гонится: её снимут с параллельного прогона")

# Граница именно на единице: двойка — уже нагрузка, и мерить её осмысленно
assert TESTS_BY_ID["par_no_so"].skip_reason(context(parallel=2, par_no_so=True)) == ""
ok("граница проведена по единице: при двух запросах тест идёт")


print()
print("Пропускной способности нужен настоящий параллельный прогон")

lonely = context(parallel=10, seq_no_so=True, throughput=True)
result = outcome("throughput", lonely)
assert result.status == STATUS_SKIPPED, result.status
assert "хотя бы один параллельный" in result.reason, result.reason
ok("без единого параллельного теста пропускная способность пропущена: "
   + result.reason)

half = context(parallel=10, par_so=True, throughput=True)
assert outcome("throughput", half).status == STATUS_OK
ok("одного включённого параллельного теста уже достаточно")


print()
print("Снятая галочка и вложенные тесты")

# Снятую галочку объяснять незачем: причина пропуска и так на экране.
# Причина у пропуска означает «просили, но гнать было бессмысленно»
off = context(parallel=10)
for test_id in PARALLEL_TESTS + ("throughput", "prefix_cache"):
    result = outcome(test_id, off)
    assert result.status == STATUS_SKIPPED, test_id
    assert result.reason == "", (test_id, result.reason)
ok("невыбранный тест пропущен без причины: снятую галочку объяснять нечем")

# Префилл своего запуска не имеет: его считает блок латентности и кладёт
# в `nested`. Забрать его оттуда надо раньше любых решений о пропуске
measured = TestOutcome(status=STATUS_OK, metrics={'ttft_short': 0.4},
                       nested={'prefill': TestOutcome(
                           status=STATUS_OK, metrics={'prefill_tps': 3480.0})})
nested = outcome("prefill", off, {'latency': measured})
assert nested.status == STATUS_OK and nested.metrics == {'prefill_tps': 3480.0}, nested
ok("префилл поднят из результата латентности, а не пропущен вместе с галочкой")

assert outcome("prefill", off).status == STATUS_SKIPPED, \
    "лестница не гонялась — префиллу неоткуда взяться"
ok("без блока латентности префилл пропущен")


print()
print("Агентская траектория и потолок контекста")

# Последний ход траектории — почти тридцать тысяч токенов входа. На сборке
# с 8k или 16k вторая половина ходов вернула бы 400 на каждом запросе,
# а тест объявил бы это находкой про шаблон чата: диагноз ложный, и лечить
# по нему стали бы не то. Пропуск с причиной честнее нулевой точности
cramped = outcome("agent_trajectory", alone)
assert cramped.status == STATUS_SKIPPED, cramped
assert "контекст" in cramped.reason.lower(), cramped.reason
assert str(REQUIRED_CONTEXT_TOKENS) in cramped.reason, cramped.reason
assert not cramped.metrics, cramped.metrics
ok("на сборке с 8k контекста траектория пропущена с причиной: " + cramped.reason)

assert TESTS_BY_ID["agent_trajectory"].skip_reason(crowd) == "",     "на сборке со 131072 токенами контекста траектории ничего не мешает"
assert TESTS_BY_ID["agent_trajectory"].skip_reason(
    context(context_limit=REQUIRED_CONTEXT_TOKENS, agent_trajectory=True)) == "",     "граница проведена по объявленному потолку: ровно столько уже годится"
ok(f"при потолке от {REQUIRED_CONTEXT_TOKENS} токенов траектория гонится")

# Потолок, который прочитать не удалось, поводом для пропуска не считается:
# гадать за движок нельзя, а отказ по длине тест разберёт сам
assert TESTS_BY_ID["agent_trajectory"].skip_reason(
    context(context_limit=None, agent_trajectory=True)) == "",     "молчание движка о потолке — не причина не мерить"
ok("движок, не сказавший о потолке контекста, траекторию не отменяет")


print()
print("Лестница параллельности и слоты движка")

# Один слот — движок не батчит, лестница свелась бы к одной ступени, уже
# померенной последовательным тестом. Пропуск с причиной, а не пустая колонка
single = outcome("concurrency", alone)
assert single.status == STATUS_SKIPPED, single
assert "один слот" in single.reason, single.reason
assert not single.metrics, single.metrics
ok("при одном слоте лестница пропущена с причиной: " + single.reason)

for slots in (None, 4):
    assert TESTS_BY_ID["concurrency"].skip_reason(
        context(slots=slots, concurrency=True)) == "", slots
ok("четыре слота или молчание движка о слотах лестницу не отменяют")

print()
print("Согласованность с реестром")

# Причина пропуска — необязательное поле, и тесты без неё обязаны решаться
# по-старому: галочка есть — гоним
declared = [spec.id for spec in TESTS if spec.skip_reason is not None]
assert declared == ["par_no_so", "par_so", "throughput", "agent_trajectory",
                    "concurrency"], declared
ok("причину пропуска объявляют ровно пять тестов: " + ", ".join(declared))

for spec in TESTS:
    if spec.skip_reason is None:
        continue
    reason = spec.skip_reason(alone)
    assert reason and reason == reason.strip(), spec.id
    assert not reason[0].isupper(), \
        f"причина «{spec.id}» дописывается к фразе и с большой буквы не начинается"
ok("причины сформулированы для дописывания к фразе, без заглавной буквы и пробелов")

# Причина уезжает в JSON прогона, в базу и в отчёт: сериализоваться она
# обязана как обычная строка
assert isinstance(outcome("par_so", alone).reason, str)
ok("причина пропуска — обычная строка: доедет и до базы, и до отчёта")


print()
print(f"Все проверки пройдены: {checks}")
