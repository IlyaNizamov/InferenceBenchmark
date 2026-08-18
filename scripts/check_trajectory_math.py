"""
Самопроверка агентской траектории без движка инференса

Проверяется всё, что можно проверить без сети: разбор имени инструмента,
проверка аргументов по схеме и по эталонам шага, расчёт всех четырёх метрик
на синтетических данных, поведение метрики кэша на движке, который не
сообщает `cached_tokens`, нулевая точность у модели без вызова инструментов,
монотонный рост истории по шагам и детерминизм самих данных траектории.
Живой движок для этого не нужен — запросы подменяются заглушкой, отвечающей
по заранее заданному сценарию.

Отдельно проверяется, что тест умеет ловить поломку: заглушка, вызывающая
не тот инструмент, обязана уронить точность. Тест, который всегда говорит
«хорошо», бесполезен.

Pytest в окружении нет и ставить его ради полусотни проверок незачем —
скрипт запускается напрямую:

    .venv/Scripts/python.exe scripts/check_trajectory_math.py
"""

import json
import sys
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.agent_trajectory import (  # noqa: E402
    MIN_HISTORY_TOKENS,
    REQUIRED_CONTEXT_TOKENS,
    AgentTrajectoryTester,
    StepOutcome,
    cache_reuse,
    check_argument,
    check_arguments,
    context_overflow,
    marker,
    messages_for,
    step_details,
    step_verdict,
    tool_accuracy,
    ttft_growth,
    turn_median,
)
from core.trajectory_data import (  # noqa: E402
    ARG_EXACT,
    ARG_PRESENT,
    ARG_REGEX,
    DECOY_NAMES,
    STEP_COUNT,
    STEPS,
    TOOLS,
    TOOLS_BY_NAME,
    TURNS,
    WORKING_TOOLS,
    ArgCheck,
    required_arguments,
)
from core.streaming import StreamResult  # noqa: E402


checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


def call(name: str, arguments) -> StreamResult:
    """Ответ движка с одним вызовом инструмента"""
    text = arguments if isinstance(arguments, str) else json.dumps(
        arguments, ensure_ascii=False)
    return StreamResult(total=0.5, ttft=0.2, prompt_tokens=1000,
                        completion_tokens=20, cached_tokens=0,
                        tool_calls=[{"id": "1", "name": name, "arguments": text}])


def answer(text: str) -> StreamResult:
    """Ответ движка обычным текстом, без вызова инструмента"""
    return StreamResult(total=0.5, ttft=0.2, prompt_tokens=1000,
                        completion_tokens=20, cached_tokens=0, text=text)


print("Набор инструментов и шагов")

assert len(TOOLS) == len(WORKING_TOOLS) + len(DECOY_NAMES), \
    "набор обязан складываться из рабочих схем и приманок, без третьей группы"
names = [tool["function"]["name"] for tool in TOOLS]
assert len(set(names)) == len(names), "имена инструментов повторяются"
assert len(TOOLS_BY_NAME) == len(TOOLS)
for tool in TOOLS:
    parameters = tool["function"]["parameters"]
    assert tool["type"] == "function"
    assert tool["function"]["description"], f"{tool['function']['name']} без описания"
    assert parameters["type"] == "object"
    for required in parameters.get("required", []):
        assert required in parameters["properties"], \
            f"{tool['function']['name']}: обязательное поле «{required}» не описано"
ok(f"{len(TOOLS)} схем инструментов, у каждой описание и согласованный список "
   "обязательных полей")

assert STEP_COUNT == 26, f"шагов {STEP_COUNT}, а в плане 26"
assert len(STEPS) == len(TURNS)
used = {step.expected_tool for step in STEPS if step.expected_tool}
# Ход, ожидающий незаявленный инструмент, недостижим: модель этой схемы
# не видит вовсе, и шаг обязан провалиться у любой сборки
assert used <= set(names), f"шаг ждёт инструмент, которого нет в наборе: {used - set(names)}"
assert used == {tool["function"]["name"] for tool in WORKING_TOOLS}, \
    "рабочие схемы обязаны ровно совпасть с тем, что ожидают ходы"
ok(f"каждый из {STEP_COUNT} шагов ожидает схему из набора, и все "
   f"{len(WORKING_TOOLS)} рабочих схем где-то ожидаются")

# Приманки — не балласт, а способ отличить поломку от сбившегося порядка.
# Если каждая объявленная схема где-то законно ожидается, «не тот инструмент»
# почти всегда оказывается верным на другом ходе; схема, которую не ждут
# нигде, ловит подмену заведомо. Их должно быть достаточно, чтобы неверный
# выбор был вероятен, и ни одна не имеет права оказаться востребованной
assert len(DECOY_NAMES) >= 5, \
    f"приманок {len(DECOY_NAMES)}, а нужно не меньше пяти"
assert set(DECOY_NAMES) <= set(names), "приманка обязана уехать в набор схем"
assert set(DECOY_NAMES) & used == set(), \
    f"приманку ожидает ход траектории: {sorted(set(DECOY_NAMES) & used)}"
recorded = {turn.assistant_tool for turn in TURNS if turn.assistant_tool}
assert set(DECOY_NAMES) & recorded == set(), \
    f"приманка вызвана записанным ходом: {sorted(set(DECOY_NAMES) & recorded)}"
ok(f"{len(DECOY_NAMES)} схем-приманок, ни одну не ждёт и не вызывает ни один ход: "
   + ", ".join(DECOY_NAMES))

assert sum(1 for step in STEPS if step.expected_tool is None) == 1, \
    "ровно один ход обязан быть текстовым: сессия заканчивается ответом человеку"
assert STEPS[-1].expected_tool is None, \
    "текстовый ход обязан быть последним: в историю он уже не дописывается"
ok("последний ход текстовый, и он единственный такой")

# Инструмент, вызванный один раз за двадцать шесть ходов, проверен слабее,
# чем кажется, а занявший половину сессии превращает тест в замер одного
# вызова. Считаем ходы по инструментам и держим разброс в рамках
usage: dict = {}
for turn in TURNS:
    if turn.assistant_tool:
        usage[turn.assistant_tool] = usage.get(turn.assistant_tool, 0) + 1
assert sum(usage.values()) == STEP_COUNT - 1, usage
assert max(usage.values()) <= 4, f"один инструмент занял слишком много ходов: {usage}"
ok(f"ходы разложены по инструментам, чаще прочих вызывается "
   f"«{max(usage, key=usage.get)}» — {max(usage.values())} раза")

assert all(step.max_tokens > 0 for step in STEPS), \
    "потолок ответа задан всегда (docs/00-determinism.md)"
assert [step.index for step in STEPS] == list(range(1, STEP_COUNT + 1))
ok("номера шагов идут подряд с единицы, у каждого задан потолок ответа")


print("История шагов")

lengths = [len(json.dumps(step.messages, ensure_ascii=False)) for step in STEPS]
assert all(after > before for before, after in zip(lengths, lengths[1:])), \
    f"история обязана расти на каждом шаге: {lengths}"
ok(f"история растёт монотонно: с {lengths[0]} до {lengths[-1]} символов")

first = STEPS[0].messages
assert first[0]["role"] == "system" and len(first) == 2, \
    "первый шаг — это система и задача, больше на нём ничего быть не может"
assert all(step.messages[0]["role"] == "system" for step in STEPS)
ok("на каждом шаге первым сообщением идёт системное")

for step in STEPS[1:]:
    roles = [message["role"] for message in step.messages]
    assert roles.count("assistant") == step.index - 1, \
        f"шаг {step.index}: ходов ассистента {roles.count('assistant')}"
    assert roles.count("tool") == step.index - 1, \
        f"шаг {step.index}: результатов инструментов {roles.count('tool')}"
    assert roles[-1] == "user", "последним в истории обязан стоять вопрос пользователя"
ok("на шаге N в истории ровно N-1 ход ассистента и N-1 результат инструмента")

for step in STEPS[1:]:
    for message in step.messages:
        if message["role"] != "assistant":
            continue
        for tool_call in message["tool_calls"]:
            assert tool_call["function"]["name"] in TOOLS_BY_NAME
            # Аргументы записанного хода — строка JSON, как их описывает
            # OpenAI API; движок, требующий объект, разбирает её сам
            parsed = json.loads(tool_call["function"]["arguments"])
            assert isinstance(parsed, dict)
            for required in required_arguments(tool_call["function"]["name"]):
                assert required in parsed, \
                    f"записанный вызов {tool_call['function']['name']} без «{required}»"
    for message in step.messages:
        if message["role"] == "tool":
            assert message["content"], "результат инструмента не может быть пустым"
            assert message["tool_call_id"], "результат обязан ссылаться на вызов"
ok("записанные ходы ассистента валидны по схемам, у каждого есть результат")

# Эталон шага обязан засчитывать образцовый вызов из этого же хода. Разъедься
# они — и тест начал бы штрафовать модель за верное воспроизведение записанной
# сессии, а выглядело бы это как поломка сборки
for step, turn in zip(STEPS, TURNS):
    if step.expected_tool is None:
        assert turn.assistant_tool is None, \
            f"шаг {step.index} текстовый, а ход записан с вызовом инструмента"
        continue
    assert turn.assistant_tool == step.expected_tool, \
        f"шаг {step.index} ждёт «{step.expected_tool}», записан «{turn.assistant_tool}»"
    passed, reason = check_arguments(
        step, json.dumps(turn.assistant_args or {}, ensure_ascii=False))
    assert passed, (f"шаг {step.index}: записанный вызов не проходит собственные "
                    f"проверки этого хода — {reason}")
checked = sum(len(step.arg_checks) for step in STEPS)
ok(f"записанный вызов каждого хода проходит его же arg_checks: "
   f"{checked} проверок аргументов на {STEP_COUNT} ходов")

# Целевая длина в токенах проверяется на живом движке, здесь — оценка по
# символам. Ниже — самое пессимистичное отношение, какое встречалось на этой
# смеси русского текста, кода и журналов: замер на llama.cpp с Qwen давал
# около 2.9 символа на токен, берём с запасом. Считать сюда блок описаний
# инструментов нельзя: он в историю шага не входит, а к длине входа движок
# прибавит его сам — это ещё около двух тысяч токенов сверху
CHARS_PER_TOKEN = 3.2
# Порог длины истории обязан быть достижим и на скупом токенизаторе: сессия,
# набравшая положенную длину, не должна помечаться короткой из-за модели.
# Четыре символа на токен — граница, ниже которой не опускается ни один
# разумный токенизатор на этой смеси русского текста, кода и журналов
PESSIMISTIC_CHARS_PER_TOKEN = 4.0
# Оценка сверху для потолка контекста: чем больше токенов насчитает
# токенизатор, тем больше контекста нужно сборке
GENEROUS_CHARS_PER_TOKEN = 2.9
# Сколько токенов движок прибавит к истории за блок описаний инструментов.
# Замерено живьём на llama.cpp: шестнадцать схем давали 1738 токенов,
# девятнадцать рабочих — примерно две тысячи. Приманки блок удлиняют ещё
# на сотни токенов, и сюда они намеренно не входят: порог MIN_HISTORY_TOKENS
# обязан набираться самой перепиской. Засчитай мы приманки — и проверка длины
# начала бы проходить за счёт схем, а не за счёт выросшей истории
TOOLS_TOKENS = 2000
# Порог сравнивается с `prompt_tokens`, а в них движок считает и блок схем,
# поэтому он входит и в оценку
history_estimate = TOOLS_TOKENS + int(lengths[-1] / CHARS_PER_TOKEN)
worst = TOOLS_TOKENS + int(lengths[-1] / PESSIMISTIC_CHARS_PER_TOKEN)
assert worst >= MIN_HISTORY_TOKENS, \
    f"история последнего шага {lengths[-1]} символов — это {worst} токенов " \
    f"входа на скупом токенизаторе, а порог {MIN_HISTORY_TOKENS}: исправная " \
    f"траектория до него не дотянет"
ok(f"история последнего шага {lengths[-1]} символов — это от {worst} "
   f"до {history_estimate} токенов входа при пороге {MIN_HISTORY_TOKENS}")

# Потолок контекста, ниже которого тест пропускается, обязан вмещать
# самый длинный шаг целиком — вместе с блоком схем и ответом. Иначе
# пропуск не спасёт: сессия упрётся в контекст на сборке, которую
# тест счёл пригодной
TOOLS_CHARS = len(json.dumps(list(TOOLS), ensure_ascii=False))
longest = int((lengths[-1] + TOOLS_CHARS) / GENEROUS_CHARS_PER_TOKEN) \
    + max(step.max_tokens for step in STEPS)
assert REQUIRED_CONTEXT_TOKENS >= longest, \
    f"самому длинному ходу нужно {longest} токенов контекста, " \
    f"а порог пропуска {REQUIRED_CONTEXT_TOKENS}"
ok(f"самый длинный ход укладывается в {REQUIRED_CONTEXT_TOKENS} токенов "
   f"контекста: ему нужно около {longest} вместе со схемами и ответом")

# Рост обязан быть распределён по сессии, а не свален в один длинный результат:
# на одном раздутом ходе кэш префикса ведёт себя не так, как на длинной
# переписке, ради которой тест и написан
steps_growth = [after - before for before, after in zip(lengths, lengths[1:])]
assert min(steps_growth) > 400, \
    f"ход, почти не удлинивший историю, есть в траектории: {steps_growth}"
assert max(steps_growth) < lengths[-1] / 6, \
    f"один ход даёт слишком большую долю истории: {max(steps_growth)} символов"
ok(f"каждый ход удлиняет историю на {min(steps_growth)}—{max(steps_growth)} "
   "символов, ни один не даёт больше шестой части")

# Вторая половина сессии — та, ради которой траекторию удлиняли. Если она
# перестанет нести основную часть роста, порог MIN_HISTORY_TOKENS будет
# держаться на первых ходах, а длинной сессии в тесте не станет
half = lengths[STEP_COUNT // 2 - 1]
assert lengths[-1] - half > half, \
    f"вторая половина сессии добавляет меньше первой: {half} и {lengths[-1]}"
ok(f"первая половина сессии даёт {half} символов, вторая добавляет "
   f"{lengths[-1] - half}")


print("Детерминизм данных траектории")

assert messages_for(STEPS[3], "прогон-1") == messages_for(STEPS[3], "прогон-1"), \
    "тот же run_id обязан дать ту же историю"
assert messages_for(STEPS[3], "прогон-1") != messages_for(STEPS[3], "прогон-2"), \
    "разные прогоны обязаны быть холодными друг для друга"
assert marker("прогон-1") == marker("прогон-1")
session_markers = {messages_for(step, "прогон-1")[0]["content"][:40] for step in STEPS}
assert len(session_markers) == 1, \
    "внутри траектории маркер обязан быть одинаковым, иначе шаги не делят префикс"
ok("маркер один на всю сессию и разный между прогонами")

taken = messages_for(STEPS[2], "прогон-1")
taken[0]["content"] = "испорчено"
assert STEPS[2].messages[0]["content"] != "испорчено", \
    "правка копии истории не должна портить данные траектории"
ok("история отдаётся копией: испортить константу вызывающий не может")


print("Проверка имени инструмента")

step = STEPS[0]
passed, reason, called, shown = step_verdict(step, call("read_logs", {"service": "wms-import"}))
assert passed, reason
assert called == "read_logs" and "wms-import" in shown
ok("ожидаемый инструмент с верным аргументом засчитывается")

passed, reason, called, _ = step_verdict(step, call("read_file", {"path": "a.py"}))
assert not passed and "вместо" in reason, reason
assert called == "read_file", "в вердикте обязано остаться то, что вызвала модель"
ok(f"чужой инструмент не засчитывается: {reason}")

passed, reason, _, shown = step_verdict(step, answer("Сейчас посмотрю журнал сервиса."))
assert not passed and "tool_calls" in reason, reason
assert shown.startswith("Сейчас"), "ответ текстом обязан дойти до деталей"
ok("пересказ действия текстом вместо вызова не засчитывается")

text_step = STEPS[-1]
assert text_step.expected_tool is None
passed, reason, _, _ = step_verdict(text_step, answer("Причина — переименование поля."))
assert passed, reason
passed, reason, _, _ = step_verdict(text_step, call("read_logs", {"service": "wms-import"}))
assert not passed and "текстового ответа" in reason, reason
passed, reason, _, _ = step_verdict(text_step, answer("   "))
assert not passed, "пустой ответ засчитывать нельзя"
ok("на текстовом ходе вызов инструмента не засчитывается, а пустой ответ тем более")

lost = StreamResult(total=1.0, error="HTTPError: 500 Server Error")
passed, reason, _, _ = step_verdict(step, lost)
assert not passed and reason == lost.error
ok("отказ движка обязан провалить шаг с сохранением текста ошибки")


print("Проверка аргументов по схеме")

assert check_arguments(step, '{"service": "wms-import"}')[0]
passed, reason = check_arguments(step, '{"limit": 100}')
assert not passed and "service" in reason, reason
ok(f"обязательное поле схемы проверяется: {reason}")

passed, reason = check_arguments(step, '{"service": ')
assert not passed and "JSON" in reason, reason
ok(f"невалидный JSON аргументов проваливает шаг: {reason}")

passed, reason = check_arguments(step, '["wms-import"]')
assert not passed and "объект" in reason, reason
assert not check_arguments(step, "")[0], "вызов без аргументов не проходит схему"
ok("аргументы не объектом и пустые аргументы не засчитываются")

passed, reason = check_arguments(step, '{"service": "billing"}')
assert not passed and "billing" in reason, reason
ok(f"неверное значение ключевого аргумента ловится: {reason}")

exact = ArgCheck("method", ARG_EXACT, "GET")
assert check_argument(exact, {"method": "GET"})[0]
assert check_argument(exact, {"method": " get "})[0], \
    "регистр и края к значению аргумента не относятся"
assert not check_argument(exact, {"method": "POST"})[0]
assert not check_argument(exact, {})[0], "отсутствующий аргумент не засчитывается"

regex = ArgCheck("path", ARG_REGEX, r"src/wms_import/parser\.py$")
assert check_argument(regex, {"path": "src/wms_import/parser.py"})[0]
assert not check_argument(regex, {"path": "src/wms_import/mapping.py"})[0]

present = ArgCheck("message", ARG_PRESENT)
assert check_argument(present, {"message": "правка"})[0]
assert not check_argument(present, {"message": "   "})[0], "пустая строка это не значение"

assert not check_argument(ArgCheck("x", "выдумка", ""), {"x": "1"})[0], \
    "неизвестный способ проверки обязан проваливать шаг, а не засчитывать его"
ok("три способа проверки аргумента работают, четвёртого молча не появляется")

# Значение-массив сериализуется и проверяется как текст: иначе шаг с файлами
# коммита пришлось бы проверять отдельной веткой
assert check_argument(ArgCheck("files", ARG_REGEX, r"parser\.py"),
                      {"files": ["src/wms_import/parser.py"]})[0]
ok("аргумент-массив проверяется по сериализованному значению")


print("Расчёт метрик на синтетических данных")


def outcome(index: int, passed: bool = True, ttft: float = 1.0,
            turn: float = 2.0, prompt: int = 1000, cached=None) -> StepOutcome:
    """Итог шага с заданными числами"""
    return StepOutcome(index=index, expected_tool="read_file", passed=passed,
                       ttft=ttft, turn_s=turn, prompt_tokens=prompt,
                       cached_tokens=cached)


steps = [outcome(i) for i in range(1, 13)]
assert tool_accuracy(steps) == 100.0
steps[4].passed = False
assert abs(tool_accuracy(steps) - 100.0 * 11 / 12) < 1e-9, tool_accuracy(steps)
assert tool_accuracy([]) is None, "без шагов точность не определена, а не равна нулю"
ok(f"точность считается простой долей: один промах из 12 даёт "
   f"{tool_accuracy(steps):.1f}%")

warm = [outcome(1, prompt=1000, cached=0)] + \
       [outcome(i, prompt=1000 * i, cached=1000 * (i - 1)) for i in range(2, 13)]
share = cache_reuse(warm)
assert share is not None and 80.0 < share < 92.0, share
# Первый шаг холодный по построению — маркер прогона делает его таким.
# Войди он в медиану, она просела бы на постоянную величину, и метрика
# говорила бы о числе шагов, а не о работе кэша
assert cache_reuse([outcome(1, prompt=1000, cached=0)]) is None, \
    "по одному первому шагу переиспользование кэша не считается"
assert cache_reuse([outcome(1, cached=0), outcome(2, prompt=1000, cached=0)]) == 0.0, \
    "движок с выключенным кэшем обязан давать ноль, а не пусто"
ok(f"переиспользование кэша: медиана по шагам со второго даёт {share:.1f}%")

cold = [outcome(i, cached=None) for i in range(1, 13)]
assert cache_reuse(cold) is None, \
    "движок без cached_tokens оставляет метрику пустой, а не нулевой"
assert tool_accuracy(cold) == 100.0 and turn_median(cold) == 2.0, \
    "остальные три метрики обязаны считаться и без cached_tokens"
ok("движок без cached_tokens: кэш пуст, остальные три метрики посчитаны")

mixed = [outcome(1, cached=0), outcome(2, prompt=1000, cached=900),
         outcome(3, prompt=1000, cached=None), outcome(4, prompt=1000, cached=500)]
assert cache_reuse(mixed) == 70.0, cache_reuse(mixed)
ok("шаг без cached_tokens в медиану не входит и не считается нулём")

growing = [outcome(1, ttft=0.5), outcome(2, ttft=1.0), outcome(3, ttft=2.0)]
assert ttft_growth(growing) == 4.0
assert ttft_growth([outcome(1, ttft=1.0)]) is None, "по одному шагу рост не определён"
assert ttft_growth([outcome(1, ttft=None), outcome(2, ttft=2.0),
                    outcome(3, ttft=4.0)]) == 2.0, \
    "шаг без замера в расчёт роста не попадает"
ok("рост TTFT считается по крайним состоявшимся шагам")

turns = [outcome(1, turn=1.0), outcome(2, turn=2.0), outcome(3, turn=9.0)]
assert turn_median(turns) == 2.0, "медиана, а не среднее: выброс не должен тащить"
assert turn_median([outcome(1, turn=None)]) is None
ok("медианное время хода устойчиво к одиночному выбросу")


print("Прогон на заглушке движка")


class FakeClient:
    """
    Движок-заглушка: проходит траекторию по сценарию, заданному флагами

    Каждый флаг — отдельная поломка сборки, ради которой тест и написан.
    """

    base_url = "http://фиктивный-движок/v1"

    def __init__(self, no_tools=False, no_cache=False, wrong_at=(),
                 bad_args_at=(), seed_accepted=True, dead_at=None,
                 template_broken=False, overflow_at=None,
                 cache_share=0.9, ttft_growth_x=3.0):
        self.no_tools = no_tools
        self.no_cache = no_cache
        self.wrong_at = set(wrong_at)
        self.bad_args_at = set(bad_args_at)
        self.seed_accepted = seed_accepted
        self.dead_at = dead_at
        self.template_broken = template_broken
        self.overflow_at = overflow_at
        self.cache_share = cache_share
        self.ttft_growth_x = ttft_growth_x
        self.calls = []

    @staticmethod
    def _index(messages) -> int:
        """
        Номер шага по длине истории

        На шаге N история — это система, N-1 пар «ход ассистента плюс
        результат» и вопрос пользователя, то есть 3N-1 сообщение.
        """
        return (len(messages) + 1) // 3

    def chat(self, messages, options, label=""):
        index = self._index(messages)
        self.calls.append((index, messages[0]["content"][:40], len(messages)))

        if self.dead_at is not None and index >= self.dead_at:
            return StreamResult(total=1.0, error="ConnectionError: обрыв",
                                network_error=True)
        if self.template_broken and index > 1:
            return StreamResult(
                total=0.2,
                error="HTTPError: 500 Server Error: tool role is not supported")
        if self.overflow_at is not None and index >= self.overflow_at:
            # Так отвечает сборка, которой не хватает контекста: запрос длиннее
            # потолка. Формулировка взята у vLLM — движки говорят об этом прямо
            return StreamResult(
                total=0.2,
                error="BadRequestError: 400 - This model's maximum context "
                      "length is 8192 tokens, however you requested 15000 tokens")

        # Вход считается по той же истории, которую заглушке и прислали, плюс
        # блок описаний инструментов: числами 800 * index проверять порог
        # длины истории было бы нечестно — они не связаны с данными траектории
        prompt_tokens = TOOLS_TOKENS + int(
            len(json.dumps(messages, ensure_ascii=False)) / CHARS_PER_TOKEN)
        cached = None if self.no_cache else (
            0 if index == 1 else int(prompt_tokens * self.cache_share))
        ttft = 0.3 * (1 + (self.ttft_growth_x - 1) * (index - 1) / (STEP_COUNT - 1))

        step = STEPS[index - 1]
        base = dict(total=1.0 + 0.1 * index, ttft=ttft, prompt_tokens=prompt_tokens,
                    completion_tokens=30, cached_tokens=cached,
                    determinism_guaranteed=self.seed_accepted)

        if step.expected_tool is None:
            return StreamResult(text="Причина сбоя — переименование поля в 1С.", **base)
        if self.no_tools:
            # Модель без вызова инструментов пересказывает действие словами
            return StreamResult(text="Я бы посмотрел журнал сервиса.", **base)

        # Неверный вызов изображается приманкой: инструмент, которого не ждёт
        # ни один ход, — это и есть заведомая ошибка выбора. Возьми мы тут
        # рабочую схему, на «её» ходе промах случайно оказался бы попаданием
        name = DECOY_NAMES[0] if index in self.wrong_at else step.expected_tool
        arguments = ("{}" if index in self.bad_args_at
                     else json.dumps(RECORDED_ARGS[index], ensure_ascii=False))
        return StreamResult(tool_calls=[{"id": f"c{index}", "name": name,
                                         "arguments": arguments}], **base)

    def close(self):
        pass


# Аргументы, которые дала бы исправная модель. Берутся из записанных ходов
# самой траектории: если эталон шага не засчитывает её же собственный вызов,
# ошибка в данных, а не в модели
RECORDED_ARGS = {
    turn_index: turn.assistant_args or {}
    for turn_index, turn in enumerate(TURNS, start=1)
    if turn.assistant_tool
}


def run_fake(steps=STEPS, **flags):
    """Проход траектории на заглушке с заданными поломками"""
    client = FakeClient(**flags)
    tester = AgentTrajectoryTester("", "", client=client)
    return tester.run("прогон-1", steps=steps), client


healthy, client = run_fake()
assert healthy.available and not healthy.error
assert healthy.tool_accuracy == 100.0, healthy.tool_accuracy
assert len(client.calls) == STEP_COUNT
assert [index for index, _, _ in client.calls] == list(range(1, STEP_COUNT + 1)), \
    "заглушка обязана узнавать шаг по истории, иначе проверка ничего не значит"
ok(f"исправная заглушка проходит все {STEP_COUNT} ходов со 100% точностью")

assert healthy.cache_reuse is not None and healthy.cache_reuse > 80.0, healthy.cache_reuse
assert 2.5 < healthy.ttft_growth < 3.5, healthy.ttft_growth
assert healthy.turn_median is not None
assert healthy.history_tokens >= MIN_HISTORY_TOKENS, healthy.history_tokens
assert healthy.history_long_enough, \
    "траектория обязана дотянуть до целевой длины истории на самой заглушке"
ok(f"метрики прогона: кэш {healthy.cache_reuse:.0f}%, рост TTFT "
   f"{healthy.ttft_growth:.2f}x, история {healthy.history_tokens} ток. "
   f"при пороге {MIN_HISTORY_TOKENS}")

# И обратное: укороченная сессия обязана честно сказать, что длины не набрала.
# Порог, который никогда не срабатывает, ничего не сторожит
short, _ = run_fake(steps=STEPS[:8])
assert not short.history_long_enough, short.history_tokens
assert short.history_tokens < MIN_HISTORY_TOKENS
ok(f"первые восемь ходов дают только {short.history_tokens} токенов — "
   "порог длины истории срабатывает")

again, _ = run_fake()
assert again.tool_accuracy == healthy.tool_accuracy
assert [s.passed for s in again.steps] == [s.passed for s in healthy.steps], \
    "тот же run_id обязан дать те же вердикты по всем ходам"
ok("повторный прогон с тем же run_id дал те же вердикты")

prompts = [step.prompt_tokens for step in healthy.steps]
assert all(after > before for before, after in zip(prompts, prompts[1:])), prompts
ok(f"длина входа растёт от хода к ходу: {prompts[0]} → {prompts[-1]} токенов")


print("Отрицательный контроль: тест обязан ловить поломку")

broken, _ = run_fake(wrong_at=(3, 7, 11))
expected = 100.0 * (STEP_COUNT - 3) / STEP_COUNT
assert abs(broken.tool_accuracy - expected) < 1e-9, broken.tool_accuracy
assert {step.index for step in broken.failures} == {3, 7, 11}
assert all(DECOY_NAMES[0] in step.reason for step in broken.failures)
ok(f"три вызова приманки «{DECOY_NAMES[0]}» из {STEP_COUNT} роняют точность до "
   f"{broken.tool_accuracy:.0f}%, и все три названы в деталях")

sloppy, _ = run_fake(bad_args_at=(2, 5))
assert abs(sloppy.tool_accuracy - 100.0 * (STEP_COUNT - 2) / STEP_COUNT) < 1e-9
assert {step.index for step in sloppy.failures} == {2, 5}
ok("верный инструмент с пустыми аргументами не засчитывается")

dumb, _ = run_fake(no_tools=True)
# Текстовый ход модель проходит и без инструментов: он и не требует вызова
assert abs(dumb.tool_accuracy - 100.0 / STEP_COUNT) < 1e-9, dumb.tool_accuracy
assert dumb.available and not dumb.error, "модель без инструментов не роняет прогон"
assert dumb.turn_median is not None, "тайминги обязаны сняться и с провальных ходов"
ok(f"модель, не умеющая вызывать инструменты, даёт {dumb.tool_accuracy:.0f}% "
   "и прогон не роняет")

no_cache, _ = run_fake(no_cache=True)
assert no_cache.cache_reuse is None
assert no_cache.tool_accuracy == 100.0 and no_cache.ttft_growth is not None
ok("движок без cached_tokens: кэш пуст, три остальные метрики на месте")

cold_engine, _ = run_fake(cache_share=0.0)
assert cold_engine.cache_reuse == 0.0, cold_engine.cache_reuse
ok("движок с выключенным кэшем префикса даёт ноль — это и есть проверка метрики")


print("Находки и обрывы")

template, _ = run_fake(template_broken=True)
assert template.template_error, "отказ на первом же tool_result обязан быть замечен"
assert template.available, \
    "нерабочий шаблон — это находка теста, а не сбой прогона: результат остаётся"
assert len(template.steps) == STEP_COUNT, "траектория обязана дойти до конца"
assert abs(template.tool_accuracy - 100.0 / STEP_COUNT) < 1e-9, template.tool_accuracy
ok(f"шаблон без поддержки tool_result: точность {template.tool_accuracy:.0f}%, "
   "прогон не падает, причина записана")

dead, _ = run_fake(dead_at=4)
assert not dead.available and dead.error
assert len(dead.steps) == 3, "обрыв прерывает серию, а не подставляет нули"
assert dead.tool_accuracy == 100.0, "успевшие пройти ходы сохраняют вердикт"
ok(f"обрыв связи прерывает траекторию на шаге 4: {dead.error}")

# Шаблон чата и нехватка контекста дают отказ на одном и том же шаге, но
# лечатся разным, и путать их нельзя. До этой ветки первая же ошибка со второго
# шага объявлялась находкой про `tool_result`, и на сборке с 8k контекста тест
# врал про исправный шаблон
assert context_overflow("BadRequestError: 400 - This model's maximum context "
                        "length is 8192 tokens"), "прямой отказ по длине не опознан"
assert context_overflow("HTTPError: 400 - the prompt is too long for n_ctx")
assert not context_overflow("HTTPError: 500 Server Error: tool role is not supported"), \
    "поломка шаблона чата не имеет права выглядеть нехваткой контекста"
ok("отказ по длине запроса отличается от отказа шаблона чата по тексту")

cramped, _ = run_fake(overflow_at=14)
assert cramped.context_error, "отказ по длине обязан быть замечен"
assert not cramped.template_error, \
    "нехватку контекста нельзя приписывать шаблону чата: диагноз ложный"
assert cramped.available and len(cramped.steps) == STEP_COUNT, \
    "отказ по длине не обрывает серию: первая половина сессии измерена"
ok(f"сборке не хватило контекста с шага 14: {cramped.context_error[:60]}…")

# И обратное: поломка шаблона по-прежнему опознаётся как поломка шаблона
assert template.template_error and not template.context_error, template.context_error
ok("отказ шаблона чата остаётся находкой про шаблон, а не про контекст")

no_seed, _ = run_fake(seed_accepted=False)
assert not no_seed.determinism_guaranteed, "отказ от seed обязан дойти до результата"
ok("движок без seed помечает прогон как несопоставимый с остальными")


print("Детали результата")

details = step_details(healthy)
assert len(details) == STEP_COUNT
assert [item["index"] for item in details] == list(range(1, STEP_COUNT + 1))
assert all(item["prompt_tokens"] for item in details)
assert details[0]["cache_share"] == 0.0
assert details[-1]["expected_tool"] is None, "последний ход текстовый"
assert json.dumps(details, ensure_ascii=False), "детали обязаны сериализоваться в JSON"
ok(f"детали разложены по {len(details)} ходам и сериализуются в JSON")


print("Согласованность с реестром")

from core.registry import METRICS_BY_KEY, TESTS_BY_ID  # noqa: E402

spec = TESTS_BY_ID["agent_trajectory"]
assert spec.run is not None and not spec.default_enabled
assert [metric.key for metric in spec.metrics] == [
    'agent_tool_accuracy', 'agent_cache_reuse',
    'agent_ttft_growth', 'agent_turn_median']
assert all(METRICS_BY_KEY[metric.key].column for metric in spec.metrics), \
    "каждая метрика теста обязана принести свою колонку CSV"
assert all(METRICS_BY_KEY[metric.key].hint for metric in spec.metrics)
ok("тест объявлен в реестре с четырьмя метриками, у каждой колонка и пояснение")

from storage.csv_store import CSV_HEADER  # noqa: E402

for metric in spec.metrics:
    assert metric.column in CSV_HEADER, f"колонка «{metric.column}» не доехала до CSV"
# Строку закрывают две пометки прогона — версия методики и режим замера.
# Они не метрики, и метрики обязаны дописываться перед ними, иначе колонка
# теста встанет между пометками и сдвинет чтение накопленной истории
assert CSV_HEADER[-2:] == ['Версия методики', 'Режим замера'], \
    f"пометки прогона обязаны закрывать шапку CSV: {CSV_HEADER[-2:]}"
ok("четыре колонки теста дописаны в конец шапки CSV, пометки прогона закрывают строку")


print()
print(f"Все проверки пройдены: {checks}")
