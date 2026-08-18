"""
Самопроверка теста исправности сборки без движка инференса

Проверяется всё, что можно проверить без сети: каждый способ машинной
проверки ответа, подсчёт долей по блокам, независимость блоков друг от
друга, пропуск блоков при отказе движка от `seed` и от Structured Output
и детерминизм анти-кэш-маркеров. Живой движок для этого не нужен —
запросы подменяются заглушкой, отвечающей по заранее заданному сценарию.

Отдельно проверяется, что эталон каждой задачи из `core/quality_cases.py`
засчитывает правдоподобный ответ модели: эталоны на русском чувствительны
к падежу и к букве «ё», и промах в эталоне выглядел бы как поломка сборки.

Pytest в окружении нет и ставить его ради полусотни проверок незачем —
скрипт запускается напрямую:

    .venv/Scripts/python.exe scripts/check_quality_math.py
"""

import json
import sys
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.prompts import TEST_CASES, SummarySchema  # noqa: E402
from core.quality import (  # noqa: E402
    ANSWER_LIMIT,
    BLOCK_LANGUAGE,
    BLOCK_REPEAT,
    BLOCK_SO,
    BLOCK_TASKS,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_SKIPPED,
    QualityTester,
    alphabet_shares,
    answers_match,
    block_details,
    block_marker,
    check_answer,
    http_status,
    json_by_schema,
    language_ok,
    shorten,
    strip_code_fence,
)
from core.quality_cases import (  # noqa: E402
    CHECK_CONTAINS,
    CHECK_EXACT,
    CHECK_JSON,
    CHECK_REGEX,
    CountAnswer,
    LANGUAGE_PROMPTS,
    QualityCase,
    REPEAT_PROMPTS,
    REPEAT_RUNS,
    SO_REPEATS,
    SYSTEM_NOT_FIRST_MESSAGES,
    TASK_CASES,
    TOOL_NAME,
    WeatherArguments,
)
from core.streaming import StreamResult  # noqa: E402


checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


def case(check: str, expected, max_tokens: int = 24) -> QualityCase:
    """Задача, от которой нужен только способ проверки"""
    return QualityCase(id="проверка", category="проверка", prompt="",
                       check=check, expected=expected, max_tokens=max_tokens)


print("Способы машинной проверки ответа")

exact = case(CHECK_EXACT, "408")
assert check_answer(exact, "408")[0], "точный ответ обязан засчитываться"
assert check_answer(exact, "  408  ")[0], "пробелы по краям значения не имеют"
assert not check_answer(exact, "408 рублей")[0], "точное совпадение не терпит хвоста"
assert not check_answer(exact, "409")[0], "другое число засчитываться не должно"
assert not check_answer(exact, "")[0], "пустой ответ засчитываться не должен"
ok("точное совпадение: только эталон целиком, регистр и края не в счёт")

contains = case(CHECK_CONTAINS, "Козлов")
assert check_answer(contains, "Козлов")[0]
assert check_answer(contains, "Ответственный — Козлов Д.И.")[0], \
    "эталон внутри фразы засчитывается"
assert check_answer(contains, "козлов")[0], "регистр значения не имеет"
assert not check_answer(contains, "Петров")[0], "другая фамилия не засчитывается"
ok("вхождение подстроки: эталон внутри фразы засчитывается, чужой — нет")

regex = case(CHECK_REGEX, r"^ПАРИЖ[.!]?$")
assert check_answer(regex, "Париж")[0]
assert check_answer(regex, "Париж.")[0], "точка в конце — не второе слово"
assert not check_answer(regex, "Столица Франции — Париж")[0], \
    "ограничение «ровно одним словом» обязано проверяться"
ok("регулярное выражение ловит нарушение формата «ровно одно слово»")

schema_case = case(CHECK_JSON, CountAnswer, max_tokens=48)
assert check_answer(schema_case, '{"n": 7}')[0]
assert check_answer(schema_case, '```json\n{"n": 7}\n```')[0], \
    "обрамление ```json — это подача, а не содержание"
assert not check_answer(schema_case, '{"n": "семь"}')[0], "тип поля обязан проверяться"
assert not check_answer(schema_case, 'В неделе 7 дней')[0], "не JSON — не засчитывается"
assert not check_answer(schema_case, 'Вот ответ: {"n": 7}')[0], \
    "пояснение вокруг JSON — это невыполненное ограничение"
ok("разбор JSON по Pydantic-схеме: тип поля и отсутствие пояснений вокруг")

assert strip_code_fence("```json\n{}\n```") == "{}"
assert strip_code_fence("```\n{}\n```") == "{}", "блок без языка тоже снимается"
assert strip_code_fence(" {} ") == "{}", "необрамлённый JSON не портится"
ok("обрамление кодового блока снимается, обычный ответ не трогается")

assert not check_answer(case("выдумка", "408"), "408")[0], \
    "неизвестный способ проверки обязан проваливать задачу, а не засчитывать её"
ok("задача с неизвестным способом проверки не засчитывается молча")


print("Доля символов алфавита")

shares = alphabet_shares("Привет, мир!")
assert shares["cyrillic"] > 0.8 and shares["cjk"] == 0.0, shares
assert abs(sum(shares.values()) - 1.0) < 1e-9, "доли обязаны складываться в единицу"
ok(f"русский текст: кириллица {shares['cyrillic']:.0%}, прочее {shares['other']:.0%}")

RUSSIAN = ("Инвентаризация нужна, чтобы сверить фактические остатки на складе "
           "с учётными данными. Она выявляет пересортицу, недостачу и излишки "
           "до того, как они превратятся в убыток.")
passed, reason, shares = language_ok(RUSSIAN)
assert passed, reason
ok(f"связный русский ответ проходит: кириллицы среди букв "
   f"{shares['cyrillic'] / (shares['cyrillic'] + shares['latin']):.0%}")

MIXED = RUSSIAN + " Система WMS и модуль ERP тоже участвуют в сверке."
assert language_ok(MIXED)[0], "латинские термины и аббревиатуры допустимы"
ok("латиница в терминах не считается сваливанием в другой алфавит")

BROKEN = ("Инвентаризация нужна, чтобы 检查 库存 数据 仓库 系统 中的 实际 余额 "
          "和 账面 数据 进行 核对 并 发现 短缺 盘盈 以及 错配 的 情况。")
passed, reason, shares = language_ok(BROKEN)
assert not passed and "иероглиф" in reason, reason
ok(f"иероглифы в русском ответе проваливают проверку: {reason}")

LATIN = ("Inventory check is needed to compare actual stock with the accounting "
         "data and to find shortages before they become losses.")
assert not language_ok(LATIN)[0], "ответ не на том языке обязан проваливаться"
assert not language_ok("")[0], "пустой ответ не должен проходить порог"
assert not language_ok("Да.")[0], "на трёх символах доля алфавита случайна"
ok("ответ на другом языке, пустой и слишком короткий не засчитываются")


print("Совпадение ответов внутри тройки")

assert answers_match(["один и тот же", "один и тот же", "один и тот же"])
assert answers_match(["ответ", " ответ\n", "ответ  "]), \
    "перевод строки в конце потока к содержанию не относится"
assert not answers_match(["ответ", "ответ!", "ответ"]), \
    "расхождение в один символ — это расхождение"
assert not answers_match(["", "", ""]), "пустые ответы совпадением не считаются"
assert not answers_match(["ответ"]), "одного ответа для сравнения мало"
ok("посимвольное сравнение тройки: края обрезаются, содержание — нет")


print("Анти-кэш-маркеры")

first = block_marker("прогон-1", BLOCK_TASKS, 3, 1)
assert first == block_marker("прогон-1", BLOCK_TASKS, 3, 1), \
    "тот же run_id обязан дать тот же маркер"
assert first != block_marker("прогон-2", BLOCK_TASKS, 3, 1), \
    "разные прогоны обязаны быть холодными друг для друга"
assert first != block_marker("прогон-1", BLOCK_TASKS, 3, 2), \
    "повторы задачи обязаны идти с разными маркерами"
assert first != block_marker("прогон-1", BLOCK_LANGUAGE, 3, 1), \
    "маркеры разных блоков не должны совпадать"
ok("маркер детерминирован по run_id и уникален по блоку, задаче и повтору")

triple = [block_marker("прогон-1", BLOCK_REPEAT, 2, 0) for _ in range(REPEAT_RUNS)]
assert len(set(triple)) == 1, "внутри тройки повторов маркер обязан быть одинаковым"
assert triple[0] != block_marker("прогон-1", BLOCK_REPEAT, 3, 0), \
    "между промптами блока повторяемости маркер обязан различаться"
ok("блок повторяемости: маркер один на тройку и разный между промптами")

all_markers = {block_marker("прогон-1", block, index, repeat)
               for block in (BLOCK_SO, BLOCK_TASKS, BLOCK_LANGUAGE)
               for index in range(1, 30) for repeat in (1, 2)}
assert len(all_markers) == 3 * 29 * 2, "маркеры блоков столкнулись между собой"
ok(f"на всём наборе задач {len(all_markers)} маркеров и ни одного повтора")


print("Набор задач: эталоны против правдоподобных ответов")

# Ответ, который дала бы исправная модель. Список ведётся руками намеренно:
# он же проверяет, что эталон задачи не промахивается мимо падежа и «ё»
ANSWERS = {
    "arith_mul": "408",
    "arith_add": "501",
    "arith_sub": "747",
    "arith_div": "25",
    "arith_half": "125",
    "arith_series": "10",
    "letter_migration": "Козлов",
    "letter_scanners": "Сидорова",
    "letter_wms": "Петров",
    "letter_author": "Иванов",
    "letter_scanners_count": "120",
    "letter_room": "3",
    "letter_budget": "4 800 000",
    "letter_deadline": "30 марта",
    "count_plan_items": "3",
    "count_week": "7",
    "count_months": "12",
    "format_paris": "Париж",
    "format_tokyo": "Токио",
    "format_berlin": "Берлин",
    "format_word": "Готово",
    "format_translate": "Book",
    "json_count": '{"n": 7}',
    "json_city": '{"city": "Париж", "country": "Франция"}',
    "json_flag": '{"ok": true}',
}

assert 20 <= len(TASK_CASES) <= 30, f"задач в блоке 2 всего {len(TASK_CASES)}"
assert len(ANSWERS) == len(TASK_CASES), "список правдоподобных ответов разошёлся с задачами"
assert len({c.id for c in TASK_CASES}) == len(TASK_CASES), "идентификаторы задач повторяются"

for task in TASK_CASES:
    answer = ANSWERS[task.id]
    passed, reason = check_answer(task, answer)
    assert passed, f"задача {task.id}: ответ «{answer}» не засчитан ({reason})"
ok(f"все {len(TASK_CASES)} задач засчитывают правдоподобный ответ модели")

# Полный ответ вместо требуемого короткого обязан проваливаться: иначе блок
# перестанет ловить семплер, который договаривает лишнее
assert not check_answer(TASK_CASES[0], "Семнадцать умножить на двадцать четыре — это 408.")[0]
ok("развёрнутый ответ на задачу «только числом» не засчитывается")

assert {task.check for task in TASK_CASES} == \
    {CHECK_EXACT, CHECK_CONTAINS, CHECK_REGEX, CHECK_JSON}, \
    "в наборе обязаны быть представлены все способы проверки"
assert all(task.max_tokens > 0 for task in TASK_CASES), \
    "потолок ответа задан всегда (docs/00-determinism.md)"
ok("в наборе есть задачи всех четырёх способов проверки, у каждой задан потолок")


print("Разбор кода ответа движка")

assert http_status("HTTPError: 400 Client Error: Bad Request for url: ...") == 400
assert http_status("HTTPError: 500 Server Error: Internal Server Error") == 500
assert http_status("ConnectionError: обрыв") is None
assert http_status("") is None
ok("код ответа выделяется из текста ошибки, сетевые ошибки кодом не считаются")


print("Прогон на заглушке движка")


class FakeClient:
    """
    Движок-заглушка: отвечает по сценарию, заданному флагами

    Каждый флаг — это отдельная поломка сборки, ради которой тест и написан.
    """

    base_url = "http://фиктивный-движок/v1"

    def __init__(self, so_supported=True, template_ok=True, tools_ok=True,
                 seed_accepted=True, drift=False, cjk=False, wrong_tasks=(),
                 so_truncated=()):
        # Схемы, ответ по которым обрывается на потолке токенов: так ведёт
        # себя модель, ушедшая под грамматикой в бесконечный повтор
        self.so_truncated = set(so_truncated)
        self.so_supported = so_supported
        self.template_ok = template_ok
        self.tools_ok = tools_ok
        self.seed_accepted = seed_accepted
        self.drift = drift
        self.cjk = cjk
        self.wrong_tasks = set(wrong_tasks)
        self.calls = []
        self._seen = {}

    def _result(self, text="", tool_calls=None, finish_reason=None):
        return StreamResult(
            total=0.1, ttft=0.05, prompt_tokens=50, completion_tokens=10,
            chunks=10, text=text, tool_calls=tool_calls or [],
            finish_reason=finish_reason,
            determinism_guaranteed=self.seed_accepted,
        )

    def chat(self, messages, options, label=""):
        content = messages[-1]["content"]
        self.calls.append((label, messages[0]["content"], options.max_tokens))

        if "response_format" in options.extra:
            if not self.so_supported:
                return StreamResult(
                    total=0.1, error="HTTPError: 400 Client Error: Bad Request")
            name = options.extra["response_format"]["json_schema"]["name"]
            fields = options.extra["response_format"]["json_schema"]["schema"]["properties"]
            body = json.dumps({key: f"текст {name}" for key in fields},
                              ensure_ascii=False)
            if name in self.so_truncated:
                # Оборванный JSON: закрывающей скобки нет, потому что модель
                # упёрлась в потолок, а не потому, что сборка сломана
                return self._result(body[: len(body) // 2] + " и так далее, пункт 47",
                                    finish_reason="length")
            return self._result(body)

        if "tools" in options.extra:
            if not self.tools_ok:
                # Модель написала про погоду словами вместо вызова инструмента
                return self._result("Сейчас в Казани около нуля градусов.")
            return self._result("", [{"id": "1", "name": TOOL_NAME,
                                      "arguments": '{"city":"Казань","units":"celsius"}'}])

        if any(message["role"] == "system" for message in messages):
            if not self.template_ok:
                return StreamResult(
                    total=0.1,
                    error="HTTPError: 500 Server Error: System message must be at the beginning")
            return self._result("Париж")

        for prompt in LANGUAGE_PROMPTS:
            if content.endswith(prompt):
                return self._result(BROKEN if self.cjk else RUSSIAN)

        for index, prompt in enumerate(REPEAT_PROMPTS, start=1):
            if content.endswith(prompt):
                seen = self._seen.get(index, 0) + 1
                self._seen[index] = seen
                # Расхождение внутри тройки — это ровно то, что ловит блок 4
                suffix = f" вариант {seen}" if self.drift else ""
                return self._result(f"Ответ на промпт {index}." + suffix)

        for task in TASK_CASES:
            if content.endswith(task.prompt):
                if task.id in self.wrong_tasks:
                    return self._result("не знаю")
                return self._result(ANSWERS[task.id])

        raise AssertionError(f"заглушка не узнала промпт: {content[:80]!r}")

    def close(self):
        pass


def run_fake(**flags):
    """Полный прогон теста на заглушке с заданными поломками"""
    client = FakeClient(**flags)
    so_client = FakeClient(**flags)
    tester = QualityTester("", "", client=client, so_client=so_client)
    return tester.run("прогон-1"), client, so_client


healthy, client, so_client = run_fake()
assert healthy.available and not healthy.error
assert healthy.score == 100.0, healthy.score
for block_id in (BLOCK_SO, BLOCK_TASKS, BLOCK_LANGUAGE, BLOCK_REPEAT):
    assert healthy.share(block_id) == 100.0, (block_id, healthy.share(block_id))
expected_requests = (len(TASK_CASES) * 2 + len(LANGUAGE_PROMPTS)
                     + len(REPEAT_PROMPTS) * REPEAT_RUNS)
assert len(client.calls) == expected_requests, len(client.calls)
assert len(so_client.calls) == len(TEST_CASES) * SO_REPEATS + 2 * SO_REPEATS, \
    len(so_client.calls)
ok(f"исправная заглушка даёт 100% по всем четырём блокам "
   f"({len(client.calls) + len(so_client.calls)} запросов)")

repeat_markers = [call[1][:40] for call in client.calls
                  if call[0].startswith("качество, повторяемость")]
assert len(set(repeat_markers)) == len(REPEAT_PROMPTS), \
    "маркеров в блоке 4 обязано быть ровно по числу промптов, а не по числу запросов"
ok(f"внутри тройки повторов маркер один: {len(repeat_markers)} запросов, "
   f"{len(set(repeat_markers))} маркеров")

task_markers = [call[1][:40] for call in client.calls
                if call[0].startswith("качество, задача")]
assert len(set(task_markers)) == len(task_markers), \
    "в блоке 2 маркер обязан быть уникальным в каждом запросе"
ok("в блоках 2 и 3 маркер уникален в каждом запросе")

again, _, _ = run_fake()
assert again.score == healthy.score, "тот же run_id обязан дать тот же процент"
assert [b.passed for b in again.blocks] == [b.passed for b in healthy.blocks]
ok("повторный прогон с тем же run_id дал тот же результат")


print("Независимость блоков")

broken, _, _ = run_fake(template_ok=False)
assert broken.share(BLOCK_SO) == 80.0, broken.share(BLOCK_SO)
assert broken.share(BLOCK_TASKS) == 100.0
assert broken.share(BLOCK_LANGUAGE) == 100.0
assert broken.share(BLOCK_REPEAT) == 100.0
assert broken.score == 95.0, broken.score
ok(f"сломанный шаблон роняет блок 1 до {broken.share(BLOCK_SO):.0f}% "
   "и не трогает остальные")

no_tools, _, _ = run_fake(tools_ok=False)
assert no_tools.share(BLOCK_SO) == 80.0, no_tools.share(BLOCK_SO)
assert no_tools.share(BLOCK_TASKS) == 100.0
ok("ответ текстом вместо вызова инструмента роняет только блок 1")

drifted, _, _ = run_fake(drift=True)
assert drifted.share(BLOCK_REPEAT) == 0.0, drifted.share(BLOCK_REPEAT)
assert drifted.share(BLOCK_SO) == 100.0 and drifted.share(BLOCK_TASKS) == 100.0
assert drifted.score == 75.0, drifted.score
ok("расхождение ответов роняет блок 4 до нуля, остальные блоки целы")

garbled, _, _ = run_fake(cjk=True)
assert garbled.share(BLOCK_LANGUAGE) == 0.0
assert garbled.share(BLOCK_TASKS) == 100.0
ok("сваливание в иероглифы роняет только блок 3")

failing = ("arith_mul", "letter_room", "format_paris")
partial, _, _ = run_fake(wrong_tasks=failing)
expected_share = 100.0 * (len(TASK_CASES) - len(failing)) / len(TASK_CASES)
assert abs(partial.share(BLOCK_TASKS) - expected_share) < 1e-9, partial.share(BLOCK_TASKS)
block = partial.block(BLOCK_TASKS)
assert {c.case_id for c in block.failures} == set(failing), \
    "в деталях обязаны быть именно провалившиеся задачи"
assert all(c.answer for c in block.failures), "ответ модели обязан дойти до деталей"
ok(f"три провалённые задачи из {len(TASK_CASES)} дают "
   f"{partial.share(BLOCK_TASKS):.0f}%, и все три названы в деталях")


print("Пропуск блоков вместо нуля")

no_so, _, _ = run_fake(so_supported=False)
assert no_so.block(BLOCK_SO).status == STATUS_SKIPPED
assert no_so.share(BLOCK_SO) is None, "движок без SO даёт пропуск, а не ноль"
assert no_so.share(BLOCK_TASKS) == 100.0
assert no_so.score == 100.0, \
    f"пропущенный блок не должен входить в среднее: {no_so.score}"
# Шаблон и инструменты проверены всё равно: без них пропало бы главное,
# ради чего блок написан
assert len(no_so.block(BLOCK_SO).cases) == len(TEST_CASES) * SO_REPEATS + 2 * SO_REPEATS
ok("движок без Structured Output: блок 1 пропущен, шаблон и инструменты "
   "всё равно проверены, среднее не занижено")

# Обрыв ответа по потолку токенов — не поломка сборки, а исчерпанный бюджет.
# Ровно на этом тест однажды и соврал: Qwen3.8 под грамматикой ушёл в повтор,
# JSON остался недописанным, и блок показал 90% там, где сборка была цела
truncated, _, _ = run_fake(so_truncated=("SummarySchema",))
so_block = truncated.block(BLOCK_SO)
cut = [case for case in so_block.cases if case.inconclusive]
assert len(cut) == SO_REPEATS,     f"обрыв обязан быть отмечен на каждом повторе схемы: {len(cut)}"
assert all("потолок" in case.reason for case in cut),     "причина обязана называть потолок, иначе её не отличить от поломки шаблона"
assert truncated.share(BLOCK_SO) == 100.0,     (f"не состоявшаяся проверка не идёт ни в числитель, ни в знаменатель: "
     f"{truncated.share(BLOCK_SO)}")
assert truncated.score == 100.0, truncated.score
assert len(so_block.cases) > len(so_block.conclusive),     "оборванные проверки обязаны остаться в деталях: молча исчезнув, они "    "читались бы как пройденные"
assert all(case in so_block.failures for case in cut),     "человеку их надо показать: доля не пострадала, но проверки не было"
ok(f"ответ, упёршийся в потолок: {len(cut)} проверки не состоялись, доля блока "
   f"осталась 100% и посчитана по {so_block.total} состоявшимся")

# Тот же обрыв не должен маскировать настоящую поломку соседней схемы
mixed, _, _ = run_fake(so_truncated=("SummarySchema",), template_ok=False)
assert mixed.share(BLOCK_SO) is not None and mixed.share(BLOCK_SO) < 100.0,     "поломка шаблона обязана быть видна и при оборванной схеме рядом"
ok("обрыв по потолку не прячет поломку шаблона чата в том же блоке")

# Причина отказа схемы обязана называть суть, а не считать ошибки
broken, reason = json_by_schema('{"summary": "оборвался на полусло', SummarySchema)
assert not broken
assert "EOF" in reason or "Invalid JSON" in reason, reason
assert "1 validation error" not in reason,     "счётчик ошибок вместо причины — это то, что уже стояло в отчёте"
missing, reason_missing = json_by_schema('{"summary": "есть"}', SummarySchema)
assert not missing
assert "action_items" in reason_missing, reason_missing
assert reason_missing != reason,     "недописанный JSON и недостающее поле — разные поломки и чинятся по-разному"
ok("причина отказа схемы различает оборванный JSON и недостающее поле")

# Обрезка ответа для деталей: хвост важнее середины
long_answer = "начало " + "х" * 500 + " хвост-с-поломкой"
short = shorten(long_answer)
assert len(short) <= ANSWER_LIMIT + 8, len(short)
assert short.startswith("начало"), short[:20]
assert short.endswith("хвост-с-поломкой"), short[-20:]
assert shorten("коротко") == "коротко", "короткий ответ обрезать нечем"
ok("ответ в деталях сохраняет и начало, и хвост: повтор виден только с конца")


no_seed, _, _ = run_fake(seed_accepted=False)
assert no_seed.block(BLOCK_REPEAT).status == STATUS_SKIPPED
assert no_seed.share(BLOCK_REPEAT) is None, "движок без seed даёт пропуск, а не ноль"
assert not no_seed.determinism_guaranteed, "отказ от seed обязан дойти до результата"
assert no_seed.share(BLOCK_TASKS) == 100.0, "остальные блоки обязаны остаться валидными"
assert no_seed.score == 100.0, no_seed.score
ok("движок без seed: блок 4 пропущен, остальные блоки дают валидный результат")


print("Обрыв связи")


class DeadClient(FakeClient):
    """Движок, замолчавший на первом же запросе блока задач"""

    def chat(self, messages, options, label=""):
        if label.startswith("качество, задача"):
            return StreamResult(total=1.0, error="ConnectionError: обрыв",
                                network_error=True)
        return super().chat(messages, options, label)


dead = DeadClient()
lost = QualityTester("", "", client=dead, so_client=FakeClient()).run("прогон-1")
assert not lost.available and lost.error, "обрыв обязан пометить результат недоступным"
assert lost.block(BLOCK_TASKS).status == STATUS_FAILED
assert lost.block(BLOCK_LANGUAGE) is None, \
    "после обрыва остальные блоки не гоняются: они только повторили бы обрыв"
assert lost.share(BLOCK_SO) == 100.0, "успевший пройти блок обязан сохранить результат"
ok(f"обрыв связи прерывает тест целиком: {lost.error}")


print("Детали результата")

details = block_details(healthy)
assert [block["id"] for block in details] == \
    [BLOCK_SO, BLOCK_TASKS, BLOCK_LANGUAGE, BLOCK_REPEAT]
assert all(block["status"] == STATUS_OK for block in details)
assert sum(len(block["cases"]) for block in details) == \
    len(client.calls) - len(REPEAT_PROMPTS) * (REPEAT_RUNS - 1) + len(so_client.calls), \
    "в деталях обязана быть строка на каждую проверку (тройка повторов — одна)"
assert all(case["category"] for block in details for case in block["cases"])
ok(f"детали разложены по {len(details)} блокам, у каждой проверки есть категория")


print("Проверки, встроенные в набор данных")

assert len(SYSTEM_NOT_FIRST_MESSAGES) >= 3
assert SYSTEM_NOT_FIRST_MESSAGES[0]["role"] != "system", \
    "смысл сценария в том, что system стоит не первым"
assert any(m["role"] == "system" for m in SYSTEM_NOT_FIRST_MESSAGES)
ok("сценарий блока 1 действительно ставит system не в начало списка")

passed, reason = json_by_schema('{"city":"Казань","units":"celsius"}', WeatherArguments)
assert passed, reason
assert json_by_schema('{"units":"celsius"}', WeatherArguments)[0] is False, \
    "обязательный аргумент инструмента обязан проверяться"
assert json_by_schema('{"city":"Казань"}', WeatherArguments)[0], \
    "необязательный аргумент требовать нельзя: это проверка сборки, а не покладистости"
ok("аргументы инструмента проверяются схемой: город обязателен, единицы нет")


print()
print(f"Все проверки пройдены: {checks}")
