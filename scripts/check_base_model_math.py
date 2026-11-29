"""
Самопроверка разбора имён моделей — без сети и без базы

Проверяется правило, по которому имя сборки сводится к базовой модели:
«unsloth/Qwen3.8-27B-NVFP4» — это веса «Qwen3.8-27B», и группировать замеры
надо по вторым, иначе одна модель занимает в списке столько строк, сколько
нашлось издателей и форматов весов.

Таблица входов `GUESSES` дословно повторяет
`benchmark/tests/test_base_models.py::GUESSES` на портале: правило одно,
реализации две, и разъехаться им нельзя. Правя одну, править и вторую —
и таблицу заодно.

Имена в таблице — не выдумка: это весь справочник моделей портала
на 29.08.2026 плюс две строки из живой базы стенда. Сводятся они
к одиннадцати базовым моделям.

    .venv/Scripts/python.exe scripts/check_base_model_math.py
"""

import sys
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from storage.base_models import (  # noqa: E402
    base_key,
    guess_base_model,
    is_confident,
    pick_display,
)

checks = 0
failures = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


def fail(message: str):
    """Отмечает провал, не останавливая остальные проверки"""
    global failures
    failures += 1
    print(f"  ОШИБКА  {message}")


# Таблица входов дословно повторяет портальную (`GUESSES` в
# `benchmark/tests/test_base_models.py`). Третья колонка — уверенно ли угадано
GUESSES = [
    ("unsloth/Qwen3.6-27B-NVFP4", "Qwen3.6-27B", True),
    ("nvidia/Qwen3.6-27B-NVFP4", "Qwen3.6-27B", True),
    ("g0chu/Qwen3.6-27B-NVFP4-gguf", "Qwen3.6-27B", True),
    ("AxionML/Qwen3.5-9B-NVFP4", "Qwen3.5-9B", True),
    ("lovedheart/Qwen3.5-9B-FP8", "Qwen3.5-9B", True),
    ("Qwen/Qwen3.5-9B", "Qwen3.5-9B", True),
    ("Qwen/Qwen3-4B-Instruct-2507", "Qwen3-4B-Instruct-2507", True),
    ("unsloth/Qwen3-4B-Instruct-2507-GGUF:F16", "Qwen3-4B-Instruct-2507", True),
    ("Qwen/Qwen3-30B-A3B-Instruct-2507-FP8", "Qwen3-30B-A3B-Instruct-2507", True),
    ("ggml-org/gpt-oss-120b-GGUF", "gpt-oss-120b", True),
    ("openai/gpt-oss-20b", "gpt-oss-20b", True),
    ("unsloth/gpt-oss-20b", "gpt-oss-20b", True),
    ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B", True),
    ("unsloth/Qwen3.8-27B-NVFP4", "Qwen3.8-27B", True),
    ("qwen3.5:35b", "qwen3.5-35b", True),
    ("qwen3.5-4b", "qwen3.5-4b", True),
    ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B", True),
    ("nvidia/Qwen3.6-35B-A3B-NVFP4", "Qwen3.6-35B-A3B", True),
    # Тег Ollama и «UD» — приставка к кванту, а не часть имени модели:
    # обе строки взяты из живой базы стенда
    ("unsloth/Qwen3.8-27B-GGUF:UD-Q8_K_XL", "Qwen3.8-27B", True),
    ("Qwen3.8-Flash-Next-UD-Q3_K_XL", "Qwen3.8-Flash-Next", False),
    # Размера в имени нет — угадать нечего, решает человек
    ("Qwen3.8-Flash-Next", "Qwen3.8-Flash-Next", False),
    ("", "", False),
]


print("Имя сборки сводится к базовой модели")

for raw, expected, confident in GUESSES:
    guess = guess_base_model(raw)
    if guess != expected:
        fail(f"«{raw}» → «{guess}», ожидалось «{expected}»")
    elif is_confident(guess) is not confident:
        fail(f"«{raw}»: уверенность {is_confident(guess)}, ожидалась {confident}")
    else:
        ok(f"«{raw or '(пусто)'}» → «{guess or '(пусто)'}»"
           f"{'' if confident else ' (решает человек)'}")


print("\nВесь накопленный справочник — одиннадцать базовых моделей")

keys = {base_key(guess_base_model(raw)) for raw, _, _ in GUESSES if raw}
names = [raw for raw, _, _ in GUESSES if raw]
if len(keys) == 11:
    ok(f"имён в таблице {len(names)}, базовых моделей — {len(keys)}")
else:
    fail(f"базовых моделей вышло {len(keys)}, ожидалось 11: {sorted(keys)}")


print("\nКлюч сравнения не зависит от регистра и разделителей")

# «qwen3.5-4b» от Ollama и «Qwen/Qwen3.5-4B» с HuggingFace — одна базовая модель.
# Различай их ключ — в справочнике завелись бы две записи на одни веса
if base_key("Qwen3.5-4B") == base_key("qwen3.5-4b") == "qwen3.5-4b":
    ok("«Qwen3.5-4B» и «qwen3.5-4b» дают один ключ")
else:
    fail(f"ключи разошлись: {base_key('Qwen3.5-4B')} и {base_key('qwen3.5-4b')}")

if base_key("Qwen3.6-35B-A3B") == "qwen3.6-35b-a3b":
    ok("точка версии в ключе сохраняется: 3.5 и 3.6 — разные модели")
else:
    fail(f"точка версии потеряна: {base_key('Qwen3.6-35B-A3B')}")


print("\nНаписание выбирается по заглавным буквам")

# Ollama пишет имя строчными, автор модели — как задумано. В справочник и на
# страницу витрины должно попасть второе
if pick_display(["qwen3.5-35b", "Qwen3.5-35B"]) == "Qwen3.5-35B":
    ok("из двух написаний выбрано «Qwen3.5-35B»")
else:
    fail(f"выбрано «{pick_display(['qwen3.5-35b', 'Qwen3.5-35B'])}»")

if pick_display(["gpt-oss-20b"]) == "gpt-oss-20b":
    ok("единственное написание остаётся как есть, даже без заглавных")
else:
    fail(f"единственное написание испорчено: «{pick_display(['gpt-oss-20b'])}»")

if pick_display([]) == "":
    ok("пустой список даёт пустую строку, а не отказ")
else:
    fail(f"пустой список дал «{pick_display([])}»")


print("\nПорядок снятия суффиксов")

# Суффиксов бывает несколько подряд, и снимаются они все: «-NVFP4-gguf» —
# это формат весов дважды, а не часть имени модели
if guess_base_model("g0chu/Qwen3.6-27B-NVFP4-gguf") == "Qwen3.6-27B":
    ok("два суффикса подряд снимаются оба")
else:
    fail("двойной суффикс снят не полностью")

# Тег Ollama значит разное: размер модели — часть имени, формат весов — нет
if (guess_base_model("qwen3.5:35b") == "qwen3.5-35b"
        and guess_base_model("unsloth/Qwen3-4B-Instruct-2507-GGUF:F16")
        == "Qwen3-4B-Instruct-2507"):
    ok("тег Ollama: размер остаётся, формат весов отбрасывается")
else:
    fail("тег Ollama разобран неверно")

# Размер и вариант модели — не квантование: «A3B» и «Instruct-2507» остаются
if guess_base_model("Qwen/Qwen3-30B-A3B-Instruct-2507-FP8") == "Qwen3-30B-A3B-Instruct-2507":
    ok("вариант модели и число активных параметров сохранены")
else:
    fail("вариант модели срезан вместе с квантованием")


print(f"\nПроверок: {checks}, ошибок: {failures}")
sys.exit(1 if failures else 0)
