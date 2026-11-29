"""
Базовая модель по имени сборки: «unsloth/Qwen3.8-27B-NVFP4» → «Qwen3.8-27B»

Справочник моделей хранит то, что назвал движок, — а имя движку дал тот, кто
выкладывал веса. Одна и та же модель лежит там столько раз, сколько нашлось
издателей и форматов: `unsloth/Qwen3.6-27B-NVFP4`, `nvidia/Qwen3.6-27B-NVFP4`
и `g0chu/Qwen3.6-27B-NVFP4-gguf` — три записи и одни веса.

Здесь из имени сборки достаётся имя базовой модели. Это подсказка человеку,
а не истина: имя без размера («Qwen3.8-Flash-Next») уверенным не считается,
и такую запись классифицирует владелец стенда.

Зеркало `benchmark/services/base_models.py` на портале — как `slugs.py` там же
зеркалит `benchmarkSlug.js`. Правило одно, реализации две, и разъехаться им
нельзя: таблица входов в `scripts/check_base_model_math.py` дословно повторяет
`tests/test_base_models.py::GUESSES` портала.

Модуль чистый: только `re` из стандартной библиотеки. Ни sqlite, ни Qt, ни сети —
эвристика живёт рядом со справочниками, но ничего о них не знает.
"""

import re

# Формат весов и квантование: то, чем сборки одной и той же модели отличаются
QUANT = re.compile(
    r"(?:^|[-_.])(?:"
    r"nvfp4|fp4|fp8|bf16|f16|fp16|int8|int4|"
    r"gguf|awq|gptq|exl2|exl3|mlx|"
    # «UD» — unsloth dynamic, приставка к кванту: «UD-Q3_K_XL», «UD-IQ2_M».
    # Сама по себе размера не несёт и к базовой модели не относится
    r"ud|"
    r"q\d(?:_[0-9kmsxl]+)*|iq\d(?:_[a-z0-9]+)*|"
    r"[0-9]+bit|w\d+a\d+"
    r")(?=$|[-_.])",
    re.I,
)

# Размер модели: «27B», «120b», «3.5B». По нему тег Ollama с размером отличается
# от тега с форматом весов, и по нему же судят, уверенно ли угадана базовая модель
SIZE = re.compile(r"\d+(?:\.\d+)?[bm](?=$|[-_.])", re.I)


def guess_base_model(name):
    """«unsloth/Qwen3.8-27B-NVFP4» → «Qwen3.8-27B». Регистр имени сохраняется."""
    text = str(name or "").strip().split("/")[-1]  # издатель к базовой не относится
    if ":" in text:
        head, tag = text.split(":", 1)
        # «qwen3.5:35b» — размер, часть имени; «…-GGUF:F16» — формат весов
        text = f"{head}-{tag}" if SIZE.fullmatch(tag) else head
    previous = None
    while previous != text:  # суффиксов бывает несколько: «-NVFP4-gguf»
        previous = text
        text = QUANT.sub("", text).strip("-_. ")
    return text


def is_confident(base):
    """Уверенное угадывание — то, где в имени остался размер модели."""
    return bool(SIZE.search(str(base or "")))


def base_key(name):
    """Ключ сравнения: регистр и разделители не должны плодить базовые модели."""
    return re.sub(r"[^a-z0-9.]+", "-", str(name or "").lower()).strip("-")


def pick_display(names):
    """Из написаний одной базовой модели выбирает то, где больше заглавных букв."""
    best = ""
    for name in names:
        if sum(character.isupper() for character in name) > sum(
            character.isupper() for character in best
        ):
            best = name
    return best or (names[0] if names else "")
