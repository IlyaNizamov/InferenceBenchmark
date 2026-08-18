"""
Исправность сборки: четыре независимых блока машинных проверок

Тест отвечает на вопрос «не сломана ли эта сборка», а не «хороша ли эта
модель». Веса у Qwen3.8-27B на vLLM и на llama.cpp одни и те же, и умнее
на одном движке она не станет. Различаются квантизация, шаблон чата, семплер
и спекулятивное декодирование — и ломаются они незаметно: движок отвечает
200, ответы выглядят правдоподобно, а согласованность с форматом или языком
уже потеряна. Сравнивать этим тестом модели между собой нельзя: он покажет
размер модели, а не состояние сборки.

Показательный случай: шаблон Qwen3.8 бросал
`raise_exception('System message must be at the beginning')` на любом
system-сообщении не в начале списка. Модель исправна, веса исправны, сборка
нерабочая — Claude Code получал 500 на каждом втором запросе. Однократный
запрос «привет» этого не показывал. Ровно этот сценарий и стоит в блоке 1.

Блоки независимы: поломка одного не влияет на остальные, и по проценту
видно, что именно сломалось. Поэтому у них разные исходы, а не общий:
движок без Structured Output даёт по блоку 1 `skipped`, а не ноль, и
движок, отклонивший `seed`, даёт `skipped` по блоку повторяемости —
молча деградировать нельзя (`docs/00-determinism.md`).

Блок 4 — единственное место в проекте, где анти-кэш-маркер внутри серии
повторов одинаковый. Там кэш не мешает, а помогает: три запроса обязаны
пройти по одному и тому же пути, и разойтись они могут только из-за
батчинга или спекуляции. Между разными промптами маркер, как и везде,
разный.
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from core.haystack import normalize
from core.prefill import anti_cache_marker
from core.prompts import TEST_CASES
from core.quality_cases import (
    CHECK_CONTAINS,
    CHECK_EXACT,
    CHECK_JSON,
    CHECK_REGEX,
    LANGUAGE_MAX_TOKENS,
    LANGUAGE_PROMPTS,
    MIN_CYRILLIC_SHARE,
    QualityCase,
    REPEAT_MAX_TOKENS,
    REPEAT_PROMPTS,
    REPEAT_RUNS,
    SO_MAX_TOKENS,
    SO_REPEATS,
    SO_SCHEMAS,
    SYSTEM_NOT_FIRST_EXPECTED,
    SYSTEM_NOT_FIRST_MESSAGES,
    TASK_CASES,
    TOOL_MAX_TOKENS,
    TOOL_NAME,
    TOOL_PROMPT,
    WEATHER_TOOL,
    WeatherArguments,
)
from core.sampling import SamplingProfile
from core.streaming import StreamClient, StreamOptions, StreamResult

logger = logging.getLogger(__name__)


# Идентификаторы блоков. Порядок фиксирован: из номера блока собирается
# анти-кэш-маркер, и прогон с тем же `run_id` обязан повториться байт в байт
BLOCK_SO = "so"
BLOCK_TASKS = "tasks"
BLOCK_LANGUAGE = "language"
BLOCK_REPEAT = "repeat"

BLOCK_TITLES: Dict[str, str] = {
    BLOCK_SO: "Structured Output, шаблон чата и вызов инструментов",
    BLOCK_TASKS: "Задачи с проверяемым ответом",
    BLOCK_LANGUAGE: "Языковая целостность",
    BLOCK_REPEAT: "Повторяемость",
}

BLOCK_ORDER: Tuple[str, ...] = (BLOCK_SO, BLOCK_TASKS, BLOCK_LANGUAGE, BLOCK_REPEAT)

# Номер блока в анти-кэш-маркере. Сотнями, чтобы номер задачи внутри блока
# приписывался младшими разрядами и маркеры не сталкивались между блоками
BLOCK_POINTS: Dict[str, int] = {
    BLOCK_SO: 1000,
    BLOCK_TASKS: 2000,
    BLOCK_LANGUAGE: 3000,
    BLOCK_REPEAT: 4000,
}

# Статусы блока. Значения совпадают со статусами реестра намеренно, но
# импортировать реестр отсюда нельзя: это он импортирует этот модуль
STATUS_OK = "ok"
STATUS_SKIPPED = "skipped"
STATUS_FAILED = "failed"

# Коды, по которым отказ движка читается как «Structured Output не поддержан»,
# а не как поломка сборки. Пятисотые сюда не входят: 500 на грамматике —
# это ровно та поломка, которую тест обязан поймать
UNSUPPORTED_CODES = (400, 404, 405, 422, 501)

# Ответ в деталях обрезается: разбирать провал по нему нужно, а хранить
# перевод письма целиком в JSON результата — нет
ANSWER_LIMIT = 300


def shorten(text: str, limit: int = ANSWER_LIMIT) -> str:
    """
    Ответ до предела: начало и конец, а середина выброшена

    Обрезка только с начала прячет ровно то место, где провал и виден.
    Оборванный по потолку JSON и уход модели в бесконечный повтор опознаются
    по хвосту: голова у них выглядит совершенно здоровой. Наступали на это
    на замере Qwen3.8 — в отчёте лежало безупречное начало саммари, а того,
    что дальше идут полтораста повторяющихся пунктов списка, видно не было.
    """
    body = (text or "").strip()
    if len(body) <= limit:
        return body
    # Хвост короче головы: причина обычно в последних символах, но и контекст
    # начала нужен, иначе непонятно, о каком ответе речь
    head = (limit * 2) // 3
    tail = limit - head
    return f"{body[:head]} […] {body[-tail:]}"


# Диапазоны символов для разбора алфавита ответа
_CYRILLIC = ((0x0400, 0x04FF), (0x0500, 0x052F))
_LATIN = ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F))
# Иероглифы, кана и хангыль: битая квантизация сваливается именно в них
_CJK = ((0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF),
        (0xAC00, 0xD7AF), (0xF900, 0xFAFF))


def block_marker(run_id: str, block: str, case_index: int,
                 repeat_index: int) -> str:
    """
    Анти-кэш-маркер запроса

    Номер блока входит в номер точки, поэтому маркеры разных блоков не
    совпадают даже при одинаковых номерах задач. Для блока повторяемости
    вызывающий передаёт один и тот же `repeat_index` на всю тройку —
    там одинаковый префикс нужен по методике.
    """
    return anti_cache_marker(run_id, BLOCK_POINTS[block] + case_index, repeat_index)


def http_status(error: str) -> Optional[int]:
    """Код ответа из текста ошибки; None — ошибка не про HTTP"""
    match = re.search(r"HTTPError:\s*(\d{3})", error or "")
    return int(match.group(1)) if match else None


def strip_code_fence(text: str) -> str:
    """
    Снимает обрамление ```json ... ``` вокруг ответа

    Обрамление — способ подачи, а не содержание: llama.cpp в режиме
    `json_object` возвращает JSON именно так. Дальше этого снисхождение
    не идёт — текст пояснения вокруг JSON засчитывается за невыполненное
    ограничение, потому что ограничение просили выполнить.
    """
    stripped = (text or "").strip()
    if not stripped.startswith("```"):
        return stripped
    body = stripped[3:]
    newline = body.find("\n")
    if newline != -1:
        # Первая строка — это язык блока (```json), а не данные
        body = body[newline + 1:]
    if body.rstrip().endswith("```"):
        body = body.rstrip()[:-3]
    return body.strip()


def json_by_schema(text: str, schema) -> Tuple[bool, str]:
    """Разбор ответа как JSON и валидация по Pydantic-схеме"""
    payload = strip_code_fence(text)
    if not payload:
        return False, "пустой ответ"
    try:
        schema.model_validate_json(payload)
    except Exception as e:
        # Разбор и валидация различаются только текстом причины: и то и
        # другое означает, что ответ не выполнил заданный формат
        return False, f"{type(e).__name__}: {_validation_reason(e)}"
    return True, ""


def _validation_reason(error: Exception) -> str:
    """
    Внятная причина отказа схемы одной строкой

    Первая строка исключения pydantic — это «1 validation error for
    SummarySchema», то есть счётчик, а не причина; всё содержательное лежит
    во второй и третьей. Ровно на этом уже спотыкались: в отчёте стояло
    «1 validation error for SummarySchema», и по нему нельзя было отличить
    недостающее поле от оборванного на полуслове JSON — а это разные поломки
    и чинятся они в разных местах.
    """
    errors = getattr(error, "errors", None)
    if callable(errors):
        try:
            first = errors()[0]
        except (IndexError, TypeError, ValueError):
            first = None
        if first:
            where = ".".join(str(part) for part in first.get("loc") or ())
            message = str(first.get("msg") or "").strip()
            return f"{where}: {message}" if where else message

    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    # Первая строка — счётчик ошибок, вторая и дальше — сама причина
    return " ".join(lines[1:3]) if len(lines) > 1 else (lines[0] if lines else "")


def check_answer(case: QualityCase, answer: str) -> Tuple[bool, str]:
    """
    Машинная проверка ответа по способу, заданному в задаче

    Нормализация одна на весь проект (`core.haystack.normalize`): обрезка
    пробелов, единый регистр, типографские кавычки и тире к простым,
    схлопывание пробелов. Второй нормализации быть не должно — разойдясь,
    они дали бы разные вердикты на одном и том же ответе.
    """
    if case.check == CHECK_JSON:
        return json_by_schema(answer, case.expected)

    text = normalize(answer)
    if not text:
        return False, "пустой ответ"

    if case.check == CHECK_EXACT:
        expected = normalize(str(case.expected))
        return (text == expected), ("" if text == expected else f"ожидалось «{case.expected}»")

    if case.check == CHECK_CONTAINS:
        expected = normalize(str(case.expected))
        return (expected in text), ("" if expected in text else f"нет вхождения «{case.expected}»")

    if case.check == CHECK_REGEX:
        found = re.search(str(case.expected), text) is not None
        return found, ("" if found else f"не совпало с /{case.expected}/")

    # Способ проверки, которого нет: это ошибка в наборе задач, и молча
    # засчитывать такую задачу нельзя
    return False, f"неизвестный способ проверки «{case.check}»"


def _in_ranges(code: int, ranges) -> bool:
    """Попадает ли код символа в один из диапазонов"""
    return any(low <= code <= high for low, high in ranges)


def alphabet_shares(text: str) -> Dict[str, float]:
    """
    Доли символов по классам: кириллица, латиница, CJK, прочее

    Пробелы не считаются: их доля зависит от длины слов и к алфавиту
    отношения не имеет. Знаки препинания и цифры попадают в «прочее» —
    в исправном ответе их немного, и порог по ним не ставится.
    """
    counts = {"cyrillic": 0, "latin": 0, "cjk": 0, "other": 0}
    total = 0
    for char in text or "":
        if char.isspace():
            continue
        total += 1
        code = ord(char)
        if _in_ranges(code, _CYRILLIC):
            counts["cyrillic"] += 1
        elif _in_ranges(code, _LATIN):
            counts["latin"] += 1
        elif _in_ranges(code, _CJK):
            counts["cjk"] += 1
        else:
            counts["other"] += 1

    if not total:
        return {key: 0.0 for key in counts}
    return {key: value / total for key, value in counts.items()}


def language_ok(text: str) -> Tuple[bool, str, Dict[str, float]]:
    """
    Прошёл ли ответ проверку языковой целостности

    Порог по кириллице считается среди буквенных символов, а не среди всех:
    в деловом ответе цифры и знаки препинания занимают заметную долю, и
    единый порог по всей строке пришлось бы занижать до бессмысленного.
    Латиница разрешена — термины, названия систем и аббревиатуры пишутся ею
    и в исправном ответе.
    """
    shares = alphabet_shares(text)
    letters = shares["cyrillic"] + shares["latin"] + shares["cjk"]

    # Короткий ответ проверять нечем: в трёх словах доля любого алфавита
    # случайна, а пустой ответ прошёл бы порог просто потому, что делить нечего
    visible = len((text or "").replace(" ", ""))
    if visible < 40 or letters <= 0:
        return False, f"ответ слишком короткий для оценки алфавита ({visible} симв.)", shares

    if shares["cjk"] > 0:
        return False, f"в ответе {shares['cjk']:.1%} иероглифов", shares

    cyrillic = shares["cyrillic"] / letters
    if cyrillic < MIN_CYRILLIC_SHARE:
        return False, (f"кириллицы среди букв {cyrillic:.0%} при пороге "
                       f"{MIN_CYRILLIC_SHARE:.0%}"), shares
    return True, "", shares


def answers_match(answers: Sequence[str]) -> bool:
    """
    Совпали ли все ответы серии посимвольно

    Сравниваются ответы целиком, без нормализации: расхождение в регистре
    или в пробеле — это и есть то расхождение, которое ищет блок. Обрезаются
    только края: перевод строки в конце потока к содержанию не относится.
    """
    if len(answers) < 2:
        return False
    trimmed = [(answer or "").strip() for answer in answers]
    if not all(trimmed):
        return False
    return all(answer == trimmed[0] for answer in trimmed[1:])


@dataclass
class CaseOutcome:
    """Итог одной проверки: что спрашивали, что ответили, засчитано ли"""

    case_id: str
    category: str
    repeat: int
    passed: bool
    # Ответ обрезан: он нужен для разбора провала, а не целиком
    answer: str = ""
    reason: str = ""
    error: str = ""
    # Ответ упёрся в потолок токенов, и разобрать его было нечем. Это не
    # успех и не провал: проверка не состоялась, и в долю блока она не идёт
    inconclusive: bool = False


@dataclass
class BlockOutcome:
    """Итог блока: доля пройденных проверок и разбивка по ним"""

    id: str
    title: str
    status: str = STATUS_OK
    cases: List[CaseOutcome] = field(default_factory=list)
    # Почему блок пропущен или провален — текстом для пользователя
    reason: str = ""

    @property
    def conclusive(self) -> List[CaseOutcome]:
        """Проверки, по которым есть вердикт: остальные не состоялись"""
        return [case for case in self.cases if not case.inconclusive]

    @property
    def total(self) -> int:
        """Сколько проверок в блоке состоялось"""
        return len(self.conclusive)

    @property
    def passed(self) -> int:
        """Сколько из них засчитано"""
        return sum(1 for case in self.conclusive if case.passed)

    @property
    def share(self) -> Optional[float]:
        """
        Доля пройденных проверок в процентах

        None у пропущенного блока: ноль означал бы «всё провалено», а это
        разные вещи — движок без Structured Output не сломан, он просто
        другой (`docs/04-build-quality.md`).
        """
        if self.status == STATUS_SKIPPED or not self.conclusive:
            return None
        return 100.0 * self.passed / self.total

    @property
    def failures(self) -> List[CaseOutcome]:
        """
        Непройденные проверки: по одному проценту поломку не чинят

        Не состоявшиеся сюда входят намеренно: в долю блока они не идут,
        но человеку их надо показать — молча исчезнувшая проверка читается
        как пройденная, а она не пройдена, её просто нечем было судить.
        """
        return [case for case in self.cases if not case.passed]


@dataclass
class QualityResult:
    """Итог теста: четыре блока и сводная оценка исправности"""

    blocks: List[BlockOutcome] = field(default_factory=list)
    determinism_guaranteed: bool = True
    error: str = ""
    # False — движок перестал отвечать; пустые метрики тогда говорят о связи,
    # а не об исправности сборки
    available: bool = True

    def block(self, block_id: str) -> Optional[BlockOutcome]:
        """Блок по идентификатору или None, если он не выполнялся"""
        for block in self.blocks:
            if block.id == block_id:
                return block
        return None

    def share(self, block_id: str) -> Optional[float]:
        """Доля пройденных проверок блока в процентах"""
        block = self.block(block_id)
        return block.share if block else None

    @property
    def score(self) -> Optional[float]:
        """
        Исправность сборки: среднее по блокам с равным весом

        Пропущенный блок в среднее не входит. Иначе движок без Structured
        Output получал бы 75% при полностью исправной сборке, и число
        читалось бы как поломка.
        """
        shares = [block.share for block in self.blocks if block.share is not None]
        return sum(shares) / len(shares) if shares else None


class QualityTester:
    """Гоняет четыре блока проверок и собирает доли по каждому"""

    def __init__(self, base_url: str, model: str, api_key: str = "local",
                 timeout: float = 300.0, client: Optional[StreamClient] = None,
                 so_client: Optional[StreamClient] = None,
                 sampling: Optional[SamplingProfile] = None):
        """
        Args:
            client: клиент для блоков 2–4
            so_client: отдельный клиент для блока 1

        Клиента два не для скорости. `StreamClient` при отказе движка с кодом
        400 навсегда переходит на минимальное тело запроса — без `seed`.
        Движок, не понявший `response_format`, отвечает именно 400, и на общем
        клиенте блок 1 молча лишил бы блок 4 детерминизма: тот стал бы
        `skipped` из-за чужой поломки. Блоки обязаны быть независимы.
        """
        self.client = client or StreamClient(base_url, model, api_key, timeout,
                                             sampling=sampling)
        self.so_client = so_client or StreamClient(base_url, model, api_key, timeout,
                                                   sampling=sampling)
        self.base_url = getattr(self.client, "base_url", base_url)
        self._own_clients = client is None
        # Отказ движка от seed на клиенте блоков 2–4. Заводится здесь, а не
        # в `run`, чтобы блок можно было прогнать отдельно — так его гоняет
        # самопроверка методики
        self._determinism = True

    # --- Блок 1: Structured Output, шаблон чата, инструменты ----------------

    @staticmethod
    def response_format(schema) -> Dict:
        """
        Тело `response_format` для Pydantic-схемы

        Схема строится из той же модели, что и в замерах скорости: грамматика
        движка обязана принять ровно то, что принимает langchain, иначе тест
        мерил бы расхождение между двумя описаниями одной схемы.
        """
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "schema": schema.model_json_schema(),
                "strict": True,
            },
        }

    def _run_so(self, run_id: str, report: Callable[[str], None]) -> BlockOutcome:
        """Схемы, system не в начале списка и вызов инструмента"""
        block = BlockOutcome(id=BLOCK_SO, title=BLOCK_TITLES[BLOCK_SO])
        cases_by_name = {case.name: case for case in TEST_CASES}
        rejected = 0
        attempted = 0

        for index, (case_id, name, schema) in enumerate(SO_SCHEMAS, start=1):
            scenario = cases_by_name.get(name)
            if scenario is None:
                # Сценарий переименовали в `core/prompts.py`: молча пропустить
                # проверку нельзя, иначе блок тихо усохнет до двух пунктов
                block.cases.append(CaseOutcome(
                    case_id=case_id, category="Structured Output", repeat=1,
                    passed=False, reason=f"сценарий «{name}» не найден в TEST_CASES"))
                continue

            for repeat in range(1, SO_REPEATS + 1):
                marker = block_marker(run_id, BLOCK_SO, index, repeat)
                result = self.so_client.chat(
                    [{"role": "user", "content": marker + scenario.prompt}],
                    StreamOptions(max_tokens=SO_MAX_TOKENS,
                                  extra={"response_format": self.response_format(schema)}),
                    label=f"качество, SO «{name}» #{repeat}",
                )
                if result.network_error:
                    return self._network_failure(block, result)

                attempted += 1
                status = http_status(result.error)
                if status in UNSUPPORTED_CODES:
                    rejected += 1

                passed, reason = (False, result.error) if result.error else \
                    json_by_schema(result.text, schema)

                # Ответ, упёршийся в потолок, схеме не соответствует просто
                # потому, что не дописан: закрывающей скобки в нём нет и быть
                # не может. Это не поломка шаблона чата, а исчерпанный бюджет
                # токенов — чаще всего оттого, что модель ушла в повтор,
                # и такой вердикт обязан отличаться от «сборка сломана»
                inconclusive = bool(not passed and not result.error
                                    and result.truncated)
                if inconclusive:
                    reason = (f"ответ упёрся в потолок {SO_MAX_TOKENS} токенов "
                              f"и остался недописанным — проверять схему не на чем "
                              f"({reason})")

                block.cases.append(CaseOutcome(
                    case_id=case_id, category="Structured Output", repeat=repeat,
                    passed=passed, answer=shorten(result.text),
                    reason=reason, error=result.error,
                    inconclusive=inconclusive))

        # Движок без Structured Output — не сломанный движок. Отличить его от
        # поломки можно только по коду ответа: 400 на грамматике означает
        # «не умею», 500 — «умею, но падаю»
        if attempted and rejected == attempted:
            block.status = STATUS_SKIPPED
            block.reason = ("движок не принял response_format — Structured Output "
                            "не поддержан. Шаблон чата и вызов инструментов "
                            "проверены отдельно, их итог в деталях")
            report("Блок 1 пропущен: движок не поддерживает Structured Output. "
                   "Это не поломка сборки, а её свойство")

        # Обрыв по потолку в долю блока не идёт, и без этого сообщения он ушёл
        # бы в отчёт молча: доля осталась бы прежней, а чем она посчитана —
        # неизвестно. Сказать надо, потому что чинится это не в сборке
        cut = [case for case in block.cases if case.inconclusive]
        if cut:
            report(f"Блок 1: {len(cut)} из {len(block.cases)} ответов по схеме "
                   f"упёрлись в потолок {SO_MAX_TOKENS} токенов и в долю блока "
                   f"не вошли. Обычно это признак того, что модель ушла "
                   f"в повтор — смотрите хвост ответа в деталях прогона")

        template, lost = self._check_system_not_first(run_id, report)
        block.cases.extend(template)
        if lost is not None:
            return self._network_failure(block, lost)

        tools, lost = self._check_tool_call(run_id, report)
        block.cases.extend(tools)
        if lost is not None:
            return self._network_failure(block, lost)

        if block.status != STATUS_SKIPPED:
            report(f"Блок 1 (SO, шаблон, инструменты): {block.passed} из {block.total}")
        return block

    def _check_system_not_first(self, run_id: str, report: Callable[[str], None]
                                ) -> Tuple[List[CaseOutcome], Optional[StreamResult]]:
        """
        System-сообщение вторым в списке — та самая поломка шаблона

        Returns:
            (что успели проверить, оборвавший связь ответ или None). Обрыв
            связи прекращает серию целиком: остальные проверки только
            повторили бы его.
        """
        outcomes: List[CaseOutcome] = []
        for repeat in range(1, SO_REPEATS + 1):
            marker = block_marker(run_id, BLOCK_SO, 10, repeat)
            messages = [dict(message) for message in SYSTEM_NOT_FIRST_MESSAGES]
            messages[0]["content"] = marker + messages[0]["content"]

            result = self.so_client.chat(
                messages, StreamOptions(max_tokens=32),
                label=f"качество, system не в начале #{repeat}",
            )
            if result.network_error:
                return outcomes, result

            if result.error:
                passed, reason = False, result.error
                report(f"Шаблон чата не принял system не в начале списка: {result.error}. "
                       "Это ровно та поломка, ради которой блок и написан")
            else:
                expected = normalize(SYSTEM_NOT_FIRST_EXPECTED)
                passed = expected in normalize(result.text)
                reason = "" if passed else f"нет вхождения «{SYSTEM_NOT_FIRST_EXPECTED}»"

            outcomes.append(CaseOutcome(
                case_id="system_not_first", category="Шаблон чата", repeat=repeat,
                passed=passed, answer=shorten(result.text),
                reason=reason, error=result.error))
        return outcomes, None

    def _check_tool_call(self, run_id: str, report: Callable[[str], None]
                         ) -> Tuple[List[CaseOutcome], Optional[StreamResult]]:
        """Вызов инструмента: пришёл ли `tool_calls` и разбираются ли аргументы"""
        outcomes: List[CaseOutcome] = []
        for repeat in range(1, SO_REPEATS + 1):
            marker = block_marker(run_id, BLOCK_SO, 20, repeat)
            result = self.so_client.chat(
                [{"role": "user", "content": marker + TOOL_PROMPT}],
                StreamOptions(max_tokens=TOOL_MAX_TOKENS,
                              extra={"tools": [WEATHER_TOOL], "tool_choice": "auto"}),
                label=f"качество, вызов инструмента #{repeat}",
            )
            if result.network_error:
                return outcomes, result

            passed, reason, answer = self._tool_verdict(result)
            if not passed:
                report(f"Вызов инструмента не состоялся: {reason}")
            outcomes.append(CaseOutcome(
                case_id="tool_call", category="Вызов инструмента", repeat=repeat,
                passed=passed, answer=shorten(answer), reason=reason,
                error=result.error))
        return outcomes, None

    @staticmethod
    def _tool_verdict(result: StreamResult) -> Tuple[bool, str, str]:
        """Разбор ответа с инструментом: (засчитано, причина, что показать)"""
        if result.error:
            return False, result.error, ""
        if not result.tool_calls:
            # Модель написала про погоду текстом вместо вызова — для сборки
            # это поломка разбора инструментов, а не стиль ответа
            return False, "движок не прислал tool_calls", (result.text or "")

        call = result.tool_calls[0]
        shown = f"{call.get('name')}({call.get('arguments')})"
        if call.get("name") != TOOL_NAME:
            return False, f"вызван «{call.get('name')}» вместо «{TOOL_NAME}»", shown

        passed, reason = json_by_schema(call.get("arguments") or "", WeatherArguments)
        return passed, ("" if passed else f"аргументы не по схеме: {reason}"), shown

    # --- Блок 2: задачи с проверяемым ответом ------------------------------

    def _run_tasks(self, run_id: str, repeats: int,
                   report: Callable[[str], None]) -> BlockOutcome:
        """Каждая задача по два прогона, ответ проверяется машинно"""
        block = BlockOutcome(id=BLOCK_TASKS, title=BLOCK_TITLES[BLOCK_TASKS])

        for index, case in enumerate(TASK_CASES, start=1):
            for repeat in range(1, repeats + 1):
                marker = block_marker(run_id, BLOCK_TASKS, index, repeat)
                result = self.client.chat(
                    [{"role": "user", "content": marker + case.prompt}],
                    StreamOptions(max_tokens=case.max_tokens),
                    label=f"качество, задача {case.id} #{repeat}",
                )
                if result.network_error:
                    return self._network_failure(block, result)

                self._note_determinism(result)
                passed, reason = (False, result.error) if result.error else \
                    check_answer(case, result.text)
                block.cases.append(CaseOutcome(
                    case_id=case.id, category=case.category, repeat=repeat,
                    passed=passed, answer=shorten(result.text),
                    reason=reason, error=result.error))

        report(f"Блок 2 (задачи с ответом): {block.passed} из {block.total}")
        return block

    # --- Блок 3: языковая целостность --------------------------------------

    def _run_language(self, run_id: str,
                      report: Callable[[str], None]) -> BlockOutcome:
        """Доля символов по алфавитам на пяти русских промптах"""
        block = BlockOutcome(id=BLOCK_LANGUAGE, title=BLOCK_TITLES[BLOCK_LANGUAGE])

        for index, prompt in enumerate(LANGUAGE_PROMPTS, start=1):
            marker = block_marker(run_id, BLOCK_LANGUAGE, index, 1)
            result = self.client.chat(
                [{"role": "user", "content": marker + prompt}],
                StreamOptions(max_tokens=LANGUAGE_MAX_TOKENS),
                label=f"качество, язык #{index}",
            )
            if result.network_error:
                return self._network_failure(block, result)

            self._note_determinism(result)
            if result.error:
                passed, reason = False, result.error
            else:
                passed, reason, shares = language_ok(result.text)
                if passed:
                    reason = (f"кириллица {shares['cyrillic']:.0%}, "
                              f"латиница {shares['latin']:.0%}, CJK 0%")

            block.cases.append(CaseOutcome(
                case_id=f"language_{index}", category="Языковая целостность",
                repeat=1, passed=passed,
                answer=shorten(result.text),
                reason=reason, error=result.error))

        report(f"Блок 3 (языковая целостность): {block.passed} из {block.total}")
        return block

    # --- Блок 4: повторяемость ---------------------------------------------

    def _run_repeat(self, run_id: str, report: Callable[[str], None]) -> BlockOutcome:
        """Три одинаковых запроса подряд обязаны дать один и тот же ответ"""
        block = BlockOutcome(id=BLOCK_REPEAT, title=BLOCK_TITLES[BLOCK_REPEAT])
        determinism = True

        for index, prompt in enumerate(REPEAT_PROMPTS, start=1):
            # Маркер один на всю тройку: здесь кэш префикса не мешает, а
            # помогает воспроизвести условия. Уникальным он остаётся между
            # промптами — иначе второй промпт мерил бы кэш от первого
            marker = block_marker(run_id, BLOCK_REPEAT, index, 0)
            answers: List[str] = []
            error = ""

            for repeat in range(1, REPEAT_RUNS + 1):
                result = self.client.chat(
                    [{"role": "user", "content": marker + prompt}],
                    StreamOptions(max_tokens=REPEAT_MAX_TOKENS),
                    label=f"качество, повторяемость {index} #{repeat}",
                )
                if result.network_error:
                    return self._network_failure(block, result)

                self._note_determinism(result)
                determinism = determinism and result.determinism_guaranteed
                if result.error:
                    error = result.error
                    break
                answers.append(result.text or "")

            passed = not error and answers_match(answers)
            reason = error or ("" if passed else "ответы разошлись между прогонами")
            block.cases.append(CaseOutcome(
                case_id=f"repeat_{index}", category="Повторяемость", repeat=REPEAT_RUNS,
                passed=passed, answer=self._diff_hint(answers), reason=reason,
                error=error))

        if not determinism:
            # Молча деградировать нельзя: без seed расхождение ответов ничего
            # не говорит о батчинге, и ноль здесь был бы неправдой о сборке
            block.status = STATUS_SKIPPED
            block.reason = ("движок отклонил seed и запросы ушли без него: "
                            "повторяемость на таких условиях не проверяется")
            report("Блок 4 пропущен: движок не принял seed, "
                   "проверять повторяемость нечем")
        else:
            report(f"Блок 4 (повторяемость): {block.passed} из {block.total}")
        return block

    @staticmethod
    def _diff_hint(answers: Sequence[str]) -> str:
        """
        Где именно разошлись ответы

        Три ответа целиком в детали не кладутся: они длинные и почти
        одинаковые. Для разбора хватает первого расхождения — по нему видно,
        отличается ли ответ словом или уезжает целиком.
        """
        if not answers:
            return ""
        first = answers[0].strip()
        for other in answers[1:]:
            other = other.strip()
            if other == first:
                continue
            common = 0
            while (common < len(first) and common < len(other)
                   and first[common] == other[common]):
                common += 1
            return (f"разошлись с символа {common}: "
                    f"«{first[common:common + 60]}» против «{other[common:common + 60]}»")
        return shorten(first)

    # --- Общее -------------------------------------------------------------

    def _note_determinism(self, result: StreamResult):
        """Запоминает отказ движка от seed на общем клиенте блоков 2–4"""
        if not result.determinism_guaranteed:
            self._determinism = False

    @staticmethod
    def _network_failure(block: BlockOutcome, result: StreamResult) -> BlockOutcome:
        """Обрыв связи: серия прерывается целиком, а не подставляет нули"""
        block.status = STATUS_FAILED
        block.reason = f"движок перестал отвечать ({result.error})"
        logger.error("Тест исправности сборки прерван: %s", result.error)
        return block

    def run(self, run_id: str, task_repeats: int = 2,
            progress: Optional[Callable[[str], None]] = None) -> QualityResult:
        """
        Прогоняет четыре блока проверок

        Args:
            run_id: идентификатор прогона; из него собираются анти-кэш-маркеры
            task_repeats: прогонов на каждую задачу блока 2
            progress: колбэк для сообщений о ходе теста
        """
        def report(message: str):
            logger.info(message)
            if progress:
                progress(message)

        started = time.perf_counter()
        total_requests = (len(SO_SCHEMAS) * SO_REPEATS + 2 * SO_REPEATS
                          + len(TASK_CASES) * task_repeats
                          + len(LANGUAGE_PROMPTS)
                          + len(REPEAT_PROMPTS) * REPEAT_RUNS)
        report(
            f"Проверка исправности сборки: четыре блока, {total_requests} запросов. "
            "Тест отвечает на вопрос «не сломана ли сборка», а не «хороша ли модель» — "
            "сравнивать им разные модели нельзя"
        )

        result = QualityResult()
        for runner in (lambda: self._run_so(run_id, report),
                       lambda: self._run_tasks(run_id, task_repeats, report),
                       lambda: self._run_language(run_id, report),
                       lambda: self._run_repeat(run_id, report)):
            block = runner()
            result.blocks.append(block)
            if block.status == STATUS_FAILED:
                # Движок замолчал: остальные блоки только повторят обрыв
                result.available = False
                result.error = block.reason
                break

        result.determinism_guaranteed = self._determinism
        self._summarize(result, time.perf_counter() - started, report)
        return result

    @staticmethod
    def _summarize(result: QualityResult, elapsed: float,
                   report: Callable[[str], None]):
        """Сводка словами: по одному проценту поломку не чинят"""
        if result.score is None:
            report("Исправность сборки не оценена: ни один блок не дал данных")
            return

        parts = []
        for block in result.blocks:
            share = block.share
            parts.append(f"{block.title} — "
                         + ("пропущен" if share is None else f"{share:.0f}%"))
        report(f"Исправность сборки {result.score:.0f}%: " + "; ".join(parts)
               + f" (проверка заняла {elapsed:.0f} с)")

        for block in result.blocks:
            for case in block.failures:
                report(f"Не прошло: {case.case_id} ({case.category}) — "
                       f"{case.reason or 'без причины'}; ответ: "
                       f"«{case.answer[:120]}»")

    def close(self):
        """Закрывает HTTP-сессии, если клиенты создавали здесь"""
        if self._own_clients:
            self.client.close()
            self.so_client.close()


def block_details(result: QualityResult) -> List[Dict[str, object]]:
    """
    Разбивка по блокам и задачам для деталей результата

    В CSV этому места нет — там одна строка на прогон и пять процентов.
    Зато по разбивке видно, какая именно задача провалилась и что ответила
    модель: по одному проценту поломку не чинят.
    """
    return [
        {
            "id": block.id,
            "title": block.title,
            "status": block.status,
            "passed": block.passed,
            "total": block.total,
            "share": block.share,
            "reason": block.reason,
            "cases": [
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "repeat": case.repeat,
                    "passed": case.passed,
                    "answer": case.answer,
                    "reason": case.reason,
                }
                for case in block.cases
            ],
        }
        for block in result.blocks
    ]
