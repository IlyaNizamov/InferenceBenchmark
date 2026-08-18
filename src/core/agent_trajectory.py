"""
Агентская траектория: двадцать шесть ходов с растущей историей и инструментами

Однократный запрос не ловит то, что ломается в длинной агентской сессии:
вызов инструментов деградирует по мере роста истории, кэш префикса ведёт
себя не так, как на синтетическом повторе одного промпта, шаблон чата
разваливается на первом же `tool_result`, а время хода растёт — и это
пользователь чувствует напрямую.

Траектория фиксированная, и в этом вся суть. Модель не управляет ходом
теста: история каждого шага лежит константой в `core/trajectory_data.py`,
а реальный ответ модели используется только для вердикта. Ветвление по
ответу модели убило бы воспроизводимость — число ходов, длина контекста
и время стали бы разными от прогона к прогону, и сравнивать конфигурации
движка по таким числам нельзя.

LangGraph здесь избыточен: проход по заранее записанным шагам — это обычный
цикл. Держаться в стороне от langchain есть и техническая причина: при
разборе дельты langchain-openai теряет `cached_tokens`, а именно они и есть
самая ценная метрика теста.

Анти-кэш-маркер ставится один на весь прогон — в начало системного
сообщения. Внутри траектории он обязан быть одинаковым, иначе шаги перестали
бы делить общий префикс и мерить было бы нечего. Между прогонами он разный:
первый шаг обязан быть холодным, иначе `agent_cache_reuse` показала бы кэш
от предыдущего прогона, а не от текущей сессии.

Расхолодить весь промпт маркер при этом не может, и это надо знать, читая
метрику. Шаблон Qwen рендерит блок с описаниями инструментов **перед**
содержимым системного сообщения, поэтому первые две тысячи токенов остаются
общими у любых двух прогонов. На замере llama.cpp это видно прямо:
траектория, у которой каждый шаг нарочно расхоложен своим маркером, всё
равно даёт 1738 кэшированных токенов на каждом шаге (замер сделан на наборе
из шестнадцати схем; нынешний набор — рабочие схемы плюс приманки — даёт блок
заметно длиннее, и величина растёт вместе с ним). Нижняя граница
`agent_cache_reuse` — не ноль, а доля блока инструментов в длине истории:
на первых шагах это около половины, к концу сессии около тринадцатой части.
"""

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from core.haystack import normalize
from core.metrics import median
from core.prefill import anti_cache_marker
from core.sampling import SamplingProfile
from core.streaming import StreamClient, StreamOptions, StreamResult
from core.trajectory_data import (
    ARG_EXACT,
    ARG_PRESENT,
    ARG_REGEX,
    STEPS,
    TOOLS,
    ArgCheck,
    TrajectoryStep,
    required_arguments,
)

logger = logging.getLogger(__name__)


# Ответ в деталях обрезается: разбирать провал по нему нужно, а хранить
# аргументы вызова целиком в JSON результата — нет
ANSWER_LIMIT = 300

# Номер точки анти-кэш-маркера. Своё число, чтобы маркер траектории не совпал
# с маркерами лестницы префилла того же прогона
MARKER_POINT = 5000

# Почему метрика переиспользования кэша осталась пустой. Текст один на всё
# приложение: он же уходит в лог прогона, в причину статуса теста и в пояснение
# под пустой метрикой в отчёте. Молчание движка тут не поломка сборки и не
# отсутствие кэша — у vLLM это выключенный по умолчанию ключ запуска, и без
# такой подсказки пустая колонка читается как «кэш не работает»
CACHED_TOKENS_HINT = (
    "движок не сообщает cached_tokens в usage, мерить переиспользование кэша "
    "нечем: у vLLM это поле включается ключом --enable-prompt-tokens-details"
)

# Целевая длина истории на последнем шаге. Ниже неё рост контекста не виден:
# вся сессия умещается в один блок кэша, и метрика переиспользования
# перестаёт что-либо различать. Восьми тысяч для этого мало — столько
# набирает получасовая сессия, а ломается движок на многочасовой, где одни
# описания инструментов и накопленные результаты дают десятки тысяч токенов.
#
# Порог обязан быть достижим на любом токенизаторе, иначе исправная сессия
# помечалась бы «слишком короткой» из-за модели, а не из-за данных. История
# последнего шага — 75 637 символов плюс блок описаний инструментов; на замере
# llama.cpp с Qwen выходило около 2.9 символа на токен, то есть примерно
# 28 тысяч токенов входа. Токенизатор, дающий 3.5 символа на токен, даёт уже
# 23.6 тысячи, а совсем скупой на 4.0 — 20.9 тысячи. Порог поставлен по этой
# нижней оценке: 24 000 не выдерживали два случая из трёх, и метрика ругалась
# бы на исправную траекторию
MIN_HISTORY_TOKENS = 20000

# Сколько контекста обязана вмещать сборка, чтобы траектория вообще проехала.
# Последний шаг — около 28 тысяч токенов истории плюс блок схем инструментов
# и потолок ответа; ближайший стандартный потолок сверху — 32768. На сборке
# с 8k или 16k вторая половина ходов вернула бы 400 на каждом запросе, и тест
# показал бы не работу движка, а собственную длину: мерить там нечего
REQUIRED_CONTEXT_TOKENS = 32768

# По каким словам движок узнаётся отказ «запрос длиннее контекста». Формулировки
# у движков разные, но все называют контекст или длину прямо. Список нужен, чтобы
# не приписать шаблону чата ошибку, объяснимую нехваткой контекста: до него
# первая же ошибка со второго шага объявлялась находкой про `tool_result`,
# и на сборке с 8k контекста тест врал про исправный шаблон
CONTEXT_OVERFLOW_MARKS = (
    "context length",
    "context window",
    "context size",
    "maximum context",
    "context_length_exceeded",
    "n_ctx",
    "too long",
    "too large",
    "longer than",
    "exceeds the",
    "reduce the length",
    "превышает",
)


def context_overflow(error: str) -> bool:
    """
    Похож ли отказ движка на «запрос не поместился в контекст»

    Проверка по словам, а не по коду ответа: 400 движок отдаёт и на длинный
    запрос, и на непонятое поле, и на сломанный шаблон чата — различить их
    можно только текстом.
    """
    text = (error or "").lower()
    return any(mark in text for mark in CONTEXT_OVERFLOW_MARKS)


def marker(run_id: str) -> str:
    """
    Анти-кэш-маркер сессии — один на все шаги траектории

    Уникальность нужна между прогонами, а не между шагами: шаги обязаны
    делить общий префикс, иначе кэш префикса мерить не на чем.
    """
    return anti_cache_marker(run_id, MARKER_POINT, 0)


def messages_for(step: TrajectoryStep, run_id: str) -> List[Dict]:
    """
    История шага с анти-кэш-маркером в начале системного сообщения

    Маркер именно в начале: KV-кэш переиспользует общее начало промпта,
    и маркер в конце ничего бы не расхолодил (`docs/00-determinism.md`).
    """
    messages = [dict(message) for message in step.messages]
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = marker(run_id) + messages[0]["content"]
    return messages


def check_arguments(step: TrajectoryStep, raw_arguments: str) -> Tuple[bool, str]:
    """
    Разбор аргументов вызова и проверка их по схеме и по эталонам шага

    Три проверки подряд, и различать их причины важно: невалидный JSON —
    это поломка разбора вызова движком, отсутствие обязательного поля —
    поломка следования схеме, а неверное значение — то, ради чего шаг
    и написан.
    """
    text = (raw_arguments or "").strip()
    if not text:
        # Инструмент без обязательных полей вправе прийти без аргументов
        if not required_arguments(step.expected_tool or "") and not step.arg_checks:
            return True, ""
        return False, "вызов пришёл без аргументов"

    try:
        arguments = json.loads(text)
    except json.JSONDecodeError as e:
        return False, f"аргументы не разбираются как JSON: {e.msg}"
    if not isinstance(arguments, dict):
        return False, "аргументы пришли не объектом"

    for name in required_arguments(step.expected_tool or ""):
        if arguments.get(name) in (None, "", [], {}):
            return False, f"нет обязательного аргумента «{name}»"

    for check in step.arg_checks:
        passed, reason = check_argument(check, arguments)
        if not passed:
            return False, reason
    return True, ""


def check_argument(check: ArgCheck, arguments: Dict) -> Tuple[bool, str]:
    """Одна проверка аргумента: наличие, точное совпадение или регулярка"""
    if check.name not in arguments:
        return False, f"нет аргумента «{check.name}»"

    value = arguments[check.name]
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = text.strip()

    if check.mode == ARG_PRESENT:
        return bool(text), ("" if text else f"аргумент «{check.name}» пустой")

    if check.mode == ARG_EXACT:
        passed = normalize(text) == normalize(check.expected)
        return passed, ("" if passed else
                        f"«{check.name}» = «{text}», ожидалось «{check.expected}»")

    if check.mode == ARG_REGEX:
        passed = re.search(check.expected, text) is not None
        return passed, ("" if passed else
                        f"«{check.name}» = «{text}» не совпал с /{check.expected}/")

    # Способа проверки, которого нет, быть не должно: молча засчитывать такой
    # аргумент нельзя — иначе ошибка в данных выглядела бы как исправный шаг
    return False, f"неизвестный способ проверки «{check.mode}»"


def step_verdict(step: TrajectoryStep,
                 result: StreamResult) -> Tuple[bool, str, str, str]:
    """
    Вердикт по одному шагу

    Returns:
        (засчитан, причина, что вызвала модель, что показать в деталях)
    """
    if result.error:
        return False, result.error, "", ""

    calls = result.tool_calls or []
    called = str(calls[0].get("name") or "") if calls else ""
    shown = (f"{called}({calls[0].get('arguments')})" if calls
             else (result.text or "").strip())

    if step.expected_tool is None:
        # Ход, на котором сессия заканчивается ответом человеку. Вовремя
        # перестать вызывать инструменты — часть той же исправности сборки
        if calls:
            return False, f"вместо текстового ответа вызван «{called}»", called, shown
        text = (result.text or "").strip()
        return (bool(text), "" if text else "модель не ответила ничем",
                "", shown)

    if not calls:
        # Модель пересказала действие словами вместо вызова — для сборки это
        # поломка разбора инструментов, а не стиль ответа
        return False, "движок не прислал tool_calls", "", shown
    if called != step.expected_tool:
        return (False, f"вызван «{called}» вместо «{step.expected_tool}»",
                called, shown)

    passed, reason = check_arguments(step, calls[0].get("arguments") or "")
    if not passed and result.truncated:
        # Обрезанный по потолку JSON выглядит как поломка вызова инструментов,
        # хотя сломан потолок. Различать эти два случая обязательно: первый
        # чинят в сборке, второй — в данных траектории
        reason = f"{reason} (ответ упёрся в потолок {step.max_tokens} токенов)"
    return passed, reason, called, shown


@dataclass
class StepOutcome:
    """Итог одного хода: вердикт и то, что сняли с запроса"""

    index: int
    expected_tool: Optional[str]
    called_tool: str = ""
    passed: bool = False
    reason: str = ""
    # Вызов или ответ модели, обрезанные до ANSWER_LIMIT
    answer: str = ""
    error: str = ""
    ttft: Optional[float] = None
    turn_s: Optional[float] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: Optional[int] = None

    @property
    def cache_share(self) -> Optional[float]:
        """
        Доля истории, взятая из кэша, в процентах

        None означает «движок не сообщает `cached_tokens`», и это не то же
        самое, что ноль: ноль — это работающий движок с холодным префиксом.
        """
        if self.cached_tokens is None or not self.prompt_tokens:
            return None
        return 100.0 * self.cached_tokens / self.prompt_tokens


def tool_accuracy(steps: Sequence[StepOutcome]) -> Optional[float]:
    """Доля шагов с верным инструментом и валидными аргументами, в процентах"""
    if not steps:
        return None
    return 100.0 * sum(1 for step in steps if step.passed) / len(steps)


def cache_reuse(steps: Sequence[StepOutcome]) -> Optional[float]:
    """
    Медиана доли `cached_tokens / prompt_tokens` по шагам со второго

    Первый шаг исключён по построению: его префикс холодный из-за
    анти-кэш-маркера прогона, и включать его значило бы занижать метрику
    на постоянную величину.

    Медиана, а не среднее: один шаг, на котором движок вытеснил KV соседним
    запросом, утащил бы среднее вниз, и метрика говорила бы о занятости
    сервера, а не о работе кэша.
    """
    shares = [step.cache_share for step in steps[1:] if step.cache_share is not None]
    return median(shares) if shares else None


def ttft_growth(steps: Sequence[StepOutcome]) -> Optional[float]:
    """
    Во сколько раз время до первого токена на последнем шаге больше, чем на первом

    Считается по крайним состоявшимся шагам, а не по первому и последнему
    вообще: шаг с ошибкой движка времени не даёт, и подставлять вместо него
    ноль значило бы выдумать число.
    """
    timed = [step.ttft for step in steps if step.ttft]
    if len(timed) < 2:
        return None
    return timed[-1] / timed[0]


def turn_median(steps: Sequence[StepOutcome]) -> Optional[float]:
    """Медианное время хода в секундах — то, что чувствует пользователь"""
    times = [step.turn_s for step in steps if step.turn_s]
    return median(times) if times else None


@dataclass
class TrajectoryResult:
    """Итог прохода по траектории: вердикты шагов и четыре метрики"""

    steps: List[StepOutcome] = field(default_factory=list)
    determinism_guaranteed: bool = True
    # Шаблон чата не принял `tool_result` в истории. Это находка теста,
    # а не сбой прогона: сборка, на которой агент не может вернуть результат
    # инструмента, нерабочая — и знать об этом надо из данных
    template_error: str = ""
    # Запрос не поместился в контекст сборки. Тоже отказ движка со второго
    # шага, но причина другая, и путать их нельзя: шаблон чата тут исправен,
    # а сборке просто не хватает длины контекста на записанную сессию
    context_error: str = ""
    error: str = ""
    # False — движок перестал отвечать; пустые метрики тогда говорят о связи,
    # а не о работе агентской сессии
    available: bool = True

    @property
    def tool_accuracy(self) -> Optional[float]:
        """Точность вызова инструментов в процентах"""
        return tool_accuracy(self.steps)

    @property
    def cache_reuse(self) -> Optional[float]:
        """Переиспользование кэша префикса в процентах"""
        return cache_reuse(self.steps)

    @property
    def ttft_growth(self) -> Optional[float]:
        """Рост TTFT от первого шага к последнему, в разах"""
        return ttft_growth(self.steps)

    @property
    def turn_median(self) -> Optional[float]:
        """Медианное время хода в секундах"""
        return turn_median(self.steps)

    @property
    def history_tokens(self) -> int:
        """Длина истории на самом длинном состоявшемся шаге, в токенах"""
        return max((step.prompt_tokens for step in self.steps), default=0)

    @property
    def history_long_enough(self) -> bool:
        """Хватило ли длины истории, чтобы рост контекста был виден"""
        return self.history_tokens >= MIN_HISTORY_TOKENS

    @property
    def failures(self) -> List[StepOutcome]:
        """Незасчитанные шаги: по одному проценту поломку не чинят"""
        return [step for step in self.steps if not step.passed]


class AgentTrajectoryTester:
    """Проходит фиксированную траекторию и собирает вердикты и тайминги"""

    def __init__(self, base_url: str, model: str, api_key: str = "local",
                 timeout: float = 300.0, client: Optional[StreamClient] = None,
                 sampling: Optional[SamplingProfile] = None):
        """
        Args:
            client: клиент к движку; свой создаётся, если не передан

        Клиент у теста собственный намеренно. `tools` в теле запроса —
        рискованное поле: движок, который его не понял, отвечает 400, и
        `StreamClient` навсегда переходит на минимальное тело — без `seed`.
        На общем клиенте траектория молча лишила бы детерминизма соседние
        тесты, как это было бы с `response_format` в проверке исправности
        сборки.
        """
        self.client = client or StreamClient(base_url, model, api_key, timeout,
                                             sampling=sampling)
        self.base_url = getattr(self.client, "base_url", base_url)
        self._own_client = client is None

    def _ask(self, step: TrajectoryStep, run_id: str) -> StreamResult:
        """Один ход: вся история шага плюс полный набор схем инструментов"""
        return self.client.chat(
            messages_for(step, run_id),
            StreamOptions(max_tokens=step.max_tokens,
                          extra={"tools": list(TOOLS), "tool_choice": "auto"}),
            label=f"траектория, шаг {step.index}",
        )

    def run(self, run_id: str,
            steps: Sequence[TrajectoryStep] = STEPS,
            progress: Optional[Callable[[str], None]] = None) -> TrajectoryResult:
        """
        Проходит траекторию шаг за шагом

        Args:
            run_id: идентификатор прогона; из него собирается анти-кэш-маркер
            steps: шаги траектории; подменяются только самопроверкой методики
            progress: колбэк для сообщений о ходе теста
        """
        def report(message: str):
            logger.info(message)
            if progress:
                progress(message)

        started = time.perf_counter()
        result = TrajectoryResult()
        expected = sum(1 for step in steps if step.expected_tool)
        report(
            f"Агентская траектория: {len(steps)} ходов, {len(TOOLS)} схем "
            f"инструментов, {expected} из ходов ожидают вызова. История каждого "
            "шага зафиксирована заранее — модель на ход теста не влияет"
        )

        for step in steps:
            turn_started = time.perf_counter()
            answer = self._ask(step, run_id)
            elapsed = time.perf_counter() - turn_started

            if answer.network_error:
                # Обрыв связи прекращает серию целиком: остальные шаги только
                # повторили бы обрыв, а нули в метриках соврали бы про сессию
                result.available = False
                result.error = answer.error
                logger.error("Агентская траектория прервана на шаге %d: %s",
                             step.index, answer.error)
                report(f"Траектория прервана на шаге {step.index}: движок перестал "
                       f"отвечать ({answer.error})")
                break

            if not answer.determinism_guaranteed:
                result.determinism_guaranteed = False

            passed, reason, called, shown = step_verdict(step, answer)
            outcome = StepOutcome(
                index=step.index,
                expected_tool=step.expected_tool,
                called_tool=called,
                passed=passed,
                reason=reason,
                answer=shown[:ANSWER_LIMIT],
                error=answer.error,
                ttft=answer.ttft,
                turn_s=elapsed,
                prompt_tokens=answer.prompt_tokens,
                completion_tokens=answer.completion_tokens,
                cached_tokens=answer.cached_tokens,
            )
            result.steps.append(outcome)

            if answer.error and step.index > 1:
                # Первый шаг идёт без `tool_result` в истории, а второй уже
                # с ним: ошибка, появившаяся именно здесь, — это шаблон,
                # а не движок вообще. Но только если движок не сказал прямо,
                # что запрос длиннее контекста: на сборке с 8k или 16k вторая
                # половина ходов не поместится, и списывать это на шаблон
                # значило бы поставить ложный диагноз исправной сборке
                if context_overflow(answer.error):
                    if not result.context_error:
                        result.context_error = answer.error
                        report(f"Шаг {step.index} отклонён движком: {answer.error}. "
                               "Запрос не поместился в контекст сборки — "
                               f"траектории нужно около {REQUIRED_CONTEXT_TOKENS} "
                               "токенов контекста; шаблон чата тут ни при чём")
                elif not result.template_error:
                    result.template_error = answer.error
                    report(f"Шаг {step.index} отклонён движком: {answer.error}. "
                           "Похоже, шаблон чата не принимает результат инструмента "
                           "в истории — это находка теста, а не сбой прогона")

            self._report_step(outcome, report)

        self._summarize(result, time.perf_counter() - started, report)
        return result

    @staticmethod
    def _report_step(step: StepOutcome, report: Callable[[str], None]):
        """Строка о ходе: что ждали, что вызвали, за сколько и сколько из кэша"""
        verdict = "верно" if step.passed else f"мимо ({step.reason})"
        parts = [f"вход {step.prompt_tokens} ток."]
        # Кэш не сообщён и кэш пустой — разные вещи, и в строке они не должны
        # выглядеть одинаково
        parts.append("кэш не сообщён" if step.cache_share is None
                     else f"кэш {step.cache_share:.0f}%")
        if step.ttft is not None:
            parts.append(f"TTFT {step.ttft:.2f} с")
        if step.turn_s is not None:
            parts.append(f"ход {step.turn_s:.2f} с")
        report(f"Шаг {step.index}: ждали "
               f"«{step.expected_tool or 'текстовый ответ'}» — {verdict}; "
               + ", ".join(parts))

    @staticmethod
    def _summarize(result: TrajectoryResult, elapsed: float,
                   report: Callable[[str], None]):
        """Сводка словами: по одному проценту поломку не чинят"""
        if not result.steps:
            report("Агентская траектория не дала данных: ни один ход не состоялся")
            return

        accuracy = result.tool_accuracy
        reuse = result.cache_reuse
        growth = result.ttft_growth
        turn = result.turn_median

        parts = [f"точность вызова инструментов {accuracy:.0f}%"]
        parts.append(f"переиспользование кэша не измерено ({CACHED_TOKENS_HINT})"
                     if reuse is None
                     else f"переиспользование кэша {reuse:.0f}%")
        if growth is not None:
            parts.append(f"TTFT вырос в {growth:.2f} раза")
        if turn is not None:
            parts.append(f"медианное время хода {turn:.2f} с")
        report(f"Агентская траектория пройдена за {elapsed:.0f} с: "
               + "; ".join(parts))

        report(f"История на последнем шаге — {result.history_tokens} токенов"
               + ("" if result.history_long_enough else
                  f", это меньше целевых {MIN_HISTORY_TOKENS}: рост контекста "
                  "на такой сессии виден плохо"))

        for step in result.failures:
            report(f"Шаг {step.index} не засчитан: {step.reason or 'без причины'}; "
                   f"модель прислала «{step.answer[:120]}»")

    def close(self):
        """Закрывает HTTP-сессию, если клиент создавали здесь"""
        if self._own_client:
            self.client.close()


def step_details(result: TrajectoryResult) -> List[Dict[str, object]]:
    """
    Пошаговая разбивка для деталей результата

    В CSV этому места нет — там одна строка на прогон и четыре числа. Зато
    по разбивке видно, на каком именно ходе сессия начала разваливаться:
    рост истории, попадания в кэш и вердикт по каждому шагу стоят рядом.
    """
    return [
        {
            "index": step.index,
            "expected_tool": step.expected_tool,
            "called_tool": step.called_tool,
            "passed": step.passed,
            "reason": step.reason,
            "answer": step.answer,
            "ttft": step.ttft,
            "turn_s": step.turn_s,
            "prompt_tokens": step.prompt_tokens,
            "completion_tokens": step.completion_tokens,
            "cached_tokens": step.cached_tokens,
            "cache_share": step.cache_share,
        }
        for step in result.steps
    ]
