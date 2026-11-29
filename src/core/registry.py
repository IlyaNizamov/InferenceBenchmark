"""
Реестр тестов: единственное место, где тест объявляет себя

Каждый тест описывает свои метрики один раз, а чекбокс на «Параметрах»,
колонка в CSV, строка в «Результатах» и поле в payload портала строятся
по этому объявлению. Без реестра каждый новый тест пришлось бы руками
протаскивать через четыре места, и рано или поздно одно из них забылось бы.

Порядок тестов и порядок метрик внутри теста зафиксированы навсегда: из них
выводится порядок колонок CSV, а накопленная история читается по позиции
колонки, а не по её названию. Новые метрики только дописываются в конец
списка своего теста; существующие не переставляются и не переименовываются.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from core.agent_trajectory import (
    CACHED_TOKENS_HINT,
    MIN_HISTORY_TOKENS,
    REQUIRED_CONTEXT_TOKENS,
    AgentTrajectoryTester,
    step_details,
)
from core.concurrency import ITL_THRESHOLD_S, ConcurrencyTester, curve as concurrency_curve
from core.context import RunContext
from core.launch_flags import parse_launch
from core.context_scaling import ContextScalingTester, curves, falloff_details
from core.metrics import Stats
from core.prefix_cache import PrefixCacheTester
from core.quality import (
    BLOCK_LANGUAGE,
    BLOCK_REPEAT,
    BLOCK_SO,
    BLOCK_TASKS,
    QualityTester,
    block_details,
)
from core.trajectory_data import TOOLS as TRAJECTORY_TOOLS
from core.trajectory_data import STEP_COUNT

logger = logging.getLogger(__name__)


# Версия методики замеров. Поднимается при любом изменении формулы метрики,
# пишется в CSV и уходит на портал. Строки с разными версиями нельзя класть
# на один график — это должно быть видно из данных, а не из памяти автора.
#
# 4 — тест длины контекста стал сравнимым между прогонами с разным потолком.
#     Лестницу обрезала доля потолка (0.9), и точка, равная потолку, вылетала
#     целиком: на движке с `--max-model-len 65536` замер обрывался на 16384,
#     верхние две трети контекста не мерились вовсе, а подтверждённый контекст
#     показывал 15370 ток. вместо 61533 — приговор модели на месте артефакта
#     отсечки. Теперь точка отбрасывается, только если действительно не влезает:
#     сначала по номиналу (цель не выше потолка), потом по замеренному на
#     пройденных точках расширению стога с запасом под ответ. Сетка длин при
#     этом остаётся степенями двойки и от потолка не зависит — точки одной цели
#     дают одинаковую длину промпта, и прогоны сравниваются по общему началу
#     лестницы поточечно.
#
#     Падение скорости с длиной приведено к удвоению контекста. Отношение
#     «первая точка к последней» мерено на разной дистанции: лестница до 131072
#     проходит пять удвоений, обрезанная потолком 65536 — два, и 1.84 против
#     1.05 читалось как «стало лучше» вместо «мерено короче». В метрику идёт
#     падение на одно удвоение, отношение концов и длина отрезка остались
#     в деталях прогона. Оба числа падения относительно версии 3 поехали.
#
# 3 — сэмплирование задаёт движок из настроек модели, а не методика. Раньше
#     все замеры шли с `temperature 0.0`, и на моделях, которым жадное
#     декодирование противопоказано (Qwen3 пишет об этом в карточке прямым
#     текстом), ответ под грамматикой Structured Output уходил в бесконечный
#     повтор и упирался в потолок токенов. Детерминизм держится на `seed`,
#     а не на нулевой температуре: проверено живьём — при `temperature 1.0`
#     три одинаковых запроса с общим зерном дают побайтно один ответ.
#     Заодно ушло расхождение между клиентами: langchain мерил скорость
#     на `temperature 0.1`, а SSE-клиент латентность — на нуле.
#
#     Ею же выровнены тела запросов у двух клиентов целиком — отчёт ставит
#     их числа рядом как одно измерение, а меряли они разное. В тестах
#     скорости появился потолок ответа `GENERATION_MAX_TOKENS` (без него
#     доля префилла в скорости зависела от того, сколько модель решила
#     написать — при заданной методикой температуре длина держалась почти
#     постоянной и это не было видно); рассуждения выключаются и там
#     (`enable_thinking: false`, у Ollama `think: false`), а не только
#     в латентности; «с SO» означает строгую JSON-схему, ту же, что
#     в проверке исправности сборки, а не свободный `json_mode`, который
#     дешевле грамматики. Все шесть чисел скорости из-за этого поехали
#     относительно версии 2.
#
#     Сюда же — выросшая агентская траектория: 26 ходов против 12, 25 схем
#     инструментов против 16 (19 рабочих плюс 6 приманок, которых не ждёт
#     ни один ход), история последнего шага около 28 тысяч токенов вместо
#     восьми. На восьми тысячах движок о себе ничего не рассказывает: столько
#     набирает получасовая сессия, а ломается сборка на многочасовой. Числа
#     теста со старыми несопоставимы, и сборке теперь нужно не меньше
#     `REQUIRED_CONTEXT_TOKENS` контекста, иначе тест пропускается с причиной.
# 2 — префилл считается по наклону прямой на лестнице длин промпта, а не как
#     `prompt_tokens / TTFT`; рядом появились накладные расходы и R². Замеры
#     детерминированы: temperature 0.0, фиксированный seed, анти-кэш-маркер
#     из идентификатора прогона.
# 1 — префилл из TTFT одного запроса. Занижен в 5–7 раз, с версией 2
#     несопоставим.
METHODOLOGY_VERSION = 4


# Статус теста в результате прогона. Четыре состояния, а не два, потому что
# «метрика посчиталась, но не прошла проверку достоверности» — это не то же
# самое, что «тест упал», и читатель таблицы обязан их различать
STATUS_OK = "ok"
STATUS_SKIPPED = "skipped"
STATUS_UNRELIABLE = "unreliable"
STATUS_FAILED = "failed"


# Как метрика попадает на портал
PORTAL_NONE = ""
# Поле, которое портал принимает с самой первой версии
PORTAL_BASE = "base"
# Поле появилось позже; сервер может его не знать, поэтому весь блок таких
# полей при отказе отбрасывается и отправка повторяется без него
PORTAL_EXTENDED = "extended"
# То же расширенное поле, но собирается вручную: у метрик кэша префикса
# правила разные (bool, целое число и своё округление)
PORTAL_SPECIAL = "special"


@dataclass(frozen=True)
class MetricSpec:
    """Одна метрика: где её ключ, как её звать и куда она уезжает"""

    # Ключ в результате прогона
    key: str
    # Заголовок колонки CSV; None — метрика в файл не пишется
    column: Optional[str]
    # Подпись строки на вкладке «Результаты»
    title: str
    unit: str = ""
    # Знаков после запятой в CSV и в интерфейсе; None — величина не число
    digits: Optional[int] = None
    portal_field: Optional[str] = None
    portal_mode: str = PORTAL_NONE
    # Округление при отправке отличается от отображения: у префилла на портале
    # исторически десятые, а в CSV целые токены в секунду
    portal_digits: Optional[int] = None
    # У времени ожидания и накладных расходов лучше меньшее значение,
    # у скоростей — большее. Нужно сравнению прогонов в истории
    lower_is_better: bool = False
    # Служебные величины вроде «попал ли в кэш» отдельной строкой не показываем:
    # они уже сказаны словами в строке статуса
    show_in_results: bool = True
    # Пояснение в интерфейсе: без него таблица читается как набор одинаковых
    # «ток/сек», из которого не ясно, что с чем сравнивать
    hint: str = ""

    @property
    def is_number(self) -> bool:
        """Числовая метрика: её можно округлять, сравнивать и подсвечивать"""
        return self.digits is not None


@dataclass
class TestOutcome:
    """
    Что вернул один тест

    `metrics` — сырые значения по ключам реестра. Тест вправе посчитать метрику,
    объявленную соседним тестом: пропускная способность считается из тех же
    параллельных запросов, что и средняя скорость, второй раз их гонять нельзя.
    Раскладыванием по владельцам занимается runner.
    """

    status: str
    metrics: Dict[str, object] = field(default_factory=dict)
    details: Dict[str, object] = field(default_factory=dict)
    # Почему статус не «ok» — текстом для пользователя
    reason: str = ""
    error: str = ""
    # Тесты, посчитанные внутри этого. Префилл меряется в блоке латентности
    # и своего запуска не имеет, но статус у него собственный
    nested: Dict[str, "TestOutcome"] = field(default_factory=dict)


@dataclass(frozen=True)
class TestSpec:
    """Объявление теста: подпись, метрики и как его запустить"""

    id: str
    # Подпись чекбокса на вкладке «Параметры»
    title: str
    # Всплывающая подсказка и постоянное пояснение под чекбоксом
    description: str
    metrics: Tuple[MetricSpec, ...]
    # None — тест не запускается сам: его метрики считает другой тест
    run: Optional[Callable[[RunContext], TestOutcome]] = None
    # False — своего чекбокса нет, тест идёт внутри другого
    selectable: bool = True
    default_enabled: bool = True
    # Короткое имя для сообщений об ошибках: подпись чекбокса для них длинна
    short_title: str = ""
    # Развёрнутое пояснение для человека, который открыл приложение впервые:
    # что происходит во время теста, зачем это меряют и как читать результат.
    # Показывается отдельным абзацем над разделом теста в отчёте; там, где его
    # нет, отчёт откатывается на короткое `description`. Поэтому это связный
    # текст, а не список: он читается подряд, а не пробегается глазами
    explainer: str = ""
    # Почему тест бессмыслен в этой конфигурации прогона — текстом для
    # пользователя; пустая строка означает «гнать можно». Вызывается у теста,
    # который пользователь **выбрал**: снятая галочка и так даёт пропуск.
    # Нужно, чтобы «параллельный» тест при параллельности 1 не повторял
    # последовательный, а колонка осталась пустой, а не задвоенной
    skip_reason: Optional[Callable[[RunContext], str]] = None

    @property
    def name(self) -> str:
        """Короткое имя, если задано, иначе подпись чекбокса"""
        return self.short_title or self.title


# --- Запуск тестов -----------------------------------------------------------
#
# Функции ниже — тонкие обёртки над `core.throughput`, `core.latency` и
# `core.prefix_cache`. Формулы и порядок запросов живут там; здесь только
# раскладка результата по ключам реестра и определение статуса.


def _speed_outcome(context: RunContext, result: Dict,
                   metrics: Dict[str, object]) -> TestOutcome:
    """
    Статус замера скорости по тому, сколько запросов дошло до движка

    Четыре исхода, и различать их обязательно. Движок не принял строгую
    JSON-схему — `skipped` с причиной: число, снятое свободным JSON, означало
    бы не то, что написано в колонке, а тихо подставить другой механизм хуже
    пустой клетки. Не дошло ни одного запроса — `failed`. Не дошла часть —
    `unreliable`: средняя посчитана по остальным, и класть её на один график
    с полными замерами нельзя. Всё дошло — `ok`.
    """
    rejected = result.get('schema_rejected') or ""
    # Откат клиента на минимальное тело роняет и `seed`: об этом обязан узнать
    # прогон целиком, иначе строка молча встанет рядом с сопоставимыми
    details = {'determinism_guaranteed': result.get('determinism_guaranteed', True)}
    if rejected:
        context.report(f"Тест «с SO» пропущен — {rejected}")
        return TestOutcome(status=STATUS_SKIPPED, reason=rejected, details=details)

    attempted = int(result.get('attempted') or 0)
    failed = int(result.get('failed') or 0)

    if attempted and failed >= attempted:
        return TestOutcome(
            status=STATUS_FAILED, details=details,
            reason=f"ни один из {attempted} запросов не дошёл до движка")
    if failed:
        reason = (f"{failed} из {attempted} запросов не дошли до движка "
                  f"или не дали ни одного токена ответа: "
                  f"средняя посчитана по остальным")
        context.report(f"Замер неполон — {reason}")
        return TestOutcome(status=STATUS_UNRELIABLE, metrics=metrics, reason=reason,
                           details=details)

    return TestOutcome(status=STATUS_OK, metrics=metrics, details=details)


def _run_seq_no_so(context: RunContext) -> TestOutcome:
    """Последовательные запросы обычным текстом"""
    context.report("Запуск последовательного теста (без SO)...")
    result = context.throughput.run_sequential(
        num_runs=context.config.runs, use_structured_output=False
    )
    return _speed_outcome(context, result, {'seq_no_so': result['avg_speed']})


def _run_seq_so(context: RunContext) -> TestOutcome:
    """Последовательные запросы с ответом по JSON-схеме"""
    context.report("Запуск последовательного теста (с SO)...")
    result = context.throughput.run_sequential(
        num_runs=context.config.runs, use_structured_output=True
    )
    return _speed_outcome(context, result, {'seq_so': result['avg_speed']})


def _parallel_metrics(context: RunContext, use_structured_output: bool,
                      speed_key: str, throughput_key: str) -> TestOutcome:
    """
    Параллельный прогон: средняя скорость запроса и суммарная пропускная

    Обе величины снимаются с одного и того же прогона. Пропускная способность
    попадает в результат нулём, если её чекбокс снят: колонка появилась позже
    остальных, и ноль отличает «не просили» от «тест не запускали» (пусто).

    Отказ движка от строгой схемы уносит обе метрики разом: суммарная скорость
    у них общая, и снимать её с запросов, которые не состоялись, не с чего.
    """
    result = asyncio.run(context.throughput.run_parallel(
        num_parallel=context.config.parallel,
        use_structured_output=use_structured_output,
    ))
    throughput = result['throughput'] if context.enabled('throughput') else 0.0
    return _speed_outcome(context, result, {
        speed_key: result['avg_speed'],
        throughput_key: throughput,
    })


def _no_parallel(context: RunContext) -> str:
    """
    При параллельности 1 параллельный тест повторяет последовательный

    Один запрос за раз — это и есть последовательный прогон; нагрузки, ради
    которой тест существует, не возникает вовсе. Записать такой замер в
    колонку «параллельный» значило бы положить в таблицу два одинаковых числа
    под разными заголовками, а потом годами сравнивать их между собой.
    """
    if context.config.parallel <= 1:
        return ("параллельность 1: одновременной нагрузки не возникает, "
                "тест повторил бы последовательный")
    return ""


def _no_throughput(context: RunContext) -> str:
    """
    Пропускной способности нужен настоящий параллельный прогон

    Своего запуска у неё нет: суммарная скорость снимается с тех же запросов,
    что и средняя. Не с чего снимать — метрика остаётся пустой, и причина
    обязана дойти до читателя таблицы.
    """
    if context.config.parallel <= 1:
        return ("параллельность 1: суммарная скорость совпала бы "
                "со скоростью одного запроса")
    if not (context.enabled('par_no_so') or context.enabled('par_so')):
        return ("нужен хотя бы один параллельный тест: своего прогона "
                "у пропускной способности нет")
    return ""


def _run_par_no_so(context: RunContext) -> TestOutcome:
    """Параллельные запросы обычным текстом"""
    context.report("Запуск параллельного теста (без SO)...")
    return _parallel_metrics(context, False, 'par_no_so', 'throughput_no_so')


def _run_par_so(context: RunContext) -> TestOutcome:
    """Параллельные запросы с ответом по JSON-схеме"""
    context.report("Запуск параллельного теста (с SO)...")
    return _parallel_metrics(context, True, 'par_so', 'throughput_so')


def _prefill_outcome(prefill) -> TestOutcome:
    """
    Статус префилла по результату регрессии

    Три исхода различаются намеренно: движок не ответил — `failed`, точки
    не легли на прямую — `unreliable` (число посчиталось, но публиковать его
    нельзя), лестница не запускалась — `skipped`.
    """
    if prefill is None:
        return TestOutcome(status=STATUS_SKIPPED,
                           reason="блок латентности прервался до лестницы длин")

    metrics = {
        'prefill_tps': prefill.prefill_tps,
        'prefill_overhead_s': prefill.overhead_s,
        'prefill_r2': prefill.r_squared,
    }
    details = {
        'points': prefill.points,
        'server_prefill_tps': prefill.server_prefill_tps,
        'cache_polluted': prefill.cache_polluted,
        'determinism_guaranteed': prefill.determinism_guaranteed,
    }

    if not prefill.available:
        status = STATUS_FAILED
    elif not prefill.reliable:
        status = STATUS_UNRELIABLE
    else:
        status = STATUS_OK

    return TestOutcome(status=status, metrics=metrics, details=details,
                       reason=prefill.reason, error=prefill.error)


def _run_latency(context: RunContext) -> TestOutcome:
    """Стриминговый блок: TTFT, генерация, декодирование и лестница префилла"""
    context.report("Запуск теста латентности (TTFT, префилл, генерация)...")
    stats = context.latency.run_latency(
        num_runs=context.config.runs,
        long_tokens=context.config.long_tokens,
        progress=context.report,
    )

    metrics = {
        'ttft_short': stats['ttft_short'].median or None,
        'ttft_prompt': stats['ttft_prompt'].median or None,
        'gen_tps': stats['gen_tps'].median or None,
        'decode_tps': stats['decode_tps'].median or None,
    }

    # Префилл приходит не серией замеров, а результатом регрессии, и публикуется
    # только если прошёл проверку достоверности
    prefill = stats.get('prefill')
    nested = {'prefill': _prefill_outcome(prefill)}
    if prefill is not None:
        metrics.update(nested['prefill'].metrics)
        if not prefill.reliable and prefill.reason:
            context.report(f"Префилл не измерен: {prefill.reason}")
        if prefill.reliable:
            # Накладные расходы нужны тесту длины контекста: он считает
            # скорость на своих точках от них, а не отдельной регрессией.
            # Недостоверный результат туда не отдаём — лучше пустая метрика
            context.prefill_overhead_s = prefill.overhead_s
            context.prefill_tps = prefill.prefill_tps

    # Тест, который запускали, но данных он не дал: об этом должен знать
    # и лог, и пользователь — иначе пустые колонки в CSV читаются
    # как «движок так умеет», а не как «замер не состоялся»
    series = [s for s in stats.values() if isinstance(s, Stats)]
    if not any(s.count for s in series):
        status = STATUS_FAILED
    else:
        status = STATUS_OK

    return TestOutcome(status=status, metrics=metrics,
                       details={'stats': stats}, nested=nested)


def _run_prefix_cache(context: RunContext) -> TestOutcome:
    """Переиспользует ли движок KV общего начала промпта"""
    context.report("Запуск теста кэша префикса...")
    tester = PrefixCacheTester(context.config.base_url, context.config.model,
                               context.config.api_key,
                               sampling=context.sampling)
    try:
        prefix = tester.run(context.run_id, progress=context.report)
    finally:
        tester.close()

    metrics: Dict[str, object] = {
        'prefix_cache_status': '',
        'prefix_cache_hit': False,
        'prefix_cache_gain': None,
        'prefix_cache_from_tokens': 0,
    }
    details = {
        'points': prefix.points,
        'supported': prefix.supported,
        'detected': prefix.detected,
    }
    status = STATUS_OK

    if not prefix.available:
        # «Кэша нет» здесь было бы неправдой про конфигурацию: движок молчал
        metrics['prefix_cache_status'] = "движок недоступен"
        status = STATUS_FAILED
    elif not prefix.supported:
        metrics['prefix_cache_status'] = "не поддерживается движком"
    elif prefix.detected:
        metrics['prefix_cache_hit'] = True
        metrics['prefix_cache_gain'] = prefix.gain
        metrics['prefix_cache_from_tokens'] = prefix.hit_from_tokens
        metrics['prefix_cache_status'] = f"да, с {prefix.hit_from_tokens} ток."
    else:
        metrics['prefix_cache_status'] = "нет"
        metrics['prefix_cache_gain'] = prefix.gain

    return TestOutcome(status=status, metrics=metrics, details=details,
                       error=prefix.error)


def _run_context_scaling(context: RunContext) -> TestOutcome:
    """
    Деградация по длине контекста: кривая скорости плюс поиск иголки в стоге

    Потолок читается у движка до первого замера. Прочитать не удалось —
    тест всё равно идёт: лестницу тогда ограничивает бюджет времени, а
    метрика заявленного контекста остаётся пустой. Гадать о потолке нельзя.
    """
    context.report("Запуск теста длины контекста (кривая скорости и иголка в стоге)...")
    info = context.engine_info

    tester = ContextScalingTester(context.config.base_url, context.config.model,
                                  context.config.api_key,
                                  sampling=context.sampling)
    try:
        scaling = tester.run(
            context.run_id,
            context_limit=info.context_limit,
            context_source=info.source,
            overhead_s=context.prefill_overhead_s,
            prefill_tps=context.prefill_tps,
            budget_s=context.config.context_budget_s,
            progress=context.report,
        )
    finally:
        tester.close()

    metrics: Dict[str, object] = {
        'context_declared': scaling.context_declared,
        'context_verified': scaling.context_verified,
        'context_prefill_falloff': scaling.prefill_falloff,
        'context_decode_falloff': scaling.decode_falloff,
    }
    details = {
        # Кривые целиком: в CSV им не место, там одна строка на прогон
        'curves': curves(scaling),
        'ladder': list(scaling.ladder),
        'context_source': scaling.context_source,
        'slots': info.slots,
        'stopped_reason': scaling.stopped_reason,
        'determinism_guaranteed': scaling.determinism_guaranteed,
        # На каком отрезке считалось падение скорости и каким было отношение
        # концов. В метрику уходит падение на удвоение — число сравнимое, но
        # по нему не видно, прошла лестница два удвоения или пять
        'falloff': falloff_details(scaling),
        # Насколько реальный стог оказался длиннее заказанного: по этому числу
        # тест решал, влезает ли верхняя точка в потолок
        'token_ratio': scaling.token_ratio,
    }

    if not scaling.available:
        status = STATUS_FAILED
    elif not scaling.points:
        status = STATUS_FAILED
    elif scaling.context_verified is None:
        # Точки прошли, но иголка не нашлась нигде. На короткой длине это
        # означает сломанный промпт, а не модель, и выдавать такое за
        # результат нельзя
        status = STATUS_UNRELIABLE
    else:
        status = STATUS_OK

    return TestOutcome(status=status, metrics=metrics, details=details,
                       reason=scaling.stopped_reason, error=scaling.error)


def _run_quality(context: RunContext) -> TestOutcome:
    """
    Исправность сборки: четыре независимых блока машинных проверок

    Тест ловит поломки квантизации, шаблона чата, семплера и спекулятивного
    декодирования. Рейтингом моделей он не является и сравнивать им разные
    модели нельзя — об этом сказано и в описании теста, и в `readme.md`.
    """
    context.report("Запуск проверки исправности сборки (SO, задачи, язык, повторяемость)...")

    tester = QualityTester(context.config.base_url, context.config.model,
                           context.config.api_key,
                           sampling=context.sampling)
    try:
        quality = tester.run(context.run_id, progress=context.report)
    finally:
        tester.close()

    metrics: Dict[str, object] = {
        'quality_score': quality.score,
        'quality_so': quality.share(BLOCK_SO),
        'quality_tasks': quality.share(BLOCK_TASKS),
        'quality_language': quality.share(BLOCK_LANGUAGE),
        'quality_repeat': quality.share(BLOCK_REPEAT),
    }
    details = {
        # Разбивка по задачам с ответами модели: по одному проценту
        # непонятно, что именно сломалось, а по нему не починишь
        'blocks': block_details(quality),
        'determinism_guaranteed': quality.determinism_guaranteed,
    }

    # Пропущенный блок — это не провал, и причина пропуска обязана дойти
    # до пользователя: иначе пустая колонка читается как поломка
    skipped = [f"{block.title}: {block.reason}" for block in quality.blocks
               if block.status == STATUS_SKIPPED and block.reason]

    if not quality.available:
        status = STATUS_FAILED
    elif quality.score is None:
        status = STATUS_SKIPPED
    else:
        status = STATUS_OK

    return TestOutcome(status=status, metrics=metrics, details=details,
                       reason="; ".join(skipped), error=quality.error)


def _run_concurrency(context: RunContext) -> TestOutcome:
    """
    Ёмкость реплики: лестница параллельности

    Число слотов берётся до первой ступени: ступень сверх слотов меряет
    очередь, и без слотов её не опознать. Источников два, по убыванию
    доверия: что объявил движок (`/props` у llama.cpp) и строка запуска
    (`--max-num-seqs` у vLLM — по API он слотов не отдаёт). Нет ни того,
    ни другого — тест всё равно идёт, лестницу тогда ограничивают очередь
    движка, бюджет и полка.
    """
    context.report("Запуск лестницы параллельности (ёмкость реплики)...")
    launch = parse_launch(context.config.launch)
    slots, slots_source = context.engine_info.slots, "движок"
    if slots is None and launch.slots:
        slots, slots_source = launch.slots, f"строка запуска ({launch.slots_flag})"
        context.report(f"Слоты взяты из строки запуска: {launch.slots_flag} {slots}")
    elif slots is None:
        slots_source = ""

    tester = ConcurrencyTester(context.config.base_url, context.config.model,
                               context.config.api_key, sampling=context.sampling)
    try:
        ladder = tester.run(context.run_id, slots=slots, progress=context.report)
    finally:
        tester.close()

    peak = ladder.peak
    metrics: Dict[str, object] = {
        'capacity_at_itl': ladder.capacity,
        'capacity_peak_tps': peak.aggregate_tps if peak else None,
        'capacity_peak_batch': peak.concurrency if peak else None,
        'capacity_user_drop': ladder.user_drop,
    }
    details = {
        # Кривая целиком: в CSV ей не место, там одна строка на прогон
        'curve': concurrency_curve(ladder),
        'ladder': list(ladder.ladder),
        'slots': slots,
        'itl_threshold_ms': ITL_THRESHOLD_S * 1000,
        'stopped_reason': ladder.stopped_reason,
        'determinism_guaranteed': ladder.determinism_guaranteed,
        'slots_source': slots_source,
        # Слоты, которые движок показал под нагрузкой — проверка тому, что
        # объявлено или написано в строке запуска
        'observed_slots': ladder.observed_slots,
        # Сколько карт в реплике: ёмкость считается на реплику, и без этого
        # «4 пользователя» при TP 2 прочитались бы как 4 на карту
        'replica_gpus': launch.replica_gpus,
        # Спекуляция на запросах теста: она объясняет «ITL по чанкам» —
        # в чанке приходит столько токенов, сколько принято за шаг
        'spec_decode': ladder.spec_decode.to_dict() if ladder.spec_decode else None,
    }

    if not ladder.available or not ladder.steps:
        status = STATUS_FAILED
    elif not all(step.complete for step in ladder.steps):
        # Ступени снизу посчитаны и в ёмкость идут, но кривая оборвана
        # отказом движка, а не бюджетом или полкой: класть её на один график
        # с полными нельзя
        status = STATUS_UNRELIABLE
    elif ladder.capacity is None:
        # Суммарная скорость и TTFT честные, а время между токенами нет
        # ни на одной ступени: чанки приходили пачкой, и порог ёмкости
        # сравнивать не с чем
        status = STATUS_UNRELIABLE
    else:
        status = STATUS_OK

    reason = ladder.stopped_reason
    observed = ladder.observed_slots
    if slots and observed and observed != slots:
        # Строку запуска вводят руками, и она могла устареть: движок
        # перезапустили с другим флагом, а поле на «Параметрах» осталось
        reason = (f"слотов по источнику «{slots_source}» {slots}, а движок держал "
                  f"в работе {observed}; " + reason)
    if ladder.buffered_steps:
        steps = ", ".join(str(n) for n in ladder.buffered_steps)
        reason = (f"на ступенях {steps} поток пришёл пачкой — время между "
                  "токенами там не измерено, ёмкость считается по остальным; "
                  + reason)

    return TestOutcome(status=status, metrics=metrics, details=details,
                       reason=reason, error=ladder.error)


def _single_slot(context: RunContext) -> str:
    """У движка один слот — лестницы нет, есть одна ступень"""
    if context.engine_info.slots == 1:
        return ("движок объявил один слот: одновременных запросов он не батчит, "
                "лестница свелась бы к одной ступени, а её уже померил "
                "последовательный тест")
    return ""


def _no_context_for_trajectory(context: RunContext) -> str:
    """
    Сборке не хватает контекста на записанную сессию

    Последний ход траектории — около 28 тысяч токенов входа. На сборке
    с 8k или 16k контекста вторая половина ходов вернула бы 400 на каждом
    запросе: точность вызова инструментов уехала бы к нулю не из-за модели,
    а из-за длины, и тест списал бы это на шаблон чата. Потолок контекста
    прогон и так читает у движка перед замерами — спросить его дешевле,
    чем потом разбирать пошаговую разбивку.

    Потолок, который прочитать не удалось, поводом для пропуска не считается:
    гадать за движок нельзя, а тест сам разберёт отказ по длине.
    """
    limit = context.engine_info.context_limit
    if limit and limit < REQUIRED_CONTEXT_TOKENS:
        return (f"потолок контекста движка {limit} ток., а последнему ходу "
                f"траектории нужно около {REQUIRED_CONTEXT_TOKENS}: вторая "
                "половина сессии не поместилась бы в контекст, и тест мерил бы "
                "собственную длину, а не работу сборки")
    return ""


def _run_agent_trajectory(context: RunContext) -> TestOutcome:
    """
    Агентская траектория: ходы с растущей историей и набором инструментов

    Траектория фиксированная: история каждого шага записана заранее, модель
    на ход теста не влияет. Свободная сессия дала бы разное число ходов и
    разную длину контекста, и сравнивать по ней конфигурации движка было бы
    нельзя.
    """
    context.report(f"Запуск агентской траектории ({STEP_COUNT} ходов, "
                   f"{len(TRAJECTORY_TOOLS)} схем инструментов)...")

    tester = AgentTrajectoryTester(context.config.base_url, context.config.model,
                                   context.config.api_key,
                                   sampling=context.sampling)
    try:
        trajectory = tester.run(context.run_id, progress=context.report)
    finally:
        tester.close()

    metrics: Dict[str, object] = {
        'agent_tool_accuracy': trajectory.tool_accuracy,
        'agent_cache_reuse': trajectory.cache_reuse,
        'agent_ttft_growth': trajectory.ttft_growth,
        'agent_turn_median': trajectory.turn_median,
    }
    details = {
        # Пошаговая разбивка: по четырём процентам не видно, на каком ходе
        # сессия начала разваливаться, а по ней видно
        'steps': step_details(trajectory),
        'history_tokens': trajectory.history_tokens,
        'history_long_enough': trajectory.history_long_enough,
        'template_error': trajectory.template_error,
        'context_error': trajectory.context_error,
        'determinism_guaranteed': trajectory.determinism_guaranteed,
    }

    notes = []
    # Пустая метрика кэша — не поломка сборки, а молчание движка, и лечится
    # оно ключом запуска. Без этой строки пустая колонка читается как «кэш
    # не работает», хотя измерить его было просто нечем
    if trajectory.steps and trajectory.cache_reuse is None:
        notes.append(CACHED_TOKENS_HINT)
    if trajectory.template_error:
        notes.append("шаблон чата не принял результат инструмента в истории: "
                     f"{trajectory.template_error}")
    if trajectory.context_error:
        notes.append(f"движок отказал по длине запроса: сессии нужно около "
                     f"{REQUIRED_CONTEXT_TOKENS} токенов контекста "
                     f"({trajectory.context_error})")
    if trajectory.steps and not trajectory.history_long_enough:
        notes.append(f"история на последнем шаге {trajectory.history_tokens} ток. "
                     f"при целевых {MIN_HISTORY_TOKENS}: рост контекста виден плохо")

    if not trajectory.available:
        status = STATUS_FAILED
    elif not trajectory.steps:
        status = STATUS_FAILED
    elif trajectory.template_error or trajectory.context_error:
        # Числа посчитались, но часть сессии не состоялась: по нерабочему
        # шаблону чата или по нехватке контекста. Публиковать их наравне
        # с обычными нельзя — в первом случае это находка теста, во втором
        # свойство сборки, и оба видны только из причины
        status = STATUS_UNRELIABLE
    else:
        status = STATUS_OK

    return TestOutcome(status=status, metrics=metrics, details=details,
                       reason="; ".join(notes), error=trajectory.error)


# --- Сам реестр --------------------------------------------------------------

TESTS: Tuple[TestSpec, ...] = (
    TestSpec(
        id="seq_no_so",
        title="Последовательный без SO",
        short_title="последовательный без SO",
        description=(
            "Запросы идут по одному, ответ обычным текстом. Базовая скорость "
            "генерации для одного пользователя — верхняя планка отзывчивости."
        ),
        explainer=(
            "Движок получает деловые задачи — перевод письма, краткое содержание, "
            "ответ на письмо — по одному запросу за раз, без всякой посторонней "
            "нагрузки, и отвечает обычным текстом. Считается, сколько токенов "
            "ответа приходится на секунду, от отправки запроса до последнего "
            "символа. Это верхняя планка отзывчивости: быстрее, чем здесь, один "
            "пользователь ответ не получит ни при каких условиях. Число полезно "
            "и само по себе — примерно так будет ощущаться чат с одним человеком "
            "за пультом, — и как точка отсчёта для всех остальных скоростей: "
            "параллельные тесты и тесты со строгим форматом сравниваются именно "
            "с ним. Тревожен не низкий результат сам по себе, а его расхождение "
            "с прошлым прогоном: та же модель на том же железе не должна вдруг "
            "выдавать вдвое меньше."
        ),
        metrics=(
            MetricSpec(
                key='seq_no_so',
                column='Послед. без SO (ток/сек)',
                title="Последовательный без SO",
                unit="ток/сек", digits=2,
                portal_field='sequential_no_so', portal_mode=PORTAL_BASE,
                hint="Скорость генерации для одного пользователя без ограничений формата — "
                     "верхняя планка отзывчивости движка.",
            ),
        ),
        run=_run_seq_no_so,
    ),
    TestSpec(
        id="seq_so",
        title="Последовательный с SO",
        short_title="последовательный с SO",
        description=(
            "То же по одному запросу, но ответ строго по JSON-схеме — это и есть "
            "SO, structured output. Разница с предыдущим тестом показывает, во "
            "сколько обходится строгий формат."
        ),
        explainer=(
            "Те же задачи и тот же режим «по одному запросу», но модель обязана "
            "ответить не свободным текстом, а строго по заданной JSON-схеме — "
            "именно это и называется structured output, сокращённо SO. Движок при "
            "этом на каждом шаге ограничивает выбор следующего токена так, чтобы "
            "ответ оставался валидным JSON, и часть его работы уходит не на "
            "генерацию, а на соблюдение формата. Меряется это отдельно, потому что "
            "для интеграций строгий формат — обычный рабочий режим, а не "
            "экзотика, и его цену надо знать заранее. Читать результат надо в "
            "сравнении со строкой выше: просадка на несколько процентов — норма, "
            "просадка в разы означает, что на этом движке строгий формат "
            "реализован дорого, и разбирать свободный текст самому окажется "
            "выгоднее."
        ),
        metrics=(
            MetricSpec(
                key='seq_so',
                column='Послед. с SO (ток/сек)',
                title="Последовательный с SO",
                unit="ток/сек", digits=2,
                portal_field='sequential_with_so', portal_mode=PORTAL_BASE,
                hint="Та же скорость на одном пользователе, но при ответе строго по "
                     "JSON-схеме. Разница со строкой выше — цена строгого формата: "
                     "несколько процентов норма, разы — повод разбираться.",
            ),
        ),
        run=_run_seq_so,
    ),
    TestSpec(
        id="par_no_so",
        title="Параллельный без SO",
        short_title="параллельный без SO",
        description=(
            "Все запросы уходят одновременно (сколько — задаётся полем «Параллельных "
            "запросов»), ответ обычным текстом. Скорость одного запроса под "
            "нагрузкой: то, что чувствует пользователь, когда сервером пользуется "
            "не он один."
        ),
        explainer=(
            "Все запросы уходят на движок разом — сколько именно, задаётся полем "
            "«Параллельных запросов» на вкладке «Параметры», — каждый меряется "
            "отдельно, а в метрику идёт средняя скорость одного запроса. Это взгляд "
            "со стороны человека, который сидит в чате, пока рядом работают ещё "
            "девять таких же: он видит не суммарную мощность сервера, а свою "
            "собственную скорость. Проседание относительно последовательного теста "
            "нормально и неизбежно — ресурсы карты делятся между всеми. Ориентир: "
            "примерно последовательная скорость, поделённая на число запросов; всё, "
            "что заметно лучше, означает хорошо работающий батчинг, когда движок "
            "считает запросы одной пачкой. Тревожно, если скорость падает намного "
            "сильнее, чем во столько раз, — обычно это нехватка видеопамяти под кэш "
            "или слишком маленький размер батча в настройках движка."
        ),
        metrics=(
            MetricSpec(
                key='par_no_so',
                column='Паралл. без SO (ток/сек)',
                title="Параллельный без SO",
                unit="ток/сек", digits=2,
                portal_field='parallel_no_so', portal_mode=PORTAL_BASE,
                hint="Средняя скорость одного запроса, когда их идёт много одновременно; "
                     "больше — лучше. Проседание относительно последовательного теста "
                     "нормально: ресурсы карты делятся между всеми.",
            ),
        ),
        run=_run_par_no_so,
        skip_reason=_no_parallel,
    ),
    TestSpec(
        id="par_so",
        title="Параллельный с SO",
        short_title="параллельный с SO",
        description=(
            "То же под нагрузкой, но с ответом по JSON-схеме: во сколько обходится "
            "строгий формат, когда движок обслуживает много клиентов сразу."
        ),
        explainer=(
            "То же одновременное давление на движок, но каждый из запросов обязан "
            "вернуть ответ строго по JSON-схеме. Это самый близкий к настоящей "
            "эксплуатации сценарий для сервиса, который обслуживает не людей, а "
            "другие программы: им почти всегда нужен структурированный ответ, и "
            "приходят они пачками. Смотреть надо на две разницы сразу — с "
            "параллельным тестом без схемы (сколько стоит формат под нагрузкой) и "
            "с последовательным тестом со схемой (сколько стоит конкуренция за "
            "карту). Если под нагрузкой строгий формат обходится заметно дороже, "
            "чем обходился на одиночном запросе, значит движок считает его "
            "неэффективно, и на потоке структурированных запросов он станет узким "
            "местом."
        ),
        metrics=(
            MetricSpec(
                key='par_so',
                column='Паралл. с SO (ток/сек)',
                title="Параллельный с SO",
                unit="ток/сек", digits=2,
                portal_field='parallel_with_so', portal_mode=PORTAL_BASE,
                hint="Средняя скорость одного запроса под нагрузкой при ответе по "
                     "JSON-схеме. Сравнивать надо и со строкой выше, и с "
                     "последовательным тестом с SO.",
            ),
        ),
        run=_run_par_so,
        skip_reason=_no_parallel,
    ),
    # Своего прогона у пропускной способности нет: она снимается с тех же
    # параллельных запросов. Отдельный тест гонять нельзя — это была бы вторая
    # нагрузка на движок, и числа разошлись бы со средней скоростью
    TestSpec(
        id="throughput",
        title="Пропускная способность",
        short_title="пропускная способность",
        description=(
            "Суммарная скорость сервера на всех параллельных запросах сразу, а не "
            "скорость одного запроса. Считается из параллельных тестов, своего "
            "прогона нет — нужен хотя бы один параллельный тест выше."
        ),
        explainer=(
            "Это место, где путаются чаще всего, поэтому по порядку. Параллельные "
            "тесты выше отвечают на вопрос «как быстро ответят лично мне», а "
            "пропускная способность — на вопрос «сколько всего сервер выдаёт за "
            "секунду»: все токены всех одновременных запросов делятся на общее "
            "время работы. Числа расходятся сильно, и это правильно: десять "
            "запросов по двести токенов, завершившиеся за четыре секунды, дают "
            "пятьдесят токенов в секунду каждому пользователю и пятьсот суммарно "
            "серверу. Своего прогона у теста нет — обе цифры снимаются с тех же "
            "параллельных запросов, второй раз нагружать движок ради них нельзя, "
            "поэтому нужен включённый параллельный тест. На пропускную способность "
            "смотрят, когда планируют, сколько людей или сервисов потянет одна "
            "машина; отдельному пользователю она не говорит ничего, ему важны "
            "строки выше."
        ),
        metrics=(
            MetricSpec(
                key='throughput_no_so',
                column='Пропускная без SO (ток/сек)',
                title="Пропускная без SO",
                unit="ток/сек", digits=2,
                portal_field='throughput_no_so', portal_mode=PORTAL_BASE,
                hint="Сколько токенов сервер выдаёт за секунду суммарно по всем "
                     "одновременным запросам. Главная цифра, когда прикидывают, скольких "
                     "пользователей потянет машина.",
            ),
            MetricSpec(
                key='throughput_so',
                column='Пропускная с SO (ток/сек)',
                title="Пропускная с SO",
                unit="ток/сек", digits=2,
                portal_field='throughput_with_so', portal_mode=PORTAL_BASE,
                hint="То же суммарное число, но когда все клиенты просят ответ по "
                     "JSON-схеме. Ближе всего к нагрузке от программ, а не от людей.",
            ),
        ),
        default_enabled=False,
        skip_reason=_no_throughput,
    ),
    TestSpec(
        id="latency",
        title="Латентность: TTFT, префилл, скорость генерации",
        short_title="латентность",
        description=(
            "Сколько ждать первого токена на коротком и на деловом запросе, с какой "
            "скоростью идёт ответ и как быстро движок прочитывает вход. Внутри "
            "отрабатывает лестница длин до 16 тысяч токенов, поэтому блок идёт "
            "заметно дольше остальных."
        ),
        explainer=(
            "Одна цифра «токенов в секунду» усредняет два совершенно разных "
            "процесса: сначала движок целиком прочитывает присланный промпт и "
            "только потом начинает выдавать ответ по токену. Этот блок разделяет "
            "их по времени и меряет четыре вещи: сколько ждать первого символа на "
            "коротком вопросе, сколько его ждать на деловом письме примерно в 450 "
            "токенов, с какой скоростью идёт ответ целиком от момента отправки и с "
            "какой он идёт уже после появления первого символа. Ответ читается "
            "по мере поступления, так же как его видит пользователь в чате. "
            "Практический смысл в том, что две сборки с одинаковой средней "
            "скоростью могут отличаться в разы по времени до первого символа — а "
            "видит человек именно его, и именно оно ощущается как «тормозит». "
            "Хорошо, когда ожидание на деловом письме держится в пределах "
            "секунды-двух и мало отличается от ожидания на коротком вопросе: это "
            "значит, что чтение входа обходится дёшево и длинные промпты не "
            "страшны."
        ),
        metrics=(
            MetricSpec(
                key='ttft_short',
                column='TTFT короткий (с)',
                title="TTFT, короткий промпт",
                unit="сек", digits=3,
                portal_field='ttft_short', portal_mode=PORTAL_EXTENDED,
                lower_is_better=True,
                hint="Сколько проходит от отправки короткого вопроса до первого символа "
                     "ответа; меньше — лучше. Почти чистая задержка самого движка, "
                     "читать в нём ещё нечего.",
            ),
            MetricSpec(
                key='ttft_prompt',
                column='TTFT деловой промпт (с)',
                title="TTFT, деловой промпт (~450 ток.)",
                unit="сек", digits=3,
                portal_field='ttft_prompt', portal_mode=PORTAL_EXTENDED,
                lower_is_better=True,
                hint="То же ожидание, но на деловом письме в ~450 токенов: столько молчит "
                     "экран на настоящем рабочем запросе. Разрыв со строкой выше — цена "
                     "чтения входа.",
            ),
            MetricSpec(
                key='gen_tps',
                column='Генерация (ток/сек)',
                title="Генерация (от начала запроса)",
                unit="ток/сек", digits=2,
                portal_field='generation_tps', portal_mode=PORTAL_EXTENDED,
                hint="Скорость выдачи ответа вместе с ожиданием первого токена — ровно то, "
                     "что ощущается как быстрота ответа. Больше — лучше.",
            ),
            MetricSpec(
                key='decode_tps',
                column='Декодирование (ток/сек)',
                title="Декодирование (после TTFT)",
                unit="ток/сек", digits=2,
                portal_field='decode_tps', portal_mode=PORTAL_EXTENDED,
                hint="Чистая скорость набора текста уже после первого символа, без ожидания "
                     "в начале. Прочерк означает, что движок отдал ответ одним куском и "
                     "мерить было нечего.",
            ),
        ),
        run=_run_latency,
    ),
    # Префилл меряется внутри блока латентности: лестница длин идёт по тому же
    # соединению и сразу после блоков TTFT. Отдельным чекбоксом его не выносим —
    # это изменило бы порядок запросов, а с ним и то, что лежит в кэше движка.
    # Собственный статус у него всё равно свой: R² ниже порога — это
    # «unreliable», а не «упало»
    TestSpec(
        id="prefill",
        title="Префилл (обработка входа)",
        short_title="префилл",
        description=(
            "Скорость, с которой движок прочитывает присланный текст, — по наклону "
            "прямой, проведённой через замеры на длинах 512–16384 токена. Идёт "
            "внутри теста латентности; если точки не легли на прямую, метрика "
            "остаётся пустой: пустая честнее неправильной."
        ),
        explainer=(
            "«Обработка входа», или префилл, — это чтение присланного текста до "
            "того, как появится первый символ ответа: весь системный промпт, вся "
            "история переписки и приложенные документы должны быть просчитаны "
            "прежде, чем модель скажет хоть слово. Померить это делением длины "
            "текста на время ожидания нельзя: в том времени сидят ещё и сеть, и "
            "постановка в очередь, и разбивка текста на токены, и на коротком "
            "запросе они занимают почти всё — старая формула занижала скорость в "
            "пять-семь раз. Поэтому один и тот же замер повторяется на текстах "
            "длиной 512, 2048, 8192 и 16384 токена, и через полученные точки "
            "проводится прямая: её наклон и есть скорость чтения, а начальная "
            "высота — постоянные накладные расходы, то есть плата за сам факт "
            "обращения к движку. Чем выше скорость чтения, тем дешевле обходятся "
            "длинный системный промпт, приложенные файлы и растущая история "
            "диалога: на тысячах токенов входа именно она решает, ждать ответа "
            "полсекунды или пять. Тест идёт внутри блока латентности и своего "
            "чекбокса не имеет; если замеры не легли на прямую, метрика остаётся "
            "пустой намеренно — пустая клетка честнее случайного числа, которое "
            "потом годами живёт в таблице как измерение."
        ),
        metrics=(
            MetricSpec(
                key='prefill_tps',
                column='Prefill (ток/сек)',
                title="Префилл (обработка входа)",
                unit="ток/сек", digits=0,
                portal_field='prefill_tps', portal_mode=PORTAL_EXTENDED,
                portal_digits=1,
                hint="Сколько токенов присланного текста движок прочитывает за секунду. Чем "
                     "выше, тем дешевле обходятся длинный системный промпт, приложенные "
                     "файлы и растущая история диалога.",
            ),
            MetricSpec(
                key='prefill_overhead_s',
                column='Накладные (с)',
                title="Накладные расходы запроса",
                unit="сек", digits=3,
                portal_field='prefill_overhead_s', portal_mode=PORTAL_EXTENDED,
                lower_is_better=True,
                hint="Плата за сам факт обращения к движку, не зависящая от длины запроса: "
                     "сеть, очередь, разбивка текста на токены. Меньше — лучше; на "
                     "коротком запросе это почти всё ожидание.",
            ),
            MetricSpec(
                key='prefill_r2',
                column='Достоверность префилла (R²)',
                title="Достоверность префилла (R²)",
                unit="", digits=3,
                portal_field='prefill_r2', portal_mode=PORTAL_EXTENDED,
                hint="Насколько ровно замеры легли на прямую: единица — идеально, ниже "
                     "0.95 — замер шумный, и строка выше остаётся пустой. Пустая метрика "
                     "честнее неправильной.",
            ),
        ),
        selectable=False,
    ),
    TestSpec(
        id="prefix_cache",
        title="Кэш префикса",
        short_title="кэш префикса",
        description=(
            "Проверяет, умеет ли движок не перечитывать заново одинаковое начало "
            "запросов — на длинных системных промптах это экономит почти всё "
            "ожидание. Нужен OpenAI-совместимый адрес /v1; для Ollama укажите "
            "именно её /v1."
        ),
        explainer=(
            "Кэш префикса — это умение движка не считать заново то, что он уже "
            "посчитал: если два запроса начинаются одинаково (общий системный "
            "промпт, одни и те же инструкции, один и тот же приложенный документ), "
            "второй может взять готовую работу первого и сразу перейти к новой "
            "части. Тест гоняет пары «холодный запрос — точный его повтор» на "
            "четырёх длинах примерно от 550 до 4500 токенов и смотрит, сообщил ли "
            "движок сам о попадании в кэш и во сколько раз быстрее пришёл первый "
            "символ на повторе; выигрыша по времени одного мало — при быстром "
            "чтении входа он тонет в шуме, поэтому нужно подтверждение от самого "
            "движка. Проверяется здесь конфигурация, а не модель: одна и та же "
            "сборка с ключом включения кэша и без него даёт разный результат, так "
            "что тест отвечает на вопрос «правильно ли запущен сервер», а не «какая "
            "модель лучше». Читать результат просто: «да, с 550 ток.» — кэш "
            "работает уже на коротких запросах, лучше не бывает; «да, с 4500 ток.» "
            "— кэш включён, но срабатывает поздно, обычно из-за раздутого размера "
            "страницы памяти; «нет» — кэш выключен или движок о нём молчит, и "
            "каждый запрос заново платит за общий системный промпт."
        ),
        metrics=(
            MetricSpec(
                key='prefix_cache_status',
                column='Кэш префикса',
                title="Кэш префикса",
                hint="Умеет ли движок переиспользовать уже посчитанное начало запроса. "
                     "«да, с 550 ток.» — работает и на коротких запросах; «да, с 4500 "
                     "ток.» — включён, но срабатывает поздно; «нет» — каждый запрос "
                     "перечитывает системный промпт заново.",
            ),
            MetricSpec(
                key='prefix_cache_gain',
                column='Выигрыш кэша (x)',
                title="Выигрыш кэша по TTFT",
                unit="раз", digits=1,
                portal_field='prefix_cache_gain', portal_mode=PORTAL_SPECIAL,
                hint="Во сколько раз быстрее приходит первый символ, когда начало запроса "
                     "уже посчитано. Больше — лучше; около единицы означает, что экономии "
                     "нет.",
            ),
            # Дальше — то, что нужно только порталу: в CSV этих колонок никогда
            # не было, а в таблице результатов они повторили бы строку статуса
            MetricSpec(
                key='prefix_cache_hit',
                column=None,
                title="Попадание в кэш префикса",
                portal_field='prefix_cache_hit', portal_mode=PORTAL_SPECIAL,
                show_in_results=False,
            ),
            MetricSpec(
                key='prefix_cache_from_tokens',
                column=None,
                title="Кэш срабатывает с длины промпта",
                unit="ток.",
                portal_field='prefix_cache_from_tokens', portal_mode=PORTAL_SPECIAL,
                show_in_results=False,
            ),
        ),
        run=_run_prefix_cache,
        default_enabled=False,
    ),
    # Тест длинный: одна точка на 131072 токена — это минуты только на чтение
    # входа. Поэтому по умолчанию он выключен и ограничен бюджетом времени
    TestSpec(
        id="context_scaling",
        title="Длина контекста: деградация и поиск иголки",
        short_title="длина контекста",
        description=(
            "Заявленный потолок контекста читается у движка, а дальше проверяется, "
            "до какой длины модель ещё находит короткую строчку, спрятанную в "
            "длинном тексте на 10%, 50% и 90% глубины. Заодно меряется падение "
            "скорости с длиной; тест идёт минутами и ограничен бюджетом времени."
        ),
        explainer=(
            "«Стог» — это длинный текст из пронумерованных деловых абзацев, а "
            "«иголка» — одна короткая строка, спрятанная где-то внутри него: "
            "«Секретный код доступа к складу №7 — 4821-KX». После всего текста "
            "модель спрашивают только про этот код. Такого кода нет и не может "
            "быть в весах модели — он придуман для теста, — поэтому «вспомнить» "
            "ответ она не в состоянии: либо она действительно прочитала присланный "
            "текст, либо нет. Проверка машинная и предельно грубая: код в ответе "
            "или есть, или его нет, ни судьи, ни оценки формулировки. Иголку "
            "кладут на трёх глубинах — на 10%, 50% и 90% длины текста, — потому "
            "что модели чаще всего теряют именно середину, и вердикт по одной "
            "глубине не значил бы ничего. Всё это повторяется по лестнице длин от "
            "1024 токенов и дальше удвоением, и на тех же запросах заодно "
            "меряется, во сколько раз проседают чтение входа и выдача ответа на "
            "длинном контексте; тест идёт минутами и обрывается на первой не "
            "прошедшей точке или по исчерпании бюджета времени. Главный результат "
            "— расхождение двух чисел: заявленный контекст движок сообщает о себе "
            "сам, это факт его конфигурации, а подтверждённый — наибольшая длина, "
            "на которой иголка нашлась сразу на всех трёх глубинах. Если "
            "подтверждённый вдвое-вчетверо меньше заявленного, значит длинный "
            "запрос формально принимается, но информация из него уже не "
            "извлекается, и полагаться в работе на заявленную цифру нельзя. "
            "Одна оговорка про сравнение: подтверждённый контекст — это ещё "
            "и верхняя точка лестницы, а выше потолка движка лестница не идёт. "
            "Два прогона одной модели с разным потолком сравнивают не этими "
            "токенами, а долей от заявленного и кривыми: сетка длин у них "
            "общая, и точки одной длины сравниваются напрямую."
        ),
        metrics=(
            MetricSpec(
                key='context_declared',
                column='Заявленный контекст (ток.)',
                title="Заявленный контекст",
                unit="ток.", digits=0,
                portal_field='context_declared', portal_mode=PORTAL_EXTENDED,
                hint="Сколько текста движок соглашается принять. Прочитано у него самого — "
                     "это не замер, а факт настройки запуска.",
            ),
            MetricSpec(
                key='context_verified',
                column='Подтверждённый контекст (ток.)',
                title="Подтверждённый контекст",
                unit="ток.", digits=0,
                portal_field='context_verified', portal_mode=PORTAL_EXTENDED,
                hint="Наибольшая длина, на которой модель ещё нашла спрятанную строку сразу "
                     "на всех трёх глубинах. Одновременно это верхняя точка лестницы, "
                     "а её ставит потолок движка — поэтому между прогонами с разным "
                     "потолком сравнивают долю от заявленного и кривые ниже, а не сами "
                     "токены. Разрыв с заявленным на одной и той же настройке означает, "
                     "что текст принимается, но информация из него уже не извлекается.",
            ),
            MetricSpec(
                key='context_prefill_falloff',
                column='Падение префилла на удвоение (x)',
                title="Падение префилла на удвоение длины",
                unit="раз", digits=2,
                portal_field='context_prefill_falloff', portal_mode=PORTAL_EXTENDED,
                lower_is_better=True,
                hint="Во сколько раз медленнее движок читает вход при каждом удвоении "
                     "длины контекста. Единица означает, что длина не мешает вовсе; "
                     "чем ближе к ней, тем лучше. Приведено к удвоению именно затем, "
                     "чтобы число не зависело от того, где кончилась лестница: отрезок "
                     "замера и отношение концов лежат в деталях прогона.",
            ),
            MetricSpec(
                key='context_decode_falloff',
                column='Падение генерации на удвоение (x)',
                title="Падение генерации на удвоение длины",
                unit="раз", digits=2,
                portal_field='context_decode_falloff', portal_mode=PORTAL_EXTENDED,
                lower_is_better=True,
                hint="То же для скорости набора ответа: чем длиннее присланный текст, тем "
                     "по большему объёму модель сверяется на каждом токене. Ближе "
                     "к единице — лучше, и так же приведено к одному удвоению длины.",
            ),
        ),
        run=_run_context_scaling,
        default_enabled=False,
    ),
    # Тест идёт три-пять минут: задач много, но ответы короткие. По умолчанию
    # выключен не поэтому, а потому что отвечает на другой вопрос — не «как
    # быстро», а «не сломано ли»; его включают, когда сборку меняли
    TestSpec(
        id="quality",
        title="Исправность сборки: SO, задачи, язык, повторяемость",
        short_title="исправность сборки",
        description=(
            "Проверка того, не сломана ли конкретная сборка: четыре блока машинных "
            "проверок — формат ответа, простые задачи, язык и повторяемость. "
            "Сравнивать этим тестом разные модели нельзя: он покажет размер "
            "модели, а не состояние сборки."
        ),
        explainer=(
            "Речь не о том, умна ли модель, а о том, не сломана ли конкретная "
            "сборка — набор из весов, их сжатия, шаблона чата и настроек, с "
            "которым запущен движок. Веса на разных движках одни и те же, и умнее "
            "на другом движке модель не станет; зато сжатие весов, шаблон чата и "
            "ускорители генерации ломаются, причём незаметно: движок отвечает "
            "успешно, ответы выглядят правдоподобно, а формат или язык уже поехали "
            "— однократное «привет» этого не покажет и не может показать. Тест "
            "задаёт около восьмидесяти запросов четырьмя независимыми блоками: "
            "ответ по JSON-схеме вместе с вызовом инструмента и системным "
            "сообщением не в начале списка, два с половиной десятка простых задач с "
            "однозначным ответом, доля кириллицы в русских ответах и совпадение "
            "трёх одинаковых запросов между собой. Задачи подобраны так, чтобы их "
            "решала любая исправная модель от 4B: задача посложнее превратила бы "
            "детектор поломки в рейтинг, и упавший процент начал бы означать "
            "«модель мельче», а не «сборка сломана». Все проверки машинные — "
            "точное совпадение, поиск подстроки, регулярное выражение, разбор JSON "
            "по схеме, — судьи нет и не будет. Заведомо исправная сборка даёт сто "
            "процентов по трём блокам и не ниже девяноста по блоку задач, так что "
            "тревожно любое заметное отклонение вниз; чинят при этом не проценты, "
            "а конкретную поломку, и видна она в пошаговой разбивке в деталях "
            "прогона. Сравнивать этим тестом разные модели между собой нельзя."
        ),
        metrics=(
            MetricSpec(
                key='quality_score',
                column='Исправность сборки (%)',
                title="Исправность сборки",
                unit="%", digits=1,
                portal_field='quality_score', portal_mode=PORTAL_EXTENDED,
                hint="Среднее по четырём блокам с равным весом. Это детектор поломки "
                     "сборки, а не рейтинг модели: сравнивать им разные модели нельзя. "
                     "Пропущенный блок в среднее не входит.",
            ),
            MetricSpec(
                key='quality_so',
                column='Валидность SO (%)',
                title="Валидность SO и вызова инструментов",
                unit="%", digits=1,
                portal_field='quality_so', portal_mode=PORTAL_EXTENDED,
                hint="Доля ответов по JSON-схеме, которые действительно ей соответствуют, "
                     "вместе со сценарием системного сообщения не в начале списка и "
                     "вызовом инструмента. Прямой детектор кривого шаблона чата: "
                     "исправная сборка даёт 100%.",
            ),
            MetricSpec(
                key='quality_tasks',
                column='Задачи с ответом (%)',
                title="Задачи с проверяемым ответом",
                unit="%", digits=1,
                portal_field='quality_tasks', portal_mode=PORTAL_EXTENDED,
                hint="Доля верных ответов на задачи, которые решает любая исправная модель "
                     "от 4B: арифметика, извлечение факта из письма, счёт, формат ответа. "
                     "Ниже 90% — сломано сжатие весов или настройки генерации.",
            ),
            MetricSpec(
                key='quality_language',
                column='Языковая целостность (%)',
                title="Языковая целостность",
                unit="%", digits=1,
                portal_field='quality_language', portal_mode=PORTAL_EXTENDED,
                hint="Доля русских ответов, в которых нет иероглифов, а кириллицы среди "
                     "букв не меньше 80%. Битое сжатие весов сваливается в чужой алфавит "
                     "раньше, чем начинает ошибаться по смыслу, — это самый ранний "
                     "признак.",
            ),
            MetricSpec(
                key='quality_repeat',
                column='Повторяемость (%)',
                title="Повторяемость ответа",
                unit="%", digits=1,
                portal_field='quality_repeat', portal_mode=PORTAL_EXTENDED,
                hint="Доля запросов, на которых три одинаковых отправки дали буква в букву "
                     "одинаковый ответ. При нулевой температуре обязано быть 100%; "
                     "расхождение указывает на объединение запросов в пачки или на "
                     "ускоритель генерации. Движок, не принимающий seed, даёт пропуск.",
            ),
        ),
        run=_run_quality,
        default_enabled=False,
    ),
    # Тест идёт от полутора до семи минут: ходов столько, сколько их в
    # `STEP_COUNT`, история к концу вырастает примерно до двадцати восьми тысяч,
    # и каждый ход платит
    # за её чтение. Разброс — это и есть работа кэша префикса: со включённым
    # кэшем ход дочитывает только новый кусок, без него каждый раз перечитывает
    # всю переписку заново. По умолчанию выключен: он отвечает на вопрос
    # «как сборка держит длинную агентскую сессию», а не «как быстро
    # она отвечает»
    TestSpec(
        id="agent_trajectory",
        title="Агентская траектория: инструменты на растущей истории",
        short_title="агентская траектория",
        description=(
            f"{STEP_COUNT} ходов заранее записанной рабочей сессии агента: "
            f"{len(TRAJECTORY_TOOLS)} инструментов в каждом запросе, история "
            "растёт почти "
            "до двадцати восьми тысяч токенов. Ловит то, чего не видно на однократном "
            "запросе: как по ходу сессии портится вызов инструментов, работает "
            "ли кэш и цел ли шаблон чата."
        ),
        explainer=(
            "Тест изображает рабочую сессию агента — такого, каким пользуются "
            f"внутри редактора кода: {STEP_COUNT} ходов подряд, в каждом запросе "
            f"{len(TRAJECTORY_TOOLS)} описаний инструментов (чтение и правка "
            "файлов, поиск по "
            "репозиторию, запуск тестов, git, запрос к базе, чтение метрик, "
            "ожидание задания планировщика, комментарий в ревью), а история "
            "переписки растёт от двух до двадцати восьми тысяч токенов. Сценарий "
            "деловой и доигран до конца рабочего дня: ночной импорт накладных упал, "
            "надо по журналу найти причину, поправить файл, прогнать тесты, "
            "закоммитить, завести задачу, починить упавший тест, дотянуть правку "
            "до второго контура, ответить в ревью, выложить сборку на предпрод, "
            "дождаться ночного задания, посмотреть метрики, откатить неудачную "
            "часть и предупредить дежурных. Сессия "
            "записана заранее и целиком: ответы «ассистента» и результаты "
            "инструментов — заготовленные константы, на самом деле ничего не "
            "исполняется, а ответ модели идёт только в оценку и на дальнейший ход "
            "теста не влияет; свободная сессия каждый раз давала бы разное число "
            "ходов и разную длину переписки, и сравнивать по ней две сборки было бы "
            "нельзя. Смысл в том, что однократный короткий запрос не показывает "
            "ничего из того, что ломается в длинной сессии: вызов инструментов "
            "портится по мере роста истории, шаблон чата разваливается на первом же "
            "возвращённом результате инструмента, а кэш ведёт себя совсем не так, "
            "как на искусственном повторе одного и того же промпта. Читать "
            "результат стоит начиная с переиспользования кэша: у правильно "
            "настроенной сборки оно около 90%, а падение до четверти означает, что "
            "каждый ход перечитывает всю историю заново — и время хода вырастает "
            "вдвое. Часть объявленных инструментов — приманки: их не ждёт ни один "
            "ход сессии, но по имени и описанию они соседние с настоящими "
            "(«хвост журнала» рядом с чтением журнала, «применить патч» рядом "
            "с правкой файла). Взятая приманка — это заведомая ошибка выбора, "
            "а не сбившийся порядок ходов, и именно она отличает сломанный "
            "шаблон чата от невезения. "
            "Точность вызова инструментов у исправной сборки стопроцентная, "
            "просадка ниже девяноста — повод смотреть пошаговую разбивку; а рост "
            "времени ожидания меньше единицы не ошибка, а признак работающего кэша: "
            "первый ход платит за холодное чтение всей истории, следующие "
            "дочитывают только новый кусок."
        ),
        metrics=(
            MetricSpec(
                key='agent_tool_accuracy',
                column='Точность вызова инструментов (%)',
                title="Точность вызова инструментов",
                unit="%", digits=1,
                portal_field='agent_tool_accuracy', portal_mode=PORTAL_EXTENDED,
                hint="Доля ходов, на которых модель взяла именно тот инструмент, который "
                     "нужен, и заполнила его поля правильно. У исправной сборки 100%; "
                     "модель, не умеющая вызывать инструменты, даёт ноль и прогон не "
                     "роняет.",
            ),
            MetricSpec(
                key='agent_cache_reuse',
                column='Переиспользование кэша (%)',
                title="Переиспользование кэша префикса",
                unit="%", digits=1,
                portal_field='agent_cache_reuse', portal_mode=PORTAL_EXTENDED,
                hint="Какая доля переписки на очередном ходе бралась готовой, а не "
                     "перечитывалась заново (по ходам со второго). Самая ценная метрика "
                     "теста: около 90% — кэш работает как надо, около четверти — каждый "
                     "ход перечитывает всё сначала. Движок, не сообщающий этих чисел, "
                     "оставляет метрику пустой: у vLLM их отдаёт ключ запуска "
                     "--enable-prompt-tokens-details, у llama.cpp они есть всегда.",
            ),
            MetricSpec(
                key='agent_ttft_growth',
                column='Рост TTFT по сессии (x)',
                title="Рост TTFT по ходу сессии",
                unit="раз", digits=2,
                portal_field='agent_ttft_growth', portal_mode=PORTAL_EXTENDED,
                lower_is_better=True,
                hint="Во сколько раз дольше ждать первого символа на последнем ходе по "
                     "сравнению с первым. Без кэша растёт вслед за длиной переписки. "
                     "Значение меньше единицы — не ошибка: с кэшем "
                     "первый ход платит за холодный префилл целиком, а следующие "
                     "дочитывают только новый кусок, и первый ход оказывается самым "
                     "долгим (на живом llama.cpp 0.60 против 2.37 без кэша).",
            ),
            MetricSpec(
                key='agent_turn_median',
                column='Медианное время хода (с)',
                title="Медианное время хода",
                unit="сек", digits=2,
                portal_field='agent_turn_median', portal_mode=PORTAL_EXTENDED,
                lower_is_better=True,
                hint="Сколько занимает один ход агента целиком, от запроса до готового "
                     "ответа. Меньше — лучше; это то, что пользователь чувствует "
                     "напрямую.",
            ),
        ),
        run=_run_agent_trajectory,
        skip_reason=_no_context_for_trajectory,
        default_enabled=False,
    ),
    TestSpec(
        id="concurrency",
        title="Ёмкость: лестница параллельности",
        short_title="ёмкость",
        description=(
            "Одновременные запросы ступенями 1, 2, 4 … 64: как суммарная скорость "
            "сервера и скорость каждого пользователя меняются с ростом батча. "
            "Даёт ёмкость реплики — сколько пользователей она держит, пока каждый "
            "видит не меньше 20 ток/сек."
        ),
        explainer=(
            "Тест отвечает на вопрос, ради которого обычно и затевают замер: "
            "сколько людей одновременно выдержит одна реплика, прежде чем текст "
            "начнёт ползти по экрану медленнее, чем его читают. На каждой "
            "ступени ровно столько запросов уходит одновременно, сколько написано "
            "на ступени, и так дважды; следующая ступень начинается после "
            "предыдущей. Пока батч маленький, карта почти всё время ждёт, пока "
            "из памяти приедут веса, и лишние пользователи достаются ей почти "
            "даром: суммарная скорость растёт, скорость каждого почти не падает. "
            "Дальше она упирается в вычисления или в число слотов движка — "
            "суммарная скорость выходит на полку, а каждый пользователь получает "
            "всё меньше. Время между токенами снимается внутри каждого ответа, "
            "и в зачёт идёт его 95-й перцентиль: среднее прячет рывки, которые "
            "видит каждый. Ёмкость — наибольший батч, при котором этот перцентиль "
            "не больше 50 мс, то есть не меньше 20 ток/сек на пользователя. "
            "Ступень сверх числа слотов движка делается одна и помечается: там "
            "половина запросов стоит в очереди, и в ёмкость она не идёт. Если "
            "ёмкость упёрлась в слоты при запасе по скорости — лечится это "
            "настройкой запуска, а не второй картой."
        ),
        metrics=(
            MetricSpec(
                key='capacity_at_itl',
                portal_mode=PORTAL_EXTENDED, portal_field='capacity_at_itl',
                column='Ёмкость при ITL ≤ 50 мс (запросов)',
                title="Ёмкость при ITL ≤ 50 мс",
                unit="запросов", digits=0,
                hint="Сколько одновременных запросов реплика держит, пока 95% "
                     "интервалов между токенами укладываются в 50 мс — то есть каждый "
                     "пользователь видит не меньше 20 ток/сек. Ноль — даже один "
                     "пользователь получает текст медленнее порога.",
            ),
            MetricSpec(
                key='capacity_peak_tps',
                portal_mode=PORTAL_EXTENDED, portal_field='capacity_peak_tps',
                column='Пиковая суммарная скорость (ток/сек)',
                title="Пиковая суммарная скорость",
                unit="ток/сек", digits=1,
                hint="Наибольшая суммарная скорость сервера на лестнице — потолок "
                     "пропускной способности реплики, без ступени сверх слотов.",
            ),
            MetricSpec(
                key='capacity_peak_batch',
                portal_mode=PORTAL_EXTENDED, portal_field='capacity_peak_batch',
                column='Батч пиковой скорости',
                title="Батч пиковой скорости",
                unit="запросов", digits=0,
                hint="На скольких одновременных запросах достигнута пиковая "
                     "суммарная скорость.",
            ),
            MetricSpec(
                key='capacity_user_drop',
                portal_mode=PORTAL_EXTENDED, portal_field='capacity_user_drop',
                column='Падение скорости на пользователя (%)',
                title="Падение скорости на пользователя",
                unit="%", digits=1,
                lower_is_better=True,
                hint="Насколько каждый пользователь получает текст медленнее "
                     "на батче пиковой скорости, чем в одиночку. Цена пиковой "
                     "пропускной способности.",
            ),
        ),
        run=_run_concurrency,
        skip_reason=_single_slot,
        default_enabled=False,
    ),
)


TESTS_BY_ID: Dict[str, TestSpec] = {spec.id: spec for spec in TESTS}


def all_metrics() -> List[MetricSpec]:
    """Все метрики реестра в порядке объявления тестов"""
    return [metric for spec in TESTS for metric in spec.metrics]


METRICS_BY_KEY: Dict[str, MetricSpec] = {m.key: m for m in all_metrics()}

# Тест-владелец каждой метрики: тесты вправе считать чужие метрики
# (пропускная способность снимается с параллельного прогона), а в схеме
# результата метрика обязана лежать у того, кто её объявил
OWNER_BY_METRIC: Dict[str, str] = {
    metric.key: spec.id for spec in TESTS for metric in spec.metrics
}


def metric_columns() -> List[str]:
    """Заголовки колонок в порядке реестра, без метрик, которых нет в CSV"""
    return [m.column for m in all_metrics() if m.column]


def default_test_flags() -> Dict[str, bool]:
    """Набор тестов по умолчанию — то, что видит пользователь при первом запуске"""
    return {spec.id: spec.default_enabled for spec in TESTS if spec.selectable}


def empty_metrics() -> Dict[str, object]:
    """
    Пустой результат прогона: все метрики объявлены, ни одна не посчитана

    None означает «тест не запускали», и в CSV такая метрика уходит пустой
    ячейкой, а не нулём: ноль читался бы как «померили и получилось ноль».
    Исключения — статус кэша префикса и его вспомогательные поля: у них
    пустое значение своего типа.
    """
    values: Dict[str, object] = {m.key: None for m in all_metrics()}
    values['prefix_cache_status'] = ''
    values['prefix_cache_hit'] = False
    values['prefix_cache_from_tokens'] = 0
    return values
