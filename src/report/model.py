"""
Модель отчёта: что показать и в каком порядке — отдельно от того, как рисовать

Между JSON прогона и HTML стоит промежуточный слой из таблиц, графиков и
заметок. Он нужен ровно затем, чтобы отчёт в окне приложения и отчёт в файле
показывали одно и то же: разметка у них разная (QTextBrowser понимает лишь
подмножество HTML), а содержание обязано совпадать до последней сноски.

Порядок разделов повторяет порядок тестов в реестре — тот же, в котором они
шли в прогоне. Метрики внутри раздела тоже берутся из реестра, вместе
с подписями, единицами и пояснениями: второй список названий здесь завёлся бы
ровно до первого переименования метрики.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

from core.agent_trajectory import CACHED_TOKENS_HINT
from core.concurrency import ConcurrencyStep, queued
from core.gpu_specs import report_ceiling
from core.trajectory_data import STEP_COUNT
from core.registry import (
    METHODOLOGY_VERSION,
    METRICS_BY_KEY,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_SKIPPED,
    STATUS_UNRELIABLE,
    TESTS,
    TESTS_BY_ID,
    MetricSpec,
)
from report.charts import (
    BETTER_DOWN,
    BETTER_UP,
    THEME_DARK,
    Bar,
    Series,
    Theme,
    bar_chart,
    format_number,
    format_tokens,
    line_chart,
    STYLE_DASHED,
)


# Цвета статусов — те же, что в окне приложения
STATUS_COLORS = {
    STATUS_OK: "#50fa7b",
    STATUS_SKIPPED: "#6272a4",
    STATUS_UNRELIABLE: "#ffb86c",
    STATUS_FAILED: "#ff5555",
}

STATUS_TITLES = {
    STATUS_OK: "выполнен",
    STATUS_SKIPPED: "не запускался",
    STATUS_UNRELIABLE: "недостоверен",
    STATUS_FAILED: "данных не дал",
}

STATUS_NOTES = {
    STATUS_SKIPPED: "тест не запускался",
    STATUS_FAILED: "тест не дал данных — проверьте, жив ли движок инференса",
    STATUS_UNRELIABLE: "замер не прошёл проверку достоверности",
}

MODE_TITLES = {
    "network": "по сети из приложения",
    "local": "на сервере через агент",
}

# Виды заметок: от них зависит только цвет полосы слева
NOTE_INFO = "info"
NOTE_GOOD = "good"
NOTE_WARN = "warn"
NOTE_BAD = "bad"


@dataclass
class Cell:
    """Ячейка таблицы: текст плюс то, как его подать"""

    text: str = ""
    color: Optional[str] = None
    bold: bool = False
    # Правое выравнивание у чисел: колонка значений читается сверху вниз,
    # и разряды должны стоять под разрядами
    numeric: bool = False


@dataclass
class Table:
    """Таблица раздела"""

    columns: List[str]
    rows: List[List[Cell]] = field(default_factory=list)
    title: str = ""
    note: str = ""
    # Ширины колонок в процентах; пусто — браузер решает сам
    widths: Tuple[int, ...] = ()


@dataclass
class Chart:
    """
    График: данные, готовый SVG и подпись под ним

    Данные лежат рядом с картинкой не для красоты: страница отчёта рисует
    графики скриптом — с наведением, тултипами и легендой-переключателем, —
    и ей нужны сами точки. SVG при этом никуда не делся: он показывается
    в окне приложения, попадает в печать и остаётся единственной картинкой
    там, где скрипты выключены.
    """

    svg: str
    title: str = ""
    note: str = ""
    # «line» или «bar» — что именно рисовать по данным ниже
    kind: str = ""
    series: List[Series] = field(default_factory=list)
    bars: List[Bar] = field(default_factory=list)
    x_label: str = ""
    y_label: str = ""
    x_log: bool = False
    x_format: str = "number"
    y_digits: Optional[int] = None
    # Куда на этом графике «хорошо»: `BETTER_UP` или `BETTER_DOWN`. Пометка
    # обязана быть у каждого графика — соседние картинки в отчёте выглядят
    # одинаково, а растущая кривая на них означает противоположное
    better: str = ""


@dataclass
class Note:
    """Замечание к разделу — то, что цифрами не сказать"""

    text: str
    kind: str = NOTE_INFO


Block = Union[Table, Chart, Note]


@dataclass
class Section:
    """Раздел отчёта"""

    title: str
    anchor: str = ""
    lead: str = ""
    status: str = ""
    status_note: str = ""
    blocks: List[Block] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        """В разделе нечего показывать"""
        return not self.blocks


@dataclass
class Card:
    """Крупная цифра в шапке: то, ради чего отчёт вообще открывают"""

    title: str
    value: str
    unit: str = ""
    note: str = ""
    color: Optional[str] = None


@dataclass
class Report:
    """Отчёт целиком"""

    title: str
    subtitle: str = ""
    cards: List[Card] = field(default_factory=list)
    sections: List[Section] = field(default_factory=list)
    theme: Theme = THEME_DARK
    # Идентификатор прогона: по нему замер воспроизводится байт в байт,
    # поэтому он стоит в отчёте, а не только в базе
    run_id: str = ""
    # Шапка: что за модель, на чём и какой версии. Три вещи, без которых
    # отчёт нельзя ни сравнить с другим, ни повторить, поэтому они вынесены
    # отдельными полями, а не растворены в подзаголовке
    model: str = ""
    engine: str = ""
    engine_version: str = ""


# --- Построение графиков -----------------------------------------------------
#
# Обе функции ниже делают одну и ту же работу дважды: рисуют SVG и складывают
# те же самые данные в блок. Иначе интерактивный график на странице и картинка
# в окне приложения разошлись бы при первой же правке — а это два вида одного
# замера, и расходиться им нельзя.


def _line_block(series: Sequence[Series], *, theme: Theme, better: str,
                title: str = "", note: str = "",
                x_label: str = "", y_label: str = "",
                x_log: bool = False, x_format: str = "number",
                y_digits: Optional[int] = None) -> Chart:
    """Линейный график: точки замеров, подписи осей и направление «лучше»"""
    usable = [item for item in series if item.usable]
    return Chart(
        svg=line_chart(usable, x_label=x_label, y_label=y_label, x_log=x_log,
                       x_format=x_format, y_digits=y_digits, better=better,
                       theme=theme),
        title=title, note=note, kind="line", series=usable,
        x_label=x_label, y_label=y_label, x_log=x_log, x_format=x_format,
        y_digits=y_digits, better=better)


def _bar_block(bars: Sequence[Bar], *, theme: Theme, better: str,
               title: str = "", note: str = "", y_label: str = "",
               y_digits: Optional[int] = None) -> Chart:
    """Столбчатый график: величины с разбросом замеров"""
    items = list(bars)
    return Chart(
        svg=bar_chart(items, y_label=y_label, y_digits=y_digits, better=better,
                      theme=theme),
        title=title, note=note, kind="bar", bars=items,
        y_label=y_label, y_digits=y_digits, better=better)


# --- Доступ к данным ---------------------------------------------------------
#
# Отчёт строится из словарей — так результат приходит и из `RunResult.to_dict()`,
# и из колонки `raw_json` базы, и по сети от сервиса. Датаклассы сюда не
# добираются вовсе, поэтому ни один разбор ниже не делает `getattr`.


def _dig(source: object, *path: str, default=None):
    """Значение по цепочке ключей; отсутствующее звено даёт умолчание"""
    current = source
    for key in path:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
        if current is None:
            return default
    return current


def _tests(data: Dict) -> Dict[str, Dict]:
    """Тесты прогона словарями"""
    tests = data.get("tests")
    return tests if isinstance(tests, dict) else {}


def flat_metrics(data: Dict) -> Dict[str, object]:
    """
    Все метрики прогона одним словарём

    Тот же плоский вид, в каком метрики уходят в базу и на портал. Считается
    здесь заново, а не берётся из `runner`, чтобы отчёт зависел только от JSON
    и строился по файлу, поднятому откуда угодно.
    """
    values: Dict[str, object] = {}
    for outcome in _tests(data).values():
        metrics = outcome.get("metrics") if isinstance(outcome, dict) else None
        if isinstance(metrics, dict):
            values.update(metrics)
    return values


def _status(data: Dict, test_id: str) -> str:
    """Статус теста или пусто, если такого теста в прогоне не было"""
    outcome = _tests(data).get(test_id)
    return str(outcome.get("status") or "") if isinstance(outcome, dict) else ""


def _details(data: Dict, test_id: str) -> Dict:
    """Подробности теста"""
    outcome = _tests(data).get(test_id)
    details = outcome.get("details") if isinstance(outcome, dict) else None
    return details if isinstance(details, dict) else {}


def _number(value: object) -> Optional[float]:
    """Число или ничего: в JSON метрика может прийти строкой или пустой"""
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def _metric_text(metric: MetricSpec, values: Dict[str, object]) -> str:
    """Значение метрики так, как его показывают человеку"""
    value = values.get(metric.key)
    if metric.is_number:
        number = _number(value)
        return format_number(number, metric.digits) if number is not None else "—"
    return str(value) if value else "—"


# --- Примечания к метрикам ---------------------------------------------------


def _spread(stats: Dict, key: str, digits: int = 2) -> str:
    """Разброс серии замеров: в колонке значения стоит медиана, здесь границы"""
    series = _dig(stats, key) or {}
    count = series.get("count")
    if not count:
        return ""
    return (f"мин {format_number(_number(series.get('minimum')), digits)}, "
            f"макс {format_number(_number(series.get('maximum')), digits)}, "
            f"p95 {format_number(_number(series.get('p95')), digits)} — "
            f"по {count} замерам")


def _metric_note(metric: MetricSpec, data: Dict, values: Dict[str, object]) -> str:
    """
    Примечание к строке метрики

    Прочерк без объяснения читается как «движок так умеет», хотя означает
    «замер не состоялся». Поэтому у каждой пустой метрики здесь стоит причина.
    """
    key = metric.key
    stats = _dig(_details(data, "latency"), "stats") or {}

    if key in ("ttft_short", "ttft_prompt"):
        return _spread(stats, key, 3)
    if key == "gen_tps":
        return _spread(stats, key)
    if key == "decode_tps":
        note = _spread(stats, key)
        if not note and values.get("decode_tps") is None:
            return "движок отдаёт ответ пачками — замер пропущен"
        return note

    if key == "prefill_tps":
        points = _dig(stats, "prefill", "points") or []
        if _number(values.get("prefill_tps")):
            return f"по {len(points)} точкам лестницы длин" if points else ""
        outcome = _tests(data).get("prefill") or {}
        return str(outcome.get("reason") or "") or "замер не проводился"
    if key == "prefill_overhead_s":
        return "постоянная часть TTFT, не зависящая от длины промпта"
    if key == "prefill_r2":
        return "порог публикации — 0.95"

    if key == "prefix_cache_status":
        points = _details(data, "prefix_cache").get("points") or []
        return ", ".join(
            f"{point.get('prompt_tokens', 0)} ток. → "
            f"{format_number(_number(point.get('gain')), 1)}x"
            for point in points if isinstance(point, dict)
        ) or "нет данных по точкам"
    if key == "prefix_cache_gain":
        return "медиана по точкам длины промпта"

    if key == "context_declared":
        source = _details(data, "context_scaling").get("context_source")
        return f"прочитано у движка: {source}" if source else ""
    if key == "context_verified":
        details = _details(data, "context_scaling")
        curves = details.get("curves") or []
        if not curves:
            return ""
        note = f"проверено точек лестницы: {len(curves)}"
        # Доля от заявленного — единственное, чем это число сравнивается
        # с другим прогоном: сами токены упираются в потолок движка, то есть
        # в настройку запуска, а не в предел модели
        verified = _number(values.get("context_verified"))
        declared = _number(values.get("context_declared"))
        if verified and declared:
            note = f"{verified / declared:.0%} заявленного, {note}"
        return note

    if key in ("context_prefill_falloff", "context_decode_falloff"):
        name = "prefill" if key.endswith("prefill_falloff") else "decode"
        stats = _details(data, "context_scaling").get("falloff") or {}
        stats = stats.get(name) if isinstance(stats, dict) else None
        if not isinstance(stats, dict):
            return ""
        octaves = _number(stats.get("octaves"))
        raw = _number(stats.get("raw"))
        if octaves is None or raw is None:
            return ""
        return (f"на отрезке {int(stats.get('from_tokens') or 0)} → "
                f"{int(stats.get('to_tokens') or 0)} ток. — это "
                f"{format_number(octaves, 1)} удвоения, от конца к концу "
                f"{format_number(raw, 2)}x")

    if key == "agent_cache_reuse" and values.get("agent_cache_reuse") is None:
        return CACHED_TOKENS_HINT

    return ""


# --- Пояснения к разделам ----------------------------------------------------
#
# Человек, открывший отчёт впервые, видит колонку одинаковых «ток/сек» и не
# знает, чем эти числа друг от друга отличаются. Развёрнутое пояснение к тесту
# объявлено в реестре ровно один раз — и вкладка «Параметры», и отчёт берут
# его оттуда. Второй копии этих слов здесь не заводим: разойдутся.


# Сколько знаков пояснений раздел выдерживает, не превращаясь в стену текста.
# Разделы «Скорость» и «Латентность» покрывают по нескольку тестов сразу,
# и полный пересказ всех пяти читать никто не станет: в бюджет помещаются два
# самых важных, остальное досказывают примечания под графиками и подсказки
# в таблице метрик
LEAD_BUDGET = 2200


def _explainer(spec) -> str:
    """
    Развёрнутое пояснение теста

    Поле `explainer` в реестре появилось позже описания под чекбоксом, поэтому
    читается устойчиво: пока его нет, в отчёт идёт то же описание.
    """
    text = getattr(spec, "explainer", "") or getattr(spec, "description", "")
    return str(text or "").strip()


def _section_lead(data: Dict, hook: str, test_ids: Sequence[str]) -> str:
    """
    Абзац над разделом: пояснения его тестов человеческими словами

    Тесты перечисляются в порядке важности для раздела, а не в порядке реестра:
    из пяти тестов скорости пояснить надо прежде всего базовый и суммарный.
    Тесты, которых в прогоне не было, пропускаются — рассказывать про замер,
    которого нет в отчёте, незачем.

    `hook` — короткая подводка на случай, когда реестр пояснения не дал.
    Ставить её перед пояснением нельзя: она пересказывает его первую фразу,
    и абзац начинался бы с одного и того же дважды.
    """
    present = [test_id for test_id in test_ids if _status(data, test_id)]
    parts: List[str] = []
    used = 0
    seen = set()
    for test_id in (present or list(test_ids)):
        spec = TESTS_BY_ID.get(test_id)
        text = _explainer(spec) if spec is not None else ""
        if not text or text in seen:
            continue
        # Первое пояснение идёт всегда: раздел без единого слова объяснения
        # хуже длинного абзаца
        if parts and used + len(text) > LEAD_BUDGET:
            break
        seen.add(text)
        parts.append(text)
        used += len(text) + 1
    return " ".join(parts).strip() or hook


# Строка шапки → поле, у которого бывает происхождение. Перечислены только
# те, что движок умеет сообщить о себе сам: у описания прогона источник всегда
# человек, и пометка напротив каждой строки была бы шумом
SOURCE_FIELDS = {
    "Модель": "model",
    "Квантование": "quantization",
    "Движок инференса": "inference",
    "Версия движка": "inference_version",
    "Параметры запуска": "launch_args",
    "Видеокарты": "gpu_models",
}

SOURCE_TITLES = {
    "engine": "замер",
    "user": "введено",
}


# --- Разделы -----------------------------------------------------------------


def _cache_and_spec(data):
    kv = _dig(data, "environment", "engine_kv_cache") or {}
    spec = _dig(data, "environment", "engine_spec_decode") or {}
    kv_parts = [str(kv["dtype"])] if kv.get("dtype") else []
    if kv.get("capacity_tokens"):
        kv_parts.append(f"{kv['capacity_tokens']} токенов")
    if kv.get("bytes_per_token"):
        kv_parts.append(f"{kv['bytes_per_token']:g} Б/токен ({kv.get('source') or 'оценка'})")
    name = spec.get("method") or ("включён" if spec.get("enabled") else "")
    if spec.get("draft_length"):
        name += f" · черновик {spec['draft_length']:g} ток."
    return {"KV-кэш": ", ".join(kv_parts), "Спекулятивный декодинг": name}


def _header_section(data: Dict, params: Dict,
                    values: Optional[Dict[str, object]] = None) -> Section:
    """
    Что мерили и можно ли этому верить

    `values` — плоские метрики строки истории. У строки без полного JSON версия
    методики и режим замера лежат только там, и без них шапка объявляла бы
    старый прогон посчитанным по текущей методике, а предупреждение о том, что
    строки разных версий нельзя класть на один график, не появлялось бы вовсе.
    """
    values = values or {}
    target = data.get("target") if isinstance(data.get("target"), dict) else {}
    section = Section(title="Что мерили", anchor="target")

    # Происхождение полей шапки: что снято с движка замером, а что набрано
    # руками. Прогон, где модель заявлена одна, а на сервере запущена другая,
    # выглядит совершенно нормально — и именно поэтому источник надо показать
    sources = target.get("sources") if isinstance(target.get("sources"), dict) else {}
    if not sources and isinstance(params.get("meta_sources"), dict):
        sources = params["meta_sources"]

    def row(name: str, value: object) -> Optional[List[Cell]]:
        text = "" if value is None else str(value)
        if not text.strip():
            return None
        cells = [Cell(name), Cell(text)]
        if sources:
            origin = sources.get(SOURCE_FIELDS.get(name, ""), "")
            cells.append(Cell(SOURCE_TITLES.get(origin, "")))
        return cells

    gpus = params.get("gpu_models") or target.get("gpu_models") or []
    if isinstance(gpus, str):
        gpus = [gpus]
    gpu_count = params.get("gpu_count") or target.get("gpu_count") or 0
    gpu_text = ", ".join(str(name) for name in gpus if name)
    if gpu_count and gpu_text:
        gpu_text = f"{gpu_text} × {gpu_count}"

    # Порядок один и тот же: полный JSON прогона, потом шапка от окна, потом
    # плоские метрики строки истории. Умолчание — только когда не сказал никто
    mode = str(data.get("measure_mode") or params.get("measure_mode")
               or values.get("measure_mode") or "network")
    version = (data.get("methodology_version")
               or params.get("methodology_version")
               or values.get("methodology_version")
               or METHODOLOGY_VERSION)

    # Чем движок выбирал токен. Строка в шапке, а не в примечании: два
    # прогона одной модели с разным сэмплированием — это два разных замера,
    # и увидеть это надо там же, где смотрят на параллельность и потолок
    determinism = data.get("determinism") if isinstance(data.get("determinism"), dict) else {}
    sampling = determinism.get("sampling") if isinstance(determinism.get("sampling"), dict) else {}
    sampling_text = str(sampling.get("summary") or "")

    candidates = [
        ("Модель", params.get("model") or target.get("model")),
        ("Квантование", params.get("quantization") or target.get("quantization")),
        ("Движок инференса", params.get("inference") or target.get("inference")),
        ("Версия движка", params.get("inference_version")
         or target.get("inference_version")),
        ("Адрес движка", params.get("base_url") or target.get("base_url")),
        ("Параметры запуска", params.get("launch") or target.get("launch_args")),
        ("Видеокарты", gpu_text),
        ("Описание", params.get("description") or target.get("description")),
        ("Параллельных запросов", params.get("parallel") or target.get("parallel")),
        ("Замеров в серии", params.get("runs") or target.get("runs")),
        ("Токенов в длинном прогоне", params.get("long_tokens")
         or target.get("long_tokens")),
        ("Запуск в Docker", "да" if (params.get("is_docker")
                                     or target.get("is_docker")) else ""),
        ("Сэмплирование", sampling_text),
        *_cache_and_spec(data).items(),
        ("Режим замера", MODE_TITLES.get(mode, mode)),
        ("Версия методики", version),
        ("Начало прогона", data.get("started_at") or params.get("started_at")),
        ("Конец прогона", data.get("finished_at") or params.get("finished_at")),
        ("Идентификатор прогона", data.get("run_id") or params.get("run_id")),
    ]
    rows = [item for item in (row(name, value) for name, value in candidates) if item]
    if sources:
        section.blocks.append(Table(
            columns=["Параметр", "Значение", "Откуда"], rows=rows,
            widths=(28, 56, 16),
            note="«Замер» — значение снято с движка во время прогона; "
                 "«введено» — набрано в окне руками и движком не подтверждено."))
    else:
        section.blocks.append(Table(columns=["Параметр", "Значение"], rows=rows,
                                    widths=(32, 68)))

    if int(version or 0) != METHODOLOGY_VERSION:
        section.blocks.append(Note(
            f"Прогон посчитан по методике версии {version}, текущая — "
            f"{METHODOLOGY_VERSION}. Строки разных версий нельзя класть "
            "на один график.", NOTE_WARN))

    notes = determinism.get("notes") or []
    if determinism and not determinism.get("guaranteed", True):
        section.blocks.append(Note(
            "Детерминизм не гарантирован: движок не принял seed, запрос ушёл "
            "без него. Повторный прогон даст другие числа — сравнивать эту "
            "строку с обычными нельзя. " + "; ".join(str(n) for n in notes),
            NOTE_BAD))
    elif notes:
        section.blocks.append(Note(
            "Детерминизм подтвердить нечем: " + "; ".join(str(n) for n in notes),
            NOTE_INFO))

    mismatch = _dig(data, "environment", "environment_mismatch") or []
    if mismatch:
        section.blocks.append(Note(
            "Расхождение окружения: " + "; ".join(str(item) for item in mismatch)
            + ". Движок запущен не так, как заявлено — именно это однажды "
              "испортило замер целиком.", NOTE_BAD))

    errors = data.get("errors") or []
    if errors:
        section.blocks.append(Note(
            "Ошибки прогона: " + "; ".join(str(item) for item in errors), NOTE_BAD))

    return section


def _metrics_table(test_ids: Sequence[str], data: Dict,
                   values: Dict[str, object]) -> Optional[Table]:
    """Таблица метрик по тестам реестра: значение, единица, примечание, смысл"""
    rows: List[List[Cell]] = []
    for test_id in test_ids:
        spec = TESTS_BY_ID.get(test_id)
        if spec is None:
            continue
        for metric in spec.metrics:
            if not metric.show_in_results:
                continue
            if metric.key not in values and not _status(data, test_id):
                continue
            rows.append([
                Cell(metric.title),
                Cell(_metric_text(metric, values), numeric=metric.is_number,
                     bold=True),
                Cell(metric.unit),
                Cell(_metric_note(metric, data, values)),
                Cell(metric.hint),
            ])
    if not rows:
        return None
    return Table(
        columns=["Метрика", "Значение", "Ед.изм.", "Примечание", "Что это значит"],
        rows=rows, widths=(22, 10, 8, 26, 34))


def _status_blocks(data: Dict, test_ids: Sequence[str]) -> List[Block]:
    """Строки статусов тестов раздела — почему у метрики нет числа"""
    blocks: List[Block] = []
    for test_id in test_ids:
        status = _status(data, test_id)
        spec = TESTS_BY_ID.get(test_id)
        if not status or status == STATUS_OK or spec is None:
            continue
        outcome = _tests(data).get(test_id) or {}
        reason = str(outcome.get("reason") or "") or str(outcome.get("error") or "")
        note = STATUS_NOTES.get(status, status)
        text = f"{spec.name}: {note}"
        if reason:
            text += f" — {reason}"
        kind = NOTE_BAD if status == STATUS_FAILED else (
            NOTE_WARN if status == STATUS_UNRELIABLE else NOTE_INFO)
        blocks.append(Note(text, kind))
    return blocks


def _speed_section(data: Dict, values: Dict[str, object], theme: Theme) -> Section:
    """Скорость генерации: последовательно, под нагрузкой и суммарно"""
    ids = ("seq_no_so", "seq_so", "par_no_so", "par_so", "throughput")
    # Порядок для пояснения — не порядок реестра: рассказывать надо сперва
    # про базовую скорость и суммарную пропускную, остальное — их варианты
    section = Section(
        title="Скорость генерации", anchor="speed",
        lead=_section_lead(
            data, "Один пользователь против нагрузки и цена JSON-схемы.",
            ("seq_no_so", "throughput", "par_no_so", "seq_so", "par_so")))

    bars = [
        Bar("Последовательный без SO", _number(values.get("seq_no_so"))),
        Bar("Последовательный с SO", _number(values.get("seq_so"))),
        Bar("Параллельный без SO", _number(values.get("par_no_so"))),
        Bar("Параллельный с SO", _number(values.get("par_so"))),
    ]
    bars = [bar for bar in bars if bar.value]
    if bars:
        section.blocks.append(_bar_block(
            bars, theme=theme, better=BETTER_UP, y_label="ток/сек", y_digits=1,
            title="Скорость одного запроса",
            note="Проседание параллельных столбиков относительно "
                 "последовательных — норма: движок делит вычисления между "
                 "запросами. Разница «с SO» и «без SO» — цена грамматики."))

    throughput = [
        Bar("Пропускная без SO", _number(values.get("throughput_no_so"))),
        Bar("Пропускная с SO", _number(values.get("throughput_so"))),
    ]
    throughput = [bar for bar in throughput if bar.value]
    if throughput:
        section.blocks.append(_bar_block(
            throughput, theme=theme, better=BETTER_UP, y_label="ток/сек", y_digits=1,
            title="Суммарная скорость сервера",
            note="Главная цифра многопользовательского сценария: сколько "
                 "токенов в секунду выдаёт сервер на всех запросах сразу."))

    table = _metrics_table(ids, data, values)
    if table:
        section.blocks.append(table)
    section.blocks.extend(_status_blocks(data, ids))
    return section


def _latency_section(data: Dict, values: Dict[str, object], theme: Theme) -> Section:
    """Отзывчивость и обработка входа, включая лестницу префилла"""
    ids = ("latency", "prefill")
    section = Section(
        title="Латентность и префилл", anchor="latency",
        lead=_section_lead(
            data, "Сколько ждёт пользователь и как быстро движок читает вход.",
            ids))

    stats = _dig(_details(data, "latency"), "stats") or {}

    def bar_from(key: str, title: str) -> Optional[Bar]:
        series = _dig(stats, key) or {}
        median = _number(series.get("median"))
        if not series.get("count") or median is None:
            return None
        return Bar(title, median,
                   low=_number(series.get("minimum")),
                   high=_number(series.get("maximum")),
                   note=f"по {series.get('count')} замерам")

    ttft_bars = [bar for bar in (bar_from("ttft_short", "TTFT короткий промпт"),
                                 bar_from("ttft_prompt", "TTFT деловой промпт"))
                 if bar]
    if ttft_bars:
        section.blocks.append(_bar_block(
            ttft_bars, theme=theme, better=BETTER_DOWN, y_label="секунды", y_digits=3,
            title="Время до первого токена",
            note="Столбик — медиана, усы — минимум и максимум серии. Широкие "
                 "усы означают, что движок отвечает нестабильно, и одной "
                 "медианой такой замер описывать нельзя."))

    speed_bars = [bar for bar in (bar_from("gen_tps", "Генерация от начала запроса"),
                                  bar_from("decode_tps", "Декодирование после TTFT"))
                  if bar]
    if speed_bars:
        section.blocks.append(_bar_block(
            speed_bars, theme=theme, better=BETTER_UP, y_label="ток/сек", y_digits=1,
            title="Скорость выдачи ответа",
            note="Разница между столбиками — это ровно ожидание первого "
                 "токена, размазанное по всему ответу."))

    section.blocks.extend(_prefill_blocks(stats, theme))
    ceiling = report_ceiling(data)
    if ceiling:
        tps, assumed = ceiling
        measured = _number(values.get("decode_tps"))
        message = f"Оценка потолка decode по чтению весов на батче 1 — {tps:.1f} ток/с."
        if measured is not None:
            message += f" Замер {measured:.1f} ток/с ({100 * measured / tps:.0f}% от оценки)."
        if assumed:
            message += " Принято равномерное размещение всех весов на GPU."
        section.blocks.append(Note(message))

    table = _metrics_table(ids, data, values)
    if table:
        section.blocks.append(table)
    section.blocks.extend(_status_blocks(data, ids))
    return section


def _prefill_blocks(stats: Dict, theme: Theme) -> List[Block]:
    """Лестница длин промпта: точки замера и прямая, по которой считан префилл"""
    prefill = _dig(stats, "prefill") or {}
    points = [p for p in (prefill.get("points") or []) if isinstance(p, dict)]
    if len(points) < 2:
        return []

    measured = Series(
        title="Замеры: время до первого токена",
        points=[(float(p.get("prompt_tokens") or 0), float(p.get("ttft") or 0.0))
                for p in points if p.get("prompt_tokens") and p.get("ttft")],
    )
    if len(measured.points) < 2:
        return []

    series = [measured]
    tps = _number(prefill.get("prefill_tps"))
    overhead = _number(prefill.get("overhead_s"))
    if tps and overhead is not None:
        # Та самая прямая `t(N) = a + N / s`, наклон которой и есть префилл.
        # Без неё график остаётся набором точек, и непонятно, откуда взялось
        # число в таблице
        xs = [x for x, _ in measured.points]
        series.append(Series(
            title="Прямая t = a + N/s, по которой считан префилл",
            points=[(x, overhead + x / tps) for x in (min(xs), max(xs))],
            style=STYLE_DASHED,
        ))

    note = ("Наклон прямой — скорость префилла, точка её пересечения с осью — "
            "постоянные накладные расходы запроса. Точки, легшие мимо прямой, "
            "означают, что мерить было нечего: результат тогда не публикуется.")
    if tps and overhead is not None:
        note += (f" Здесь получилось {format_number(tps, 0)} ток/сек при "
                 f"накладных {format_number(overhead, 3)} с.")
    r2 = _number(prefill.get("r_squared"))
    if r2 is not None:
        note += f" R² замера — {format_number(r2, 3)}."

    blocks: List[Block] = [_line_block(
        series, theme=theme, better=BETTER_DOWN,
        x_label="длина промпта, токенов",
        y_label="время до первого токена, с",
        x_log=True, x_format="tokens", y_digits=2,
        title="Лестница длин промпта",
        note=note,
    )]

    segments = Series("Чтение входа на отрезке лестницы", [
        (float(p["prompt_tokens"]), float(p["segment_tps"]))
        for p in points
        if p.get("prompt_tokens") and _number(p.get("segment_tps"))])
    if len(segments.points) >= 2:
        blocks.append(_line_block(
            [segments], theme=theme, better=BETTER_UP,
            x_label="длина промпта, токенов", y_label="ток/сек",
            x_log=True, x_format="tokens", y_digits=0,
            title="Скорость чтения входа по ступеням",
            note="Скорость считается по разности соседних ступеней, поэтому "
                 "постоянные накладные расходы запроса в неё не попадают. "
                 "Ровная линия означает, что число выше — честная скорость "
                 "префилла; проседание вправо — что на длинном промпте "
                 "движок читает вход медленнее, и сводное число это "
                 "усредняет. У нижней ступени отрезка нет, и на графике "
                 "её не будет."))

    blocks.append(_prefill_table(points))
    return blocks


def _prefill_table(points: Sequence[Dict]) -> Table:
    """Ступени лестницы числами: график показывает форму, таблица — величины"""
    rows: List[List[Cell]] = []
    for point in sorted(points, key=lambda p: _number(p.get("prompt_tokens")) or 0):
        samples = [x for x in (point.get("samples") or []) if _number(x) is not None]
        spread = (f"{format_number(min(samples), 3)}…{format_number(max(samples), 3)}"
                  if len(samples) > 1 else "—")
        cached = _number(point.get("cached_tokens"))
        rows.append([
            Cell(format_tokens(float(point.get("prompt_tokens") or 0)), numeric=True),
            Cell(format_number(_number(point.get("ttft")), 3), numeric=True),
            Cell(spread, numeric=True),
            Cell(format_number(_number(point.get("segment_tps")), 0), numeric=True),
            Cell("—" if not cached else format_tokens(cached),
                 numeric=True,
                 color=STATUS_COLORS[STATUS_UNRELIABLE] if cached else None),
        ])
    return Table(
        columns=["Длина промпта, ток.", "TTFT минимум, с", "Разброс замеров, с",
                 "Чтение входа, ток/сек", "Из кэша, ток."],
        rows=rows, title="Ступени лестницы",
        note="В регрессию идёт минимум по повторам: очередь, сборка мусора "
             "и сетевой джиттер время только добавляют. Непустая колонка "
             "кэша означает, что движок переиспользовал KV вопреки "
             "анти-кэш-маркеру — такая ступень занижена, и скорость "
             "на её отрезке завышена.")


def _prefix_cache_section(data: Dict, values: Dict[str, object],
                          theme: Theme) -> Section:
    """Переиспользование KV общего начала промпта"""
    section = Section(
        title="Кэш префикса", anchor="prefix-cache",
        lead=_section_lead(
            data, "Платит ли движок за общий системный промпт каждый раз "
                  "заново.", ("prefix_cache",)))
    points = [p for p in (_details(data, "prefix_cache").get("points") or [])
              if isinstance(p, dict)]

    if len(points) >= 2:
        cold = Series("Холодный запрос", [
            (float(p.get("prompt_tokens") or 0), float(p.get("cold_ttft") or 0.0))
            for p in points if p.get("prompt_tokens")])
        warm = Series("Повтор с тем же префиксом", [
            (float(p.get("prompt_tokens") or 0), float(p.get("warm_ttft") or 0.0))
            for p in points if p.get("prompt_tokens")])
        section.blocks.append(_line_block(
            [cold, warm], theme=theme, better=BETTER_DOWN,
            x_label="длина промпта, токенов",
            y_label="время до первого токена, с",
            x_log=True, x_format="tokens", y_digits=2,
            title="Первый токен: холодный запрос против повтора",
            note="Расхождение линий и есть работа кэша. Если они идут "
                 "вплотную, KV общего начала не переиспользуется, и длинный "
                 "системный промпт оплачивается на каждом запросе."))

    table = _metrics_table(("prefix_cache",), data, values)
    if table:
        section.blocks.append(table)
    section.blocks.extend(_status_blocks(data, ("prefix_cache",)))
    return section


def _context_section(data: Dict, values: Dict[str, object], theme: Theme) -> Section:
    """Деградация по длине контекста — главный раздел для подбора параметров"""
    section = Section(
        title="Длина контекста: деградация и поиск иголки", anchor="context",
        lead=_section_lead(
            data, "Во что превращаются заявленные токены по мере роста "
                  "контекста.", ("context_scaling",)))

    details = _details(data, "context_scaling")
    curves = [c for c in (details.get("curves") or []) if isinstance(c, dict)]
    points = [c for c in curves if c.get("prompt_tokens")]

    if points:
        needle_labels = [
            f"иголка {sum(1 for n in (c.get('needle') or []) if n.get('found'))}"
            f"/{len(c.get('needle') or [])}" if c.get("needle") else ""
            for c in points
        ]

        ttft = Series("Время до первого токена", [
            (float(c["prompt_tokens"]), float(c["ttft_s"]))
            for c in points if _number(c.get("ttft_s")) is not None],
            labels=needle_labels)
        if len(ttft.points) >= 2:
            section.blocks.append(_line_block(
                [ttft], theme=theme, better=BETTER_DOWN,
                x_label="длина контекста, токенов",
                y_label="время до первого токена, с",
                x_log=True, x_format="tokens", y_digits=1,
                title="Ожидание первого токена по длине контекста",
                note="Это то, что чувствует пользователь на длинном диалоге: "
                     "время растёт вместе с историей, которую движок обязан "
                     "перечитать. Подпись под точкой — на скольких глубинах "
                     "из трёх модель нашла спрятанный факт."))

        prefill = Series("Префилл на отрезке лестницы", [
            (float(c["prompt_tokens"]), float(c["prefill_tps"]))
            for c in points if _number(c.get("prefill_tps"))])
        if len(prefill.points) >= 2:
            section.blocks.append(_line_block(
                [prefill], theme=theme, better=BETTER_UP,
                x_label="длина контекста, токенов", y_label="ток/сек",
                x_log=True, x_format="tokens", y_digits=0,
                title="Скорость чтения входа",
                note="Скорость считается по разности соседних точек, поэтому "
                     "постоянные накладные расходы в неё не попадают. У первой "
                     "точки отрезка нет, и её на графике не будет."))

        decode = Series("Скорость выдачи токенов", [
            (float(c["prompt_tokens"]), float(c["decode_tps"]))
            for c in points if _number(c.get("decode_tps"))])
        if len(decode.points) >= 2:
            section.blocks.append(_line_block(
                [decode], theme=theme, better=BETTER_UP,
                x_label="длина контекста, токенов", y_label="ток/сек",
                x_log=True, x_format="tokens", y_digits=1,
                title="Скорость генерации по длине контекста",
                note="С ростом контекста внимание считается по всё большей "
                     "истории, и генерация замедляется. Именно эта кривая "
                     "показывает, до какой длины сборкой ещё можно "
                     "пользоваться."))

        relative = _relative_series(points)
        if relative:
            section.blocks.append(_line_block(
                relative, theme=theme, better=BETTER_UP,
                x_label="длина контекста, токенов",
                y_label="доля от первой точки",
                x_log=True, x_format="tokens", y_digits=2,
                title="Деградация относительно короткого контекста",
                note="Всё приведено к первой точке лестницы: единица — "
                     "скорость как на коротком промпте, 0.5 — вдвое медленнее. "
                     "Этот график и отвечает на вопрос «стало лучше или хуже» "
                     "после смены параметров запуска."))

        section.blocks.append(_context_table(points))

    stopped = details.get("stopped_reason")
    if stopped:
        section.blocks.append(Note(f"Лестница остановлена: {stopped}", NOTE_INFO))

    # Лестница дошла до потолка движка и остановилась сама. Без этой заметки
    # подтверждённый контекст читается как предел модели, хотя предел здесь
    # у ключа запуска: следующая точка сетки просто не влезла бы.
    #
    # Верхняя точка берётся из пройденных, а не из запланированной лестницы:
    # оборванный прогон оставляет в `ladder` длины, до которых дело не дошло,
    # и заметка обещала бы замер, которого не было
    ladder = [int(n) for n in (details.get("ladder") or []) if _number(n)]
    reached = [int(c.get("target_tokens") or 0) for c in points
               if _number(c.get("target_tokens"))]
    declared = _number(values.get("context_declared"))
    if ladder and reached and declared and not stopped and ladder[-1] == reached[-1]:
        top = reached[-1]
        if top * 2 > declared:
            section.blocks.append(Note(
                f"Верхняя точка лестницы — {top} ток.: следующее удвоение "
                f"({top * 2} ток.) в заявленный потолок {int(declared)} ток. "
                "уже не влезает. Подтверждённый контекст здесь ограничен "
                "настройкой запуска движка, а не моделью — с прогоном на другом "
                "потолке его сравнивают долей от заявленного и кривыми выше, "
                "а не самими токенами.", NOTE_INFO))

    slots = details.get("slots")
    if slots and int(slots or 0) > 1:
        section.blocks.append(Note(
            f"Движок запущен с {slots} слотами: заявленный контекст делится "
            "между ними, и на длинных точках лестница упрётся раньше, чем "
            "в потолок модели.", NOTE_WARN))

    table = _metrics_table(("context_scaling",), data, values)
    if table:
        section.blocks.append(table)
    section.blocks.extend(_status_blocks(data, ("context_scaling",)))
    return section


def _relative_series(points: Sequence[Dict]) -> List[Series]:
    """Кривые, приведённые к первой точке: во сколько раз стало хуже"""
    series: List[Series] = []
    for key, title, invert in (("prefill_tps", "Префилл", False),
                               ("decode_tps", "Генерация", False),
                               ("ttft_s", "Ожидание первого токена", True)):
        measured = [(float(c["prompt_tokens"]), _number(c.get(key)))
                    for c in points if _number(c.get(key))]
        if len(measured) < 2:
            continue
        base = measured[0][1]
        if not base:
            continue
        # У времени «лучше» — меньше, поэтому оно переворачивается: на общем
        # графике все кривые обязаны означать одно и то же — доля былой
        # производительности, и единица везде «как на коротком контексте»
        values = [(x, (base / value) if invert else (value / base))
                  for x, value in measured]
        series.append(Series(title, values))
    return series


def _context_table(points: Sequence[Dict]) -> Table:
    """Точки лестницы числами: график показывает форму, таблица — величины"""
    rows: List[List[Cell]] = []
    for point in points:
        needles = point.get("needle") or []
        found = sum(1 for n in needles if n.get("found"))
        colour = None
        if needles:
            colour = (STATUS_COLORS[STATUS_OK] if found == len(needles)
                      else STATUS_COLORS[STATUS_FAILED] if found == 0
                      else STATUS_COLORS[STATUS_UNRELIABLE])
        rows.append([
            Cell(format_tokens(float(point.get("prompt_tokens") or 0)), numeric=True),
            Cell(format_number(_number(point.get("ttft_s")), 2), numeric=True),
            Cell(format_number(_number(point.get("prefill_tps")), 0), numeric=True),
            Cell(format_number(_number(point.get("decode_tps")), 1), numeric=True),
            Cell(f"{found} из {len(needles)}" if needles else "—", color=colour),
            Cell(format_number(_number(point.get("elapsed_s")), 0), numeric=True),
        ])
    return Table(
        columns=["Контекст, ток.", "TTFT, с", "Префилл, ток/сек",
                 "Генерация, ток/сек", "Иголка найдена", "Замер занял, с"],
        rows=rows, title="Точки лестницы",
        note="Глубины иголки — 10%, 50% и 90% от длины контекста. "
             "«2 из 3» означает, что факт из середины стога модель уже "
             "не достала, хотя контекст формально приняла.")


def _capacity_section(data, values, theme):
    section = Section(title="Ёмкость реплики", anchor="capacity")
    details = _details(data, "concurrency")
    steps = [ConcurrencyStep(**{k: v for k, v in point.items() if k in ConcurrencyStep.__dataclass_fields__})
             for point in details.get("curve") or [] if isinstance(point, dict) and point.get("concurrency")]
    if steps:
        series = Series("Задержка между токенами", labels=[])
        table = Table(columns=["Батч", "Суммарно, ток/с", "ITL p95, мс/токен", "TTFT p95, с", "Ступень"])
        baseline = next((s for s in steps if s.complete), None)
        for step in steps:
            state = ("отказ запроса" if not step.complete else "сверх слотов" if step.over_slots
                     else "очередь" if queued(step, baseline) else "поток пачкой" if step.buffered else "измерена")
            itl = step.itl_p95_per_token
            ms = itl * 1000 if itl is not None else None
            if step.complete and step.aggregate_tps is not None and ms is not None:
                series.points.append((step.aggregate_tps, ms))
                series.labels.append(f"батч {step.concurrency} · {state}")
            table.rows.append([Cell(str(step.concurrency)), Cell(format_number(step.aggregate_tps, 1)),
                               Cell(format_number(ms, 2)), Cell(format_number(step.ttft_p95, 2)), Cell(state)])
        if series.points:
            section.blocks.append(_line_block(
                [series], theme=theme, better=BETTER_DOWN, title="Скорость и задержка при росте нагрузки",
                x_label="суммарная скорость, ток/с", y_label="ITL p95, мс/токен", y_digits=2))
        section.blocks.append(table)
    metrics = _metrics_table(("concurrency",), data, values)
    if metrics:
        section.blocks.append(metrics)
    if steps or metrics:
        section.blocks.extend(_status_blocks(data, ("concurrency",)))
    return section


def _quality_section(data: Dict, values: Dict[str, object], theme: Theme) -> Section:
    """Исправность сборки — детектор поломки, а не рейтинг модели"""
    section = Section(
        title="Исправность сборки", anchor="quality",
        lead=_section_lead(
            data, "Проверка сборки, а не сравнение моделей: ловятся поломки "
                  "квантизации, шаблона чата, семплера и спекулятивного "
                  "декодирования.", ("quality",)))

    blocks = [b for b in (_details(data, "quality").get("blocks") or [])
              if isinstance(b, dict)]
    bars = [Bar(str(block.get("title") or block.get("id")),
                _number(block.get("share")),
                note=f"{block.get('passed')} из {block.get('total')}")
            for block in blocks if _number(block.get("share")) is not None]
    if bars:
        section.blocks.append(_bar_block(
            bars, theme=theme, better=BETTER_UP, y_label="%", y_digits=1,
            title="Блоки проверок",
            note="Блоки независимы и в среднее входят с равным весом. "
                 "Проседание одного блока при целых остальных сразу называет "
                 "поломку: язык — квантизация, SO — шаблон чата, "
                 "повторяемость — семплер или спекулятивное декодирование."))

    failures: List[List[Cell]] = []
    for block in blocks:
        for case in (block.get("cases") or []):
            if not isinstance(case, dict) or case.get("passed"):
                continue
            failures.append([
                Cell(str(block.get("title") or "")),
                Cell(str(case.get("case_id") or "")),
                Cell(str(case.get("category") or "")),
                Cell(str(case.get("reason") or "")),
                Cell((str(case.get("answer") or "")).strip()[:160]),
            ])
    if failures:
        section.blocks.append(Table(
            columns=["Блок", "Задача", "Категория", "Почему не зачтено",
                     "Что ответила модель"],
            rows=failures[:40], title="Провалившиеся проверки",
            note="По одному проценту поломку не чинят — здесь видно, какая "
                 "именно задача не прошла и что модель ответила."))

    table = _metrics_table(("quality",), data, values)
    if table:
        section.blocks.append(table)
    section.blocks.extend(_status_blocks(data, ("quality",)))
    return section


def _trajectory_section(data: Dict, values: Dict[str, object],
                        theme: Theme) -> Section:
    """Агентская сессия: ходы с растущей историей"""
    section = Section(
        title="Агентская траектория", anchor="agent",
        lead=_section_lead(
            data, f"{STEP_COUNT} ходов заранее записанной сессии: история "
                  "растёт до десятков тысяч токенов, инструменты те же, "
                  "и видно, где сборка начинает разваливаться.",
            ("agent_trajectory",)))

    steps = [s for s in (_details(data, "agent_trajectory").get("steps") or [])
             if isinstance(s, dict)]
    if steps:
        indices = [float(s.get("index") or i + 1) for i, s in enumerate(steps)]

        ttft = Series("Время до первого токена, с", [
            (index, float(step["ttft"]))
            for index, step in zip(indices, steps)
            if _number(step.get("ttft")) is not None],
            labels=[("✓" if step.get("passed") else "✗") for step in steps])
        turn = Series("Ход целиком, с", [
            (index, float(step["turn_s"]))
            for index, step in zip(indices, steps)
            if _number(step.get("turn_s")) is not None])
        if ttft.points or turn.points:
            section.blocks.append(_line_block(
                [ttft, turn], theme=theme, better=BETTER_DOWN,
                x_label="ход сессии", y_label="секунды",
                x_format="index", y_digits=2,
                title="Время хода по мере роста истории",
                note="Отметка под точкой — вызвала ли модель ожидаемый "
                     "инструмент. Растущая кривая при работающем кэше "
                     "префикса означает, что кэш на этой сессии не помогает."))

        cache = Series("Доля истории из кэша, %", [
            (index, float(step["cache_share"]) * 100.0)
            for index, step in zip(indices, steps)
            if _number(step.get("cache_share")) is not None])
        history = Series("Длина истории, тысяч токенов", [
            (index, float(step["prompt_tokens"]) / 1000.0)
            for index, step in zip(indices, steps)
            if _number(step.get("prompt_tokens"))])
        usable = [s for s in (cache, history) if s.usable]
        if usable:
            section.blocks.append(_line_block(
                usable, theme=theme, better=BETTER_UP,
                x_label="ход сессии", y_label="проценты и тысячи токенов",
                x_format="index", y_digits=1,
                title="Кэш префикса на растущей истории",
                note="Самая ценная кривая теста: она показывает кэш в том "
                     "режиме, в котором его используют на самом деле, а не "
                     "на синтетическом повторе одного промпта. «Больше — "
                     "лучше» здесь относится к доле из кэша: длина истории "
                     "растёт по условию замера, а не потому, что стало "
                     "хорошо или плохо."))

        rows = [[
            Cell(str(step.get("index") or "")),
            Cell(str(step.get("expected_tool") or "")),
            Cell(str(step.get("called_tool") or "—")),
            Cell("да" if step.get("passed") else "нет",
                 color=STATUS_COLORS[STATUS_OK] if step.get("passed")
                 else STATUS_COLORS[STATUS_FAILED]),
            Cell(format_number(_number(step.get("ttft")), 2), numeric=True),
            Cell(format_number(_number(step.get("turn_s")), 2), numeric=True),
            Cell(str(step.get("prompt_tokens") or ""), numeric=True),
            Cell(format_number((_number(step.get("cache_share")) or 0) * 100, 0)
                 if _number(step.get("cache_share")) is not None else "—",
                 numeric=True),
        ] for step in steps]
        section.blocks.append(Table(
            columns=["Ход", "Ожидался инструмент", "Вызван", "Зачтено",
                     "TTFT, с", "Ход, с", "История, ток.", "Из кэша, %"],
            rows=rows, title="Ходы сессии"))

    table = _metrics_table(("agent_trajectory",), data, values)
    if table:
        section.blocks.append(table)
    section.blocks.extend(_status_blocks(data, ("agent_trajectory",)))
    return section


def _environment_section(data: Dict, hardware: Optional[Dict]) -> Section:
    """Железо и окружение — есть только у замера, сделанного на самом сервере"""
    section = Section(title="Машина и окружение", anchor="environment")
    environment = data.get("environment") if isinstance(data.get("environment"), dict) else {}
    passport = hardware if isinstance(hardware, dict) and hardware else \
        (environment.get("hardware") if isinstance(environment.get("hardware"), dict) else {})

    rows: List[List[Cell]] = []

    def add(name: str, value: object):
        text = "" if value is None else str(value)
        if text.strip():
            rows.append([Cell(name), Cell(text)])

    board = _dig(passport, "board") or {}
    cpu = _dig(passport, "cpu") or {}
    memory = _dig(passport, "memory") or {}

    def either(*names: str):
        """Значение из окружения прогона или из паспорта, поднятого из базы"""
        for name in names:
            value = environment.get(name) or (passport or {}).get(name)
            if value:
                return value
        return None

    add("Хост", either("hostname"))
    add("Операционная система", either("os", "os_name"))
    add("Ядро", either("kernel"))
    add("Драйвер NVIDIA", either("driver_version"))
    add("CUDA", either("cuda_version"))
    add("Материнская плата",
        " ".join(str(part) for part in (board.get("vendor"), board.get("name"),
                                        board.get("version")) if part))
    add("BIOS", " ".join(str(part) for part in (board.get("bios_vendor"),
                                                board.get("bios_version"),
                                                board.get("bios_date")) if part))
    add("Процессор", cpu.get("model"))
    add("Ядер и потоков",
        f"{cpu.get('cores')} / {cpu.get('threads')}" if cpu.get("cores") else "")
    add("Оперативная память",
        f"{memory.get('total_mb')} МБ, {memory.get('kind') or ''}".strip(", ")
        if memory.get("total_mb") else "")
    # Тайминги из SPD: на равной частоте «3200 CL16» и «3200 CL22» — это
    # разная память, а в SMBIOS их нет вовсе. Рядом с ними обязателен профиль:
    # у планки их несколько, и «JEDEC» вместо «XMP 1» — это другая машина
    timings_title = str(memory.get("timings") or "")
    timings_source = str(memory.get("timings_source") or "")
    if timings_title and timings_source:
        timings_title = f"{timings_title} ({timings_source})"
    add("Тайминги ОЗУ", timings_title)
    # Вторичные тайминги знает только контроллер: в SPD командной скорости
    # нет вовсе, а на латентности памяти она видна
    controller = memory.get("controller") if isinstance(
        memory.get("controller"), dict) else {}
    details = []
    if controller.get("command_rate"):
        details.append(str(controller["command_rate"]))
    if controller.get("gdm") is not None:
        details.append("GDM вкл." if controller["gdm"] else "GDM выкл.")
    if controller.get("trc"):
        details.append(f"tRC {controller['trc']}")
    if controller.get("trfc_ns"):
        details.append(f"tRFC {controller['trfc_ns']} нс")
    add("Тайминги ОЗУ, подробности", ", ".join(details))
    bandwidth = memory.get("bandwidth") if isinstance(memory.get("bandwidth"), dict) else {}
    add("Пропускная способность ОЗУ", bandwidth.get("title"))
    add("Командная строка движка", either("engine_command"))
    add("Версия движка", either("engine_version"))
    add("Потолок контекста у движка", either("engine_context_limit"))
    add("Слотов у движка", either("engine_slots"))

    if rows:
        section.blocks.append(Table(columns=["Параметр", "Значение"], rows=rows,
                                    widths=(32, 68)))

    cards = environment.get("gpus") or []
    passport_cards = _dig(passport, "gpus") or []
    if passport_cards:
        cards = passport_cards
    gpu_rows = []
    for card in cards:
        if not isinstance(card, dict):
            continue
        link = card.get("link") if isinstance(card.get("link"), dict) else {}
        observed = link.get("observed_gen") or link.get("gen_current")
        width = link.get("observed_width") or link.get("width_current")
        gpu_rows.append([
            Cell(str(card.get("index") if card.get("index") is not None else "")),
            # Полное имя знает PCI, а не драйвер: «RTX 4090» превращается
            # в «RTX 4090 (ASUSTeK TUF Gaming …)» — по нему карту и опознают
            Cell(str(card.get("full_name") or card.get("name") or "")),
            Cell(format_number(_number(card.get("memory_total_mb")), 0), numeric=True),
            Cell(format_number(_number(card.get("power_limit_w")), 0), numeric=True),
            Cell(f"Gen{observed} x{width}" if observed and width else "—"),
            Cell(str(card.get("vbios") or "")),
        ])
    if gpu_rows:
        section.blocks.append(Table(
            columns=["№", "Карта", "Память, МБ", "Лимит мощности, Вт",
                     "Линк PCIe", "VBIOS"],
            rows=gpu_rows, title="Видеокарты",
            note="Линк снят под нагрузкой: на простое карта уходит в Gen1 "
                 "ради энергосбережения, и снимок «до прогона» рассказал бы "
                 "про энергосбережение, а не про машину."))

    modules = _dig(passport, "memory", "modules") or []
    module_rows = []
    for module in modules:
        if not isinstance(module, dict):
            continue
        timings = module.get("timings") if isinstance(module.get("timings"), dict) else {}
        module_rows.append([
            Cell(str(module.get("locator") or "")),
            Cell(str(module.get("size_mb") or ""), numeric=True),
            Cell(str(module.get("kind") or "")),
            Cell(str(module.get("speed_mts") or ""), numeric=True),
            Cell(str(module.get("configured_mts") or ""), numeric=True),
            Cell(str(timings.get("title") or module.get("timings") or "")),
            # Из базы модуль приходит плоским, из свежего прогона — вложенным
            Cell(str(timings.get("source") or module.get("timings_source") or "")),
            Cell(str(module.get("manufacturer") or "")),
            Cell(str(module.get("part_number") or "")),
        ])
    if module_rows:
        section.blocks.append(Table(
            columns=["Слот", "Объём, МБ", "Тип", "Паспортная, MT/s",
                     "Рабочая, MT/s", "Тайминги", "Профиль", "Производитель",
                     "Партномер"],
            rows=module_rows, title="Модули памяти",
            note="Расхождение паспортной и рабочей частоты означает, что "
                 "профиль XMP не включён или плата его не потянула. Тайминги "
                 "прочитаны из SPD самого модуля: в SMBIOS их нет, а на равной "
                 "частоте они решают не меньше самой частоты. Профилей в SPD "
                 "несколько — обязательный JEDEC и разгонные XMP или EXPO, — "
                 "и показан тот, чья частота совпала с рабочей. Пустые "
                 "тайминги означают, что не совпал ни один: частоту и задержки "
                 "набрали в BIOS вручную, и SPD про них не знает."))

    notes = environment.get("notes") or []
    for note in notes:
        section.blocks.append(Note(str(note), NOTE_INFO))

    return section


# --- Сводка ------------------------------------------------------------------


# Ключевые метрики отчёта: то, ради чего его вообще открывают. Тот же список
# работает и в сводном отчёте — крупные цифры одного прогона и столбики
# сравнения обязаны говорить об одном и том же
CARD_METRICS: Tuple[Tuple[str, str, str, str], ...] = (
    ("gen_tps", "Генерация", "ток/сек", "от начала запроса"),
    ("throughput_no_so", "Пропускная способность", "ток/сек",
     "сервер целиком, без SO"),
    ("ttft_prompt", "Первый токен", "с", "на деловом промпте"),
    ("prefill_tps", "Префилл", "ток/сек", "чтение входа"),
    ("context_verified", "Контекст подтверждён", "ток.", "иголка найдена"),
    ("quality_score", "Исправность сборки", "%", "среднее по блокам"),
)


def _cards(data: Dict, values: Dict[str, object]) -> List[Card]:
    """Крупные цифры шапки: то, ради чего отчёт открывают"""
    cards: List[Card] = []
    for key, title, unit, note in CARD_METRICS:
        spec = METRICS_BY_KEY.get(key)
        value = _number(values.get(key))
        if spec is None or value is None:
            continue
        cards.append(Card(title=title,
                          value=format_number(value, spec.digits),
                          unit=unit, note=note))
    return cards


def _subtitle(data: Dict, params: Dict) -> str:
    """Подзаголовок: когда мерили и чем"""
    target = data.get("target") if isinstance(data.get("target"), dict) else {}
    parts = []
    when = data.get("finished_at") or params.get("saved_at") or ""
    if when:
        parts.append(str(when).replace("T", " "))
    engine = params.get("inference") or target.get("inference") or ""
    version = params.get("inference_version") or target.get("inference_version") or ""
    if engine:
        parts.append(f"{engine} {version}".strip())
    description = params.get("description") or ""
    if description:
        parts.append(str(description))
    return " · ".join(parts)


def build_report(data: Optional[Dict] = None, *,
                 params: Optional[Dict] = None,
                 hardware: Optional[Dict] = None,
                 metrics: Optional[Dict] = None,
                 theme: Theme = THEME_DARK) -> Report:
    """
    Собирает отчёт из результата прогона

    Args:
        data: результат в виде `RunResult.to_dict()` — он же лежит в базе
            в колонке `raw_json` и он же приезжает от сервиса по сети
        params: шапка прогона: модель, движок, карты, описание. Свежий прогон
            приносит её в `target`, строка из истории — из своих колонок
        hardware: паспорт машины из базы, если он там есть
        metrics: плоские метрики. Нужны единственному случаю — строке истории,
            сохранённой до появления полного JSON: тесты там неизвестны, а
            медианы есть, и показать их всё равно надо
        theme: цвета графиков

    Returns:
        Report — модель отчёта; отрисовкой занимается `report.html`
    """
    data = data or {}
    params = params or {}
    values = flat_metrics(data)
    if metrics:
        # Полный результат главнее: в нём метрики лежат ровно так, как их
        # посчитали, а колонки базы могли быть дописаны позже
        for key, value in metrics.items():
            values.setdefault(key, value)

    title_model = params.get("model") or _dig(data, "target", "model") or "модель"
    title_engine = params.get("inference") or _dig(data, "target", "inference") or ""
    engine_version = (params.get("inference_version")
                      or _dig(data, "target", "inference_version") or "")
    title = f"Замер {title_model}" + (f" на {title_engine}" if title_engine else "")

    report = Report(title=title, subtitle=_subtitle(data, params), theme=theme,
                    run_id=str(data.get("run_id") or params.get("run_id") or ""),
                    model=str(title_model), engine=str(title_engine),
                    engine_version=str(engine_version))
    report.cards = _cards(data, values)

    sections = [
        _header_section(data, params, values),
        _speed_section(data, values, theme),
        _latency_section(data, values, theme),
        _prefix_cache_section(data, values, theme),
        _context_section(data, values, theme),
        _capacity_section(data, values, theme),
        _quality_section(data, values, theme),
        _trajectory_section(data, values, theme),
        _environment_section(data, hardware),
    ]
    # Раздел без единого блока не показывается вовсе: пустой заголовок с
    # прочерками читается как «тест провалился», хотя его просто не включали
    report.sections = [section for section in sections if not section.empty]
    return report


# --- Сводный отчёт -----------------------------------------------------------
#
# Сравнение прогонов — не таблица чисел в модальном окне, а тот же самый отчёт:
# те же разделы, те же графики, только серия на каждый прогон. Иначе ответ на
# вопрос «стало лучше или хуже после смены параметров запуска» приходится
# собирать глазами из двух отдельных страниц.
#
# Новых видов блоков здесь не появляется. Всё складывается из `Table`, `Chart`
# и `Note`, и готовый отчёт без единой правки проходит и через `render_page`,
# и через `render_preview`.


@dataclass
class _RunView:
    """Один прогон сравнения, приведённый к общему виду"""

    label: str
    data: Dict
    params: Dict
    metrics: Dict[str, object]
    hardware: Dict


def _run_views(runs: Sequence[Dict]) -> List[_RunView]:
    """
    Разбор входа сводного отчёта

    Строка истории может не иметь полного JSON, паспорта машины и даже
    подписи — сравнению это не мешает, поэтому ни одно поле не обязательно.
    """
    views: List[_RunView] = []
    for index, run in enumerate(runs or []):
        run = run if isinstance(run, dict) else {}
        data = run.get("data") if isinstance(run.get("data"), dict) else {}
        params = run.get("params") if isinstance(run.get("params"), dict) else {}
        hardware = run.get("hardware") if isinstance(run.get("hardware"), dict) else {}
        values = flat_metrics(data)
        metrics = run.get("metrics") if isinstance(run.get("metrics"), dict) else {}
        for key, value in metrics.items():
            values.setdefault(key, value)
        label = str(run.get("label") or "").strip() or f"Прогон {index + 1}"
        views.append(_RunView(label=label, data=data, params=params,
                              metrics=values, hardware=hardware))
    return views


def _plural(count: int, one: str, few: str, many: str) -> str:
    """Русское склонение числительного: «1 прогон», «2 прогона», «5 прогонов»"""
    tail, hundred = count % 10, count % 100
    if 11 <= hundred <= 14:
        return many
    if tail == 1:
        return one
    if 2 <= tail <= 4:
        return few
    return many


def _run_fact(view: _RunView, name: str) -> str:
    """Значение поля шапки прогона: из параметров строки или из самого JSON"""
    data, params = view.data, view.params
    target = data.get("target") if isinstance(data.get("target"), dict) else {}

    def either(*names: str) -> object:
        for key in names:
            value = params.get(key)
            if value not in (None, "", 0):
                return value
            value = target.get(key) or data.get(key)
            if value not in (None, "", 0):
                return value
        return None

    if name == "Видеокарты":
        gpus = params.get("gpu_models") or target.get("gpu_models") or []
        if isinstance(gpus, str):
            gpus = [gpus]
        text = ", ".join(str(item) for item in gpus if item)
        count = params.get("gpu_count") or target.get("gpu_count") or 0
        return f"{text} × {count}" if count and text else text
    if name == "Режим замера":
        mode = str(either("measure_mode") or "network")
        return MODE_TITLES.get(mode, mode)
    if name == "Версия методики":
        version = either("methodology_version")
        return "" if version is None else str(version)
    if name == "Сэмплирование":
        # Прогоны на разных настройках выбора токена сравнимы не больше, чем
        # прогоны на разных версиях методики: разница в числах скажет
        # о сэмплировании, а не о сборке
        determinism = data.get("determinism")
        determinism = determinism if isinstance(determinism, dict) else {}
        sampling = determinism.get("sampling")
        sampling = sampling if isinstance(sampling, dict) else {}
        return str(sampling.get("summary") or "")
    if name in ("KV-кэш", "Спекулятивный декодинг"):
        return _cache_and_spec(data)[name]
    if name == "Дата":
        when = either("finished_at", "saved_at", "started_at")
        return str(when or "").replace("T", " ")

    return str({
        "Модель": either("model"),
        # Прогоны, различающиеся одним квантованием, — самый частый повод
        # открыть сравнение: без этой строки они выглядели бы одинаковыми
        "Квантование": either("quantization"),
        "Движок инференса": either("inference"),
        "Версия движка": either("inference_version"),
        "Параллельных запросов": either("parallel"),
        "Описание": either("description"),
    }.get(name) or "")


# Шапка сравнения: то, чем прогоны вообще могут отличаться друг от друга
COMPARE_FACTS: Tuple[str, ...] = (
    "Модель", "Квантование", "Движок инференса", "Версия движка", "Видеокарты",
    "Параллельных запросов", "Сэмплирование", "KV-кэш", "Спекулятивный декодинг", "Режим замера",
    "Версия методики", "Дата", "Описание",
)


def _compare_header_section(views: Sequence[_RunView], theme: Theme) -> Section:
    """
    Чем прогоны отличаются друг от друга

    Различающиеся значения помечены, совпадающие оставлены обычным текстом:
    в таблице из восьми строк на четыре прогона взгляд обязан находить
    отличия сам, без вычитания строк глазами.
    """
    section = Section(
        title="Что сравниваем", anchor="compare",
        lead="Отличия прогонов помечены цветом. Всё, что осталось обычным "
             "текстом, у прогонов одинаково — и на разницу в числах "
             "не влияет.")

    rows: List[List[Cell]] = []
    for name in COMPARE_FACTS:
        texts = [_run_fact(view, name) for view in views]
        if not any(text.strip() for text in texts):
            continue
        differs = len({text.strip() for text in texts}) > 1
        cells = [Cell(name)]
        for text in texts:
            cells.append(Cell(text or "—", bold=differs,
                              color=theme.palette[2] if differs else None))
        rows.append(cells)

    if rows:
        section.blocks.append(Table(
            columns=["Параметр"] + [view.label for view in views], rows=rows,
            note="Цветом выделены строки, в которых прогоны разошлись."))

    versions = {_run_fact(view, "Версия методики") for view in views}
    versions = {text for text in versions if text}
    if len(versions) > 1:
        section.blocks.append(Note(
            "Прогоны посчитаны по разным версиям методики: "
            + ", ".join(sorted(versions))
            + ". Формулы метрик между версиями менялись, и числа из разных "
              "версий сравнивать нельзя — их разница говорит о методике, "
              "а не о движке.", NOTE_BAD))

    return section


def _advantage(best: float, second: float, lower_is_better: bool) -> str:
    """Насколько лучший прогон опережает следующий за ним"""
    if best is None or second is None:
        return ""
    high, low = (second, best) if lower_is_better else (best, second)
    if low is None or low <= 0 or high is None:
        return ""
    share = (high / low - 1.0) * 100.0
    if share < 0.5:
        return "наравне со следующим"
    if share >= 100:
        return f"в {format_number(high / low, 2)} раза лучше следующего"
    return f"на {format_number(share, 0)}% лучше следующего"


def _ranked(views: Sequence[_RunView], key: str,
            lower_is_better: bool) -> List[Tuple[_RunView, float]]:
    """Прогоны с этой метрикой, от лучшего к худшему"""
    pairs = [(view, _number(view.metrics.get(key))) for view in views]
    pairs = [(view, value) for view, value in pairs if value is not None]
    return sorted(pairs, key=lambda pair: pair[1], reverse=not lower_is_better)


def _ladder_tops(views: Sequence[_RunView]) -> List[Tuple[str, int, int]]:
    """
    Докуда дошла лестница и каким был заявленный потолок — по каждому прогону

    Берётся пройденная длина, а не запланированная: лестницу режет и потолок
    движка, и бюджет времени, и упавшая точка, — а подтверждённый контекст
    равен именно пройденному.
    """
    tops: List[Tuple[str, int, int]] = []
    for view in views:
        details = _details(view.data, "context_scaling")
        reached = [_number(c.get("prompt_tokens")) for c in (details.get("curves") or [])
                   if isinstance(c, dict) and _number(c.get("prompt_tokens"))]
        ladder = [n for n in (details.get("ladder") or []) if _number(n)]
        top = int(reached[-1]) if reached else (int(ladder[-1]) if ladder else 0)
        declared = _number(view.metrics.get("context_declared"))
        if top:
            tops.append((view.label, top, int(declared or 0)))
    return tops


def _ladders_differ(views: Sequence[_RunView]) -> str:
    """
    Лестницы прогонов кончились на разной длине — и почему это важно

    Подтверждённый контекст равен верхней точке лестницы, а её ставит потолок
    движка. Прогоны с разным `--max-model-len` дают тут разные числа при
    одинаково исправной модели, и столбики рядом читаются как приговор одной
    из сборок. Возвращается текст предупреждения или пустая строка.
    """
    tops = _ladder_tops(views)
    if len(tops) < 2 or len({top for _label, top, _declared in tops}) == 1:
        return ""
    listing = ", ".join(f"{label} — до {top} ток. при заявленных {declared}"
                        if declared else f"{label} — до {top} ток."
                        for label, top, declared in tops)
    return ("Лестницы кончились на разной длине, и подтверждённый контекст "
            f"это просто их верхняя точка: {listing}. Сравнивать эти токены "
            "между собой нельзя: где кончилась лестница, решили потолок движка "
            "и бюджет времени, а не модель. Сравнимы доля подтверждённого "
            "от заявленного и кривые лестниц ниже — сетка длин у прогонов "
            "общая, и точки одной длины сопоставляются напрямую.")


def _comparison_cards(views: Sequence[_RunView]) -> List[Card]:
    """Крупные цифры сводки: кто победил по каждой ключевой метрике"""
    cards: List[Card] = []
    mismatch = _ladders_differ(views)
    for key, title, unit, _note in CARD_METRICS:
        spec = METRICS_BY_KEY.get(key)
        if spec is None:
            continue
        # Победителя по несравнимой метрике не объявляем вовсе: крупная цифра
        # в шапке — самое сильное утверждение отчёта, и здесь она была бы ложью
        if key == "context_verified" and mismatch:
            continue
        ranked = _ranked(views, key, spec.lower_is_better)
        if not ranked:
            continue
        winner, value = ranked[0]
        note = winner.label
        if len(ranked) > 1:
            gap = _advantage(value, ranked[1][1], spec.lower_is_better)
            if gap:
                note = f"{winner.label} — {gap}"
        cards.append(Card(title=title, value=format_number(value, spec.digits),
                          unit=unit, note=note))
    return cards


def _comparison_bars_section(views: Sequence[_RunView], theme: Theme) -> Section:
    """Ключевые метрики столбиками: столбик — прогон"""
    section = Section(
        title="Ключевые метрики", anchor="key-metrics",
        lead="По одному графику на метрику, столбик — прогон. Куда на графике "
             "«лучше», написано у заголовка: у скоростей больше, у времени "
             "ожидания меньше.")

    mismatch = _ladders_differ(views)
    for key, title, unit, _note in CARD_METRICS:
        spec = METRICS_BY_KEY.get(key)
        if spec is None:
            continue
        bars = []
        for index, view in enumerate(views):
            value = _number(view.metrics.get(key))
            if value is None:
                continue
            bars.append(Bar(view.label, value,
                            color=theme.palette[index % len(theme.palette)]))
        # Метрика, которой нет ни у одного прогона, графика не получает:
        # пустой холст читается как «замерили и вышел ноль»
        if not bars:
            continue
        section.blocks.append(_bar_block(
            bars, theme=theme,
            better=BETTER_DOWN if spec.lower_is_better else BETTER_UP,
            y_label=spec.unit or unit, y_digits=spec.digits,
            title=title, note=spec.hint))
        # Сами столбики остаются: это факт замера. Рядом с ними — чем этот
        # факт ограничен, иначе разная высота читается как разное качество
        if key == "context_verified" and mismatch:
            section.blocks.append(Note(mismatch, NOTE_WARN))
    return section


def _comparison_table_section(views: Sequence[_RunView],
                              theme: Theme) -> Section:
    """
    Все метрики реестра одной таблицей

    Строка — метрика, колонка — прогон. Лучшее в строке подсвечено, пустое
    даёт прочерк. Текстовые метрики вроде статуса кэша префикса сравнением
    не размечаются: «да, с 1024 ток.» и «нет» числами не меряются.
    """
    section = Section(
        title="Все метрики", anchor="all-metrics",
        lead="Лучшее значение в строке выделено цветом. Учтено, где лучше "
             "большее, а где меньшее: у времени ожидания и падения скорости "
             "выигрывает меньшее число.")

    rows: List[List[Cell]] = []
    for spec in TESTS:
        for metric in spec.metrics:
            if not metric.show_in_results:
                continue
            texts = [_metric_text(metric, view.metrics) for view in views]
            if all(text == "—" for text in texts):
                continue

            best = None
            if metric.is_number:
                numbers = [_number(view.metrics.get(metric.key))
                           for view in views]
                numbers = [value for value in numbers if value is not None]
                # Подсвечивать единственное значение не за что: сравнивать
                # его не с чем, и цвет соврал бы про победу
                if len(numbers) > 1 and len(set(numbers)) > 1:
                    best = min(numbers) if metric.lower_is_better else max(numbers)

            cells = [Cell(f"{metric.title}, {metric.unit}" if metric.unit
                          else metric.title)]
            for view, text in zip(views, texts):
                value = _number(view.metrics.get(metric.key))
                winner = best is not None and value is not None \
                    and abs(value - best) < 1e-9
                cells.append(Cell(text, numeric=metric.is_number, bold=winner,
                                  color=theme.palette[0] if winner else None))
            cells.append(Cell(metric.hint))
            rows.append(cells)

    if rows:
        section.blocks.append(Table(
            columns=["Метрика"] + [view.label for view in views]
                    + ["Что это значит"],
            rows=rows))
    return section


def _series_by_run(views: Sequence[_RunView], theme: Theme,
                   extract) -> List[Series]:
    """
    По серии на прогон из подробностей замера

    Цвет закреплён за прогоном, а не за номером кривой на графике: у прогона
    без лестницы серии не будет вовсе, и без явного цвета соседние графики
    красили бы один и тот же прогон по-разному.
    """
    series: List[Series] = []
    for index, view in enumerate(views):
        points = [(x, y) for x, y in extract(view.data)
                  if _number(x) is not None and _number(y) is not None]
        if len(points) < 2:
            continue
        series.append(Series(view.label, sorted(points),
                             color=theme.palette[index % len(theme.palette)]))
    return series


def _curve_points(data: Dict, key: str) -> List[Tuple[float, float]]:
    """Точки лестницы длин контекста по одной из её кривых"""
    curves = _details(data, "context_scaling").get("curves") or []
    points = []
    for curve in curves:
        if not isinstance(curve, dict):
            continue
        x, y = _number(curve.get("prompt_tokens")), _number(curve.get(key))
        if x and y:
            points.append((x, y))
    return points


def _prefill_points(data: Dict) -> List[Tuple[float, float]]:
    """Точки лестницы длин промпта: длина против времени до первого токена"""
    stats = _dig(_details(data, "latency"), "stats") or {}
    raw = _dig(stats, "prefill", "points") or []
    points = []
    for point in raw:
        if not isinstance(point, dict):
            continue
        x, y = _number(point.get("prompt_tokens")), _number(point.get("ttft"))
        if x and y:
            points.append((x, y))
    return points


def _comparison_ladders_section(views: Sequence[_RunView],
                                theme: Theme) -> Section:
    """Лестницы длин в одних осях: та самая картинка, ради которой сравнивают"""
    section = Section(
        title="Лестницы длин", anchor="ladders",
        lead="Кривые прогонов наложены друг на друга. Расходящиеся кривые "
             "и есть ответ на вопрос, что дала смена параметров запуска: "
             "по одной точке этого не видно. Сетка длин у прогонов общая, "
             "поэтому точки одной длины сравниваются напрямую даже когда "
             "лестницы кончились в разных местах; по той же причине падение "
             "скорости в таблицах приведено к одному удвоению длины, а не "
             "взято отношением концов лестницы.")

    wanted = (
        ("decode_tps", "Скорость генерации по длине контекста", "ток/сек", 1,
         BETTER_UP,
         "С ростом контекста внимание считается по всё большей истории. "
         "Прогон, у которого кривая падает позже и положе, держит длинный "
         "диалог лучше."),
        ("prefill_tps", "Скорость чтения входа по длине контекста", "ток/сек", 0,
         BETTER_UP,
         "Скорость считается по разности соседних точек лестницы, поэтому "
         "постоянные накладные расходы в неё не попадают. У первой точки "
         "отрезка нет, и на графике её не будет."),
    )
    for key, title, unit, digits, better, note in wanted:
        series = _series_by_run(
            views, theme, lambda data, key=key: _curve_points(data, key))
        if not series:
            continue
        section.blocks.append(_line_block(
            series, theme=theme, better=better,
            x_label="длина контекста, токенов", y_label=unit,
            x_log=True, x_format="tokens", y_digits=digits,
            title=title, note=note))

    prefill = _series_by_run(views, theme, _prefill_points)
    if prefill:
        section.blocks.append(_line_block(
            prefill, theme=theme, better=BETTER_DOWN,
            x_label="длина промпта, токенов",
            y_label="время до первого токена, с",
            x_log=True, x_format="tokens", y_digits=2,
            title="Лестница длин промпта",
            note="Наклон кривой — скорость префилла, её пересечение с осью — "
                 "постоянные накладные расходы запроса. Кривая, идущая ниже "
                 "и положе, означает и более быстрое чтение входа, и меньшую "
                 "задержку на коротком запросе."))
    return section


def _machine_facts(view: _RunView) -> Dict[str, str]:
    """Три строки паспорта, по которым машины и различают"""
    environment = view.data.get("environment") \
        if isinstance(view.data.get("environment"), dict) else {}
    passport = view.hardware or (
        environment.get("hardware")
        if isinstance(environment.get("hardware"), dict) else {})

    cards = _dig(passport, "gpus") or environment.get("gpus") or []
    names = []
    for card in cards:
        if isinstance(card, dict):
            names.append(str(card.get("full_name") or card.get("name") or ""))
    gpu = ", ".join(name for name in names if name)
    if not gpu:
        gpu = _run_fact(view, "Видеокарты")

    cpu = _dig(passport, "cpu") or {}
    memory = _dig(passport, "memory") or {}
    total = _number(memory.get("total_mb"))
    ram = ""
    if total:
        ram = f"{format_number(total / 1024, 0)} ГБ"
        if memory.get("kind"):
            ram += f", {memory.get('kind')}"
        if memory.get("timings"):
            ram += f", {memory.get('timings')}"
            if memory.get("timings_source"):
                ram += f" ({memory.get('timings_source')})"

    return {
        "Видеокарты": gpu,
        "Процессор": str(cpu.get("model") or ""),
        "Оперативная память": ram,
        "Хост": str(environment.get("hostname") or passport.get("hostname") or ""),
    }


def _comparison_machines_section(views: Sequence[_RunView],
                                 theme: Theme) -> Section:
    """
    Машины прогонов, если они разные

    Совпадающий паспорт в сводном отчёте не нужен: он ничего не объясняет,
    а строк добавляет. Раздел появляется ровно тогда, когда часть разницы
    в числах объясняется железом, а не движком.
    """
    section = Section(
        title="Машины", anchor="machines",
        lead="Прогоны сделаны на разном железе — часть разницы в числах "
             "объясняется им, а не настройками движка.")

    facts = [_machine_facts(view) for view in views]
    rows: List[List[Cell]] = []
    differs = False
    for name in ("Хост", "Видеокарты", "Процессор", "Оперативная память"):
        texts = [item.get(name, "") for item in facts]
        if not any(text.strip() for text in texts):
            continue
        row_differs = len({text.strip() for text in texts}) > 1
        differs = differs or row_differs
        cells = [Cell(name)]
        for text in texts:
            cells.append(Cell(text or "—", bold=row_differs,
                              color=theme.palette[2] if row_differs else None))
        rows.append(cells)

    if rows and differs:
        section.blocks.append(Table(
            columns=["Параметр"] + [view.label for view in views], rows=rows))
    return section


def build_comparison_report(runs: Sequence[Dict], *,
                            theme: Theme = THEME_DARK) -> Report:
    """
    Собирает сводный отчёт по нескольким прогонам

    Args:
        runs: прогоны в порядке выбора пользователем, по словарю на каждый:

            * `label` — короткая подпись для легенды и заголовка колонки,
              например «Qwen3-32B Q4_K_M · 12.08». Пустая подпись заменяется
              на «Прогон N»;
            * `data` — `RunResult.to_dict()` или `None`, если у строки истории
              полного JSON нет. Из него берутся лестницы и подробности;
            * `params` — шапка прогона: модель, движок, версия, карты, описание;
            * `metrics` — плоские метрики строки истории;
            * `hardware` — паспорт машины или `None`.

        theme: цвета графиков

    Returns:
        Report — та же модель, что и у обычного отчёта: `render_page`
        и `render_preview` принимают её без единой правки

    Прогон без подробностей, метрика, которая есть у одного и нет у другого,
    и вовсе пустая строка истории отчёт не роняют: пустое место даёт прочерк,
    а раздел, которому нечего показать, не появляется вовсе.
    """
    views = _run_views(runs)
    count = len(views)

    report = Report(
        title=f"Сравнение {count} {_plural(count, 'прогона', 'прогонов', 'прогонов')}",
        subtitle=" · ".join(view.label for view in views),
        theme=theme)

    # Шапка страницы показывает только то, что у прогонов общее: разное
    # там читалось бы как факт про сравнение целиком
    for field_name, fact in (("model", "Модель"), ("engine", "Движок инференса"),
                             ("engine_version", "Версия движка")):
        texts = {_run_fact(view, fact) for view in views}
        if len(texts) == 1:
            setattr(report, field_name, texts.pop())

    report.cards = _comparison_cards(views)

    sections = [
        _compare_header_section(views, theme),
        _comparison_bars_section(views, theme),
        _comparison_table_section(views, theme),
        _comparison_ladders_section(views, theme),
        _comparison_machines_section(views, theme),
    ]
    report.sections = [section for section in sections if not section.empty]
    return report
