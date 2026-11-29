"""
Перебор конфигураций движка: белый список, прогон по кругу и откат

Ценность перебора в том, что он повторяет вручную сделанное исследование:
`--split-mode tensor` против `layer`, `--ubatch-size` 512 против 1024,
четыре варианта `--tensor-split` — с полным перезапуском сервера между
конфигурациями. Ровно такой перебор дал +63% префилла ценой −29% генерации,
и найден он был за много часов ручной работы.

Опасность у него ровно одна: сервис, умеющий запускать процессы, — это
удалённое выполнение кода. Поэтому здесь три ограничения, и они не
обсуждаются.

**Только белый список.** Конфигурации лежат в YAML на самой машине сервиса,
с правами `600`. По сети приходит один идентификатор из этого файла. Ни
аргументов, ни путей, ни фрагментов команды снаружи не принимается — схема
запроса запрещает даже неизвестное поле, а не игнорирует его.

**Отдельный флаг запуска.** Без `--allow-engine-control` этот модуль не
подключается вовсе: эндпоинты не регистрируются, и в схеме OpenAPI их нет.

**Проверка готовности и откат.** После перезапуска сверяются `n_slots`
и `n_ctx`; расхождение помечает конфигурацию невалидной, и её числа в сводную
таблицу не идут. По завершении перебора — хоть штатному, хоть оборванному —
движок возвращается на исходную конфигурацию.

Про FastAPI модуль не знает: схему запроса, разбор белого списка и решение
о валидности проверяет `scripts/check_sweep_math.py` без сети и без движка.
"""

import logging
import os
import re
import stat
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Sequence

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.environment import collect_environment, read_engine_props
from core.registry import METRICS_BY_KEY, TESTS
from service.config import RunRequest, ServiceSettings, build_run_config, normalize_tests
from service.engine_log import LogRing, blocking_warnings, prompt_evals, warning_summary
from service.engine_process import (
    DEFAULT_GRACE_S,
    DEFAULT_READY_TIMEOUT_S,
    VRAM_FREE_MB,
    VRAM_RELEASE_TIMEOUT_S,
    EngineProcess,
    EngineStartError,
    wait_vram_release,
)
from service.jobs import (
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_RUNNING,
    RunCancelled,
)
from runner.run import run_benchmark_safe

logger = logging.getLogger(__name__)


# Идентификатор конфигурации: тот же узкий алфавит, что у прогонов. Он
# приходит по сети и попадает в имя прогона и в сообщения — экранировать
# что-либо дешевле, чем не пускать посторонние символы вовсе
CONFIG_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

# Ключи, которые разбираются в белом списке. Незнакомый ключ — это опечатка
# в имени поля, из-за которой перебор пошёл бы не с теми аргументами
TOP_LEVEL_KEYS = frozenset({
    "engine", "binary", "common_args", "configs", "baseline", "log_dir",
    "log_lines", "ready_timeout_s", "stop_grace_s", "expect",
    "vram_free_mb", "vram_timeout_s",
})
CONFIG_KEYS = frozenset({"id", "title", "args", "expect"})
EXPECT_KEYS = frozenset({"n_slots", "n_ctx"})

# Сколько строк лога класть в результат конфигурации. Вырезка нужна, чтобы
# перечитать запуск и тайминги, а не чтобы возить весь лог по сети
DEFAULT_EXCERPT_LINES = 400

# Сколько переборов помнить после завершения
HISTORY_LIMIT = 10


class WhitelistError(RuntimeError):
    """Белый список не прочитан: нет файла, чужие права, кривая схема"""


# --- Белый список -------------------------------------------------------------


@dataclass(frozen=True)
class EngineConfig:
    """Одна конфигурация запуска из белого списка"""

    id: str
    args: List[str]
    title: str = ""
    expect_slots: Optional[int] = None
    expect_ctx: Optional[int] = None

    def to_dict(self) -> Dict[str, object]:
        """Описание для клиента; аргументы показываются, но не принимаются"""
        return {
            "id": self.id,
            "title": self.title,
            "args": list(self.args),
            "expect": {"n_slots": self.expect_slots, "n_ctx": self.expect_ctx},
        }


@dataclass(frozen=True)
class Whitelist:
    """Разобранный файл конфигураций: что и чем запускать"""

    engine: str
    binary: str
    common_args: List[str]
    configs: List[EngineConfig]
    baseline: str
    path: str = ""
    log_dir: str = ""
    log_lines: int = 2000
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S
    stop_grace_s: float = DEFAULT_GRACE_S
    # Сколько ждать освобождения VRAM и с какого остатка считать карту
    # свободной. Настраивается, потому что на машине с дисплеем сотни
    # мегабайт держит рабочий стол, и «свободно» там никогда не наступит
    vram_free_mb: float = VRAM_FREE_MB
    vram_timeout_s: float = VRAM_RELEASE_TIMEOUT_S
    notes: List[str] = field(default_factory=list)

    def get(self, config_id: str) -> Optional[EngineConfig]:
        """Конфигурация по идентификатору или None"""
        for config in self.configs:
            if config.id == config_id:
                return config
        return None

    @property
    def ids(self) -> List[str]:
        """Идентификаторы в порядке файла — в нём же идёт перебор"""
        return [config.id for config in self.configs]

    def command(self, config: EngineConfig) -> List[str]:
        """
        Полная командная строка списком: двоичный файл, общие и свои аргументы

        Именно списком, а не строкой. Никакой оболочки, никакой конкатенации:
        аргумент с пробелом или кавычкой обязан доехать до движка ровно тем,
        чем его записал человек в файле с правами `600`.
        """
        return [self.binary, *self.common_args, *config.args]


def _check_file_mode(path: str, notes: List[str]) -> None:
    """
    Права на файл конфигураций: `600` и никак иначе

    Файл задаёт, какие процессы сервис вправе запускать. Доступный на запись
    группе, он превращает белый список в чёрный ход, поэтому проверка жёсткая.
    На Windows биты `st_mode` не отражают ACL, и отказ по ним был бы ложным —
    там остаётся заметка.
    """
    if os.name != "posix":
        notes.append("права на файл конфигураций не проверены: на этой ОС биты "
                     "доступа не отражают действительных прав")
        return
    mode = os.stat(path).st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise WhitelistError(
            f"файл конфигураций {path} доступен группе или всем остальным. "
            "В нём написано, что сервису разрешено запускать: chmod 600 " + path
        )


def _as_str_list(value, where: str) -> List[str]:
    """Список строк или понятный отказ: аргументы уезжают в `subprocess`"""
    if value is None:
        return []
    if not isinstance(value, list):
        raise WhitelistError(f"{where}: ожидается список аргументов, а не "
                             f"{type(value).__name__}")
    args: List[str] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (str, int, float)):
            raise WhitelistError(
                f"{where}: аргумент {item!r} не строка. Аргументы уезжают "
                "в процесс списком, и собирать их из чего попало нельзя")
        args.append(str(item))
    return args


def _positive_int(value, where: str) -> Optional[int]:
    """Целое больше нуля или None; мусор — отказ, а не молчаливый пропуск"""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise WhitelistError(f"{where}: ожидается целое число больше нуля")
    return value


def _expect(value, where: str) -> tuple:
    """Ожидаемые слоты и контекст из блока `expect`"""
    if value is None:
        return None, None
    if not isinstance(value, dict):
        raise WhitelistError(f"{where}: блок expect должен быть объектом")
    unknown = set(value) - EXPECT_KEYS
    if unknown:
        raise WhitelistError(f"{where}: в expect незнакомые ключи: "
                             + ", ".join(sorted(unknown)))
    return (_positive_int(value.get("n_slots"), f"{where}.n_slots"),
            _positive_int(value.get("n_ctx"), f"{where}.n_ctx"))


def parse_whitelist(data: Dict, path: str = "") -> Whitelist:
    """
    Разбирает уже прочитанный YAML в белый список

    Отделено от чтения файла намеренно: самопроверка гоняет разбор на десятке
    кривых описаний, и заводить под каждое временный файл незачем.
    """
    if not isinstance(data, dict):
        raise WhitelistError("файл конфигураций должен быть объектом с ключами "
                             "engine, binary, configs")

    unknown = set(data) - TOP_LEVEL_KEYS
    if unknown:
        raise WhitelistError("незнакомые ключи верхнего уровня: "
                             + ", ".join(sorted(unknown)))

    binary = data.get("binary")
    if not isinstance(binary, str) or not binary.strip():
        raise WhitelistError("не задан binary — путь к движку")
    binary = binary.strip()
    if not os.path.isabs(binary):
        raise WhitelistError(
            f"binary «{binary}» задан относительным путём. Он разрешался бы "
            "от текущего каталога сервиса, а тот сервис не выбирает")

    notes: List[str] = []
    if not os.path.exists(binary):
        # Не отказ: белый список может готовиться заранее, а движок ставиться
        # позже. Но запуск такой конфигурации всё равно упадёт, и знать
        # об этом надо до перебора, а не в его середине
        notes.append(f"файла {binary} нет на месте: перебор упадёт на запуске")

    default_slots, default_ctx = _expect(data.get("expect"), "expect")
    raw_configs = data.get("configs")
    if not isinstance(raw_configs, list) or not raw_configs:
        raise WhitelistError("в файле нет ни одной конфигурации: список configs пуст")

    configs: List[EngineConfig] = []
    seen = set()
    for number, item in enumerate(raw_configs, start=1):
        where = f"configs[{number}]"
        if not isinstance(item, dict):
            raise WhitelistError(f"{where}: конфигурация должна быть объектом")
        extra = set(item) - CONFIG_KEYS
        if extra:
            raise WhitelistError(f"{where}: незнакомые ключи: " + ", ".join(sorted(extra)))

        config_id = item.get("id")
        if not isinstance(config_id, str) or not CONFIG_ID_PATTERN.match(config_id.strip()):
            raise WhitelistError(
                f"{where}: идентификатор «{config_id}» негоден. Буквы, цифры "
                "и «. _ -», не длиннее 64 символов")
        config_id = config_id.strip()
        if config_id in seen:
            raise WhitelistError(f"{where}: идентификатор «{config_id}» уже был. "
                                 "По нему ищут результат, и двух одинаковых быть не может")
        seen.add(config_id)

        slots, ctx = _expect(item.get("expect"), f"{where}.expect")
        configs.append(EngineConfig(
            id=config_id,
            args=_as_str_list(item.get("args"), f"{where}.args"),
            title=str(item.get("title") or ""),
            expect_slots=slots if slots is not None else default_slots,
            expect_ctx=ctx if ctx is not None else default_ctx,
        ))

    baseline = data.get("baseline")
    if baseline is None:
        # Без исходной конфигурации откатывать некуда, и перебор оставил бы
        # сервер на последней проверенной — то есть, возможно, на сломанной
        raise WhitelistError(
            "не задан baseline — конфигурация, на которую движок возвращается "
            "после перебора. Без неё откат невозможен")
    baseline = str(baseline).strip()
    if baseline not in seen:
        raise WhitelistError(f"baseline «{baseline}» не найден среди конфигураций")

    log_dir = str(data.get("log_dir") or "")
    if log_dir and not os.path.isabs(log_dir):
        raise WhitelistError(f"log_dir «{log_dir}» задан относительным путём")

    return Whitelist(
        engine=str(data.get("engine") or "llama.cpp"),
        binary=binary,
        common_args=_as_str_list(data.get("common_args"), "common_args"),
        configs=configs,
        baseline=baseline,
        path=path,
        log_dir=log_dir,
        log_lines=_positive_int(data.get("log_lines"), "log_lines") or 2000,
        ready_timeout_s=float(_positive_int(data.get("ready_timeout_s"),
                                            "ready_timeout_s")
                              or DEFAULT_READY_TIMEOUT_S),
        stop_grace_s=float(_positive_int(data.get("stop_grace_s"), "stop_grace_s")
                           or DEFAULT_GRACE_S),
        vram_free_mb=float(_positive_int(data.get("vram_free_mb"), "vram_free_mb")
                           or VRAM_FREE_MB),
        vram_timeout_s=float(_positive_int(data.get("vram_timeout_s"),
                                           "vram_timeout_s")
                             or VRAM_RELEASE_TIMEOUT_S),
        notes=notes,
    )


def load_whitelist(path: str) -> Whitelist:
    """
    Читает белый список с диска, проверив права доступа

    Raises:
        WhitelistError: файла нет, права шире `600`, YAML не разобрался
    """
    notes: List[str] = []
    try:
        _check_file_mode(path, notes)
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except OSError as e:
        raise WhitelistError(f"файл конфигураций {path} не прочитан: {e}") from e
    except yaml.YAMLError as e:
        raise WhitelistError(f"файл конфигураций {path} не разобран как YAML: {e}") from e

    whitelist = parse_whitelist(data, path=path)
    whitelist.notes.extend(notes)
    return whitelist


# --- Схема запроса ------------------------------------------------------------


class SweepRequest(BaseModel):
    """
    Тело `POST /sweep`

    Здесь нет и не может быть ни аргументов запуска, ни путей, ни имени
    двоичного файла: `extra="forbid"` превращает попытку их прислать в отказ
    схемы, а не в проигнорированное поле. Единственное, что приходит снаружи
    про конфигурацию, — её идентификатор из файла на диске сервиса.
    """

    model_config = ConfigDict(extra="forbid")

    # Идентификаторы конфигураций. Порядок клиента сохраняется: человек
    # выбирает, что проверить первым, и перебор идёт часами
    configs: List[str] = Field(min_length=1, max_length=32)
    tests: List[str] = Field(min_length=1)
    runs: int = Field(default=3, ge=1, le=10)
    parallel: int = Field(default=10, ge=1, le=64)
    long_tokens: int = Field(default=300, ge=32, le=4096)
    context_budget_s: int = Field(default=20 * 60, ge=60, le=3 * 3600)
    expected_context: Optional[int] = Field(default=None, ge=512, le=4_000_000)
    # Согласие на перезапуск движка. Обязательное поле без значения по
    # умолчанию: перебор выключает сервер на часы, и если им кто-то
    # пользуется, он об этом узнает первым
    confirm_restart: bool
    # Общее начало идентификаторов прогонов: по нему результаты перебора
    # находятся в истории одной пачкой
    run_id_prefix: Optional[str] = None

    @field_validator("configs")
    @classmethod
    def _valid_ids(cls, value: List[str]) -> List[str]:
        """Узкий алфавит и без повторов; принадлежность списку проверит сервис"""
        seen: List[str] = []
        for item in value:
            item = (item or "").strip()
            if not CONFIG_ID_PATTERN.match(item):
                raise ValueError(
                    "идентификатор конфигурации: буквы, цифры и «. _ -», "
                    "не длиннее 64 символов. Аргументы запуска сервис "
                    "принимает только из файла на своей машине")
            if item not in seen:
                seen.append(item)
        return seen

    @field_validator("tests")
    @classmethod
    def _known_tests(cls, value: List[str]) -> List[str]:
        """Те же тесты и тот же порядок реестра, что и у обычного прогона"""
        return normalize_tests(value)

    @field_validator("run_id_prefix")
    @classmethod
    def _valid_prefix(cls, value: Optional[str]) -> Optional[str]:
        """Начало идентификатора прогона — тем же узким алфавитом"""
        if value is None:
            return None
        value = value.strip()
        if not CONFIG_ID_PATTERN.match(value):
            raise ValueError("начало идентификатора прогона: буквы, цифры и «. _ -»")
        return value


def unknown_configs(asked: Sequence[str], whitelist: Whitelist) -> List[str]:
    """
    Идентификаторы, которых в белом списке нет

    Отдельной функцией, потому что это главная проверка всего плана: всё,
    что не перечислено в файле на диске сервиса, не запускается никогда.
    """
    known = set(whitelist.ids)
    return [config_id for config_id in asked if config_id not in known]


# --- Проверка поднявшегося движка ---------------------------------------------


def readiness_mismatch(report, config: EngineConfig) -> List[str]:
    """
    Расхождения поднявшегося движка с тем, что заявлено в конфигурации

    Чистая функция: ровно этот случай — четыре слота вместо одного — испортил
    замер в исследовании, и проверять его надо на числах, а не поднимая
    сломанную сборку.
    """
    reasons: List[str] = []
    if not report.ready:
        reasons.append(report.reason or "движок не поднялся")
        return reasons

    if config.expect_slots is not None:
        if report.n_slots is None:
            reasons.append(
                f"слоты прочитать не удалось, а конфигурация обещает "
                f"{config.expect_slots}: сверить нечем")
        elif report.n_slots != config.expect_slots:
            reasons.append(
                f"движок поднялся с {report.n_slots} слотами вместо "
                f"{config.expect_slots}: заявленный контекст делится между ними, "
                "и замер идёт не на том контексте")

    if config.expect_ctx is not None:
        if report.n_ctx is None:
            reasons.append(
                f"потолок контекста прочитать не удалось, а конфигурация "
                f"обещает {config.expect_ctx}")
        elif report.n_ctx != config.expect_ctx:
            reasons.append(
                f"движок держит {report.n_ctx} ток. контекста вместо "
                f"{config.expect_ctx}: сборка поднялась не с теми флагами")

    return reasons


# --- Строка сводной таблицы ---------------------------------------------------


@dataclass
class SweepRow:
    """
    Результат одной конфигурации: числа, окружение и лог за время прогона

    Невалидная строка числа не отдаёт. Они остаются рядом, в `dropped_metrics`,
    и только для разбора: молча посчитанный прогон со сломанным запуском хуже
    отсутствующего, потому что выглядит как результат.
    """

    config_id: str
    title: str = ""
    args: List[str] = field(default_factory=list)
    valid: bool = True
    invalid_reasons: List[str] = field(default_factory=list)
    status: str = ""
    run_id: str = ""
    started_at: str = ""
    finished_at: str = ""
    engine: Dict[str, object] = field(default_factory=dict)
    metrics: Dict[str, object] = field(default_factory=dict)
    dropped_metrics: Dict[str, object] = field(default_factory=dict)
    warnings: List[Dict[str, object]] = field(default_factory=list)
    log_excerpt: List[str] = field(default_factory=list)
    prompt_eval: List[Dict[str, object]] = field(default_factory=list)
    prompt_eval_tps: Optional[float] = None
    environment: Dict[str, object] = field(default_factory=dict)
    stop_report: Dict[str, object] = field(default_factory=dict)
    error: str = ""

    def invalidate(self, reason: str) -> None:
        """
        Помечает конфигурацию невалидной и уносит её числа из таблицы

        Числа уносятся здесь же, а не при сборке ответа: между пометкой
        и сборкой могла бы вклиниться правка, оставившая их в таблице.
        """
        self.valid = False
        if reason and reason not in self.invalid_reasons:
            self.invalid_reasons.append(reason)
        if self.metrics:
            self.dropped_metrics = self.metrics
            self.metrics = {}

    def to_dict(self) -> Dict[str, object]:
        return {
            "config_id": self.config_id,
            "title": self.title,
            "args": list(self.args),
            "valid": self.valid,
            "invalid_reasons": list(self.invalid_reasons),
            "status": self.status,
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "engine": dict(self.engine),
            "metrics": dict(self.metrics),
            "dropped_metrics": dict(self.dropped_metrics),
            "warnings": list(self.warnings),
            "log_excerpt": list(self.log_excerpt),
            "prompt_eval": list(self.prompt_eval),
            "prompt_eval_tps": self.prompt_eval_tps,
            "environment": dict(self.environment),
            "stop_report": dict(self.stop_report),
            "error": self.error,
        }


def summary_table(rows: Sequence[SweepRow], metric_keys: Sequence[str]) -> Dict[str, object]:
    """
    Таблица «конфигурация × метрика» — то, ради чего затевался перебор

    В неё попадают только валидные строки. Невалидные перечислены отдельно
    с причинами: читателю нужно видеть не только победителя, но и то, что
    часть конфигураций до сравнения не дошла.
    """
    keys = [key for key in metric_keys if key in METRICS_BY_KEY]
    table = []
    for row in rows:
        if not row.valid:
            continue
        table.append({
            "config_id": row.config_id,
            "title": row.title,
            "values": {key: row.metrics.get(key) for key in keys},
        })

    best: Dict[str, object] = {}
    for key in keys:
        metric = METRICS_BY_KEY[key]
        numbers = [(entry["config_id"], entry["values"][key]) for entry in table
                   if isinstance(entry["values"][key], (int, float))]
        if not numbers:
            continue
        # У времени ожидания лучше меньшее, у скоростей — большее. Без этого
        # «лучшая конфигурация» по TTFT оказалась бы самой медленной
        chooser = min if metric.lower_is_better else max
        best[key] = chooser(numbers, key=lambda pair: pair[1])[0]

    return {
        "metrics": [{"key": key, "title": METRICS_BY_KEY[key].title,
                     "unit": METRICS_BY_KEY[key].unit,
                     "lower_is_better": METRICS_BY_KEY[key].lower_is_better}
                    for key in keys],
        "rows": table,
        "best": best,
        "invalid": [{"config_id": row.config_id, "reasons": row.invalid_reasons}
                    for row in rows if not row.valid],
    }


# --- Движок под управлением сервиса -------------------------------------------


class EngineController:
    """
    Кто сейчас поднят, чем и с каким логом

    Живёт дольше одного перебора: `GET /engine/log` и `GET /engine/warnings`
    отвечают и между переборами, пока движок запущен сервисом. Если движок
    подняли руками, контроллер пуст — и оба эндпоинта честно говорят, что
    лога нет, вместо того чтобы выдумывать пустой список.
    """

    def __init__(self, whitelist: Whitelist):
        self.whitelist = whitelist
        self.log = LogRing(capacity=whitelist.log_lines,
                           path=self._log_path(whitelist))
        self.process: Optional[EngineProcess] = None
        self.config_id: str = ""
        self._lock = threading.Lock()

    @staticmethod
    def _log_path(whitelist: Whitelist) -> Optional[str]:
        """Файл лога рядом с конфигом; каталог не создаётся молча"""
        if not whitelist.log_dir:
            return None
        try:
            os.makedirs(whitelist.log_dir, exist_ok=True)
        except OSError as e:
            logger.warning("Каталог лога %s недоступен (%s): лог останется "
                           "только в памяти", whitelist.log_dir, e)
            return None
        return os.path.join(whitelist.log_dir, "engine.log")

    @property
    def owns_engine(self) -> bool:
        """Движок запущен этим сервисом и его лог доступен"""
        return self.process is not None

    def start(self, config: EngineConfig, engine_url: str, api_key: str,
              model: str):
        """Запускает конфигурацию и ждёт готовности; отчёт — наружу"""
        with self._lock:
            process = EngineProcess(self.whitelist.binary,
                                    self.whitelist.common_args + list(config.args),
                                    self.log, config_id=config.id)
            process.start()
            self.process = process
            self.config_id = config.id
        return process.wait_ready(engine_url, api_key, model,
                                  timeout=self.whitelist.ready_timeout_s)

    def stop(self):
        """Останавливает движок лестницей сигналов; чужой процесс не трогает"""
        with self._lock:
            process = self.process
            self.process = None
            self.config_id = ""
        if process is None:
            return None
        report = process.stop(grace_s=self.whitelist.stop_grace_s)
        report.vram_note = wait_vram_release(self.whitelist.vram_timeout_s,
                                             self.whitelist.vram_free_mb)
        return report

    def close(self):
        """Закрывает файл лога — на остановке сервиса"""
        self.log.close()


# --- Задание перебора ---------------------------------------------------------


class SweepBusy(RuntimeError):
    """Перебор уже идёт; `sweep_id` — тот, что сейчас"""

    def __init__(self, sweep_id: str):
        super().__init__(f"перебор {sweep_id} ещё идёт")
        self.sweep_id = sweep_id


def foreign_engine_running(controller: "EngineController", engine_url: str) -> bool:
    """
    На адресе движка кто-то отвечает, а сервис его не запускал

    Такой процесс сервис не трогает вовсе: он не его, и остановить его — значит
    выключить чужую работу. Перебор в этом случае не начинается: он всё равно
    не смог бы занять порт, а первая конфигурация выглядела бы неподнявшейся.
    """
    if controller.owns_engine:
        return False
    return bool(read_engine_props(engine_url))


class SweepJob:
    """
    Один перебор: очередь конфигураций, накопленная таблица и откат

    Прогресс копится так же, как у обычного прогона: с номерами, чтобы
    подписчик после обрыва туннеля дочитал пропущенное. Перебор идёт часами,
    и обрыв связи здесь — норма, а не исключительная ситуация.
    """

    def __init__(self, sweep_id: str, request: SweepRequest,
                 configs: List[EngineConfig]):
        self.sweep_id = sweep_id
        self.request = request
        self.configs = configs
        self.status = STATUS_RUNNING
        self.created_at = datetime.now().isoformat(timespec="seconds")
        self.finished_at = ""
        self.error = ""
        self.rows: List[SweepRow] = []
        self.restored = ""
        self.restore_note = ""
        self._condition = threading.Condition()
        self._events: List[Dict[str, object]] = []
        self._cancel = False

    # --- Прогресс ------------------------------------------------------------

    def report(self, message: str):
        """Сообщение о ходе перебора; здесь же срабатывает остановка"""
        if self._cancel:
            raise RunCancelled("перебор остановлен по запросу клиента")
        self.note(message)

    def note(self, message: str):
        """
        Сообщение без проверки остановки

        Нужно откату: он идёт уже после того, как перебор остановили, и через
        `report` его сообщения не прошли бы — а откат обязан быть виден.
        """
        with self._condition:
            self._events.append({
                "index": len(self._events) + 1,
                "time": datetime.now().isoformat(timespec="seconds"),
                "message": message,
            })
            self._condition.notify_all()

    def events_since(self, index: int) -> List[Dict[str, object]]:
        """События с номерами больше указанного"""
        with self._condition:
            return [event for event in self._events if event["index"] > index]

    def wait_for_events(self, index: int, timeout: float) -> List[Dict[str, object]]:
        """Ждёт новых событий: подписчику SSE вместо опроса в цикле"""
        with self._condition:
            if not any(event["index"] > index for event in self._events):
                if self.status == STATUS_RUNNING:
                    self._condition.wait(timeout)
            return [event for event in self._events if event["index"] > index]

    @property
    def finished(self) -> bool:
        """Перебор закончился — успешно, с ошибкой или остановкой"""
        return self.status != STATUS_RUNNING

    @property
    def cancel_requested(self) -> bool:
        """Остановку уже просили"""
        return self._cancel

    def cancel(self):
        """
        Просит перебор остановиться

        Текущая конфигурация доигрывает до ближайшего сообщения о прогрессе,
        следующая не начинается, а откат на исходную конфигурацию происходит
        всё равно: оборванный перебор не имеет права оставить сервер
        на проверочных флагах.
        """
        self._cancel = True

    def finish(self, status: str, error: str = ""):
        """Проставляет итог и будит подписчиков"""
        with self._condition:
            self.status = status
            self.error = error
            self.finished_at = datetime.now().isoformat(timespec="seconds")
            self._condition.notify_all()

    def to_dict(self, with_rows: bool = True) -> Dict[str, object]:
        """Состояние перебора для ответа сервиса"""
        state: Dict[str, object] = {
            "sweep_id": self.sweep_id,
            "status": self.status,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "events": len(self._events),
            "error": self.error,
            "cancel_requested": self._cancel,
            "configs": [config.id for config in self.configs],
            "done": len(self.rows),
            "restored": self.restored,
            "restore_note": self.restore_note,
        }
        if with_rows:
            state["rows"] = [row.to_dict() for row in self.rows]
            state["summary"] = summary_table(self.rows, self._metric_keys())
        return state

    def _metric_keys(self) -> List[str]:
        """Метрики выбранных тестов — колонки сводной таблицы"""
        asked = set(self.request.tests)
        keys: List[str] = []
        for spec in TESTS:
            # Префилл своего чекбокса не имеет и считается внутри латентности,
            # но в таблице перебора он и есть главная колонка
            if spec.id in asked or (spec.id == "prefill" and "latency" in asked):
                keys.extend(metric.key for metric in spec.metrics
                            if metric.is_number)
        return keys


class SweepRunner:
    """Исполнитель перебора: перезапуски, замеры, откат"""

    def __init__(self, controller: EngineController, settings: ServiceSettings,
                 excerpt_lines: int = DEFAULT_EXCERPT_LINES):
        self.controller = controller
        self.settings = settings
        self.excerpt_lines = excerpt_lines

    def execute(self, job: SweepJob) -> None:
        """
        Проходит по конфигурациям и в любом случае возвращает исходную

        Откат стоит в `finally` не для красоты: перебор обрывают, он падает,
        его останавливают из интерфейса — и во всех трёх случаях сервер обязан
        остаться на той конфигурации, на которой был.

        Итог проставляется после отката, а не до. Клиент считает перебор
        законченным по статусу и сразу идёт смотреть таблицу: объяви мы конец
        раньше, он увидел бы пустое поле «откат» и решил, что отката не было.
        """
        status, error = STATUS_DONE, ""
        try:
            for config in job.configs:
                if job.cancel_requested:
                    break
                job.report(f"Конфигурация «{config.id}»: перезапуск движка")
                row = self.one_config(job, config)
                job.rows.append(row)
                mark = "валидна" if row.valid else "невалидна"
                job.report(f"Конфигурация «{config.id}»: {mark}"
                           + (f" — {row.invalid_reasons[0]}" if row.invalid_reasons else ""))
            if job.cancel_requested:
                status, error = STATUS_CANCELLED, "перебор остановлен по запросу клиента"
        except RunCancelled as e:
            status, error = STATUS_CANCELLED, str(e)
        except Exception as e:  # noqa: BLE001 — поток не имеет права умереть молча
            logger.exception("Перебор %s упал", job.sweep_id)
            status, error = STATUS_FAILED, f"{type(e).__name__}: {e}"
        finally:
            self.restore(job)
            job.finish(status, error)

    def one_config(self, job: SweepJob, config: EngineConfig) -> SweepRow:
        """
        Один круг: остановить, запустить, сверить, померить, вырезать лог

        Тесты на невалидной конфигурации не гоняются вовсе. Это не экономия
        осторожности, а экономия часов: числа сломанного запуска всё равно
        нельзя ни с чем сравнивать, а полный набор тестов идёт десятки минут.
        """
        row = SweepRow(config_id=config.id, title=config.title,
                       args=list(config.args))
        row.started_at = datetime.now().isoformat(timespec="seconds")

        stop_report = self.controller.stop()
        if stop_report is not None:
            row.stop_report = stop_report.to_dict()
            if not stop_report.stopped:
                row.invalidate("предыдущий движок не остановился: VRAM занята, "
                               "и эта конфигурация упадёт не по своей вине")

        # Отсчёт лога — с момента запуска своего процесса, а не с начала круга:
        # иначе в вырезку и в тайминги префилла попали бы последние строки
        # предыдущей конфигурации, и число «из лога» оказалось бы чужим
        started_ts = _now()

        try:
            ready = self.controller.start(config, self.settings.engine_url,
                                          self.settings.api_key, self.settings.model)
        except EngineStartError as e:
            row.error = str(e)
            row.invalidate(str(e))
            row.status = STATUS_FAILED
            row.finished_at = datetime.now().isoformat(timespec="seconds")
            row.log_excerpt = self._excerpt(started_ts)
            return row

        row.engine = ready.to_dict()
        job.report(f"Конфигурация «{config.id}»: движок "
                   + ("поднялся" if ready.ready else "не поднялся")
                   + f" за {ready.elapsed_s:.1f} с")

        for reason in readiness_mismatch(ready, config):
            row.invalidate(reason)

        found = self.controller.process.warnings() if self.controller.process else []
        row.warnings = [warning.to_dict() for warning in found]
        for warning in blocking_warnings(found):
            row.invalidate(f"в логе запуска: {warning.meaning} ({warning.line})")
        if found:
            job.report(f"Конфигурация «{config.id}»: лог движка — "
                       + warning_summary(found))

        if not row.valid:
            row.status = "skipped"
            row.finished_at = datetime.now().isoformat(timespec="seconds")
            row.log_excerpt = self._excerpt(started_ts)
            row.prompt_eval, row.prompt_eval_tps = self._prompt_eval(started_ts)
            return row

        self._measure(job, config, row)

        # Предупреждения, вылезшие уже во время замеров: OOM на длинном
        # контексте случается не на запуске, а на первой большой точке
        during = self.controller.process.warnings() if self.controller.process else []
        row.warnings = [warning.to_dict() for warning in during]
        for warning in blocking_warnings(during):
            row.invalidate(f"во время прогона: {warning.meaning} ({warning.line})")

        row.finished_at = datetime.now().isoformat(timespec="seconds")
        row.log_excerpt = self._excerpt(started_ts)
        row.prompt_eval, row.prompt_eval_tps = self._prompt_eval(started_ts)
        return row

    def _measure(self, job: SweepJob, config: EngineConfig, row: SweepRow) -> None:
        """Гоняет выбранные тесты на поднявшейся конфигурации"""
        prefix = job.request.run_id_prefix or job.sweep_id
        run_request = RunRequest(
            tests=list(job.request.tests),
            runs=job.request.runs,
            parallel=job.request.parallel,
            long_tokens=job.request.long_tokens,
            context_budget_s=job.request.context_budget_s,
            expected_context=job.request.expected_context,
            run_id=f"{prefix}-{config.id}"[:64],
        )
        run_config = build_run_config(run_request, self.settings)
        row.run_id = run_config.run_id or ""

        # Паспорт машины на каждую конфигурацию не снимается: плата, память
        # и карты за перебор не меняются, а `dmidecode` под sudo на десятке
        # конфигураций — десяток лишних вызовов ради одних и тех же строк.
        # Перебор сравнивает флаги движка, и меняются в нём только они
        environment = collect_environment(
            self.settings.engine_url, self.settings.api_key, run_config.model,
            expected_context=job.request.expected_context, with_hardware=False)
        # Карты и фактическая командная строка движка — из окружения, а не
        # из того, что мы собирались запустить: перебор ради того и затеян,
        # чтобы видеть, чем сборка поднялась на самом деле
        if environment.gpus:
            run_config.gpu_models = environment.gpu_names()
            run_config.gpu_count = len(environment.gpus)
        if environment.engine_command:
            run_config.launch = environment.engine_command
        if environment.engine_version:
            run_config.inference_version = environment.engine_version
        if environment.engine_kind:
            run_config.inference = environment.engine_kind
        row.environment = environment.to_dict()
        process = self.controller.process
        if process and environment.engine_kind in ("", "llama.cpp"):
            self.controller.log.placement(process.log_index_at_start).enrich(row.environment)

        result, error = run_benchmark_safe(run_config, job.report, row.environment)
        if result is None:
            row.status = STATUS_FAILED
            row.error = error
            row.invalidate(f"прогон не состоялся: {error}")
            return

        row.status = STATUS_DONE
        row.error = error
        row.metrics = {key: value for key, value in result.flat_metrics().items()
                       if key in METRICS_BY_KEY}
        for reason in environment.mismatch:
            row.invalidate(f"окружение: {reason}")

    def _excerpt(self, started_ts: float) -> List[str]:
        """Вырезка лога за время прогона этой конфигурации"""
        lines = self.controller.log.between(started_ts, _now())
        if len(lines) > self.excerpt_lines:
            # Хвост, а не голова: интересен запуск и последние тайминги, а
            # середина под нагрузкой — это одна и та же строка тысячу раз
            head = lines[: self.excerpt_lines // 2]
            tail = lines[-self.excerpt_lines // 2:]
            dropped = len(lines) - len(head) - len(tail)
            return ([line.text for line in head]
                    + [f"--- пропущено {dropped} строк лога ---"]
                    + [line.text for line in tail])
        return [line.text for line in lines]

    def _prompt_eval(self, started_ts: float):
        """
        Тайминги префилла из лога — независимая проверка расчётного числа

        Медиана по всем запросам прогона: одна строка ничего не значит,
        а расчётный префилл считается регрессией по лестнице длин, и сравнивать
        его надо с такой же устойчивой величиной.
        """
        lines = self.controller.log.between(started_ts, _now())
        found = prompt_evals(lines)
        if not found:
            return [], None
        speeds = sorted(item.tps for item in found)
        middle = len(speeds) // 2
        median = (speeds[middle] if len(speeds) % 2
                  else (speeds[middle - 1] + speeds[middle]) / 2)
        return [item.to_dict() for item in found], median

    def restore(self, job: SweepJob) -> None:
        """
        Возвращает движок на исходную конфигурацию

        Вызывается всегда: и после штатного перебора, и после обрыва. Отказ
        отката записывается в задание — сервер, оставшийся на проверочных
        флагах, обязан быть виден в результате, а не только в логах сервиса.
        """
        baseline = self.controller.whitelist.get(self.controller.whitelist.baseline)
        job.note(f"Откат: движок возвращается на исходную конфигурацию "
                 f"«{self.controller.whitelist.baseline}»")
        if baseline is None:
            job.restore_note = ("исходная конфигурация не найдена в белом списке: "
                                "движок остался на последней проверенной")
            return
        try:
            self.controller.stop()
            ready = self.controller.start(baseline, self.settings.engine_url,
                                          self.settings.api_key, self.settings.model)
        except EngineStartError as e:
            job.restore_note = f"откат не удался: {e}"
            logger.error("Откат на исходную конфигурацию не удался: %s", e)
            return
        job.restored = baseline.id
        job.restore_note = ("движок возвращён на исходную конфигурацию"
                            if ready.ready else
                            f"движок возвращён на «{baseline.id}», но не отвечает: "
                            f"{ready.reason}")
        job.note(f"Откат: {job.restore_note}")


def _now() -> float:
    """Настенное время: по нему режется вырезка лога"""
    return time.time()


class SweepManager:
    """Один перебор за раз плюс короткая память о завершённых"""

    def __init__(self, controller: EngineController, settings: ServiceSettings,
                 history_limit: int = HISTORY_LIMIT):
        self.controller = controller
        self.settings = settings
        self._lock = threading.Lock()
        self._current: Optional[SweepJob] = None
        self._history: "OrderedDict[str, SweepJob]" = OrderedDict()
        self._history_limit = history_limit

    @property
    def busy(self) -> bool:
        """Идёт ли перебор прямо сейчас"""
        with self._lock:
            return self._current is not None and not self._current.finished

    @property
    def current(self) -> Optional[SweepJob]:
        """Текущий перебор или None"""
        with self._lock:
            if self._current is not None and not self._current.finished:
                return self._current
            return None

    def get(self, sweep_id: str) -> Optional[SweepJob]:
        """Перебор по идентификатору: текущий или из короткой истории"""
        with self._lock:
            if self._current is not None and self._current.sweep_id == sweep_id:
                return self._current
            return self._history.get(sweep_id)

    def start(self, request: SweepRequest, configs: List[EngineConfig]) -> SweepJob:
        """
        Ставит перебор на исполнение в отдельном потоке

        Raises:
            SweepBusy: другой перебор ещё идёт
        """
        with self._lock:
            if self._current is not None and not self._current.finished:
                raise SweepBusy(self._current.sweep_id)
            sweep_id = datetime.now().strftime("sweep-%Y%m%d-%H%M%S")
            suffix = 2
            base = sweep_id
            while sweep_id in self._history:
                sweep_id = f"{base}-{suffix}"
                suffix += 1
            job = SweepJob(sweep_id, request, configs)
            self._current = job
            self._history[sweep_id] = job
            while len(self._history) > self._history_limit:
                self._history.popitem(last=False)

        runner = SweepRunner(self.controller, self.settings)
        thread = threading.Thread(target=runner.execute, args=(job,),
                                  name=f"sweep-{sweep_id}", daemon=True)
        thread.start()
        return job
