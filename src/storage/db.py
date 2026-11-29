"""
История прогонов в SQLite: прогон, метрики, статусы тестов и паспорт железа

Пришло на смену CSV, который читался по позиции колонки. Из позиционного
чтения следовало всё остальное: колонку нельзя переставить, нельзя
переименовать, новая метрика дописывается только в конец, а у строки нет
идентификатора — поэтому «этот прогон уже отправлен на портал» негде было
записать, и отправить его второй раз ничто не мешало.

Здесь чтение идёт по имени. Колонки таблицы метрик выводятся из реестра
по `metric.key` — латинскому идентификатору, а не по русской подписи, и
переименование подписи больше ничего не ломает. Недостающие колонки
дописываются при открытии базы: новая метрика в реестре приносит своё поле
сама, как раньше приносила колонку CSV.

Схема разложена на шесть таблиц. Метрики лежат отдельно от шапки прогона,
железо — отдельно от метрик, карты и модули памяти — по строке на штуку.
Рядом с разобранными полями хранится полный JSON результата: разброс
замеров, точки лестницы и статусы тестов в колонки не раскладываются,
а поднятый из истории прогон обязан показывать то же, что показывал сразу
после замера.

Qt сюда не заходит и портал тоже: модуль знает про `core` и `runner`, но
не про то, кто его позвал.
"""

import csv
import hashlib
import json
import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from core.context import MODE_NETWORK, RunConfig
from core.registry import METHODOLOGY_VERSION, all_metrics, empty_metrics
from runner.result import RunResult
from storage.base_models import base_key, guess_base_model, is_confident, pick_display
from storage.csv_store import (
    CSV_HEADER,
    INFERENCE_VERSION_COLUMN,
    MEASURE_MODE_COLUMN,
    METHODOLOGY_COLUMN,
    get_app_path,
    measure_mode_title,
)

logger = logging.getLogger(__name__)


DB_FILE = get_app_path() / "benchmark.db"

# Версия схемы. Поднимается, когда меняется смысл уже существующих полей;
# добавление колонки версию не двигает — оно проходит дописыванием.
# Версия 2: `mem_copy_gbps` стал считаться по полному трафику контроллера
# (2 × размер буфера), как считают AIDA и STREAM, — накопленные значения
# домножаются на два при первом открытии базы новой версией.
# Версия 3: у моделей появилась базовая (`ref_models.base_model_id`), и
# накопленным записям она проставляется разбором имени — колонка дописалась бы
# и сама, а вот заполнение её содержимым правит уже накопленное
SCHEMA_VERSION = 3


# --- Схема -------------------------------------------------------------------
#
# Колонки перечислены списками, а не строками CREATE TABLE, потому что из тех
# же списков работает дописывание недостающих полей в уже созданной базе.

RUNS_COLUMNS: List[Tuple[str, str]] = [
    # Идентификатор прогона из `RunResult`: по нему прогон воспроизводится
    # байт в байт, и второй строки с тем же идентификатором быть не должно
    ("run_id", "TEXT NOT NULL UNIQUE"),
    ("saved_at", "TEXT NOT NULL"),
    ("started_at", "TEXT"),
    ("finished_at", "TEXT"),
    ("description", "TEXT"),
    ("model", "TEXT"),
    # Квантование модели. Раньше его негде было записать, и человек дописывал
    # его в имя модели — из-за чего «Qwen3-30B» и «Qwen3-30B Q4_K_M»
    # оказывались разными моделями справочника, хотя модель одна
    ("quantization", "TEXT"),
    ("inference", "TEXT"),
    ("inference_version", "TEXT"),
    # Версия сборки, как её назвал сам движок в ответе на `/props` или
    # `/v1/models`. От `inference_version` отличается происхождением: ту
    # вводит человек, эту сообщает движок, и разойтись они могут запросто
    ("engine_build", "TEXT"),
    # Откуда взято каждое поле шапки: JSON вида
    # `{"model": "engine", "inference_version": "user"}`. Без этого измеренное
    # и введённое руками неразличимы, а доверие к ним разное
    ("meta_sources", "TEXT"),
    ("launch", "TEXT"),
    ("base_url", "TEXT"),
    ("gpu_count", "INTEGER"),
    ("gpu_models", "TEXT"),
    ("parallel", "INTEGER"),
    ("runs_count", "INTEGER"),
    ("long_tokens", "INTEGER"),
    ("is_docker", "INTEGER"),
    ("measure_mode", "TEXT"),
    ("methodology_version", "INTEGER"),
    ("app_version", "TEXT"),
    ("determinism_guaranteed", "INTEGER"),
    ("determinism_notes", "TEXT"),
    ("environment_mismatch", "TEXT"),
    ("errors", "TEXT"),
    # Состояние отправки на портал. Номер записи там — единственное, чем
    # обновление отличается от второй отправки: по нему уходит `PATCH`,
    # без него — `POST`, то есть дубль. Хэш отвечает на другой вопрос —
    # изменилось ли с той отправки хоть что-то, есть ли смысл обновлять
    ("portal_id", "INTEGER"),
    ("portal_sent_at", "TEXT"),
    ("portal_hash", "TEXT"),
    # Полный результат прогона as is. Разброс замеров и точки лестницы
    # в колонки не раскладываются, а терять их нельзя
    ("raw_json", "TEXT"),
]

HARDWARE_COLUMNS: List[Tuple[str, str]] = [
    ("hostname", "TEXT"),
    ("os_name", "TEXT"),
    ("kernel", "TEXT"),
    ("driver_version", "TEXT"),
    ("cuda_version", "TEXT"),
    ("board_vendor", "TEXT"),
    ("board_name", "TEXT"),
    ("board_version", "TEXT"),
    ("bios_vendor", "TEXT"),
    ("bios_version", "TEXT"),
    ("bios_date", "TEXT"),
    ("system_vendor", "TEXT"),
    ("product_name", "TEXT"),
    ("cpu_model", "TEXT"),
    ("cpu_vendor", "TEXT"),
    ("cpu_sockets", "INTEGER"),
    ("cpu_cores", "INTEGER"),
    ("cpu_threads", "INTEGER"),
    ("cpu_max_mhz", "REAL"),
    ("numa_nodes", "INTEGER"),
    ("ram_total_mb", "INTEGER"),
    ("ram_kind", "TEXT"),
    ("ram_configured_mts", "INTEGER"),
    ("ram_slots_total", "INTEGER"),
    ("ram_slots_used", "INTEGER"),
    # Тайминги из SPD модулей: «3200 CL16-18-18-36». В SMBIOS их нет вовсе,
    # а на равной частоте они решают не меньше самой частоты
    ("ram_timings", "TEXT"),
    # Откуда тайминги: «контроллер памяти (= XMP 1)», «XMP 1», «JEDEC». Без
    # этого числа нечитаемы: у одной и той же планки профилей несколько,
    # работает из них ровно один, а выставить в BIOS могли и вовсе своё
    ("ram_timings_source", "TEXT"),
    # Вторичные тайминги — их знает только контроллер, в SPD их нет. На
    # латентность памяти они влияют не меньше первых четырёх
    ("ram_command_rate", "TEXT"),
    ("ram_gdm", "INTEGER"),
    ("ram_trc", "INTEGER"),
    ("ram_trfc_ns", "REAL"),
    # Замеренная пропускная способность ОЗУ. Сервис снимает её один раз
    # при старте и кладёт в каждый прогон: память не меняется, а нагружать
    # машину в момент замера движка нельзя
    ("mem_copy_gbps", "REAL"),
    ("mem_read_gbps", "REAL"),
    ("mem_write_gbps", "REAL"),
    ("mem_bench_threads", "INTEGER"),
    ("engine_command", "TEXT"),
    ("engine_version", "TEXT"),
    ("engine_context_limit", "INTEGER"),
    ("engine_slots", "INTEGER"),
    ("notes", "TEXT"),
]

GPU_COLUMNS: List[Tuple[str, str]] = [
    ("run_pk", "INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE"),
    ("card_index", "INTEGER"),
    ("name", "TEXT"),
    ("uuid", "TEXT"),
    ("serial", "TEXT"),
    ("vbios", "TEXT"),
    ("pci_bus_id", "TEXT"),
    ("memory_total_mb", "REAL"),
    ("power_limit_w", "REAL"),
    ("link_gen_current", "INTEGER"),
    ("link_gen_max", "INTEGER"),
    ("link_gen_gpu_max", "INTEGER"),
    ("link_gen_host_max", "INTEGER"),
    ("link_width_current", "INTEGER"),
    ("link_width_max", "INTEGER"),
    # Максимум, увиденный за прогон. Ради него всё и снимается: на простое
    # карта уходит в Gen1, и снимок «до» рассказал бы про энергосбережение
    ("link_observed_gen", "INTEGER"),
    ("link_observed_width", "INTEGER"),
    ("slot_max_gen", "INTEGER"),
    ("slot_max_width", "INTEGER"),
    ("limited_by_slot", "INTEGER"),
    ("nvlink_links", "INTEGER"),
    ("nvlink_gbps", "REAL"),
    # Полное имя вместе с производителем платы: «NVIDIA RTX 4090 (ASUSTeK …)».
    # Драйвер называет только чип, плату знает PCI
    ("full_name", "TEXT"),
    ("pci_ids", "TEXT"),
]

MODULE_COLUMNS: List[Tuple[str, str]] = [
    ("run_pk", "INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE"),
    ("locator", "TEXT"),
    ("size_mb", "INTEGER"),
    ("kind", "TEXT"),
    ("speed_mts", "INTEGER"),
    ("configured_mts", "INTEGER"),
    ("manufacturer", "TEXT"),
    ("part_number", "TEXT"),
    ("rank", "INTEGER"),
    # Рабочие тайминги этого модуля — тот профиль SPD, чья частота совпала
    # с рабочей. Пусто, если не совпал ни один: тайминги задали в BIOS руками
    ("timings", "TEXT"),
    ("timings_source", "TEXT"),
    ("spd_speed_mts", "INTEGER"),
    ("cl", "INTEGER"),
    ("trcd", "INTEGER"),
    ("trp", "INTEGER"),
    ("tras", "INTEGER"),
    # Напряжение профиля: разгонный требует больше паспортных 1.2 В
    ("voltage_v", "REAL"),
]

# --- Справочники -------------------------------------------------------------
#
# Модели, движки, версии движков и карты живут здесь же, рядом с прогонами.
# До этого они существовали только на портале и подтягивались при старте окна:
# без сети приложение не открывалось вовсе, хотя справочник — это описание
# своего же стенда. Портал стал местом публикации, а не источником.
#
# `portal_id` — номер той же записи на портале или NULL, если её там ещё нет.
# С локальным `id` он не совпадает и совпадать не обязан: нумерация чужая.

REF_NAMED_COLUMNS: List[Tuple[str, str]] = [
    ("name", "TEXT NOT NULL UNIQUE"),
    ("portal_id", "INTEGER"),
    ("created_at", "TEXT"),
]

# Модель справочника — сборка базовой модели: «unsloth/Qwen3.8-27B-NVFP4»
# построена из весов «Qwen3.8-27B». Ссылка пустая, пока человек не сказал,
# из каких именно: движок сообщает имя сборки и про базовую модель не знает.
# Удаление базовой ссылку обнуляет, а сборку оставляет — на неё ссылаются прогоны
REF_MODEL_COLUMNS: List[Tuple[str, str]] = REF_NAMED_COLUMNS + [
    ("base_model_id",
     "INTEGER REFERENCES ref_base_models(id) ON DELETE SET NULL"),
]

REF_VERSION_COLUMNS: List[Tuple[str, str]] = [
    ("inference_id",
     "INTEGER NOT NULL REFERENCES ref_inferences(id) ON DELETE CASCADE"),
    ("version", "TEXT NOT NULL"),
    ("portal_id", "INTEGER"),
    ("created_at", "TEXT"),
]

# Справочники с одним названием и без ссылок — три штуки на одну схему.
# Порядок здесь больше не свободен: `ref_base_models` обязана создаваться
# раньше `ref_models`, которая на неё ссылается, — поэтому `ref_models`
# из этого списка и вынесена
REF_NAMED_TABLES = ("ref_inferences", "ref_base_models", "ref_gpu_models")


TEST_COLUMNS: List[Tuple[str, str]] = [
    ("run_pk", "INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE"),
    ("test_id", "TEXT NOT NULL"),
    ("status", "TEXT"),
    ("reason", "TEXT"),
    ("error", "TEXT"),
]


def metric_columns() -> List[Tuple[str, str]]:
    """
    Колонки таблицы метрик — по одной на каждую метрику реестра

    Имя колонки — ключ метрики, а не её подпись: подпись русская и может
    поменяться, ключ живёт в коде и не меняется никогда.
    """
    return [
        (metric.key, "REAL" if metric.is_number else "TEXT")
        for metric in all_metrics()
    ]


# --- Колонки истории ---------------------------------------------------------


@dataclass(frozen=True)
class HistoryColumn:
    """Одна колонка таблицы истории: откуда значение и как его читать"""

    key: str
    title: str
    is_metric: bool = False
    # Знаков после запятой; None — величина не число
    digits: Optional[int] = None
    lower_is_better: bool = False

    @property
    def is_number(self) -> bool:
        """Числовую колонку можно сравнивать и подсвечивать лучшую"""
        return self.digits is not None


# Шапка прогона: что и на чём мерили. Из реестра не выводится — это описание
# конфигурации, а не метрика. Порядок здесь задаёт только вид таблицы:
# читается всё по именам, и переставить колонку теперь можно
PARAM_COLUMNS: List[HistoryColumn] = [
    HistoryColumn("saved_at", "Дата и время"),
    HistoryColumn("description", "Описание"),
    HistoryColumn("model", "Модель"),
    HistoryColumn("quantization", "Квантование"),
    HistoryColumn("inference", "Инференс"),
    HistoryColumn("inference_version", INFERENCE_VERSION_COLUMN),
    # Что о себе сказал сам движок. Стоит рядом с введённой человеком версией
    # именно затем, чтобы расхождение бросалось в глаза
    HistoryColumn("engine_build", "Сборка движка"),
    HistoryColumn("launch", "Параметры запуска"),
    HistoryColumn("gpu_count", "GPU кол-во"),
    HistoryColumn("gpu_models", "GPU модели"),
    HistoryColumn("parallel", "Параллельных запросов"),
    HistoryColumn("measure_mode_title", MEASURE_MODE_COLUMN),
    HistoryColumn("methodology_version", METHODOLOGY_COLUMN),
    # Отправка на портал: номер записи там или пусто. Ради этой колонки
    # история и переехала в базу
    HistoryColumn("portal_state", "Портал"),
]

# `meta_sources` колонкой истории намеренно не стал: это JSON для машины,
# а не для глаз. В таблице он занял бы место, ничего не сообщив; читается
# он через `config_of`, где интерфейс сам решает, что и как подсветить.


def history_columns() -> List[HistoryColumn]:
    """Колонки истории: шапка прогона плюс все метрики реестра"""
    columns = list(PARAM_COLUMNS)
    for metric in all_metrics():
        if not metric.column:
            continue
        columns.append(HistoryColumn(
            key=metric.key,
            title=metric.column,
            is_metric=True,
            digits=metric.digits,
            lower_is_better=metric.lower_is_better,
        ))
    return columns


HISTORY_COLUMNS = history_columns()


# --- Подключение и схема -----------------------------------------------------


def _path(path: Optional[Path]) -> Path:
    """
    Файл базы: переданный или общий

    Значение по умолчанию берётся при вызове, а не при объявлении функции:
    иначе подменить путь снаружи (самопроверка, второй профиль) было бы
    нельзя — аргумент навсегда указывал бы на файл, известный при импорте.
    """
    return Path(path) if path else DB_FILE


def connect(path: Optional[Path] = None) -> sqlite3.Connection:
    """Открывает базу, создавая её при первом обращении, и готовит схему"""
    target = _path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    # Без этого каскадное удаление молча не работает: SQLite проверяет
    # внешние ключи только по явному разрешению, и удаление прогона
    # оставило бы его карты и метрики сиротами
    conn.execute("PRAGMA foreign_keys = ON")
    init(conn)
    return conn


@contextmanager
def session(path: Optional[Path] = None):
    """Соединение на время операции: коммит на выходе, откат при ошибке"""
    conn = connect(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _create(conn: sqlite3.Connection, table: str, primary: str,
            columns: Sequence[Tuple[str, str]]):
    """Создаёт таблицу, если её нет; уже созданную не трогает"""
    body = ", ".join(f'"{name}" {decl}' for name, decl in columns)
    conn.execute(f'CREATE TABLE IF NOT EXISTS "{table}" ({primary}, {body})')


def table_columns(conn: sqlite3.Connection, table: str) -> List[str]:
    """Имена колонок таблицы в порядке объявления"""
    return [row["name"] for row in conn.execute(f'PRAGMA table_info("{table}")')]


def _ensure_columns(conn: sqlite3.Connection, table: str,
                    columns: Sequence[Tuple[str, str]]) -> List[str]:
    """
    Дописывает недостающие колонки в уже существующую таблицу

    Так новая метрика реестра приносит своё поле сама. Существующие колонки
    не трогаются никогда: `ALTER TABLE ADD COLUMN` — единственная операция,
    после которой накопленная база остаётся читаемой прежней версией
    приложения.
    """
    existing = set(table_columns(conn, table))
    added = []
    for name, decl in columns:
        if name in existing:
            continue
        # NOT NULL и UNIQUE в дописываемой колонке SQLite не примет: у уже
        # накопленных строк значения нет. Ограничения остаются на тех
        # колонках, что были при создании
        clean = decl.replace("NOT NULL", "").replace("UNIQUE", "").strip()
        conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {clean}')
        added.append(f"{table}.{name}")
    return added


def _migrate_copy_bandwidth(conn: sqlite3.Connection):
    """
    Приводит накопленные `mem_copy_gbps` к новому знаменателю

    До версии схемы 2 копирование памяти делилось на размер буфера, хотя
    через контроллер проходит вдвое больше: `memcpy` и читает источник,
    и пишет приёмник. Числа выходили ровно вдвое меньше правильных, и
    прогоны по разные стороны исправления сравнивались бы как скачок
    пропускной способности на ровном месте. Домножение — единственный
    способ оставить историю сравнимой: другого множителя, кроме двойки,
    здесь быть не может, ошибка была строго арифметической.
    """
    cursor = conn.execute("UPDATE hardware SET mem_copy_gbps = mem_copy_gbps * 2 "
                          "WHERE mem_copy_gbps IS NOT NULL")
    if cursor.rowcount:
        logger.info("Скорость копирования памяти в %d прогоне(ах) приведена "
                    "к полному трафику контроллера: значения удвоены",
                    cursor.rowcount)


def _migrate_base_models(conn: sqlite3.Connection):
    """
    Проставляет базовую модель у записей, заведённых до её появления

    Заполняется только уверенно угаданное — то, где в имени остался размер
    модели. «Qwen3.8-Flash-Next» может быть и базовой моделью, и сборкой;
    решить это может человек, и до его решения поле остаётся пустым. Ошибка
    здесь не выглядит ошибкой нигде в интерфейсе: сборка, приписанная не к тем
    весам, просто показывает верные числа под чужим именем.
    """
    # Импорт внутри функции: `references` импортирует этот модуль, и встречный
    # импорт наверху файла закольцевал бы их
    from storage.references import ensure_base_model_row

    rows = conn.execute(
        "SELECT id, name FROM ref_models WHERE base_model_id IS NULL").fetchall()

    # Сначала собираются все написания, и только потом выбирается одно на
    # базовую модель: иначе в справочник уедет то имя, которое просто оказалось
    # первым по алфавиту, — а Ollama пишет имена строчными
    spellings: Dict[str, List[str]] = {}
    for row in rows:
        base = guess_base_model(row["name"])
        if base and is_confident(base):
            spellings.setdefault(base_key(base), []).append(base)

    known = {key: ensure_base_model_row(conn, pick_display(names))["id"]
             for key, names in spellings.items()}

    filled = 0
    for row in rows:
        base = guess_base_model(row["name"])
        if base and is_confident(base):
            conn.execute("UPDATE ref_models SET base_model_id = ? WHERE id = ?",
                         (known[base_key(base)], row["id"]))
            filled += 1

    if filled:
        logger.info("Базовая модель проставлена у %d сборки(ок) из %d; "
                    "остальные ждут решения человека", filled, len(rows))


def init(conn: sqlite3.Connection):
    """Создаёт схему и дотягивает её до текущего состава метрик"""
    # Версия читается до всего остального: по ней решается, нужна ли правка
    # уже накопленных значений
    was = int(conn.execute("PRAGMA user_version").fetchone()[0])
    _create(conn, "runs", "id INTEGER PRIMARY KEY AUTOINCREMENT", RUNS_COLUMNS)
    _create(conn, "metrics",
            "run_pk INTEGER PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE",
            metric_columns())
    _create(conn, "hardware",
            "run_pk INTEGER PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE",
            HARDWARE_COLUMNS)
    _create(conn, "hardware_gpus", "id INTEGER PRIMARY KEY AUTOINCREMENT",
            GPU_COLUMNS)
    _create(conn, "memory_modules", "id INTEGER PRIMARY KEY AUTOINCREMENT",
            MODULE_COLUMNS)
    _create(conn, "test_status", "id INTEGER PRIMARY KEY AUTOINCREMENT",
            TEST_COLUMNS)
    _create(conn, "decision_runs", "id INTEGER PRIMARY KEY AUTOINCREMENT", [
        ("run_id", "TEXT NOT NULL UNIQUE"),
        ("summary_json", "TEXT NOT NULL"),
        ("report_json", "TEXT NOT NULL"),
    ])
    for table in REF_NAMED_TABLES:
        _create(conn, table, "id INTEGER PRIMARY KEY AUTOINCREMENT",
                REF_NAMED_COLUMNS)
    # Модели — после `ref_base_models` из списка выше: таблица со ссылкой
    # не создаётся раньше той, на которую ссылается
    _create(conn, "ref_models", "id INTEGER PRIMARY KEY AUTOINCREMENT",
            REF_MODEL_COLUMNS)
    _create(conn, "ref_inference_versions", "id INTEGER PRIMARY KEY AUTOINCREMENT",
            REF_VERSION_COLUMNS)

    added = []
    added += _ensure_columns(conn, "runs", RUNS_COLUMNS)
    added += _ensure_columns(conn, "metrics", metric_columns())
    added += _ensure_columns(conn, "hardware", HARDWARE_COLUMNS)
    added += _ensure_columns(conn, "hardware_gpus", GPU_COLUMNS)
    added += _ensure_columns(conn, "memory_modules", MODULE_COLUMNS)
    added += _ensure_columns(conn, "test_status", TEST_COLUMNS)
    for table in REF_NAMED_TABLES:
        added += _ensure_columns(conn, table, REF_NAMED_COLUMNS)
    added += _ensure_columns(conn, "ref_models", REF_MODEL_COLUMNS)
    added += _ensure_columns(conn, "ref_inference_versions", REF_VERSION_COLUMNS)
    if added:
        logger.info("В базу дописаны колонки: %s", ", ".join(added))

    conn.execute("CREATE INDEX IF NOT EXISTS idx_gpus_run ON hardware_gpus(run_pk)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_modules_run ON memory_modules(run_pk)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_tests_run ON test_status(run_pk)")
    # Пара «движок + версия» уникальна. Ограничение стоит индексом, а не
    # UNIQUE в объявлении таблицы: дописать табличное ограничение в уже
    # созданную базу нечем, а индекс создаётся когда угодно
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_ref_version "
                 "ON ref_inference_versions(inference_id, version)")
    if was < 2:
        _migrate_copy_bandwidth(conn)
    if was < 3:
        _migrate_base_models(conn)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()


# --- Запись ------------------------------------------------------------------


def _insert(conn: sqlite3.Connection, table: str, values: Dict[str, object]) -> int:
    """Одна строка в таблицу; возвращает её идентификатор"""
    if not values:
        return 0
    names = ", ".join(f'"{name}"' for name in values)
    marks = ", ".join("?" for _ in values)
    cursor = conn.execute(f'INSERT INTO "{table}" ({names}) VALUES ({marks})',
                          list(values.values()))
    return int(cursor.lastrowid)


def _app_version() -> str:
    """
    Версия приложения, записавшего строку

    Импорт внутри функции намеренно: `version` лежит вне пакета `storage`,
    и при запуске из другого корня его может не быть — история от этого
    падать не должна.
    """
    try:
        from version import __version__
        return __version__
    except ImportError:
        return ""


def _sources_json(sources: object) -> str:
    """
    Происхождение полей шапки в виде JSON-строки

    Готовую строку не переупаковываем: конфиг, пришедший по сети от сервиса,
    несёт её уже сериализованной, и второй `json.dumps` превратил бы словарь
    в строку в строке — читалось бы это потом только глазами.
    """
    if not sources:
        return ""
    if isinstance(sources, str):
        return sources
    return json.dumps(sources, ensure_ascii=False, sort_keys=True)


def _run_values(config: RunConfig, results: Dict, run: Optional[RunResult],
                timestamp: Optional[str]) -> Dict[str, object]:
    """Шапка прогона для таблицы `runs`"""
    determinism = (run.determinism if run else {}) or {}
    environment = (run.environment if run else {}) or {}
    saved_at = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Поля, появившиеся позже самого конфига, читаются через `getattr`:
    # прогон, поднятый из истории старой версии, и конфиг, собранный сервисом,
    # приходят без них, а падать история от этого не должна
    quantization = getattr(config, "quantization", None) or results.get("quantization")
    # Сборку движка сообщает сам движок — она приезжает в окружении прогона.
    # Из конфига берётся только если окружение промолчало
    engine_build = (environment.get("engine_version")
                    or getattr(config, "engine_build", None) or "")
    sources = getattr(config, "meta_sources", None) or results.get("meta_sources")

    return {
        "run_id": (run.run_id if run else "") or config.run_id or saved_at,
        "saved_at": saved_at,
        "started_at": run.started_at if run else "",
        "finished_at": run.finished_at if run else "",
        "description": config.description,
        "model": config.model,
        "quantization": quantization or "",
        "inference": config.inference,
        "inference_version": config.inference_version or "",
        "engine_build": engine_build,
        "meta_sources": _sources_json(sources),
        "launch": config.launch,
        "base_url": config.base_url,
        "gpu_count": config.gpu_count,
        "gpu_models": ", ".join(config.gpu_models),
        "parallel": config.parallel,
        "runs_count": config.runs,
        "long_tokens": config.long_tokens,
        "is_docker": int(bool(config.is_docker)),
        # Режим берём из результата, а не из конфига: пометку ставит тот,
        # кто прогон посчитал. Сервис отдаёт «local» независимо от того,
        # что было выбрано в окне
        "measure_mode": results.get("measure_mode") or config.measure_mode
                        or MODE_NETWORK,
        "methodology_version": int(results.get("methodology_version")
                                   or METHODOLOGY_VERSION),
        "app_version": _app_version(),
        "determinism_guaranteed": None if not determinism
                                  else int(bool(determinism.get("guaranteed"))),
        "determinism_notes": "\n".join(determinism.get("notes") or []),
        "environment_mismatch": "\n".join(environment.get("environment_mismatch") or []),
        "errors": "\n".join(run.errors) if run else "",
        "raw_json": json.dumps(run.to_dict(), ensure_ascii=False) if run else "",
    }


def _metric_values(results: Dict) -> Dict[str, object]:
    """
    Метрики прогона по колонкам таблицы

    Незапущенный тест остаётся NULL, а не нулём: ноль читался бы как
    «померили и получилось ноль» — та же логика, что была у пустой ячейки CSV.
    """
    values: Dict[str, object] = {}
    for metric in all_metrics():
        value = results.get(metric.key)
        if metric.is_number:
            values[metric.key] = float(value) if value not in (None, "", 0) else None
        else:
            values[metric.key] = str(value) if value else None
    return values


def _hardware_values(environment: Dict) -> Dict[str, object]:
    """Паспорт машины и параметры движка для таблицы `hardware`"""
    hardware = environment.get("hardware") or {}
    board = hardware.get("board") or {}
    cpu = hardware.get("cpu") or {}
    memory = hardware.get("memory") or {}

    return {
        "hostname": environment.get("hostname") or "",
        "os_name": environment.get("os") or "",
        "kernel": environment.get("kernel") or "",
        "driver_version": environment.get("driver_version") or "",
        "cuda_version": environment.get("cuda_version") or "",
        "board_vendor": board.get("vendor") or "",
        "board_name": board.get("name") or "",
        "board_version": board.get("version") or "",
        "bios_vendor": board.get("bios_vendor") or "",
        "bios_version": board.get("bios_version") or "",
        "bios_date": board.get("bios_date") or "",
        "system_vendor": board.get("system_vendor") or "",
        "product_name": board.get("product_name") or "",
        "cpu_model": cpu.get("model") or "",
        "cpu_vendor": cpu.get("vendor") or "",
        "cpu_sockets": cpu.get("sockets"),
        "cpu_cores": cpu.get("cores"),
        "cpu_threads": cpu.get("threads"),
        "cpu_max_mhz": cpu.get("max_mhz"),
        "numa_nodes": cpu.get("numa_nodes"),
        "ram_total_mb": memory.get("total_mb"),
        "ram_kind": memory.get("kind") or "",
        "ram_configured_mts": memory.get("configured_mts"),
        "ram_slots_total": memory.get("slots_total"),
        "ram_slots_used": memory.get("slots_used"),
        "ram_timings": memory.get("timings") or "",
        "ram_timings_source": memory.get("timings_source") or "",
        "ram_command_rate": (memory.get("controller") or {}).get("command_rate")
        or "",
        # Неизвестное остаётся пустым: ноль здесь значил бы «выключено»
        "ram_gdm": (None if (memory.get("controller") or {}).get("gdm") is None
                    else int(bool((memory["controller"]).get("gdm")))),
        "ram_trc": (memory.get("controller") or {}).get("trc"),
        "ram_trfc_ns": (memory.get("controller") or {}).get("trfc_ns"),
        "mem_copy_gbps": (memory.get("bandwidth") or {}).get("copy_gbps"),
        "mem_read_gbps": (memory.get("bandwidth") or {}).get("read_gbps"),
        "mem_write_gbps": (memory.get("bandwidth") or {}).get("write_gbps"),
        "mem_bench_threads": (memory.get("bandwidth") or {}).get("threads"),
        "engine_command": environment.get("engine_command") or "",
        "engine_version": environment.get("engine_version") or "",
        "engine_context_limit": environment.get("engine_context_limit"),
        "engine_slots": environment.get("engine_slots"),
        # Заметки о настройке стенда идут сюда наравне с фактами: на портал
        # они не едут (`portal.LOCAL_ENVIRONMENT_FIELDS`), а адресованы как раз
        # владельцу этой машины — терять их в локальной истории незачем
        "notes": "\n".join(
            list(environment.get("notes") or [])
            + list(hardware.get("notes") or [])
            + list(hardware.get("setup_notes") or [])
        ),
    }


def _gpu_values(card: Dict, run_pk: int) -> Dict[str, object]:
    """Одна карта для таблицы `hardware_gpus`"""
    link = card.get("link") or {}
    return {
        "run_pk": run_pk,
        "card_index": card.get("index"),
        "name": card.get("name") or "",
        "uuid": card.get("uuid") or "",
        "serial": card.get("serial") or "",
        "vbios": card.get("vbios") or "",
        "pci_bus_id": card.get("pci_bus_id") or "",
        "memory_total_mb": card.get("memory_total_mb"),
        "power_limit_w": card.get("power_limit_w"),
        "link_gen_current": link.get("gen_current"),
        "link_gen_max": link.get("gen_max"),
        "link_gen_gpu_max": link.get("gen_gpu_max"),
        "link_gen_host_max": link.get("gen_host_max"),
        "link_width_current": link.get("width_current"),
        "link_width_max": link.get("width_max"),
        "link_observed_gen": link.get("observed_gen"),
        "link_observed_width": link.get("observed_width"),
        "slot_max_gen": link.get("slot_max_gen"),
        "slot_max_width": link.get("slot_max_width"),
        "limited_by_slot": int(bool(link.get("limited_by_slot"))),
        "nvlink_links": card.get("nvlink_links"),
        "nvlink_gbps": card.get("nvlink_gbps"),
        "full_name": card.get("full_name") or "",
        "pci_ids": card.get("pci_ids") or "",
    }


def _write_children(conn: sqlite3.Connection, run_pk: int, results: Dict,
                    run: Optional[RunResult]):
    """
    Метрики, железо, карты, модули памяти и статусы тестов одного прогона

    Вынесено из `save_run` не ради краткости: те же строки пишет `update_run`,
    и разойдись эти два места — перезаписанный прогон отличался бы от заново
    сохранённого составом того, что о нём известно.
    """
    metrics = _metric_values(results)
    metrics["run_pk"] = run_pk
    _insert(conn, "metrics", metrics)

    environment = (run.environment if run else {}) or {}
    hardware = _hardware_values(environment)
    hardware["run_pk"] = run_pk
    _insert(conn, "hardware", hardware)

    for card in ((environment.get("hardware") or {}).get("gpus") or []):
        _insert(conn, "hardware_gpus", _gpu_values(card, run_pk))

    memory = ((environment.get("hardware") or {}).get("memory") or {})
    for module in (memory.get("modules") or []):
        timings = module.get("timings") or {}
        _insert(conn, "memory_modules", {
            "run_pk": run_pk,
            "locator": module.get("locator") or "",
            "size_mb": module.get("size_mb"),
            "kind": module.get("kind") or "",
            "speed_mts": module.get("speed_mts"),
            "configured_mts": module.get("configured_mts"),
            "manufacturer": module.get("manufacturer") or "",
            "part_number": module.get("part_number") or "",
            "rank": module.get("rank"),
            "timings": timings.get("title") or "",
            "timings_source": timings.get("source") or "",
            "spd_speed_mts": timings.get("speed_mts"),
            "cl": timings.get("cl"),
            "trcd": timings.get("trcd"),
            "trp": timings.get("trp"),
            "tras": timings.get("tras"),
            "voltage_v": timings.get("voltage_v"),
        })

    if run is not None:
        for test_id, outcome in run.tests.items():
            _insert(conn, "test_status", {
                "run_pk": run_pk,
                "test_id": test_id,
                "status": outcome.status,
                "reason": outcome.reason,
                "error": outcome.error,
            })


def save_run(config: RunConfig, results: Dict, run: Optional[RunResult] = None,
             path: Optional[Path] = None, timestamp: Optional[str] = None) -> int:
    """
    Пишет прогон в базу целиком и возвращает его идентификатор

    Args:
        config: конфиг прогона — что и на чём мерили
        results: плоские метрики, как их отдаёт `RunResult.flat_metrics`
            или строка, поднятая из истории
        run: схема результата, если она есть. Из неё берутся статусы тестов,
            окружение, паспорт железа и полный JSON. Строка, поднятая
            из истории, приходит без неё
        timestamp: время сохранения; по умолчанию — сейчас

    Returns:
        первичный ключ строки в `runs`

    Raises:
        sqlite3.IntegrityError: прогон с таким `run_id` уже сохранён
    """
    with session(path) as conn:
        run_pk = _insert(conn, "runs", _run_values(config, results, run, timestamp))
        _write_children(conn, run_pk, results, run)

    logger.info("Прогон сохранён в базу: id %d, %s", run_pk, _path(path))
    return run_pk


def update_run(run_pk: int, config: RunConfig, results: Dict,
               run: Optional[RunResult] = None, path: Optional[Path] = None,
               timestamp: Optional[str] = None) -> int:
    """
    Перезаписывает уже сохранённый прогон новым замером

    Номер строки при этом не меняется — в нём весь смысл перезаписи. За номер
    держатся две вещи: ссылки на дочерние таблицы и связь с порталом
    (`portal_id`). Портал обновлять запись умеет только по своему номеру,
    и потеряй мы его — на портале появилась бы вторая карточка вместо
    поправленной первой.

    Поэтому колонки отправки (`portal_id`, `portal_sent_at`, `portal_hash`)
    не трогаются вовсе: их пишет `mark_sent` по факту разговора с порталом,
    а не сохранение в базу. Хэш при этом перестаёт совпадать с новым payload —
    так и должно быть: по расхождению видно, что на портале лежат прежние
    числа, а здесь уже новые.

    Args:
        run_pk: номер перезаписываемой строки в `runs`
        config: конфиг нового замера
        results: его плоские метрики
        run: полная схема нового замера, если она есть
        timestamp: время сохранения; по умолчанию — сейчас

    Returns:
        тот же `run_pk` — чтобы вызов читался одинаково с `save_run`

    Raises:
        ValueError: строки с таким номером в базе нет
        sqlite3.IntegrityError: `run_id` нового замера занят другой строкой
    """
    values = _run_values(config, results, run, timestamp)
    with session(path) as conn:
        found = conn.execute("SELECT id FROM runs WHERE id = ?", (run_pk,)).fetchone()
        if found is None:
            raise ValueError(f"Прогона с номером {run_pk} в базе нет")

        assignments = ", ".join(f'"{name}" = ?' for name in values)
        conn.execute(f"UPDATE runs SET {assignments} WHERE id = ?",
                     [*values.values(), run_pk])

        # Дочерние строки заменяются целиком, а не правятся по одной: у нового
        # замера может быть другое число карт, модулей и тестов, и правка
        # оставила бы хвосты от прежнего железа
        for table in ("metrics", "hardware", "hardware_gpus",
                      "memory_modules", "test_status"):
            conn.execute(f"DELETE FROM {table} WHERE run_pk = ?", (run_pk,))

        _write_children(conn, run_pk, results, run)

    logger.info("Прогон %d перезаписан в базе: %s", run_pk, _path(path))
    return run_pk


def payload_hash(payload: Dict) -> str:
    """
    Отпечаток отправленного на портал payload

    По нему видно, изменилось ли что-нибудь с момента отправки: совпал —
    на портале ровно эти числа, и обновлять там нечего; разошёлся — прогон
    перезаписан после отправки, и запись на портале устарела.
    """
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def mark_sent(run_pk: int, portal_id: Optional[int], payload: Optional[Dict] = None,
              path: Optional[Path] = None, timestamp: Optional[str] = None):
    """Помечает прогон отправленным на портал"""
    with session(path) as conn:
        conn.execute(
            "UPDATE runs SET portal_id = ?, portal_sent_at = ?, portal_hash = ? "
            "WHERE id = ?",
            (portal_id,
             timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             payload_hash(payload) if payload else None,
             run_pk),
        )
    logger.info("Прогон %d помечен отправленным на портал (ID %s)", run_pk, portal_id)


def set_description(run_pk: int, description: str, path: Optional[Path] = None):
    """
    Меняет описание стенда у сохранённого прогона

    Описание набирают до замера, и пустое замечают только при отправке:
    портал без него запись не принимает. Числа замера при этом не трогаются,
    поэтому `saved_at` остаётся прежним — перезаписью прогона это не считается.
    """
    with session(path) as conn:
        conn.execute("UPDATE runs SET description = ? WHERE id = ?",
                     (description, run_pk))
    logger.info("Прогону %d задано описание: %s", run_pk, description)


def delete_run(run_pk: int, path: Optional[Path] = None):
    """Удаляет прогон вместе с метриками, картами и статусами тестов"""
    with session(path) as conn:
        conn.execute("DELETE FROM runs WHERE id = ?", (run_pk,))
    logger.info("Прогон %d удалён из базы", run_pk)


# --- Чтение ------------------------------------------------------------------


def _portal_state(row: sqlite3.Row) -> str:
    """Колонка «Портал»: номер записи там или пусто"""
    portal_id = row["portal_id"] if "portal_id" in row.keys() else None
    if portal_id:
        return f"№{portal_id}"
    return ""


def list_runs(path: Optional[Path] = None, newest_first: bool = True) -> List[Dict]:
    """
    История прогонов: шапка и метрики каждой строки

    Возвращает словари с ключами колонок истории плюс `id`, `run_id`
    и `portal_id` — по ним строка связывается с базой, и позиция в таблице
    больше ничего не значит.
    """
    order = "DESC" if newest_first else "ASC"
    with session(path) as conn:
        rows = conn.execute(
            "SELECT runs.*, metrics.* FROM runs "
            "LEFT JOIN metrics ON metrics.run_pk = runs.id "
            f"ORDER BY runs.saved_at {order}, runs.id {order}"
        ).fetchall()

    history: List[Dict] = []
    for row in rows:
        keys = row.keys()
        item: Dict[str, object] = {
            "id": row["id"],
            "run_id": row["run_id"],
            "portal_id": row["portal_id"],
            "portal_sent_at": row["portal_sent_at"],
            "portal_state": _portal_state(row),
            "measure_mode": row["measure_mode"] or MODE_NETWORK,
            "measure_mode_title": measure_mode_title(row["measure_mode"]),
        }
        for column in HISTORY_COLUMNS:
            if column.key in item:
                continue
            item[column.key] = row[column.key] if column.key in keys else None
        history.append(item)

    return history


def results_of(run_pk: int, path: Optional[Path] = None) -> Dict:
    """
    Метрики прогона в том виде, в каком их ждут «Результаты» и портал

    Если у строки сохранён полный результат, метрики берутся из него: вместе
    с ними приезжают разброс замеров, точки лестницы и причина пустого
    префилла. В CSV этого не было и быть не могло — там лежали одни медианы.
    """
    with session(path) as conn:
        row = conn.execute(
            "SELECT runs.*, metrics.* FROM runs "
            "LEFT JOIN metrics ON metrics.run_pk = runs.id WHERE runs.id = ?",
            (run_pk,),
        ).fetchone()

    if row is None:
        return {}

    raw = row["raw_json"]
    if raw:
        try:
            return RunResult.from_dict(json.loads(raw)).flat_metrics()
        except (ValueError, TypeError):
            logger.warning("Полный результат прогона %d не читается, "
                           "беру разложенные по колонкам метрики", run_pk)

    results = empty_metrics()
    results.update({
        "prefill_reason": "",
        "latency_stats": None,
        "prefix_points": [],
        "methodology_version": row["methodology_version"] or METHODOLOGY_VERSION,
        "measure_mode": row["measure_mode"] or MODE_NETWORK,
    })
    keys = row.keys()
    for metric in all_metrics():
        if metric.key in keys:
            results[metric.key] = row[metric.key]

    # Признак попадания в кэш отдельной колонкой не хранится: он выводится
    # из строки статуса, которая рассказывает и о попадании, и о длине
    # промпта, с которой кэш заработал
    status = str(results.get("prefix_cache_status") or "")
    results["prefix_cache_hit"] = status.lower().startswith("да")

    return results


def run_result_of(run_pk: int, path: Optional[Path] = None) -> Optional[RunResult]:
    """
    Полная схема прогона из базы или None, если её там нет

    Есть она у всех прогонов, сохранённых после перехода на базу. Нет —
    у строк, собранных вручную из метрик: тогда «Результаты» покажут медианы
    без статусов тестов, как это было во времена CSV.
    """
    with session(path) as conn:
        row = conn.execute("SELECT raw_json FROM runs WHERE id = ?",
                           (run_pk,)).fetchone()

    if row is None or not row["raw_json"]:
        return None
    try:
        return RunResult.from_dict(json.loads(row["raw_json"]))
    except (ValueError, TypeError):
        logger.warning("Полный результат прогона %d не читается", run_pk)
        return None


def run_details(run_pk: int, path: Optional[Path] = None) -> Dict:
    """Всё, что база знает о прогоне: шапка, железо, карты, память, тесты"""
    with session(path) as conn:
        run = conn.execute("SELECT * FROM runs WHERE id = ?", (run_pk,)).fetchone()
        if run is None:
            return {}
        hardware = conn.execute("SELECT * FROM hardware WHERE run_pk = ?",
                                (run_pk,)).fetchone()
        gpus = conn.execute(
            "SELECT * FROM hardware_gpus WHERE run_pk = ? ORDER BY card_index",
            (run_pk,)).fetchall()
        modules = conn.execute(
            "SELECT * FROM memory_modules WHERE run_pk = ? ORDER BY locator",
            (run_pk,)).fetchall()
        tests = conn.execute("SELECT * FROM test_status WHERE run_pk = ?",
                             (run_pk,)).fetchall()
        metrics = conn.execute("SELECT * FROM metrics WHERE run_pk = ?",
                               (run_pk,)).fetchone()

    return {
        "run": dict(run),
        "hardware": dict(hardware) if hardware else {},
        "gpus": [dict(card) for card in gpus],
        "modules": [dict(module) for module in modules],
        "tests": {row["test_id"]: dict(row) for row in tests},
        "metrics": dict(metrics) if metrics else {},
    }


def config_of(run_pk: int, path: Optional[Path] = None) -> Dict[str, object]:
    """
    Конфиг прогона из истории — тем же словарём, каким его строит окно

    Нужен, чтобы поднятую строку можно было отправить на портал: там ждут
    описание, модель, движок и карты, а не метрики.
    """
    with session(path) as conn:
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_pk,)).fetchone()

    if row is None:
        return {}

    gpu_models = [name.strip() for name in (row["gpu_models"] or "").split(",")
                  if name.strip()]

    # Происхождение полей возвращается словарём, а не строкой: окну нужен
    # ответ «это померили или это ввели руками», а не сырой JSON. Нечитаемое
    # значение — не повод не отдать всё остальное
    sources: Dict[str, str] = {}
    raw_sources = row["meta_sources"] if "meta_sources" in row.keys() else ""
    if raw_sources:
        try:
            parsed = json.loads(raw_sources)
            sources = parsed if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            logger.warning("Происхождение полей прогона %d не читается", run_pk)

    return {
        "run_id": row["run_id"],
        "inference": row["inference"] or "",
        "model": row["model"] or "",
        "quantization": (row["quantization"] or "")
                        if "quantization" in row.keys() else "",
        "engine_build": (row["engine_build"] or "")
                        if "engine_build" in row.keys() else "",
        "meta_sources": sources,
        "base_url": row["base_url"] or "",
        "launch": row["launch"] or "",
        "description": row["description"] or "",
        "gpu_count": row["gpu_count"] or len(gpu_models),
        "gpu_models": gpu_models,
        "parallel": row["parallel"] or 1,
        "runs": row["runs_count"] or 3,
        "long_tokens": row["long_tokens"] or 300,
        "inference_version": row["inference_version"] or None,
        "is_docker": bool(row["is_docker"]),
        "measure_mode": row["measure_mode"] or MODE_NETWORK,
        "portal_id": row["portal_id"],
        "portal_sent_at": row["portal_sent_at"],
        # Хэш отправленного: по нему видно, изменилось ли что-нибудь с момента
        # отправки. Перезаписанный прогон отличается от лежащего на портале
        # именно этим — и обновлять там есть что
        "portal_hash": (row["portal_hash"] if "portal_hash" in row.keys() else None),
    }


def run_pk_by_run_id(run_id: str, path: Optional[Path] = None) -> Optional[int]:
    """
    Номер строки, в которой этот замер уже лежит, — или None

    Спрашивается до сохранения: `run_id` в базе уникален, и попытка положить
    один замер второй строкой обрывается ошибкой уникальности. Ошибка эта
    верная, но человеку она ничего не объясняет — а объяснить есть что:
    строка уже есть, и её можно перезаписать.
    """
    if not run_id:
        return None
    with session(path) as conn:
        row = conn.execute("SELECT id FROM runs WHERE run_id = ?",
                           (run_id,)).fetchone()
    return int(row["id"]) if row else None


def count_runs(path: Optional[Path] = None) -> int:
    """Сколько прогонов лежит в базе"""
    with session(path) as conn:
        return int(conn.execute("SELECT COUNT(*) AS n FROM runs").fetchone()["n"])


# --- Выгрузка ----------------------------------------------------------------


def _csv_cell(column: str, item: Dict) -> str:
    """Ячейка выгрузки: значение колонки CSV из строки истории"""
    for known in HISTORY_COLUMNS:
        if known.title != column:
            continue
        value = item.get(known.key)
        if value in (None, ""):
            return ""
        if known.is_number:
            return f"{float(value):.{known.digits}f}"
        return str(value)
    return ""


def export_csv(path_to_csv: Path, path: Optional[Path] = None,
               rows: Optional[Iterable[Dict]] = None) -> int:
    """
    Выгружает историю в CSV прежнего формата

    Формат оставлен ровно тем же, каким был до перехода на базу: его читают
    внешние скрипты и таблицы, и менять его заодно с хранилищем — значит
    сломать две вещи вместо одной.

    Returns:
        сколько строк выгружено
    """
    items = list(rows) if rows is not None else list_runs(path, newest_first=False)
    target = Path(path_to_csv)
    target.parent.mkdir(parents=True, exist_ok=True)

    with open(target, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(CSV_HEADER)
        for item in items:
            writer.writerow([_csv_cell(column, item) for column in CSV_HEADER])

    logger.info("История выгружена в %s: строк %d", target, len(items))
    return len(items)


# Проверка на этапе импорта: колонка CSV, которой не нашлось соответствия
# в истории, выгружалась бы пустой всегда, и заметили бы это только по пустому
# столбцу в чужой таблице
_titles = {column.title for column in HISTORY_COLUMNS}
_lost = [column for column in CSV_HEADER if column not in _titles]
if _lost:
    raise RuntimeError(
        "Колонки CSV не на что отобразить при выгрузке из базы: "
        + ", ".join(_lost)
    )
