"""
Справочники замера в локальной базе: модели, движки, версии движков, карты

Раньше эти списки существовали только на портале: окно при старте ходило
на `nizamov.school` за четырьмя эндпоинтами и без сети не открывалось вовсе.
Справочник — это описание своего же стенда, и держать его в чужой базе,
да ещё и в оперативной памяти, значило ставить работу приложения в зависимость
от чужого сервера.

Теперь они лежат в той же `benchmark.db`, что и прогоны, а портал стал
местом публикации: выгрузка идёт по явной команде человека.

Ключевое здесь — два разных номера у одной записи. `id` — локальный,
по нему запись живёт в этой базе и на него ссылаются версии движков.
`portal_id` — номер той же записи на портале или NULL, если её там ещё нет.
Совпадать они не обязаны и по смыслу никогда не совпадают: путать их нельзя,
иначе прогон уедет на портал с чужим идентификатором модели.

Модуль чистый: sqlite3 и стандартная библиотека. Ни Qt, ни requests,
ни импорта портала здесь нет — этот слой не знает, кто его позвал.
"""

import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from storage.db import session

logger = logging.getLogger(__name__)


# --- Виды справочников -------------------------------------------------------
#
# Название вида — латинское и неизменное: оно уезжает в настройки, в подписи
# сигналов и в самопроверки. Русские подписи живут в интерфейсе.

KIND_MODEL = "model"
KIND_BASE_MODEL = "base_model"
KIND_INFERENCE = "inference"
KIND_VERSION = "inference_version"
KIND_GPU = "gpu_model"

KINDS = (KIND_INFERENCE, KIND_BASE_MODEL, KIND_MODEL, KIND_VERSION, KIND_GPU)

# Таблица, в которой живёт вид
_TABLES: Dict[str, str] = {
    KIND_INFERENCE: "ref_inferences",
    KIND_BASE_MODEL: "ref_base_models",
    KIND_MODEL: "ref_models",
    KIND_VERSION: "ref_inference_versions",
    KIND_GPU: "ref_gpu_models",
}

# Ключ вида в словаре справочников. Названия повторяют поля `ApiDataManager`:
# окно годами читало их именно так, и менять их заодно с хранилищем значило бы
# ломать две вещи вместо одной
_PAYLOAD_KEYS: Dict[str, str] = {
    KIND_MODEL: "models",
    KIND_BASE_MODEL: "base_models",
    KIND_INFERENCE: "inference_types",
    KIND_VERSION: "inference_versions",
    KIND_GPU: "gpu_models",
}

# Движки, которые приложение умеет мерить. Пустая база без них бесполезна:
# выбрать движок в окне было бы не из чего
DEFAULT_INFERENCES = ("llama.cpp", "vLLM", "Ollama", "SGLang")


def _now() -> str:
    """Отметка времени в том же виде, в каком её пишет история прогонов"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _clean(name: object) -> str:
    """
    Название справочника: без краевых пробелов и не пустое

    Пробел по краям — самая частая опечатка при ручном вводе, и без обрезки
    «vLLM» и «vLLM » стали бы двумя разными движками, у каждого своя версия
    и свой номер на портале.
    """
    text = str(name or "").strip()
    if not text:
        raise ValueError("Название справочника не может быть пустым")
    return text


def _table(kind: str) -> str:
    """Таблица вида; незнакомый вид — ошибка программиста, а не пользователя"""
    try:
        return _TABLES[kind]
    except KeyError:
        raise ValueError(f"Неизвестный вид справочника: {kind!r}") from None


# --- Чтение ------------------------------------------------------------------


def _named_rows(conn: sqlite3.Connection, table: str) -> List[Dict]:
    """Записи справочника с одним названием, по алфавиту"""
    rows = conn.execute(
        f'SELECT id, name, portal_id FROM "{table}" ORDER BY name COLLATE NOCASE'
    ).fetchall()
    return [{"id": row["id"], "name": row["name"], "portal_id": row["portal_id"]}
            for row in rows]


def _model_rows(conn: sqlite3.Connection, where: str = "",
                params: Sequence = ()) -> List[Dict]:
    """
    Модели вместе с базовой: `id`, `name`, `portal_id`, `base_model_id`,
    `base_model`, `base_model_portal_id`

    Соединение внешнее: сборка без базовой модели — обычное состояние, и
    выпасть из списка она не имеет права. Номер базовой на портале нужен
    там же, где и сама базовая: он уезжает в теле сборки при выгрузке.
    """
    rows = conn.execute(
        "SELECT m.id, m.name, m.portal_id, m.base_model_id, "
        "       b.name AS base_name, b.portal_id AS base_portal_id "
        "FROM ref_models AS m "
        "LEFT JOIN ref_base_models AS b ON b.id = m.base_model_id "
        + (f"WHERE {where} " if where else "")
        + "ORDER BY m.name COLLATE NOCASE",
        list(params),
    ).fetchall()
    return [{
        "id": row["id"],
        "name": row["name"],
        "portal_id": row["portal_id"],
        "base_model_id": row["base_model_id"],
        "base_model": row["base_name"],
        "base_model_portal_id": row["base_portal_id"],
    } for row in rows]


def _version_rows(conn: sqlite3.Connection, where: str = "",
                  params: Sequence = ()) -> List[Dict]:
    """
    Версии движков вместе с названием самого движка

    Структура записи намеренно повторяет портальную: `inference` — ссылка
    на движок, `inference_display` — его название. Разница одна, но
    принципиальная: ссылка здесь локальная.
    """
    rows = conn.execute(
        "SELECT v.id, v.inference_id, v.version, v.portal_id, i.name AS inference_name "
        "FROM ref_inference_versions AS v "
        "JOIN ref_inferences AS i ON i.id = v.inference_id "
        + (f"WHERE {where} " if where else "")
        + "ORDER BY i.name COLLATE NOCASE, v.version COLLATE NOCASE",
        list(params),
    ).fetchall()
    return [{
        "id": row["id"],
        "inference": row["inference_id"],
        "version": row["version"],
        "inference_display": row["inference_name"],
        "portal_id": row["portal_id"],
    } for row in rows]


def models(path: Optional[Path] = None) -> List[Dict]:
    """Модели вместе с базовой, по алфавиту"""
    with session(path) as conn:
        return _model_rows(conn)


def base_models(path: Optional[Path] = None) -> List[Dict]:
    """Базовые модели: `[{'id', 'name', 'portal_id'}]` по алфавиту"""
    with session(path) as conn:
        return _named_rows(conn, "ref_base_models")


def inferences(path: Optional[Path] = None) -> List[Dict]:
    """Движки инференса: `[{'id', 'name', 'portal_id'}]` по алфавиту"""
    with session(path) as conn:
        return _named_rows(conn, "ref_inferences")


def gpu_models(path: Optional[Path] = None) -> List[Dict]:
    """Модели видеокарт: `[{'id', 'name', 'portal_id'}]` по алфавиту"""
    with session(path) as conn:
        return _named_rows(conn, "ref_gpu_models")


def inference_versions(path: Optional[Path] = None) -> List[Dict]:
    """Версии движков: `[{'id', 'inference', 'version', 'inference_display', 'portal_id'}]`"""
    with session(path) as conn:
        return _version_rows(conn)


def all_references(path: Optional[Path] = None) -> Dict[str, List[Dict]]:
    """
    Все четыре справочника одним словарём

    Ключи те же, что у портального `ApiDataManager`, чтобы окно могло
    подставить локальные данные вместо портальных, ничего не переписывая
    в местах, где они читаются.
    """
    with session(path) as conn:
        return {
            "models": _model_rows(conn),
            "base_models": _named_rows(conn, "ref_base_models"),
            "inference_types": _named_rows(conn, "ref_inferences"),
            "inference_versions": _version_rows(conn),
            "gpu_models": _named_rows(conn, "ref_gpu_models"),
        }


def pending(path: Optional[Path] = None) -> Dict[str, List[Dict]]:
    """
    Записи, которых на портале ещё нет, — теми же ключами, что `all_references`

    Ровно то, что уйдёт при выгрузке. Пустой словарь списков означает,
    что локальные справочники и портал сошлись.
    """
    with session(path) as conn:
        result: Dict[str, List[Dict]] = {}
        for kind in (KIND_BASE_MODEL, KIND_INFERENCE, KIND_GPU):
            table = _table(kind)
            rows = conn.execute(
                f'SELECT id, name, portal_id FROM "{table}" '
                "WHERE portal_id IS NULL ORDER BY name COLLATE NOCASE"
            ).fetchall()
            result[_PAYLOAD_KEYS[kind]] = [
                {"id": row["id"], "name": row["name"], "portal_id": None}
                for row in rows
            ]
        # Модели едут со своей базовой: в теле сборки уезжает её номер,
        # и знать его надо до отправки
        result[_PAYLOAD_KEYS[KIND_MODEL]] = _model_rows(
            conn, "m.portal_id IS NULL")
        result[_PAYLOAD_KEYS[KIND_VERSION]] = _version_rows(
            conn, "v.portal_id IS NULL")
        return result


# --- Заведение записей -------------------------------------------------------


def _find_named(conn: sqlite3.Connection, table: str, name: str) -> Optional[Dict]:
    """Запись справочника по названию или None"""
    row = conn.execute(
        f'SELECT id, name, portal_id FROM "{table}" WHERE name = ?', (name,)
    ).fetchone()
    if row is None:
        return None
    return {"id": row["id"], "name": row["name"], "portal_id": row["portal_id"]}


def _ensure_named(conn: sqlite3.Connection, table: str, name: str,
                  portal_id: Optional[int]) -> Dict:
    """
    Найти запись по названию или завести её

    Номер портала проставляется только пустому полю: у записи, уже уехавшей
    на портал, свой номер, и перезаписывать его нельзя — прогоны ссылаются
    на портале именно на него.
    """
    name = _clean(name)
    found = _find_named(conn, table, name)
    if found is not None:
        if portal_id is not None and found["portal_id"] is None:
            conn.execute(f'UPDATE "{table}" SET portal_id = ? WHERE id = ?',
                         (int(portal_id), found["id"]))
            found["portal_id"] = int(portal_id)
        return found

    cursor = conn.execute(
        f'INSERT INTO "{table}" (name, portal_id, created_at) VALUES (?, ?, ?)',
        (name, int(portal_id) if portal_id is not None else None, _now()),
    )
    return {"id": int(cursor.lastrowid), "name": name,
            "portal_id": int(portal_id) if portal_id is not None else None}


def ensure_base_model_row(conn: sqlite3.Connection, name: str,
                          portal_id: Optional[int] = None) -> Dict:
    """
    Базовая модель на уже открытом соединении

    Нужна ровно одному вызывающему — миграции схемы 2 → 3, которая работает
    внутри `db.init()`: открывать там своё соединение через `session()` нельзя,
    база в этот момент как раз и открывается.
    """
    return _ensure_named(conn, "ref_base_models", name, portal_id)


def ensure_base_model(name: str, *, portal_id: Optional[int] = None,
                      path: Optional[Path] = None) -> Dict:
    """Базовая модель по названию: найдёт готовую или заведёт новую"""
    with session(path) as conn:
        return ensure_base_model_row(conn, name, portal_id)


def _resolve_base_model(conn: sqlite3.Connection,
                        base_model: Union[str, int]) -> Dict:
    """
    Базовая модель по названию или по локальному номеру

    Названием пользуется окно, когда человек ввёл новое имя; номером — когда
    он выбрал готовое из списка.
    """
    if isinstance(base_model, bool):
        raise ValueError("Базовая модель задаётся названием или локальным номером")
    if isinstance(base_model, int):
        row = conn.execute(
            "SELECT id, name, portal_id FROM ref_base_models WHERE id = ?",
            (base_model,)).fetchone()
        if row is None:
            raise ValueError(
                f"Базовой модели с локальным номером {base_model} нет в базе")
        return {"id": row["id"], "name": row["name"], "portal_id": row["portal_id"]}
    return _ensure_named(conn, "ref_base_models", base_model, None)


def ensure_model(name: str, *, base_model: Union[str, int, None] = None,
                 portal_id: Optional[int] = None,
                 path: Optional[Path] = None) -> Dict:
    """
    Модель по названию: найдёт готовую или заведёт новую

    Базовая модель проставляется только пустому полю — как и номер портала.
    Правило на оба поля одно: и то и другое уже принятое решение, и
    перезаписывать его вслепую нельзя. Сменить базовую можно явно, через
    `set_base_model`, — то есть руками человека.

    Args:
        base_model: название базовой модели или её локальный номер. По названию
            базовая заводится сама
    """
    with session(path) as conn:
        found = _ensure_named(conn, "ref_models", name, portal_id)
        if base_model is not None:
            base = _resolve_base_model(conn, base_model)
            row = conn.execute(
                "SELECT base_model_id FROM ref_models WHERE id = ?",
                (found["id"],)).fetchone()
            if row["base_model_id"] is None:
                conn.execute(
                    "UPDATE ref_models SET base_model_id = ? WHERE id = ?",
                    (base["id"], found["id"]))
        return _model_rows(conn, "m.id = ?", (found["id"],))[0]


def set_base_model(model_id: int, base_model_id: Optional[int],
                   path: Optional[Path] = None) -> Dict:
    """
    Явно связывает сборку с базовой моделью или снимает связь

    Единственный путь, которым заполненная базовая модель меняется. Зовётся
    из вкладки «Справочники», то есть только человеком: автоугадывание сюда
    не ходит — оно заполняет пустое, а не исправляет чужой выбор.

    Raises:
        KeyError: сборки или базовой модели с таким номером нет
    """
    with session(path) as conn:
        if conn.execute("SELECT id FROM ref_models WHERE id = ?",
                        (model_id,)).fetchone() is None:
            raise KeyError(f"Модели с номером {model_id} в справочнике нет")
        if base_model_id is not None and conn.execute(
                "SELECT id FROM ref_base_models WHERE id = ?",
                (base_model_id,)).fetchone() is None:
            raise KeyError(f"Базовой модели с номером {base_model_id} нет")

        conn.execute("UPDATE ref_models SET base_model_id = ? WHERE id = ?",
                     (base_model_id, model_id))
        return _model_rows(conn, "m.id = ?", (model_id,))[0]


def ensure_inference(name: str, *, portal_id: Optional[int] = None,
                     path: Optional[Path] = None) -> Dict:
    """Движок инференса по названию: найдёт готовый или заведёт новый"""
    with session(path) as conn:
        return _ensure_named(conn, "ref_inferences", name, portal_id)


def ensure_gpu_model(name: str, *, portal_id: Optional[int] = None,
                     path: Optional[Path] = None) -> Dict:
    """Модель видеокарты по названию: найдёт готовую или заведёт новую"""
    with session(path) as conn:
        return _ensure_named(conn, "ref_gpu_models", name, portal_id)


def _resolve_inference(conn: sqlite3.Connection,
                       inference: Union[str, int]) -> Dict:
    """
    Движок по названию или по локальному номеру

    Названием пользуется прогон: он знает «llama.cpp» и ничего не знает
    про номера. Номером — интерфейс, где движок уже выбран в списке.
    """
    if isinstance(inference, bool):
        raise ValueError("Движок задаётся названием или локальным номером")
    if isinstance(inference, int):
        row = conn.execute(
            "SELECT id, name, portal_id FROM ref_inferences WHERE id = ?",
            (inference,)).fetchone()
        if row is None:
            raise ValueError(f"Движка с локальным номером {inference} нет в базе")
        return {"id": row["id"], "name": row["name"], "portal_id": row["portal_id"]}
    return _ensure_named(conn, "ref_inferences", inference, None)


def _ensure_version(conn: sqlite3.Connection, inference: Union[str, int],
                    version: str, portal_id: Optional[int]) -> Dict:
    """Версия конкретного движка; сам движок заводится, если его ещё нет"""
    engine = _resolve_inference(conn, inference)
    version = _clean(version)

    row = conn.execute(
        "SELECT id, portal_id FROM ref_inference_versions "
        "WHERE inference_id = ? AND version = ?", (engine["id"], version)
    ).fetchone()

    if row is not None:
        local_id, known = row["id"], row["portal_id"]
        if portal_id is not None and known is None:
            conn.execute("UPDATE ref_inference_versions SET portal_id = ? WHERE id = ?",
                         (int(portal_id), local_id))
            known = int(portal_id)
    else:
        cursor = conn.execute(
            "INSERT INTO ref_inference_versions "
            "(inference_id, version, portal_id, created_at) VALUES (?, ?, ?, ?)",
            (engine["id"], version,
             int(portal_id) if portal_id is not None else None, _now()),
        )
        local_id = int(cursor.lastrowid)
        known = int(portal_id) if portal_id is not None else None

    return {"id": local_id, "inference": engine["id"], "version": version,
            "inference_display": engine["name"], "portal_id": known}


def ensure_inference_version(inference: Union[str, int], version: str, *,
                             portal_id: Optional[int] = None,
                             path: Optional[Path] = None) -> Dict:
    """
    Версия движка: найдёт готовую или заведёт новую

    Args:
        inference: название движка или его локальный номер. По названию
            движок заводится сам — версия без движка не существует
        version: строка версии, как её называет сам движок («b6100»)
    """
    with session(path) as conn:
        return _ensure_version(conn, inference, version, portal_id)


# --- Правка ------------------------------------------------------------------


def rename(kind: str, local_id: int, new_name: str,
           path: Optional[Path] = None) -> Dict:
    """
    Переименовывает запись справочника и возвращает её новое состояние

    Номер портала при переименовании остаётся: это та же запись, у неё
    поправили название. Расхождение с порталом человек разрешает выгрузкой.

    Raises:
        ValueError: пустое название, незнакомый вид или занятое название
        KeyError: записи с таким локальным номером нет
    """
    table = _table(kind)
    name = _clean(new_name)
    column = "version" if kind == KIND_VERSION else "name"

    with session(path) as conn:
        row = conn.execute(f'SELECT id FROM "{table}" WHERE id = ?',
                           (local_id,)).fetchone()
        if row is None:
            raise KeyError(f"Записи справочника {kind} с номером {local_id} нет")
        try:
            conn.execute(f'UPDATE "{table}" SET "{column}" = ? WHERE id = ?',
                         (name, local_id))
        except sqlite3.IntegrityError:
            # Уникальность названия держит база; наружу это должно уходить
            # понятным отказом, а не следом sqlite в журнале
            raise ValueError(f"Такое название в справочнике уже есть: «{name}»") from None

        if kind == KIND_VERSION:
            return _version_rows(conn, "v.id = ?", (local_id,))[0]
        found = conn.execute(
            f'SELECT id, name, portal_id FROM "{table}" WHERE id = ?',
            (local_id,)).fetchone()
        return {"id": found["id"], "name": found["name"],
                "portal_id": found["portal_id"]}


def delete(kind: str, local_id: int, path: Optional[Path] = None) -> bool:
    """
    Удаляет запись справочника

    Удаление движка каскадом уносит его версии: версия без движка —
    висячая ссылка, и показывать её в списке было бы не на что.

    Returns:
        False, если такой записи не было. Это не ошибка: список у окна мог
        устареть, а результат один и тот же — записи нет
    """
    table = _table(kind)
    with session(path) as conn:
        cursor = conn.execute(f'DELETE FROM "{table}" WHERE id = ?', (local_id,))
        removed = cursor.rowcount > 0
    if removed:
        logger.info("Из справочника %s удалена запись %d", kind, local_id)
    return removed


def mark_synced(kind: str, local_id: int, portal_id: int,
                path: Optional[Path] = None) -> None:
    """Запоминает, под каким номером запись легла на портал"""
    table = _table(kind)
    with session(path) as conn:
        cursor = conn.execute(f'UPDATE "{table}" SET portal_id = ? WHERE id = ?',
                              (int(portal_id), local_id))
        if cursor.rowcount == 0:
            logger.warning("Отметить отправку нечему: %s №%d в базе нет",
                           kind, local_id)


# --- Слияние с порталом ------------------------------------------------------


def _merge_named(conn: sqlite3.Connection, table: str, items: Sequence[Dict],
                 counters: Dict[str, int]):
    """Сливает один справочник с одним названием; считает добавленное и связанное"""
    for item in items or []:
        name = str((item or {}).get("name") or "").strip()
        portal_id = (item or {}).get("id")
        if not name or portal_id is None:
            continue
        found = _find_named(conn, table, name)
        if found is None:
            conn.execute(
                f'INSERT INTO "{table}" (name, portal_id, created_at) '
                "VALUES (?, ?, ?)", (name, int(portal_id), _now()))
            counters["added"] += 1
        elif found["portal_id"] is None:
            conn.execute(f'UPDATE "{table}" SET portal_id = ? WHERE id = ?',
                         (int(portal_id), found["id"]))
            counters["linked"] += 1


def merge_portal(payload: Dict[str, List[Dict]],
                 path: Optional[Path] = None) -> Dict[str, int]:
    """
    Принимает справочники портала и сводит их с локальными

    Слияние идёт по названию, а не по номеру: локальная запись про портал
    ничего не знала, пока её туда не отправили, и общего у них только имя.
    Знакомой записи проставляется `portal_id`, незнакомая заводится локально
    уже с ним. Запись, у которой номер портала уже есть, не трогается вовсе —
    иначе чужая нумерация переписала бы связь, по которой уходят прогоны.

    Args:
        payload: то, что отдал портал: ключи `models`, `inference_types`,
            `inference_versions`, `gpu_models`

    Returns:
        `{'added': сколько записей завелось, 'linked': скольким проставлен
        номер портала}` — окну есть что показать человеку
    """
    payload = payload or {}
    counters = {"added": 0, "linked": 0}

    with session(path) as conn:
        # Движки и базовые модели идут первыми: версии ссылаются на движки,
        # сборки — на базовые модели, и связать их по портальному номеру
        # можно только после этого
        _merge_named(conn, "ref_inferences", payload.get("inference_types") or [],
                     counters)
        _merge_named(conn, "ref_base_models", payload.get("base_models") or [],
                     counters)
        _merge_named(conn, "ref_models", payload.get("models") or [], counters)
        _merge_named(conn, "ref_gpu_models", payload.get("gpu_models") or [],
                     counters)

        # Базовая модель сборки: портал знает её своим номером, и связывать
        # надо по нему, а не по имени — имя там мог поправить владелец.
        # Пустое поле заполняется, заполненное не трогается: локальная связь
        # могла быть выставлена человеком уже после последней выгрузки
        for item in payload.get("models") or []:
            item = item or {}
            name = str(item.get("name") or "").strip()
            base_portal_id = item.get("base_model")
            if not name or base_portal_id is None:
                continue
            base = conn.execute(
                "SELECT id FROM ref_base_models WHERE portal_id = ?",
                (base_portal_id,)).fetchone()
            if base is None:
                logger.warning("Базовая модель №%s с портала неизвестна локально — "
                               "сборка «%s» осталась без неё", base_portal_id, name)
                continue
            cursor = conn.execute(
                "UPDATE ref_models SET base_model_id = ? "
                "WHERE name = ? AND base_model_id IS NULL", (base["id"], name))
            if cursor.rowcount:
                counters["linked"] += 1

        for item in payload.get("inference_versions") or []:
            item = item or {}
            version = str(item.get("version") or "").strip()
            portal_id = item.get("id")
            if not version or portal_id is None:
                continue

            # Движок ищем сперва по его номеру на портале, потом по названию:
            # у старых записей портала `inference_display` может не приехать
            engine = None
            portal_engine = item.get("inference")
            if portal_engine is not None:
                row = conn.execute(
                    "SELECT id, name, portal_id FROM ref_inferences WHERE portal_id = ?",
                    (portal_engine,)).fetchone()
                if row is not None:
                    engine = {"id": row["id"], "name": row["name"],
                              "portal_id": row["portal_id"]}
            display = str(item.get("inference_display") or "").strip()
            if engine is None and display:
                engine = _ensure_named(conn, "ref_inferences", display, None)
            if engine is None:
                logger.warning("Версия «%s» с портала пришла без движка — пропущена",
                               version)
                continue

            row = conn.execute(
                "SELECT id, portal_id FROM ref_inference_versions "
                "WHERE inference_id = ? AND version = ?",
                (engine["id"], version)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO ref_inference_versions "
                    "(inference_id, version, portal_id, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (engine["id"], version, int(portal_id), _now()))
                counters["added"] += 1
            elif row["portal_id"] is None:
                conn.execute(
                    "UPDATE ref_inference_versions SET portal_id = ? WHERE id = ?",
                    (int(portal_id), row["id"]))
                counters["linked"] += 1

    logger.info("Справочники сведены с порталом: добавлено %d, связано %d",
                counters["added"], counters["linked"])
    return counters


def seed_defaults(path: Optional[Path] = None) -> None:
    """
    Наполняет пустую базу движками, которые приложение умеет мерить

    Идемпотентно: как только в справочнике движков появилась хоть одна
    запись, база считается обжитой и её содержимое — решением человека.
    Удалённый им «Ollama» не должен возвращаться при каждом запуске.
    """
    with session(path) as conn:
        count = conn.execute(
            "SELECT COUNT(*) AS n FROM ref_inferences").fetchone()["n"]
        if count:
            return
        for name in DEFAULT_INFERENCES:
            _ensure_named(conn, "ref_inferences", name, None)
    logger.info("Справочник движков наполнен по умолчанию: %s",
                ", ".join(DEFAULT_INFERENCES))
