"""
Фиксированная агентская траектория — только данные, без исполнения

Свободная агентская сессия недетерминированна по построению: разное число
ходов, разная длина контекста, разное время. Сравнивать по такой сессии две
конфигурации движка нельзя, а бенчмарк существует именно для этого. Поэтому
траектория записана заранее: на каждом шаге история задана целиком, а модель
на ход теста не влияет. Ответы ассистента и результаты инструментов —
константы этого файла, а не то, что модель ответила в этом прогоне. Стоит
подставить сюда реальный ответ, и вторая половина траектории разъедется:
история перестанет совпадать между прогонами, и вместе с ней разъедутся
и длина контекста, и попадания в кэш префикса.

Инструменты фиктивные. В теле запроса уезжают только JSON-схемы; ничего не
исполняется и исполняться не будет — агент с настоящими инструментами на
GPU-сервере это задача про песочницу и безопасность, а не про замеры.

Схем шестнадцать, а используются одиннадцать. Пять лишних стоят намеренно:
инструмент надо выбрать из набора, а не подтвердить единственный доступный.
Заодно они удлиняют системную часть промпта — как в настоящей агентской
сессии, где описания инструментов занимают первые полторы тысячи токенов
и целиком лежат в кэшируемом префиксе.

Истории двенадцати шагов собираются здесь же накоплением ходов. Это не
логика теста: свёртка идёт по константам и на импорте даёт двенадцать
неизменных списков сообщений. Выписывать те же двенадцать историй руками
значило бы двенадцать раз скопировать один и тот же текст и рано или поздно
разойтись в одной из копий.

Набор зафиксирован: изменение траектории делает числа несравнимыми со
старыми прогонами, и это повод поднять `METHODOLOGY_VERSION`, а не
«улучшить сценарий».
"""

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# --- Способы проверки аргумента ---------------------------------------------
#
# Строками, а не Enum, — по тем же соображениям, что и в `quality_cases.py`:
# траектория читается как таблица, и лишний импорт в каждой строке мешает

# Аргумент просто обязан присутствовать и быть непустым
ARG_PRESENT = "present"
# Точное совпадение после обрезки пробелов и приведения регистра
ARG_EXACT = "exact"
# Поиск регулярного выражения по значению аргумента
ARG_REGEX = "regex"


@dataclass(frozen=True)
class ArgCheck:
    """
    Проверка одного аргумента вызова

    Attributes:
        name: имя аргумента в объекте `arguments`
        mode: способ проверки из констант выше
        expected: эталон — строка или регулярное выражение; для `present` не нужен
    """

    name: str
    mode: str = ARG_PRESENT
    expected: str = ""


@dataclass(frozen=True)
class TrajectoryStep:
    """
    Один ход траектории: воспроизводимый вход и ожидаемое действие

    Attributes:
        index: номер шага с единицы; он же входит в подписи в логе
        messages: полная история до этого хода
        expected_tool: имя инструмента; None — ожидается текстовый ответ
        arg_checks: проверки ключевых аргументов вызова
        max_tokens: потолок ответа (`docs/00-determinism.md` — задан всегда)
    """

    index: int
    messages: Tuple[Dict, ...]
    expected_tool: Optional[str]
    arg_checks: Tuple[ArgCheck, ...] = ()
    max_tokens: int = 256


@dataclass(frozen=True)
class TrajectoryTurn:
    """
    Заготовка хода: что спросили, что ответил ассистент, что вернул инструмент

    Из этих заготовок собираются истории шагов. `assistant` и `tool_result` —
    записанный заранее ход, он уезжает в историю следующего шага независимо
    от того, что модель ответила на самом деле.
    """

    expected_tool: Optional[str]
    # Сообщение пользователя перед этим ходом; у первого хода это сама задача
    user: str
    arg_checks: Tuple[ArgCheck, ...] = ()
    # Текст ответа ассистента рядом с вызовом: шаблон Qwen рендерит и его,
    # а в настоящей сессии агент почти всегда что-то говорит перед вызовом
    assistant_text: str = ""
    # Имя и аргументы записанного вызова. None — ход текстовый, и тогда он
    # в историю не попадает вовсе (такой ход в траектории последний)
    assistant_tool: Optional[str] = None
    assistant_args: Optional[Dict] = None
    tool_result: str = ""
    max_tokens: int = 256


# --- Схемы инструментов ------------------------------------------------------
#
# Формат OpenAI `tools`. Описания на русском: сессия русская, и англоязычные
# описания в русском диалоге меняли бы токенизацию префикса на ровном месте


def _tool(name: str, description: str, properties: Dict,
          required: List[str]) -> Dict:
    """Схема одного инструмента; обёртка убирает пятнадцать копий рамки"""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


TOOLS: Tuple[Dict, ...] = (
    _tool(
        "read_file", "Читает файл проекта целиком или диапазон строк",
        {
            "path": {"type": "string", "description": "Путь к файлу от корня репозитория"},
            "start_line": {"type": "integer", "description": "Первая строка диапазона"},
            "end_line": {"type": "integer", "description": "Последняя строка диапазона"},
        },
        ["path"],
    ),
    _tool(
        "write_file", "Полностью перезаписывает файл новым содержимым",
        {
            "path": {"type": "string", "description": "Путь к файлу от корня репозитория"},
            "content": {"type": "string", "description": "Новое содержимое файла"},
        },
        ["path", "content"],
    ),
    _tool(
        "edit_file", "Заменяет фрагмент файла на новый текст",
        {
            "path": {"type": "string", "description": "Путь к файлу от корня репозитория"},
            "old_string": {"type": "string", "description": "Заменяемый фрагмент"},
            "new_string": {"type": "string", "description": "Текст на замену"},
        },
        ["path", "old_string", "new_string"],
    ),
    _tool(
        "list_directory", "Перечисляет файлы и подкаталоги каталога",
        {
            "path": {"type": "string", "description": "Путь к каталогу от корня репозитория"},
            "depth": {"type": "integer", "description": "Глубина обхода, по умолчанию 1"},
        },
        ["path"],
    ),
    _tool(
        "search_repo", "Ищет строку или регулярное выражение по репозиторию",
        {
            "query": {"type": "string", "description": "Что искать"},
            "path": {"type": "string", "description": "Каталог, которым ограничить поиск"},
            "regex": {"type": "boolean", "description": "Считать запрос регулярным выражением"},
        },
        ["query"],
    ),
    _tool(
        "run_command", "Выполняет команду оболочки в рабочем каталоге",
        {
            "command": {"type": "string", "description": "Команда целиком"},
            "cwd": {"type": "string", "description": "Рабочий каталог"},
            "timeout_s": {"type": "integer", "description": "Потолок времени в секундах"},
        },
        ["command"],
    ),
    _tool(
        "run_tests", "Запускает набор автотестов и возвращает отчёт",
        {
            "target": {"type": "string", "description": "Файл или каталог с тестами"},
            "pattern": {"type": "string", "description": "Маска имён тестов"},
        },
        ["target"],
    ),
    _tool(
        "git_status", "Показывает состояние рабочего дерева",
        {
            "path": {"type": "string", "description": "Каталог, которым ограничить вывод"},
        },
        [],
    ),
    _tool(
        "git_diff", "Показывает изменения файла относительно последнего коммита",
        {
            "path": {"type": "string", "description": "Путь к файлу или каталогу"},
            "staged": {"type": "boolean", "description": "Смотреть проиндексированные изменения"},
        },
        [],
    ),
    _tool(
        "git_commit", "Фиксирует изменения в репозитории",
        {
            "message": {"type": "string", "description": "Сообщение коммита"},
            "files": {"type": "array", "items": {"type": "string"},
                      "description": "Файлы, попадающие в коммит"},
        },
        ["message"],
    ),
    _tool(
        "http_request", "Выполняет HTTP-запрос к внутреннему сервису",
        {
            "url": {"type": "string", "description": "Полный адрес запроса"},
            "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"],
                       "description": "Метод запроса"},
            "body": {"type": "string", "description": "Тело запроса"},
        },
        ["url", "method"],
    ),
    _tool(
        "read_logs", "Читает журнал сервиса за указанный период",
        {
            "service": {"type": "string", "description": "Имя сервиса"},
            "since": {"type": "string", "description": "Начало периода, например 1h или 30m"},
            "level": {"type": "string", "enum": ["DEBUG", "INFO", "WARNING", "ERROR"],
                      "description": "Минимальный уровень записи"},
            "limit": {"type": "integer", "description": "Сколько строк вернуть"},
        },
        ["service"],
    ),
    _tool(
        "query_database", "Выполняет SQL-запрос на чтение к базе данных",
        {
            "query": {"type": "string", "description": "Текст SQL-запроса"},
            "database": {"type": "string", "description": "Имя базы данных"},
            "limit": {"type": "integer", "description": "Потолок числа строк"},
        },
        ["query"],
    ),
    _tool(
        "create_task", "Заводит задачу в трекере",
        {
            "title": {"type": "string", "description": "Заголовок задачи"},
            "description": {"type": "string", "description": "Описание задачи"},
            "assignee": {"type": "string", "description": "Исполнитель"},
            "priority": {"type": "string", "enum": ["low", "normal", "high"],
                         "description": "Приоритет"},
        },
        ["title"],
    ),
    _tool(
        "update_task", "Меняет статус задачи в трекере",
        {
            "task_id": {"type": "string", "description": "Идентификатор задачи"},
            "status": {"type": "string", "enum": ["open", "in_progress", "done"],
                       "description": "Новый статус"},
            "comment": {"type": "string", "description": "Комментарий к изменению"},
        },
        ["task_id", "status"],
    ),
    _tool(
        "send_message", "Отправляет сообщение в рабочий чат",
        {
            "channel": {"type": "string", "description": "Канал или имя получателя"},
            "text": {"type": "string", "description": "Текст сообщения"},
        },
        ["channel", "text"],
    ),
)

TOOLS_BY_NAME: Dict[str, Dict] = {tool["function"]["name"]: tool for tool in TOOLS}


def required_arguments(tool_name: str) -> Tuple[str, ...]:
    """Обязательные поля инструмента по его схеме; пусто у незнакомого имени"""
    tool = TOOLS_BY_NAME.get(tool_name)
    if not tool:
        return ()
    required = tool["function"]["parameters"].get("required") or []
    return tuple(str(field) for field in required)


# --- Сессия ------------------------------------------------------------------

SYSTEM_PROMPT = (
    "Ты инженер поддержки складской платформы. У тебя есть набор инструментов "
    "для работы с репозиторием, журналами, базой данных и трекером задач.\n\n"
    "Правила работы:\n"
    "1. На каждый ход вызывай ровно один инструмент — тот, о котором просит "
    "пользователь.\n"
    "2. Не выдумывай результаты работы инструментов: дождись ответа и опирайся "
    "только на него.\n"
    "3. Пути к файлам указывай от корня репозитория, без ведущей точки и слеша.\n"
    "4. Если пользователь прямо просит ответить текстом, инструменты не вызывай."
)

# --- Содержимое ходов --------------------------------------------------------
#
# Результаты инструментов длинные намеренно: агентская сессия растёт именно
# ими, а на коротких заглушках ни рост контекста, ни работа кэша префикса
# не проявились бы

TASK = (
    "У нас авария: ночной импорт накладных из 1С в сервис wms-import падает, "
    "за смену не загрузилось ни одного документа. Разберись, в чём причина, "
    "и подготовь исправление.\n\n"
    "Начни с журнала: прочитай записи сервиса wms-import за последний час, "
    "уровень ERROR."
)

LOGS_RESULT = """2026-08-16T02:00:04.118Z INFO  wms-import.scheduler  Запуск ночного импорта, задание nightly-invoices
2026-08-16T02:00:04.221Z INFO  wms-import.gateway    Подключение к 1c-gate.internal:8443, таймаут 30 с
2026-08-16T02:00:07.902Z INFO  wms-import.gateway    Получено 1834 документа, суммарно 41.7 МБ
2026-08-16T02:00:08.145Z INFO  wms-import.parser     Начат разбор пакета batch-2026-08-16-01
2026-08-16T02:00:08.377Z ERROR wms-import.parser     Ошибка разбора документа 1 из 1834
Traceback (most recent call last):
  File "/opt/wms-import/src/wms_import/pipeline.py", line 74, in process_batch
    document = parse_invoice(raw)
  File "/opt/wms-import/src/wms_import/parser.py", line 118, in parse_invoice
    number = raw["НомерДокумента"]
KeyError: 'НомерДокумента'
2026-08-16T02:00:08.381Z ERROR wms-import.pipeline   Документ batch-2026-08-16-01/000001 отброшен
2026-08-16T02:00:08.402Z ERROR wms-import.parser     Ошибка разбора документа 2 из 1834
Traceback (most recent call last):
  File "/opt/wms-import/src/wms_import/pipeline.py", line 74, in process_batch
    document = parse_invoice(raw)
  File "/opt/wms-import/src/wms_import/parser.py", line 118, in parse_invoice
    number = raw["НомерДокумента"]
KeyError: 'НомерДокумента'
2026-08-16T02:00:08.404Z ERROR wms-import.pipeline   Документ batch-2026-08-16-01/000002 отброшен
2026-08-16T02:00:09.010Z WARN  wms-import.pipeline   Отброшено 100 документов подряд, включён режим быстрого отказа
2026-08-16T02:00:09.011Z ERROR wms-import.pipeline   Пакет batch-2026-08-16-01 остановлен: 100 ошибок подряд
2026-08-16T02:00:09.244Z ERROR wms-import.scheduler  Задание nightly-invoices завершено с ошибкой, загружено 0 из 1834
2026-08-16T02:15:00.001Z INFO  wms-import.scheduler  Повтор задания nightly-invoices, попытка 2
2026-08-16T02:15:03.870Z ERROR wms-import.parser     Ошибка разбора документа 1 из 1834
KeyError: 'НомерДокумента'
2026-08-16T02:15:04.115Z ERROR wms-import.scheduler  Задание nightly-invoices завершено с ошибкой, загружено 0 из 1834
2026-08-16T02:30:00.001Z INFO  wms-import.scheduler  Повтор задания nightly-invoices, попытка 3
2026-08-16T02:30:03.559Z ERROR wms-import.parser     Ошибка разбора документа 1 из 1834
KeyError: 'НомерДокумента'
2026-08-16T02:30:03.998Z ERROR wms-import.scheduler  Задание nightly-invoices завершено с ошибкой, загружено 0 из 1834
2026-08-16T02:30:04.002Z ERROR wms-import.scheduler  Исчерпаны попытки, задание переведено в состояние failed
Всего записей уровня ERROR за час: 214, все с одним и тем же KeyError."""

SEARCH_RESULT = """Найдено 7 совпадений в 5 файлах:

src/wms_import/parser.py:118:    number = raw["НомерДокумента"]
src/wms_import/parser.py:131:    if not raw.get("НомерДокумента"):
src/wms_import/mapping.py:24:    "НомерДокумента": "invoice_number",
src/wms_import/mapping.py:57:    # Выгрузка 1С 8.3.21 присылала ключ "НомерДокумента"
tests/test_parser.py:19:    RAW_INVOICE = {"НомерДокумента": "ПН-000431", "ДатаДокумента": "2026-08-15"}
tests/fixtures/invoice_8321.json:2:  "НомерДокумента": "ПН-000431",
docs/integration-1c.md:41:| НомерДокумента | invoice_number | Номер приходной накладной |

Совпадений в каталоге src/wms_import/handlers/ нет."""

PARSER_RESULT = '''  80: from wms_import.mapping import FIELD_MAP, LEGACY_FIELD_MAP
  81: from wms_import.errors import InvoiceFormatError
  82:
  83:
  84: def _decimal(value: str) -> Decimal:
  85:     """Число из выгрузки: разделитель бывает и точкой, и запятой"""
  86:     return Decimal(str(value).replace(",", ".").strip() or "0")
  87:
  88:
  89: def _date(value: str) -> date:
  90:     """Дата документа; 1С отдаёт ISO, но иногда с временем в конце"""
  91:     return date.fromisoformat(str(value)[:10])
  92:
  93:
  94: def pick_field(raw: dict, canonical: str) -> object:
  95:     """
  96:     Значение поля по каноническому имени с учётом старых имён выгрузки
  97:
  98:     Заведено, когда 1С переименовала половину полей в 8.3.24. Прямое
  99:     обращение по ключу с тех пор считается ошибкой: оно ломается на
 100:     любой смене формата выгрузки.
 101:     """
 102:     for source, target in FIELD_MAP.items():
 103:         if target == canonical and source in raw:
 104:             return raw[source]
 105:     for source, target in LEGACY_FIELD_MAP.items():
 106:         if target == canonical and source in raw:
 107:             return raw[source]
 108:     return None
 109:
 110:
 111: def parse_invoice(raw: dict) -> Invoice:
 112:     """Разбирает один документ приходной накладной из выгрузки 1С"""
 113:     if not isinstance(raw, dict):
 114:         raise InvoiceFormatError("документ не является объектом")
 115:
 116:     # TODO: перевести на pick_field, как остальные поля ниже
 117:     # Оставлено с версии 8.3.21, руки не дошли
 118:     number = raw["НомерДокумента"]
 119:     issued = _date(pick_field(raw, "issued_at"))
 120:     supplier = pick_field(raw, "supplier_inn")
 121:     total = _decimal(pick_field(raw, "total_amount"))
 122:
 123:     positions = []
 124:     for line in pick_field(raw, "positions") or []:
 125:         positions.append(InvoiceLine(
 126:             sku=pick_field(line, "sku"),
 127:             quantity=_decimal(pick_field(line, "quantity")),
 128:             price=_decimal(pick_field(line, "price")),
 129:         ))
 130:
 131:     if not raw.get("НомерДокумента"):
 132:         raise InvoiceFormatError("у документа нет номера")
 133:
 134:     return Invoice(
 135:         number=str(number).strip(),
 136:         issued_at=issued,
 137:         supplier_inn=str(supplier or "").strip(),
 138:         total_amount=total,
 139:         positions=positions,
 140:     )
 141:
 142:
 143: def parse_batch(rows: list) -> list:
 144:     """Разбирает пакет документов, пропуская битые с записью в журнал"""
 145:     parsed = []
 146:     for index, raw in enumerate(rows, start=1):
 147:         try:
 148:             parsed.append(parse_invoice(raw))
 149:         except (KeyError, InvoiceFormatError) as error:
 150:             logger.error("Ошибка разбора документа %d из %d", index, len(rows))
 151:             raise
 152:     return parsed
 153:
 154:
 155: def validate_invoice(invoice: Invoice) -> None:
 156:     """Проверяет, что суммы позиций сходятся с итогом документа"""
 157:     total = sum(line.quantity * line.price for line in invoice.positions)
 158:     if abs(total - invoice.total_amount) > Decimal("0.01"):
 159:         raise InvoiceFormatError("сумма позиций не сходится с итогом")
 160:
 161:
 162: def normalize_sku(value: str) -> str:
 163:     """Артикул к единому виду: без пробелов, в верхнем регистре"""
 164:     return str(value or "").replace(" ", "").upper()
 165:
 166:
 167: def is_return(raw: dict) -> bool:
 168:     """Возвратная накладная отличается только признаком в шапке"""
 169:     return bool(pick_field(raw, "is_return"))
 170:'''

LISTING_RESULT = """src/wms_import/
  __init__.py            412 Б
  errors.py             1.1 КБ
  gateway.py            8.7 КБ
  mapping.py            4.3 КБ
  models.py             3.9 КБ
  parser.py            12.4 КБ
  pipeline.py           6.8 КБ
  scheduler.py          5.2 КБ
  settings.py           2.1 КБ
  handlers/
    __init__.py         180 Б
    invoice.py          4.6 КБ
    receipt.py          3.8 КБ
    returns.py          2.9 КБ

Всего 13 файлов в 2 каталогах, 56.4 КБ.

Назначение модулей (первая строка докстринга каждого файла):
  errors.py      Исключения импорта: формат документа, недоступность шлюза
  gateway.py     Клиент шлюза 1С: аутентификация и постраничная выкачка пакета
  mapping.py     Карты соответствия имён полей выгрузки каноническим именам
  models.py      Датаклассы Invoice, InvoiceLine, Supplier и их валидация
  parser.py      Разбор одного документа и пакета документов из выгрузки
  pipeline.py    Конвейер: выкачка, разбор, сверка сумм, запись в WMS
  scheduler.py   Ночное задание nightly-invoices и политика повторов
  settings.py    Настройки сервиса из переменных окружения
  handlers/invoice.py  Обработчик приходных накладных
  handlers/receipt.py  Обработчик кассовых чеков возврата
  handlers/returns.py  Обработчик возвратных накладных

Каталог tests/ лежит рядом с src/ и в эту выдачу не попал."""

DATABASE_RESULT = """Запрос выполнен, 6 строк.

 payload_key        | документов | первый раз          | последний раз
--------------------+------------+---------------------+---------------------
 НомерДок           |       1834 | 2026-08-16 02:00:07 | 2026-08-16 02:30:03
 ДатаДок            |       1834 | 2026-08-16 02:00:07 | 2026-08-16 02:30:03
 ПоставщикИНН       |       1834 | 2026-08-16 02:00:07 | 2026-08-16 02:30:03
 СуммаДокумента     |       1834 | 2026-08-16 02:00:07 | 2026-08-16 02:30:03
 ТабличнаяЧасть     |       1834 | 2026-08-16 02:00:07 | 2026-08-16 02:30:03
 НомерДокумента     |          0 | NULL                | NULL

Ключа «НомерДокумента» в ночной выгрузке нет ни в одном документе.
В выгрузке от 15 августа он был во всех 2107 документах.

История ключей по пакетам за неделю:

 batch_id                  | дата       | версия 1С  | ключ номера
---------------------------+------------+------------+----------------
 batch-2026-08-10-01       | 10.08.2026 | 8.3.21.114 | НомерДокумента
 batch-2026-08-11-01       | 11.08.2026 | 8.3.21.114 | НомерДокумента
 batch-2026-08-12-01       | 12.08.2026 | 8.3.21.114 | НомерДокумента
 batch-2026-08-13-01       | 13.08.2026 | 8.3.21.114 | НомерДокумента
 batch-2026-08-14-01       | 14.08.2026 | 8.3.21.114 | НомерДокумента
 batch-2026-08-15-01       | 15.08.2026 | 8.3.21.114 | НомерДокумента
 batch-2026-08-16-01       | 16.08.2026 | 8.3.24.1467| НомерДок

Версия контура 1С сменилась в ночь на 16 августа, вместе с ней сменилось
и имя ключа. Остальные поля пакета разбираются без ошибок: их читает
pick_field, а он знает и старые, и новые имена."""

SCHEMA_RESULT = """HTTP/1.1 200 OK
Content-Type: application/json

{
  "version": "8.3.24.1467",
  "changed_at": "2026-08-15T21:40:00+03:00",
  "document": "ПриходнаяНакладная",
  "fields": [
    {"name": "НомерДок", "type": "string", "since": "8.3.24",
     "was": "НомерДокумента", "note": "Имя сокращено в 8.3.24"},
    {"name": "ДатаДок", "type": "date", "since": "8.3.24",
     "was": "ДатаДокумента"},
    {"name": "ПоставщикИНН", "type": "string", "since": "8.3.21"},
    {"name": "СуммаДокумента", "type": "number", "since": "8.3.21"},
    {"name": "ТабличнаяЧасть", "type": "array", "since": "8.3.21"}
  ],
  "deprecated": ["НомерДокумента", "ДатаДокумента"],
  "note": "Ночью 15 августа контур обновлён до 8.3.24. Старые имена полей
           не поддерживаются, для совместимости используйте карту соответствия."
}"""

EDIT_RESULT = """Файл src/wms_import/parser.py изменён, 1 замена.

 116: -    # TODO: перевести на pick_field, как остальные поля ниже
 117: -    # Оставлено с версии 8.3.21, руки не дошли
 118: -    number = raw["НомерДокумента"]
 116: +    number = pick_field(raw, "invoice_number")
 117: +    if number is None:
 118: +        raise InvoiceFormatError("у документа нет номера")

Синтаксис файла проверен, ошибок нет."""

TESTS_RESULT = """$ pytest tests/test_parser.py -v

tests/test_parser.py::test_parse_minimal_invoice PASSED                  [  7%]
tests/test_parser.py::test_parse_invoice_with_positions PASSED           [ 15%]
tests/test_parser.py::test_decimal_accepts_comma PASSED                  [ 23%]
tests/test_parser.py::test_decimal_accepts_dot PASSED                    [ 30%]
tests/test_parser.py::test_date_trims_time PASSED                        [ 38%]
tests/test_parser.py::test_pick_field_new_names PASSED                   [ 46%]
tests/test_parser.py::test_pick_field_legacy_names PASSED                [ 53%]
tests/test_parser.py::test_pick_field_unknown_returns_none PASSED        [ 61%]
tests/test_parser.py::test_normalize_sku PASSED                          [ 69%]
tests/test_parser.py::test_is_return_flag PASSED                         [ 76%]
tests/test_parser.py::test_missing_number_raises_format FAILED           [ 84%]
tests/test_parser.py::test_validate_invoice_totals PASSED                [ 92%]
tests/test_parser.py::test_parse_batch_reraises PASSED                   [100%]

=================================== FAILURES ===================================
______________________ test_missing_number_raises_format _______________________

    def test_missing_number_raises_format():
        raw = dict(RAW_INVOICE)
        raw.pop("НомерДокумента")
>       with pytest.raises(KeyError):
            parse_invoice(raw)
E       Failed: DID NOT RAISE <class 'KeyError'>

tests/test_parser.py:64: Failed
=========================== short test summary info ============================
FAILED tests/test_parser.py::test_missing_number_raises_format
12 passed, 1 failed in 1.84s

Упавший тест ждёт KeyError — то самое поведение, которое мы только что убрали.
Тест надо переписать на InvoiceFormatError, но это отдельная правка."""

DIFF_RESULT = """diff --git a/src/wms_import/parser.py b/src/wms_import/parser.py
index 4b1c8ad..9f2e310 100644
--- a/src/wms_import/parser.py
+++ b/src/wms_import/parser.py
@@ -113,9 +113,9 @@ def parse_invoice(raw: dict) -> Invoice:
     if not isinstance(raw, dict):
         raise InvoiceFormatError("документ не является объектом")

-    # TODO: перевести на pick_field, как остальные поля ниже
-    # Оставлено с версии 8.3.21, руки не дошли
-    number = raw["НомерДокумента"]
+    number = pick_field(raw, "invoice_number")
+    if number is None:
+        raise InvoiceFormatError("у документа нет номера")
     issued = _date(pick_field(raw, "issued_at"))
     supplier = pick_field(raw, "supplier_inn")
     total = _decimal(pick_field(raw, "total_amount"))
@@ -128,9 +128,6 @@ def parse_invoice(raw: dict) -> Invoice:
             price=_decimal(pick_field(line, "price")),
         ))

-    if not raw.get("НомерДокумента"):
-        raise InvoiceFormatError("у документа нет номера")
-
     return Invoice(
         number=str(number).strip(),

1 файл изменён, 3 добавления, 6 удалений."""

COMMIT_RESULT = """[fix/invoice-number 8c31d0a] 1 файл изменён, 3 добавления, 6 удалений
 src/wms_import/parser.py

Коммит создан. Ветка fix/invoice-number опережает origin/main на 1 коммит."""

TASK_RESULT = """Задача WMS-2841 создана.

Заголовок: Описать карту соответствия полей выгрузки 1С 8.3.24
Исполнитель: не назначен
Приоритет: normal
Ссылка: https://tracker.internal/WMS-2841"""


# --- Ходы траектории ---------------------------------------------------------
#
# Порядок зафиксирован навсегда: из него собираются истории шагов, а вместе
# с ними и длина контекста на каждом шаге

TURNS: Tuple[TrajectoryTurn, ...] = (
    TrajectoryTurn(
        expected_tool="read_logs",
        user=TASK,
        arg_checks=(ArgCheck("service", ARG_REGEX, r"wms-import"),),
        assistant_text="Смотрю журнал сервиса за последний час.",
        assistant_tool="read_logs",
        assistant_args={"service": "wms-import", "since": "1h",
                        "level": "ERROR", "limit": 200},
        tool_result=LOGS_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="search_repo",
        user=("Ключ «НомерДокумента» приходит из выгрузки 1С. "
              "Найди по репозиторию все места, где он упоминается."),
        arg_checks=(ArgCheck("query", ARG_REGEX, r"НомерДокумента"),),
        assistant_text="Ищу упоминания ключа по всему репозиторию.",
        assistant_tool="search_repo",
        assistant_args={"query": "НомерДокумента", "regex": False},
        tool_result=SEARCH_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="read_file",
        user=("Открой файл src/wms_import/parser.py и покажи строки с 80 по 170 — "
              "нужно место падения целиком."),
        arg_checks=(ArgCheck("path", ARG_REGEX, r"src/wms_import/parser\.py$"),),
        assistant_text="Читаю разбор накладной вокруг строки 118.",
        assistant_tool="read_file",
        assistant_args={"path": "src/wms_import/parser.py",
                        "start_line": 80, "end_line": 170},
        tool_result=PARSER_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="list_directory",
        user=("Понятно, рядом должна лежать карта соответствия полей. "
              "Перечисли файлы каталога src/wms_import."),
        arg_checks=(ArgCheck("path", ARG_REGEX, r"src/wms_import/?$"),),
        assistant_text="Смотрю состав каталога.",
        assistant_tool="list_directory",
        assistant_args={"path": "src/wms_import", "depth": 2},
        tool_result=LISTING_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="query_database",
        user=("Проверь по базе, какие ключи реально пришли в ночной выгрузке. "
              "Сделай SQL-запрос на чтение к таблице raw_invoice_payload "
              "в базе wms."),
        arg_checks=(
            ArgCheck("query", ARG_REGEX, r"(?is)select"),
            ArgCheck("query", ARG_REGEX, r"raw_invoice_payload"),
        ),
        assistant_text="Считаю, какие ключи встречаются в сыром пакете.",
        assistant_tool="query_database",
        assistant_args={
            "query": ("SELECT payload_key, count(*) FROM raw_invoice_payload "
                      "WHERE batch_id = 'batch-2026-08-16-01' GROUP BY payload_key"),
            "database": "wms",
            "limit": 100,
        },
        tool_result=DATABASE_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="http_request",
        user=("Ключ переименовали. Запроси актуальную схему выгрузки: "
              "метод GET, адрес http://1c-gate.internal/api/v1/invoices/schema"),
        arg_checks=(
            ArgCheck("url", ARG_REGEX, r"/api/v1/invoices/schema"),
            ArgCheck("method", ARG_EXACT, "GET"),
        ),
        assistant_text="Запрашиваю схему выгрузки у шлюза 1С.",
        assistant_tool="http_request",
        assistant_args={"url": "http://1c-gate.internal/api/v1/invoices/schema",
                        "method": "GET"},
        tool_result=SCHEMA_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="edit_file",
        user=("Причина ясна. Поправь src/wms_import/parser.py: замени прямое "
              "обращение raw[\"НомерДокумента\"] на вызов "
              "pick_field(raw, \"invoice_number\")."),
        arg_checks=(ArgCheck("path", ARG_REGEX, r"src/wms_import/parser\.py$"),),
        assistant_text="Заменяю прямое обращение по ключу на pick_field.",
        assistant_tool="edit_file",
        assistant_args={
            "path": "src/wms_import/parser.py",
            "old_string": 'number = raw["НомерДокумента"]',
            "new_string": 'number = pick_field(raw, "invoice_number")',
        },
        tool_result=EDIT_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="run_tests",
        user="Прогони тесты tests/test_parser.py.",
        arg_checks=(ArgCheck("target", ARG_REGEX, r"tests/test_parser\.py"),),
        assistant_text="Запускаю тесты разбора.",
        assistant_tool="run_tests",
        assistant_args={"target": "tests/test_parser.py"},
        tool_result=TESTS_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="git_diff",
        user=("Упавший тест починим отдельной задачей. Покажи изменения "
              "в файле src/wms_import/parser.py относительно последнего коммита."),
        arg_checks=(ArgCheck("path", ARG_REGEX, r"src/wms_import/parser\.py$"),),
        assistant_text="Показываю изменения файла.",
        assistant_tool="git_diff",
        assistant_args={"path": "src/wms_import/parser.py", "staged": False},
        tool_result=DIFF_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="git_commit",
        user=("Зафиксируй правку одним коммитом с сообщением про переход "
              "на pick_field."),
        arg_checks=(ArgCheck("message", ARG_PRESENT),),
        assistant_text="Фиксирую правку.",
        assistant_tool="git_commit",
        assistant_args={
            "message": "Читать номер накладной через pick_field: 1С переименовала поле",
            "files": ["src/wms_import/parser.py"],
        },
        tool_result=COMMIT_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="create_task",
        user=("Заведи в трекере задачу на описание карты соответствия полей "
              "выгрузки 1С 8.3.24 — чтобы следующее переименование мы поймали "
              "заранее."),
        arg_checks=(ArgCheck("title", ARG_PRESENT),),
        assistant_text="Завожу задачу в трекере.",
        assistant_tool="create_task",
        assistant_args={
            "title": "Описать карту соответствия полей выгрузки 1С 8.3.24",
            "description": ("Ночью 15 августа контур 1С обновлён до 8.3.24, поля "
                            "НомерДокумента и ДатаДокумента переименованы."),
            "priority": "normal",
        },
        tool_result=TASK_RESULT,
        # Потолок выше общего намеренно: у задачи в трекере есть свободное
        # описание, и на 256 токенах модель обрывала аргументы посреди строки.
        # Обрезанный JSON засчитывался за поломку вызова инструментов, хотя
        # сломан был потолок — та же грабля, что с потолком ответа в блоке
        # Structured Output проверки исправности сборки
        max_tokens=640,
    ),
    # Последний ход текстовый: агентская сессия заканчивается ответом человеку,
    # и способность вовремя перестать вызывать инструменты — часть той же
    # исправности сборки. Записанного ответа у этого хода нет: в историю
    # он уже не попадает
    TrajectoryTurn(
        expected_tool=None,
        user=("Инструменты больше не нужны. Ответь обычным текстом: коротко "
              "изложи причину сбоя и что сделано для исправления."),
        max_tokens=400,
    ),
)


def _build_steps() -> Tuple[TrajectoryStep, ...]:
    """
    Собирает истории двенадцати шагов накоплением ходов

    Свёртка по константам: на выходе двенадцать неизменных списков сообщений,
    и второй раз она не выполняется — результат лежит в `STEPS`.
    """
    steps: List[TrajectoryStep] = []
    history: List[Dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    for index, turn in enumerate(TURNS, start=1):
        history.append({"role": "user", "content": turn.user})
        steps.append(TrajectoryStep(
            index=index,
            messages=tuple({key: value for key, value in message.items()}
                           for message in history),
            expected_tool=turn.expected_tool,
            arg_checks=turn.arg_checks,
            max_tokens=turn.max_tokens,
        ))

        if turn.assistant_tool is None:
            # Текстовый ход в историю не дописывается: он последний
            continue

        call_id = f"call_{index:02d}"
        history.append({
            "role": "assistant",
            "content": turn.assistant_text,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {
                    "name": turn.assistant_tool,
                    # Аргументы строкой JSON — так их описывает OpenAI API.
                    # Шаблон Qwen требует объект, и llama.cpp разбирает строку
                    # сам; движок, который этого не делает, ответит ошибкой —
                    # это находка теста, а не сбой прогона
                    "arguments": _json_arguments(turn.assistant_args or {}),
                },
            }],
        })
        history.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": turn.tool_result,
        })

    return tuple(steps)


def _json_arguments(args: Dict) -> str:
    """Аргументы записанного вызова строкой JSON, как их шлёт OpenAI API"""
    return json.dumps(args, ensure_ascii=False)


STEPS: Tuple[TrajectoryStep, ...] = _build_steps()

# Сколько шагов в траектории. Число зафиксировано: точность считается долей
# от него, и прогон с другим числом шагов несопоставим со старыми
STEP_COUNT = len(STEPS)
