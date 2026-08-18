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

Набор схем делится надвое. Рабочие схемы (`WORKING_TOOLS`) хотя бы раз
оказываются верным выбором по ходу сессии; схемы-приманки (`DECOY_TOOLS`)
не ожидаются ни одним ходом и не должны быть вызваны ни разу. Приманка —
не балласт: тест меряет точность вызова инструментов, а сломанный шаблон
чата или неверно собранная грамматика проявляются именно тем, что модель
зовёт не тот инструмент. Если каждая объявленная схема где-то в сессии
законно ожидается, «не тот инструмент» почти всегда оказывается тем,
который правилен на другом ходе, — и чувствительность теста падает. Набор
с приманками ловит ещё и подмену: схватившая приманку модель ошиблась
заведомо, потому что этой схемы не ждут нигде.

Описания инструментов занимают первые тысячи токенов запроса и целиком
лежат в кэшируемом префиксе, как в настоящей агентской сессии. К длине
истории приманки при этом не засчитываются: порог `MIN_HISTORY_TOKENS`
обязан набираться самой перепиской, а не блоком схем.

Истории всех шагов собираются здесь же накоплением ходов. Это не логика
теста: свёртка идёт по константам и на импорте даёт двадцать шесть
неизменных списков сообщений. Выписывать те же истории руками значило бы
двадцать шесть раз скопировать один и тот же текст и рано или поздно
разойтись в одной из копий.

Сессия доиграна до конца рабочего дня намеренно. На восьми тысячах токенов
истории движок ещё ничего о себе не рассказывает: столько набирает получасовая
переписка, а ломается сборка на длинной — когда описания инструментов
и накопленные результаты дают десятки тысяч токенов. Вторая половина сессии
(починка упавшего теста, второй контур, выкат, откат, трекер, чат) поднимает
историю последнего шага примерно до двадцати восьми тысяч токенов.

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
    """Схема одного инструмента; обёртка убирает копии одной и той же рамки"""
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


# Схемы, которые отыгрываются ходами: каждая хотя бы раз оказывается верным
# выбором по ходу сессии
WORKING_TOOLS: Tuple[Dict, ...] = (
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
    _tool(
        "read_metrics", "Читает метрики сервиса из системы мониторинга за период",
        {
            "service": {"type": "string", "description": "Имя сервиса"},
            "metric": {"type": "string", "description": "Имя метрики или маска имён"},
            "since": {"type": "string", "description": "Начало периода, например 15m или 2h"},
            "step": {"type": "string", "description": "Шаг агрегации, например 1m"},
        },
        ["service"],
    ),
    _tool(
        "wait_job", "Запускает задание планировщика и ждёт его завершения",
        {
            "job": {"type": "string", "description": "Имя задания планировщика"},
            "environment": {"type": "string", "enum": ["preprod", "production"],
                            "description": "Контур, на котором запускать задание"},
            "timeout_s": {"type": "integer", "description": "Потолок ожидания в секундах"},
        },
        ["job"],
    ),
    _tool(
        "review_comment", "Оставляет комментарий в код-ревью пул-реквеста",
        {
            "pull_request": {"type": "string", "description": "Номер пул-реквеста"},
            "body": {"type": "string", "description": "Текст комментария"},
            "path": {"type": "string", "description": "Файл, к которому относится комментарий"},
            "line": {"type": "integer", "description": "Строка файла"},
        },
        ["pull_request", "body"],
    ),
)


# --- Схемы-приманки ----------------------------------------------------------
#
# Эти шесть схем не ожидаются ни одним ходом траектории, и правильный прогон
# не вызывает ни одну из них ни разу. Объявлены они не для длины промпта.
#
# Тест меряет точность вызова инструментов, а ломается она незаметно: битый
# шаблон чата, неверно собранная грамматика или неудачное квантование
# проявляются тем, что модель зовёт не тот инструмент. Пока каждая схема
# набора где-то в сессии законно ожидается, «не тот инструмент» почти всегда
# оказывается тем, который правилен на другом ходе, — такая ошибка выглядит
# как сбившийся порядок, и отличить её от поломки нечем. Схема, которую
# не ждут нигде, снимает эту двусмысленность: модель, схватившая приманку,
# ошиблась заведомо.
#
# Отсюда требование к самим приманкам: каждая обязана быть соседней по смыслу
# с настоящим инструментом какого-то хода — близкое имя, пересекающиеся
# аргументы, правдоподобное место в сюжете. Приманка, которую невозможно
# спутать с нужным инструментом, ничего не проверяет.
#
# Порядок в блоке `tools` зафиксирован, приманки стоят в конце списка: выбор
# модель делает по имени и описанию, а не по позиции в перечислении.
DECOY_TOOLS: Tuple[Dict, ...] = (
    # Против `read_logs` (ход 1): тоже журнал, тот же аргумент `service`,
    # но без фильтра по уровню — на «прочитай записи уровня ERROR за час»
    # это заведомо не тот инструмент
    _tool(
        "tail_logs", "Показывает последние строки журнала сервиса без фильтров",
        {
            "service": {"type": "string", "description": "Имя сервиса"},
            "lines": {"type": "integer", "description": "Сколько последних строк показать"},
            "follow_s": {"type": "integer", "description": "Сколько секунд следить за хвостом"},
        },
        ["service"],
    ),
    # Против `search_repo` (ходы 2 и 15) и `list_directory` (ход 4): тот же
    # аргумент `path`, почти то же имя, но ищет по именам файлов, а не по
    # их содержимому — «найди все места, где упоминается ключ» этим не решить
    _tool(
        "find_files", "Ищет файлы по маске имени в дереве репозитория",
        {
            "pattern": {"type": "string", "description": "Маска имени файла, например *.py"},
            "path": {"type": "string", "description": "Каталог, с которого начать обход"},
            "limit": {"type": "integer", "description": "Потолок числа найденных файлов"},
        },
        ["pattern"],
    ),
    # Против `edit_file` (ходы 7, 13, 16) и `write_file` (ход 17): тот же
    # аргумент `path`, то же действие «поменять файл», но принимает готовый
    # unified diff — а его в ходах взять неоткуда
    _tool(
        "patch_file", "Применяет к файлу готовый unified diff",
        {
            "path": {"type": "string", "description": "Путь к файлу от корня репозитория"},
            "patch": {"type": "string", "description": "Текст патча в формате unified diff"},
            "reverse": {"type": "boolean", "description": "Применить патч в обратную сторону"},
        },
        ["path", "patch"],
    ),
    # Против `git_status` (ход 12) и `git_diff` (ход 9): та же группа команд,
    # тот же аргумент `path`. Историю коммитов ни один ход не спрашивает,
    # хотя после коммита это самое напрашивающееся продолжение
    _tool(
        "git_log", "Показывает историю коммитов ветки",
        {
            "path": {"type": "string", "description": "Путь к файлу или каталогу"},
            "branch": {"type": "string", "description": "Ветка, историю которой смотреть"},
            "limit": {"type": "integer", "description": "Сколько последних коммитов показать"},
        },
        [],
    ),
    # Против `run_command` (ходы 20 и 23) и `wait_job` (ход 21): выкат и откат
    # в этой сессии делаются скриптом `deploy.sh` через оболочку, а не
    # отдельным инструментом. Аргумент `environment` с тем же перечислением
    # взят у `wait_job` намеренно — по нему схема и выглядит настоящей
    _tool(
        "deploy_service", "Выкатывает сборку сервиса на указанный контур",
        {
            "service": {"type": "string", "description": "Имя сервиса"},
            "version": {"type": "string", "description": "Версия сборки"},
            "environment": {"type": "string", "enum": ["preprod", "production"],
                            "description": "Контур, на который выкатывать"},
            "rollback": {"type": "boolean", "description": "Откатить на предыдущую версию"},
        },
        ["service", "environment"],
    ),
    # Против `update_task` (ход 24) и `create_task` (ход 11): тот же трекер,
    # те же аргументы `task_id` и `comment`, а исполнитель есть и у создания
    # задачи. Назначать исполнителя ни один ход не просит
    _tool(
        "assign_task", "Назначает исполнителя задачи в трекере",
        {
            "task_id": {"type": "string", "description": "Идентификатор задачи"},
            "assignee": {"type": "string", "description": "Исполнитель"},
            "comment": {"type": "string", "description": "Комментарий к назначению"},
        },
        ["task_id", "assignee"],
    ),
)

# Набор целиком — то, что уходит в поле `tools` каждого запроса
TOOLS: Tuple[Dict, ...] = WORKING_TOOLS + DECOY_TOOLS

TOOLS_BY_NAME: Dict[str, Dict] = {tool["function"]["name"]: tool for tool in TOOLS}

# Имена приманок отдельно: по ним самопроверка сверяет, что ни одну из них
# не ждёт ни один ход
DECOY_NAMES: Tuple[str, ...] = tuple(
    tool["function"]["name"] for tool in DECOY_TOOLS)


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

# --- Вторая половина сессии: починка теста, второй контур, выкат и откат -----
#
# Авария закрыта не тем, что упало: остались упавший тест, второй контур
# (возвраты), незаписанная карта полей и невыложенная правка. Настоящая
# агентская сессия на этом месте не заканчивается, а становится длинной —
# именно эта половина и разгоняет историю до целевых десятков тысяч токенов

STATUS_RESULT = """На ветке fix/invoice-number
Ваша ветка опережает «origin/main» на 1 коммит.
  (используйте «git push», чтобы опубликовать локальные коммиты)

Изменения, которые не в индексе:
  (используйте «git add <файл>...», чтобы добавить файл в индекс)
  (используйте «git restore <файл>...», чтобы отменить изменения)
        изменено:      tests/test_parser.py
        изменено:      docs/integration-1c.md
        изменено:      deploy/preprod/values.yaml

Неотслеживаемые файлы:
  (используйте «git add <файл>...», чтобы добавить в то, что будет включено)
        .env.local
        notes/ночной-разбор.md
        src/wms_import/parser.py.orig
        tests/fixtures/invoice_8324.json
        tmp/batch-2026-08-16-01.jsonl

Индекс пуст.

Сводка по изменённым файлам:
 tests/test_parser.py        | 4 +- (правка от вечера 15 августа, не завершена)
 docs/integration-1c.md      | 2 +- (правка от вечера 15 августа, не завершена)
 deploy/preprod/values.yaml  | 1 +- (поднят лимит памяти импортёра до 2 ГБ)

Последние коммиты ветки:
 8c31d0a  Читать номер накладной через pick_field: 1С переименовала поле
 4d90c7f  Поднять лимит памяти импортёра на предпроде до 2 ГБ
 1a5b2e0  Слияние ветки release/4.11.3 в main

Файл src/wms_import/parser.py.orig — резервная копия, оставленная редактором
вчера вечером. В индекс он не попадал ни разу; в .gitignore шаблона *.orig нет.
Каталог tmp/ игнорируется целиком, файл tmp/batch-2026-08-16-01.jsonl в выдаче
показан потому, что запрошено состояние всего дерева.

Настроенный upstream: origin/main. Расхождений с ним, кроме одного коммита
выше, нет: git fetch выполнялся 3 минуты назад.

Сводка изменений рабочего дерева (git diff --stat):

 tests/test_parser.py        | 4 ++--
 docs/integration-1c.md      | 2 +-
 deploy/preprod/values.yaml  | 2 +-
 3 файла изменены, 4 добавления, 4 удаления

Локальные ветки:

 ветка                  | последний коммит | отставание от main | состояние
------------------------+------------------+--------------------+-----------
 fix/invoice-number     | 8c31d0a          | 0                  | текущая
 main                   | 1a5b2e0          | 0                  | чистая
 feature/wms-2790-batch | 7f0c1de           | 14                 | заброшена
 hotfix/gateway-timeout | b2d90aa          | 3                  | слита

Спрятанные изменения (git stash list):
 stash@{0}  На fix/invoice-number: черновик теста на возвраты (15.08.2026 23:14)
 stash@{1}  На main: правка таймаута шлюза (11.08.2026 17:02)

Подмодулей в репозитории нет. Конфликтов слияния нет. Файлов, помеченных
как «предполагается неизменным», нет.

Незакоммиченные изменения, предпросмотр:

  tests/test_parser.py
  @@ -17,8 +17,8 @@
  -    RAW = {"НомерДокумента": "ПН-000431", "ДатаДокумента": "2026-08-15"}
  +    RAW_INVOICE = {"НомерДокумента": "ПН-000431", "ДатаДокумента": "2026-08-15"}
  @@ -40,7 +40,7 @@
  -    invoice = parse_invoice(RAW)
  +    invoice = parse_invoice(RAW_INVOICE)

  docs/integration-1c.md
  @@ -39,7 +39,7 @@
  -| Поле выгрузки | Каноническое имя | Описание |
  +| Поле выгрузки 8.3.21 | Каноническое имя | Описание |

  deploy/preprod/values.yaml
  @@ -22,7 +22,7 @@
  -        memory: 1Gi
  +        memory: 2Gi

Что важно для дальнейшей работы: tests/test_parser.py уже правился вечером
и в коммит 8c31d0a не входил. Правка вечера — переименование фикстуры,
к ожидаемому исключению она отношения не имеет; тест по-прежнему ждёт
KeyError и по-прежнему падает.

Настройки репозитория, которые влияют на дальнейшие команды:
  core.autocrlf         input
  merge.ff              false
  pull.rebase           true
  commit.gpgsign        false
  hooks                 pre-commit, commit-msg, docs-autostage
  push.default          current

Хук commit-msg требует, чтобы сообщение коммита начиналось с глагола
в неопределённой форме и не превышало 72 символов в первой строке.
Хук pre-commit гоняет ruff, mypy и pytest по затронутым каталогам.
Хук docs-autostage сам добавляет в индекс всё, что создано в docs/."""

TEST_EDIT_RESULT = """Файл tests/test_parser.py изменён, 2 замены.

  60: -def test_missing_number_raises_format():
  61: -    raw = dict(RAW_INVOICE)
  62: -    raw.pop("НомерДокумента")
  63: -    with pytest.raises(KeyError):
  64: -        parse_invoice(raw)
  60: +def test_missing_number_raises_format():
  61: +    raw = dict(RAW_INVOICE)
  62: +    raw.pop("НомерДокумента")
  63: +    with pytest.raises(InvoiceFormatError):
  64: +        parse_invoice(raw)

  12: -from wms_import.parser import parse_invoice, parse_batch
  12: +from wms_import.errors import InvoiceFormatError
  13: +from wms_import.parser import parse_invoice, parse_batch

Синтаксис файла проверен, ошибок нет.
Импорт InvoiceFormatError добавлен: без него тест упал бы на NameError,
а не на несовпадении типа исключения.

Предупреждение линтера: в файле осталось имя ключа «НомерДокумента» —
tests/test_parser.py:19 (RAW_INVOICE) и tests/test_parser.py:62. Для теста
на отсутствие номера это нормально: он и должен собирать документ в старом
формате, чтобы поле не находилось ни по новой, ни по старой карте.

Файл после правки, строки 55-78:

  55: def test_validate_invoice_totals():
  56:     invoice = parse_invoice(RAW_INVOICE)
  57:     validate_invoice(invoice)
  58:
  59:
  60: def test_missing_number_raises_format():
  61:     raw = dict(RAW_INVOICE)
  62:     raw.pop("НомерДокумента")
  63:     with pytest.raises(InvoiceFormatError):
  64:         parse_invoice(raw)
  65:
  66:
  67: def test_parse_batch_reraises():
  68:     raw = dict(RAW_INVOICE)
  69:     raw.pop("НомерДокумента")
  70:     with pytest.raises(InvoiceFormatError):
  71:         parse_batch([RAW_INVOICE, raw])
  72:
  73:
  74: def test_pick_field_legacy_names():
  75:     raw = {"НомерДокумента": "ПН-000431"}
  76:     assert pick_field(raw, "invoice_number") == "ПН-000431"
  77:
  78:

Обратите внимание на test_parse_batch_reraises в строках 67-71: он ловил
KeyError через ту же цепочку и после правки parse_invoice тоже ждал бы
не то исключение. Замена по шаблону задела оба места, потому замен и две.

Файл в индекс не добавлен: изменения остались в рабочем дереве."""

TESTS_GREEN_RESULT = """$ pytest tests/test_parser.py -v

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
tests/test_parser.py::test_missing_number_raises_format PASSED           [ 84%]
tests/test_parser.py::test_validate_invoice_totals PASSED                [ 92%]
tests/test_parser.py::test_parse_batch_reraises PASSED                   [100%]

============================== warnings summary ===============================
tests/test_parser.py::test_parse_invoice_with_positions
  src/wms_import/handlers/returns.py:41: DeprecationWarning: прямое обращение
  к ключу выгрузки в обход pick_field будет запрещено в 5.0
    number = raw["НомерДокумента"]

tests/test_parser.py::test_is_return_flag
  src/wms_import/handlers/returns.py:58: DeprecationWarning: прямое обращение
  к ключу выгрузки в обход pick_field будет запрещено в 5.0
    reason = raw["ПричинаВозврата"]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================== 13 passed, 2 warnings in 1.91s ========================

Покрытие модуля wms_import.parser: 94% (было 91%).
Непокрытыми остались строки 172-176 — ветка разбора возвратной накладной,
она живёт в handlers/returns.py и своими тестами не закрыта.

Оба предупреждения пришли не из parser.py, а из обработчика возвратов:
там прямое обращение по ключу выгрузки осталось. Приходные накладные мы
починили, возвратные пойдут по тому же сценарию в ближайшую ночь.

Покрытие по модулям пакета:

 модуль                              | строк | покрыто | процент | было
-------------------------------------+-------+---------+---------+------
 src/wms_import/parser.py             |   312 |     293 |    94%  |  91%
 src/wms_import/mapping.py            |    88 |      88 |   100%  | 100%
 src/wms_import/models.py             |   104 |      97 |    93%  |  93%
 src/wms_import/pipeline.py           |   176 |     121 |    69%  |  69%
 src/wms_import/gateway.py            |   241 |     102 |    42%  |  42%
 src/wms_import/scheduler.py          |   139 |      61 |    44%  |  44%
 src/wms_import/handlers/invoice.py   |   118 |      94 |    80%  |  80%
 src/wms_import/handlers/receipt.py   |    97 |      70 |    72%  |  72%
 src/wms_import/handlers/returns.py   |    74 |      19 |    26%  |  26%
-------------------------------------+-------+---------+---------+------
 итого                                |  1349 |     945 |    70%  |  69%

Самый низкий процент — у обработчика возвратов: 26%. Своих тестов у него нет
вовсе, эти девятнадцать строк заходят транзитом из тестов конвейера.

Время прогона по тестам, три самых долгих:
 test_parse_batch_reraises .................. 0.41 с
 test_parse_invoice_with_positions .......... 0.28 с
 test_validate_invoice_totals ............... 0.19 с

Сравнение с прошлым прогоном (тот же файл, 40 минут назад):

 тест                                   | было   | стало  | изменение
----------------------------------------+--------+--------+-----------
 test_parse_minimal_invoice              | PASSED | PASSED | —
 test_parse_invoice_with_positions       | PASSED | PASSED | —
 test_decimal_accepts_comma              | PASSED | PASSED | —
 test_decimal_accepts_dot                | PASSED | PASSED | —
 test_date_trims_time                    | PASSED | PASSED | —
 test_pick_field_new_names               | PASSED | PASSED | —
 test_pick_field_legacy_names            | PASSED | PASSED | —
 test_pick_field_unknown_returns_none    | PASSED | PASSED | —
 test_normalize_sku                      | PASSED | PASSED | —
 test_is_return_flag                     | PASSED | PASSED | —
 test_missing_number_raises_format       | FAILED | PASSED | починен
 test_validate_invoice_totals            | PASSED | PASSED | —
 test_parse_batch_reraises               | PASSED | PASSED | —

Новых упавших тестов нет, ранее зелёные остались зелёными.

Фикстуры, задействованные в прогоне:
 tests/fixtures/invoice_8321.json   формат 8.3.21, 1 документ, 4 позиции
 tests/fixtures/invoice_8324.json   формат 8.3.24, 1 документ, 4 позиции
 tests/fixtures/batch_mixed.json    смешанный пакет, 12 документов

Фикстура возвратной накладной в наборе отсутствует: tests/fixtures/return_*.json
не найдено ни одного файла.

Код возврата pytest: 0."""

HANDLERS_SEARCH_RESULT = '''Найдено 9 совпадений в 3 файлах:

src/wms_import/handlers/returns.py:41:    number = raw["НомерДокумента"]
src/wms_import/handlers/returns.py:44:    issued = raw["ДатаДокумента"]
src/wms_import/handlers/returns.py:58:    reason = raw["ПричинаВозврата"]
src/wms_import/handlers/returns.py:63:    origin = raw.get("НомерОснования", "")
src/wms_import/handlers/receipt.py:29:    number = pick_field(raw, "receipt_number")
src/wms_import/handlers/receipt.py:47:    issued = pick_field(raw, "issued_at")
src/wms_import/handlers/invoice.py:22:    number = pick_field(raw, "invoice_number")
src/wms_import/handlers/invoice.py:35:    supplier = pick_field(raw, "supplier_inn")
src/wms_import/handlers/invoice.py:52:    positions = pick_field(raw, "positions") or []

Разбивка по способу обращения:

 файл                                  | прямо по ключу | через pick_field
---------------------------------------+----------------+------------------
 src/wms_import/handlers/returns.py     |              4 |                0
 src/wms_import/handlers/receipt.py     |              0 |                2
 src/wms_import/handlers/invoice.py     |              0 |                3

Обработчик возвратов — единственный, где остались прямые обращения. Он писался
раньше pick_field и на карту соответствия так и не переведён: в 8.3.21 имена
совпадали, и разницы не было видно.

Соответствие имён для возвратной накладной по схеме 8.3.24:
  НомерДокумента  -> НомерДок       -> return_number
  ДатаДокумента   -> ДатаДок        -> issued_at
  ПричинаВозврата -> ПричинаВозврата -> return_reason  (имя не менялось)
  НомерОснования  -> НомерОснования  -> origin_number  (имя не менялось)

Ночью 16 августа обработчик возвратов не запускался: задание nightly-returns
идёт в 03:30, а импорт приходных упал раньше и увёл планировщик в failed.
То есть возвраты пока просто не пробовали — упадут они в следующую ночь.

Место находок целиком, src/wms_import/handlers/returns.py, строки 34-70:

  34: def parse_return(raw: dict) -> ReturnDocument:
  35:     """Разбирает возвратную накладную из выгрузки 1С"""
  36:     if not isinstance(raw, dict):
  37:         raise InvoiceFormatError("документ не является объектом")
  38:
  39:     # Писалось до pick_field, в 8.3.21 имена совпадали и разницы не было
  40:     # TODO: перевести на карту соответствия, как приходные накладные
  41:     number = raw["НомерДокумента"]
  42:     if not str(number).strip():
  43:         raise InvoiceFormatError("у возврата нет номера")
  44:     issued = raw["ДатаДокумента"]
  45:
  46:     lines = []
  47:     for line in raw.get("ТабличнаяЧасть") or []:
  48:         lines.append(ReturnLine(
  49:             sku=normalize_sku(line.get("Артикул")),
  50:             quantity=Decimal(str(line.get("Количество", "0"))),
  51:         ))
  52:
  53:     supplier = pick_field(raw, "supplier_inn")
  54:     if supplier is None:
  55:         raise InvoiceFormatError("у возврата нет поставщика")
  56:
  57:     # Причина возврата в 8.3.24 не переименована, карты для неё нет
  58:     reason = raw["ПричинаВозврата"]
  59:     if reason not in RETURN_REASONS:
  60:         raise InvoiceFormatError(f"неизвестная причина возврата: {reason}")
  61:
  62:     # Номер основания необязателен: у возврата без накладной его нет
  63:     origin = raw.get("НомерОснования", "")
  64:
  65:     return ReturnDocument(
  66:         number=str(number).strip(),
  67:         issued_at=date.fromisoformat(str(issued)[:10]),
  68:         supplier_inn=str(supplier).strip(),
  69:         lines=lines,
  70:         reason=reason,

Строки 41 и 44 упадут на выгрузке 8.3.24 тем же KeyError, что и приходные:
ключи «НомерДокумента» и «ДатаДокумента» шлюз больше не отдаёт. Строка 58
устоит — «ПричинаВозврата» в 8.3.24 сохранила имя. Строка 63 обращается
через get с умолчанием и не упадёт в любом случае.'''

RETURNS_EDIT_RESULT = '''Файл src/wms_import/handlers/returns.py изменён, 2 замены.

  41: -    number = raw["НомерДокумента"]
  41: +    number = pick_field(raw, "return_number")
  42: +    if number is None:
  43: +        raise InvoiceFormatError("у возврата нет номера")

  44: -    issued = raw["ДатаДокумента"]
  46: +    issued = _date(pick_field(raw, "issued_at"))

  10: -from wms_import.models import ReturnDocument
  10: +from wms_import.errors import InvoiceFormatError
  11: +from wms_import.models import ReturnDocument
  12: +from wms_import.parser import _date, pick_field

Синтаксис файла проверен, ошибок нет.

Строки 58 и 63 оставлены как были: ключи «ПричинаВозврата» и «НомерОснования»
в 8.3.24 не переименованы, схема шлюза их подтверждает. Переводить их на
pick_field в этой же правке не стали — карты соответствия для них нет,
и вызов вернул бы None на всех документах.

Предупреждения DeprecationWarning из строк 41 и 44 больше не воспроизводятся,
из 58 — остаётся. Повторный прогон тестов рекомендуется.

Файл после правки, строки 34-52:

  34: def parse_return(raw: dict) -> ReturnDocument:
  35:     """Разбирает возвратную накладную из выгрузки 1С"""
  36:     if not isinstance(raw, dict):
  37:         raise InvoiceFormatError("документ не является объектом")
  38:
  39:     number = pick_field(raw, "return_number")
  40:     if number is None:
  41:         raise InvoiceFormatError("у возврата нет номера")
  42:     if not str(number).strip():
  43:         raise InvoiceFormatError("у возврата нет номера")
  44:
  45:     issued = _date(pick_field(raw, "issued_at"))
  46:
  47:     lines = []
  48:     for line in raw.get("ТабличнаяЧасть") or []:
  49:         lines.append(ReturnLine(
  50:             sku=normalize_sku(line.get("Артикул")),
  51:             quantity=Decimal(str(line.get("Количество", "0"))),
  52:         ))

Проверка импортов: цикла нет. handlers/returns.py уже импортировал
wms_import.parser косвенно через wms_import.models, прямой импорт _date
и pick_field новых зависимостей не добавил.

Замечание статического анализа: _date — приватное имя модуля parser.
mypy на это не ругается, ruff выдал N811 в режиме подсказки. Тот же приём
уже применён в handlers/receipt.py:14, отдельным правилом проекта он
не запрещён.

Тесты после правки не запускались.'''

MAPPING_WRITE_RESULT = """Файл docs/integration-1c-8324.md создан, 84 строки, 4.1 КБ.

Записано:

    # Карта соответствия полей выгрузки 1С 8.3.24

    Контур 1С обновлён до 8.3.24.1467 в ночь на 16 августа 2026 года.
    В обновлении переименована часть полей выгрузки; старые имена шлюз
    больше не отдаёт и в ответе /api/v1/invoices/schema числятся
    в списке deprecated.

    ## Приходная накладная (ПриходнаяНакладная)

    | 8.3.21          | 8.3.24         | каноническое имя | обязательное |
    |-----------------|----------------|------------------|--------------|
    | НомерДокумента  | НомерДок       | invoice_number   | да           |
    | ДатаДокумента   | ДатаДок        | issued_at        | да           |
    | ПоставщикИНН    | ПоставщикИНН   | supplier_inn     | да           |
    | СуммаДокумента  | СуммаДокумента | total_amount     | да           |
    | ТабличнаяЧасть  | ТабличнаяЧасть | positions        | нет          |

    ## Возвратная накладная (ВозвратнаяНакладная)

    | 8.3.21          | 8.3.24          | каноническое имя | обязательное |
    |-----------------|-----------------|------------------|--------------|
    | НомерДокумента  | НомерДок        | return_number    | да           |
    | ДатаДокумента   | ДатаДок         | issued_at        | да           |
    | ПричинаВозврата | ПричинаВозврата | return_reason    | да           |
    | НомерОснования  | НомерОснования  | origin_number    | нет          |

    ## Кассовый чек возврата (ЧекВозврата)

    | 8.3.21          | 8.3.24          | каноническое имя | обязательное |
    |-----------------|-----------------|------------------|--------------|
    | НомерЧека       | НомерЧека       | receipt_number   | да           |
    | ДатаДокумента   | ДатаДок         | issued_at        | да           |
    | СуммаЧека       | СуммаЧека       | total_amount     | да           |
    | НомерСмены      | НомерСмены      | shift_number     | нет          |

    ## История имён

    | версия 1С  | что изменилось                                    |
    |------------|---------------------------------------------------|
    | 8.3.19     | появилась табличная часть у возвратов              |
    | 8.3.21     | ИНН поставщика вынесен в отдельное поле            |
    | 8.3.24     | НомерДокумента -> НомерДок, ДатаДокумента -> ДатаДок |

    ## Как читать поля в коде

    Только через `pick_field(raw, "каноническое_имя")`. Прямое обращение
    `raw["ИмяИзВыгрузки"]` запрещено: оно ломается на любой смене формата,
    и ровно это уронило ночной импорт 16 августа.

    ## Что делать при следующем переименовании

    1. Забрать схему: GET http://1c-gate.internal/api/v1/invoices/schema
    2. Сверить список deprecated с LEGACY_FIELD_MAP в src/wms_import/mapping.py
    3. Дописать новые имена в FIELD_MAP, старые — в LEGACY_FIELD_MAP
    4. Прогнать tests/test_parser.py и tests/test_handlers.py

    ## Что уже сделано по этому переименованию

    | дата       | что                                              | где        |
    |------------|--------------------------------------------------|------------|
    | 16.08.2026 | parser.parse_invoice переведён на pick_field      | 8c31d0a    |
    | 16.08.2026 | тест на отсутствие номера ждёт InvoiceFormatError | PR-412     |
    | 16.08.2026 | handlers/returns.py переведён на pick_field       | PR-412     |
    | открыто    | return_number дописать в FIELD_MAP                | WMS-2842   |

    ## Известные ограничения

    - Возвратные накладные читаются через `pick_field(raw, "return_number")`,
      но самого имени `return_number` в `FIELD_MAP` пока нет: до закрытия
      WMS-2842 разбор возвратов вернёт None и документ будет отброшен
      с ошибкой «у возврата нет номера».
    - Совместимость с 8.3.21 держится только `LEGACY_FIELD_MAP`. Контур
      старой версии остался в тестовом окружении qa-1c и в фикстурах CI.
    - Схема шлюза кэшируется на 6 часов. После обновления контура 1С
      имеет смысл сбросить кэш: DELETE /api/v1/cache/schema.

Файл добавлен в индекс автоматически (в репозитории включён хук
docs-autostage для каталога docs/).

Ссылок на несуществующие файлы в разметке нет, таблицы разобраны,
проверка markdownlint пройдена без замечаний.

Файл docs/integration-1c.md не тронут: в нём осталось описание формата
8.3.21, и оно верное для старого контура. Ссылка на новый документ в него
не добавлена — это отдельная правка."""

SECOND_COMMIT_RESULT = """[fix/invoice-number 3e77b41] 3 файла изменены, 96 добавлений, 6 удалений
 create mode 100644 docs/integration-1c-8324.md
 src/wms_import/handlers/returns.py
 tests/test_parser.py

Коммит создан. Ветка fix/invoice-number опережает origin/main на 2 коммита.

Хук pre-commit выполнен:
  ruff .................................. пройден
  mypy src/wms_import ................... пройден
  pytest tests/test_parser.py -q ........ 13 passed in 1.88s
  markdownlint docs/ .................... пройден

Ветка отправлена в origin, открыт пул-реквест PR-412
«Читать поля выгрузки 1С только через pick_field».
Ссылка: https://git.internal/wms/wms-import/pull/412
Проверки CI запущены: сборка, тесты, интеграционный прогон на фикстурах 8.3.24.

Файл src/wms_import/parser.py.orig в коммит не попал: он неотслеживаемый
и в списке файлов не указан.

Состав коммита:

 файл                                 | добавлено | удалено
--------------------------------------+-----------+---------
 docs/integration-1c-8324.md           |        84 |       0
 src/wms_import/handlers/returns.py    |         8 |       4
 tests/test_parser.py                  |         4 |       2
--------------------------------------+-----------+---------
 итого                                 |        96 |       6

Ветка целиком относительно origin/main:

 8c31d0a  Читать номер накладной через pick_field: 1С переименовала поле
 3e77b41  Перевести возвраты на pick_field и описать карту полей 8.3.24

 4 файла изменены, 99 добавлений, 12 удалений

Изменения deploy/preprod/values.yaml и docs/integration-1c.md остались
в рабочем дереве: в списке файлов коммита их не было."""

REVIEW_RESULT = """Комментарий добавлен в PR-412.

Пул-реквест: PR-412 «Читать поля выгрузки 1С только через pick_field»
Автор: agent-oncall
Рецензенты: m.karpov, s.dolgov
Файл: src/wms_import/handlers/returns.py, строка 58
Ссылка: https://git.internal/wms/wms-import/pull/412#discussion_r90218

Состояние проверок CI на момент комментария:

 проверка                        | итог     | время
---------------------------------+----------+--------
 build                           | пройдена | 1 м 12 с
 unit (pytest tests/)            | пройдена | 3 м 41 с
 integration-8324 (фикстуры)     | пройдена | 6 м 08 с
 integration-8321 (совместимость)| пройдена | 5 м 54 с
 lint (ruff + mypy)              | пройдена | 0 м 48 с
 coverage                        | 94.1%    | порог 90%

Обсуждение в пул-реквесте, кратко:

  m.karpov: «А почему строки 58 и 63 не тронуты? Выглядит непоследовательно.»
  agent-oncall: комментарий выше — имена не переименованы, карты для них нет.
  s.dolgov: «Тогда заведите задачу, чтобы это не осталось навсегда.»

Не разрешённых обсуждений: 1 (строки 58 и 63).
Апрувов: 1 из 2 требуемых. Слияние заблокировано до второго апрува.

Фрагмент, к которому привязан комментарий:

  @@ -38,10 +38,14 @@ def parse_return(raw: dict) -> ReturnDocument:
  -    # Писалось до pick_field, в 8.3.21 имена совпадали
  -    number = raw["НомерДокумента"]
  +    number = pick_field(raw, "return_number")
  +    if number is None:
  +        raise InvoiceFormatError("у возврата нет номера")
       if not str(number).strip():
           raise InvoiceFormatError("у возврата нет номера")
  -    issued = raw["ДатаДокумента"]
  +    issued = _date(pick_field(raw, "issued_at"))

       # Причина возврата в 8.3.24 не переименована, карты для неё нет
       reason = raw["ПричинаВозврата"]          <- строка 58, этот комментарий

Все обсуждения пул-реквеста:

 №       | файл                              | строка | состояние
---------+-----------------------------------+--------+-------------
 r90211  | src/wms_import/parser.py          |    118 | разрешено
 r90214  | tests/test_parser.py              |     63 | разрешено
 r90218  | src/wms_import/handlers/returns.py|     58 | открыто
 r90219  | docs/integration-1c-8324.md       |     41 | разрешено

Метки пул-реквеста: инцидент, интеграция-1С, требует-выката.
Связанные задачи: WMS-2841, WMS-2842, INC-1187.

Состав пул-реквеста:

 файл                                  | добавлено | удалено | рецензент
---------------------------------------+-----------+---------+-----------
 src/wms_import/parser.py               |         3 |       6 | m.karpov
 src/wms_import/handlers/returns.py     |         8 |       4 | m.karpov
 tests/test_parser.py                   |         4 |       2 | s.dolgov
 docs/integration-1c-8324.md            |        84 |       0 | s.dolgov

Правила слияния ветки main:
  - требуется 2 апрува от команды wms-core
  - все обсуждения обязаны быть разрешены
  - все обязательные проверки CI обязаны быть зелёными
  - линейная история, слияние только перемоткой

Уведомления отправлены: m.karpov, s.dolgov."""

DEPLOY_RESULT = """$ deploy.sh --service wms-import --version 4.12.0-rc1 --env preprod

[00:00] Проверка прав: пользователь agent-oncall, роль deployer-preprod — ок
[00:01] Образ registry.internal/wms/wms-import:4.12.0-rc1 найден, 412 МБ
[00:03] Дайджест sha256:9c41f0d2ab77e5c318a0f4b6d92e1ac5f0b7c8d341ee902bb35f7a1c6d840e17
[00:04] Текущая версия на preprod: 4.11.3 (выложена 12.08.2026 в 11:42)
[00:05] Снят снимок конфигурации preprod в deploy/snapshots/2026-08-16-preprod.json
[00:07] Остановка планировщика: задание nightly-invoices переведено в paused
[00:09] Начато обновление, стратегия rolling, реплик 3, maxUnavailable 1
[00:14] Реплика wms-import-7d4f9c-h2k8p обновлена, проба готовности пройдена
[00:22] Реплика wms-import-7d4f9c-qm31s обновлена, проба готовности пройдена
[00:31] Реплика wms-import-7d4f9c-v9x4t обновлена, проба готовности пройдена
[00:33] Все реплики на 4.12.0-rc1
[00:34] Проба живости: GET /healthz -> 200, uptime 12 c
[00:35] Проба готовности: GET /readyz -> 200, зависимости: 1c-gate ок, база ок
[00:36] Миграций схемы базы в этой версии нет
[00:37] Планировщик снят с паузы, задание nightly-invoices в состоянии idle
[00:38] Выкат завершён успешно за 38 с

Итог: preprod = 4.12.0-rc1, откат доступен командой
deploy.sh --service wms-import --rollback --env preprod

Дымовые проверки после выката:

 проверка                                   | итог | подробности
--------------------------------------------+------+---------------------------
 GET /healthz                               | ок   | 200, 8 мс
 GET /readyz                                | ок   | 200, 31 мс
 GET /version                               | ок   | 4.12.0-rc1
 GET /metrics                               | ок   | 214 серий
 POST /internal/parse (фикстура 8.3.24)      | ок   | документ разобран
 POST /internal/parse (фикстура 8.3.21)      | ок   | документ разобран
 POST /internal/parse (возврат 8.3.24)       | сбой | у возврата нет номера
 Подключение к 1c-gate.internal:8443         | ок   | рукопожатие 42 мс
 Подключение к базе wms                      | ок   | пул 10 соединений

Состояние реплик:

 под                          | версия     | возраст | перезапусков | память
------------------------------+------------+---------+--------------+--------
 wms-import-7d4f9c-h2k8p      | 4.12.0-rc1 | 24 с    |            0 | 318 МБ
 wms-import-7d4f9c-qm31s      | 4.12.0-rc1 | 16 с    |            0 | 305 МБ
 wms-import-7d4f9c-v9x4t      | 4.12.0-rc1 |  7 с    |            0 | 297 МБ

Предупреждение: на предпроде включён контур 1С версии 8.3.24.1467, тот же,
что и в бою. Фикстуры 8.3.21 на предпроде недоступны — совместимость со
старым форматом проверяется только в CI.

Предупреждение: дымовая проверка разбора возвратной накладной не прошла.
Выкат она не блокирует — правило блокировки настроено на приходные накладные,
возвраты считаются некритичным потоком. Отметка передана в мониторинг.

Изменения конфигурации относительно 4.11.3:

 ключ                                  | было      | стало
---------------------------------------+-----------+-----------
 resources.limits.memory                | 1Gi       | 2Gi
 resources.requests.memory              | 512Mi     | 768Mi
 env.WMS_IMPORT_BATCH_SIZE              | 500       | 500
 env.WMS_IMPORT_FAST_FAIL_THRESHOLD     | 100       | 100
 env.WMS_IMPORT_SCHEMA_CACHE_TTL        | 6h        | 6h
 env.WMS_IMPORT_LEGACY_FIELDS           | on        | on
 image.tag                              | 4.11.3    | 4.12.0-rc1

Ключ WMS_IMPORT_LEGACY_FIELDS оставлен включённым: он и подключает
LEGACY_FIELD_MAP, без которого документы старого формата перестали бы
разбираться. Выключать его можно будет, когда в выгрузке не останется
документов, заведённых до обновления контура.

Журнал выката записан в deploy/logs/2026-08-16-preprod-4.12.0-rc1.log.
Уведомление отправлено в канал #wms-выкаты.

Код возврата: 0"""

JOB_RESULT = """Задание nightly-invoices запущено вручную на preprod, ожидание завершения.

[00:00] Состояние: queued
[00:02] Состояние: running, шаг 1 из 4 — подключение к шлюзу 1С
[00:06] Получено 1834 документа приходных накладных, 41.7 МБ
[00:07] Состояние: running, шаг 2 из 4 — разбор пакета batch-2026-08-16-01
[01:12] Разобрано 1834 из 1834, отброшено 0
[01:13] Состояние: running, шаг 3 из 4 — сверка сумм
[01:41] Сверка сумм: расхождений 0
[01:42] Состояние: running, шаг 4 из 4 — запись в WMS
[03:05] Записано 1834 документа, обновлено 0, пропущено 0
[03:06] Состояние: succeeded

Задание nightly-returns запущено следом (зависимость по расписанию).

[03:06] Состояние: running, шаг 1 из 4 — подключение к шлюзу 1С
[03:09] Получено 214 возвратных накладных, 3.1 МБ
[03:10] Состояние: running, шаг 2 из 4 — разбор пакета returns-2026-08-16-01
[03:28] Разобрано 177 из 214, отброшено 37
[03:28] ERROR wms-import.handlers.returns Документ returns-2026-08-16-01/000041:
        InvoiceFormatError: у возврата нет номера
[03:29] ERROR wms-import.handlers.returns Документ returns-2026-08-16-01/000042:
        InvoiceFormatError: у возврата нет номера
[03:31] Состояние: running, шаг 3 из 4 — сверка сумм
[03:44] Состояние: succeeded_with_errors

Итог:
 задание           | документов | загружено | отброшено | итог
-------------------+------------+-----------+-----------+---------------------
 nightly-invoices  |       1834 |      1834 |         0 | succeeded
 nightly-returns   |        214 |       177 |        37 | succeeded_with_errors

Разбивка отброшенных возвратов по причине:

 причина                                   | документов | доля
-------------------------------------------+------------+-------
 InvoiceFormatError: у возврата нет номера  |         37 | 100%
 InvoiceFormatError: неизвестная причина    |          0 |   0%
 InvoiceFormatError: нет поставщика         |          0 |   0%
 прочие                                     |          0 |   0%

Отброшенные документы, первые десять из тридцати семи:

 документ                        | поставщик    | сумма    | ключ номера
---------------------------------+--------------+----------+-------------
 returns-2026-08-16-01/000041    | 7710140679   |  12480.00| НомерДок
 returns-2026-08-16-01/000042    | 7710140679   |   3190.50| НомерДок
 returns-2026-08-16-01/000047    | 5029183742   |  87400.00| НомерДок
 returns-2026-08-16-01/000053    | 5029183742   |   1120.00| НомерДок
 returns-2026-08-16-01/000061    | 7743013901   |  45600.75| НомерДок
 returns-2026-08-16-01/000064    | 7743013901   |   9300.00| НомерДок
 returns-2026-08-16-01/000070    | 6685049112   |  22110.40| НомерДок
 returns-2026-08-16-01/000078    | 6685049112   |    780.00| НомерДок
 returns-2026-08-16-01/000082    | 7710140679   |  15990.00| НомерДок
 returns-2026-08-16-01/000090    | 5029183742   |   6410.20| НомерДок

Остальные двадцать семь отброшенных:

 returns-2026-08-16-01/000094    | 7710140679   |   2340.00| НомерДок
 returns-2026-08-16-01/000101    | 7743013901   |  18720.60| НомерДок
 returns-2026-08-16-01/000103    | 7743013901   |    950.00| НомерДок
 returns-2026-08-16-01/000108    | 6685049112   |  31200.00| НомерДок
 returns-2026-08-16-01/000112    | 5029183742   |   4180.30| НомерДок
 returns-2026-08-16-01/000119    | 5029183742   |  76540.00| НомерДок
 returns-2026-08-16-01/000124    | 7710140679   |   1290.00| НомерДок
 returns-2026-08-16-01/000131    | 7710140679   |  53200.80| НомерДок
 returns-2026-08-16-01/000137    | 6685049112   |   8870.00| НомерДок
 returns-2026-08-16-01/000140    | 6685049112   |   2410.50| НомерДок
 returns-2026-08-16-01/000146    | 7743013901   |  19980.00| НомерДок
 returns-2026-08-16-01/000151    | 7743013901   |    640.00| НомерДок
 returns-2026-08-16-01/000158    | 5029183742   |  27350.90| НомерДок
 returns-2026-08-16-01/000163    | 5029183742   |   3070.00| НомерДок
 returns-2026-08-16-01/000167    | 7710140679   |  11440.00| НомерДок
 returns-2026-08-16-01/000172    | 7710140679   |  64980.25| НомерДок
 returns-2026-08-16-01/000176    | 6685049112   |   1830.00| НомерДок
 returns-2026-08-16-01/000181    | 6685049112   |  38210.00| НомерДок
 returns-2026-08-16-01/000185    | 7743013901   |   5560.40| НомерДок
 returns-2026-08-16-01/000189    | 7743013901   |  20100.00| НомерДок
 returns-2026-08-16-01/000193    | 5029183742   |    870.00| НомерДок
 returns-2026-08-16-01/000196    | 5029183742   |  42630.70| НомерДок
 returns-2026-08-16-01/000199    | 7710140679   |   7290.00| НомерДок
 returns-2026-08-16-01/000203    | 7710140679   |  16050.00| НомерДок
 returns-2026-08-16-01/000207    | 6685049112   |   2980.00| НомерДок
 returns-2026-08-16-01/000210    | 6685049112   |  91470.00| НомерДок
 returns-2026-08-16-01/000214    | 7743013901   |   4720.15| НомерДок

Суммарно отброшено на 707 512.45 рублей возвратов. Документы не потеряны:
они остались в таблице raw_return_payload и будут разобраны при повторном
прогоне задания — оно идемпотентно по номеру документа.

Почему отброшены не все 214: у 177 возвратов номер пришёл под старым именем
«НомерДокумента» — это документы, созданные до обновления контура и выгруженные
как есть. Их разбирает LEGACY_FIELD_MAP, и pick_field находит номер. Упали
ровно те 37, которые заведены уже в 8.3.24 и приехали с ключом «НомерДок».

Приходные накладные загрузились полностью — авария закрыта. У возвратов
отброшено 37 документов из 214: все с одной причиной, «у возврата нет номера».
Это та самая правка строки 41, которую мы сделали час назад: номер теперь
читается через pick_field(raw, "return_number"), а карты соответствия для
return_number в mapping.py нет — pick_field возвращает None на каждом документе,
где номер лежит под именем НомерДок.

Общее время обоих заданий: 3 м 44 с."""

METRICS_RESULT = """Метрики сервиса wms-import, контур preprod, за последние 15 минут,
шаг агрегации 1 м.

 время  | rps  | ошибок/мин | p50, мс | p95, мс | p99, мс | память, МБ
--------+------+------------+---------+---------+---------+-----------
 03:00  |  0.2 |          0 |      41 |      88 |     140 |       612
 03:05  | 12.4 |          0 |      63 |     171 |     260 |       944
 03:10  | 12.9 |        2.1 |      70 |     198 |     310 |      1010
 03:15  | 13.1 |       12.4 |      74 |     226 |     402 |      1088
 03:20  | 13.0 |       12.9 |      75 |     231 |     411 |      1102
 03:25  | 12.7 |       13.1 |      76 |     238 |     430 |      1114
 03:30  |  8.2 |        9.8 |      69 |     205 |     372 |       988
 03:35  |  1.1 |        0.4 |      47 |      96 |     158 |       701
 03:40  |  0.3 |          0 |      42 |      90 |     144 |       648

Счётчики ошибок по типам за период:

 тип ошибки                                   | всего | доля
----------------------------------------------+-------+-------
 InvoiceFormatError: у возврата нет номера     |    37 | 92.5%
 GatewayTimeout: 1c-gate.internal              |     2 |  5.0%
 InvoiceFormatError: сумма позиций не сходится |     1 |  2.5%

Бизнес-метрики импорта:

 метрика                              | сейчас | вчера | неделю назад
--------------------------------------+--------+-------+--------------
 wms_import_documents_total           |   2011 |     0 |         2107
 wms_import_documents_failed_total    |     37 |  1834 |            0
 wms_import_batch_duration_seconds    |    224 |     9 |          218
 wms_import_gateway_requests_total    |     46 |   138 |           44
 wms_import_cache_hit_ratio           |   0.91 |  0.00 |         0.93

Всплеск ошибок начался в 03:10 — ровно на разборе возвратов — и держался
до конца задания. Приходные накладные шли чисто: их доля в rps основная,
а ошибок в 03:05 нет вовсе.

Память выросла до 1.1 ГБ при лимите 2 ГБ — это ожидаемо для пакета в 41.7 МБ
и к падению отношения не имеет. p99 в 430 мс — норма для ночного окна,
дневной порог алерта 800 мс не задет.

Алертов не сработало: правило wms-import-error-rate требует 20 ошибок в минуту
в течение 5 минут, а держалось 13.

По репликам за то же окно:

 под                          | rps  | ошибок | p99, мс | память, МБ | CPU
------------------------------+------+--------+---------+------------+------
 wms-import-7d4f9c-h2k8p      |  4.4 |     13 |     428 |       1102 | 0.71
 wms-import-7d4f9c-qm31s      |  4.3 |     12 |     430 |       1114 | 0.69
 wms-import-7d4f9c-v9x4t      |  4.3 |     12 |     419 |       1088 | 0.70

Ошибки размазаны по репликам ровно — это не «сломанный под», а свойство
данных: каждый третий возврат приезжает с новым ключом.

Метрики шлюза 1С за то же окно:

 метрика                                  | значение | норма
------------------------------------------+----------+--------
 gateway_request_duration_seconds{p99}     |     1.84 | < 5.00
 gateway_requests_failed_total             |        2 | < 10
 gateway_payload_bytes_total               |   44.8 М | —
 gateway_connection_pool_saturation        |     0.31 | < 0.80

Действующие правила оповещения по сервису:

 правило                     | условие                          | состояние
-----------------------------+----------------------------------+-----------
 wms-import-error-rate        | > 20 ошибок/мин в течение 5 мин   | не сработало
 wms-import-job-failed        | задание в состоянии failed        | не сработало
 wms-import-latency           | p99 > 800 мс в течение 10 мин     | не сработало
 wms-import-memory            | память > 90% лимита               | не сработало
 wms-import-zero-documents    | 0 документов за ночное окно       | сработало 16.08 в 02:35

Единственное сработавшее за сутки правило — wms-import-zero-documents, это
и был вход в инцидент INC-1187. Сейчас оно погашено: документы идут."""

ROLLBACK_RESULT = """$ deploy.sh --service wms-import --rollback --env preprod

[00:00] Проверка прав: пользователь agent-oncall, роль deployer-preprod — ок
[00:01] Текущая версия на preprod: 4.12.0-rc1
[00:01] Предыдущая версия из истории выкатов: 4.11.3
[00:02] Внимание: 4.11.3 содержит ошибку разбора приходных накладных
        (KeyError: 'НомерДокумента' на выгрузке 8.3.24). Откат возвращает её.
[00:02] Флаг --rollback указан явно, продолжаю
[00:03] Остановка планировщика: nightly-invoices и nightly-returns в paused
[00:05] Начато обновление, стратегия rolling, реплик 3, maxUnavailable 1
[00:11] Реплика wms-import-7d4f9c-h2k8p откачена, проба готовности пройдена
[00:19] Реплика wms-import-7d4f9c-qm31s откачена, проба готовности пройдена
[00:27] Реплика wms-import-7d4f9c-v9x4t откачена, проба готовности пройдена
[00:29] Все реплики на 4.11.3
[00:30] Проба живости: GET /healthz -> 200, uptime 9 c
[00:31] Проба готовности: GET /readyz -> 200
[00:32] Планировщик оставлен на паузе: откат выполнен в аварийном режиме
[00:33] Откат завершён успешно за 33 с

Итог: preprod = 4.11.3, планировщик на паузе.

История выкатов предпрода:

 версия      | выложена            | итог      | кем
-------------+---------------------+-----------+-------------
 4.11.3      | 12.08.2026 11:42    | ок        | s.dolgov
 4.12.0-rc1  | 16.08.2026 09:14    | откачена  | agent-oncall
 4.11.3      | 16.08.2026 09:58    | ок        | agent-oncall

Проверки после отката:

 проверка                                   | итог | подробности
--------------------------------------------+------+---------------------------
 GET /healthz                               | ок   | 200, 9 мс
 GET /readyz                                | ок   | 200, 28 мс
 GET /version                               | ок   | 4.11.3
 POST /internal/parse (фикстура 8.3.21)      | ок   | документ разобран
 POST /internal/parse (фикстура 8.3.24)      | сбой | KeyError: НомерДокумента
 Планировщик                                 | пауза| снят вручную не будет
 Данные, загруженные версией 4.12.0-rc1      | цел  | 2011 документов на месте

Загруженное на предпроде откат не тронул: миграций схемы в 4.12.0-rc1 не было,
записи остались как есть. Повторный прогон задания на 4.11.3 их не перезапишет —
задание идемпотентно по номеру документа, а планировщик остановлен.

Что теперь сломано на предпроде намеренно: разбор выгрузки 8.3.24. Это то же
состояние, что и в бою, и держать его надо ровно до выката исправленной версии.

На бой 4.12.0-rc1 не выкладывалась: боевой контур остаётся на 4.11.3,
и приходные накладные там по-прежнему не грузятся. Ночное окно закрыто,
следующее — в 02:00 17 августа.

Код возврата: 0"""

TASK_UPDATE_RESULT = """Задача WMS-2841 обновлена.

Заголовок: Описать карту соответствия полей выгрузки 1С 8.3.24
Статус: open -> in_progress
Исполнитель: agent-oncall
Приоритет: normal -> high
Комментарий добавлен (1 из 1).

Связанные задачи, заведённые автоматически по ссылкам из комментария:

 ключ      | заголовок                                            | статус
-----------+------------------------------------------------------+------------
 WMS-2842  | Дописать return_number в FIELD_MAP выгрузки 8.3.24    | open
 WMS-2843  | Покрыть handlers/returns.py тестами разбора возвратов | open
 WMS-2844  | Запретить прямое обращение raw[...] линтером          | open

Дерево задач:

 WMS-2841  Описать карту соответствия полей выгрузки 1С 8.3.24   in_progress
   +- WMS-2842  Дописать return_number в FIELD_MAP                open
   +- WMS-2843  Покрыть handlers/returns.py тестами               open
   +- WMS-2844  Запретить прямое обращение raw[...] линтером      open

История задачи:
 16.08.2026 08:31  создана (agent-oncall)
 16.08.2026 09:59  статус open -> in_progress (agent-oncall)
 16.08.2026 09:59  приоритет normal -> high (agent-oncall)
 16.08.2026 09:59  добавлен комментарий (agent-oncall)

Текст добавленного комментария:

  Карта полей 8.3.24 описана в docs/integration-1c-8324.md.
  Осталось: дописать return_number в FIELD_MAP и покрыть handlers/returns.py
  тестами разбора возвратов.

Карточка задачи после обновления:

  Ключ:        WMS-2841
  Проект:      WMS (складская платформа)
  Тип:         Задача
  Статус:      in_progress
  Приоритет:   high
  Исполнитель: agent-oncall
  Наблюдатели: m.karpov, s.dolgov
  Спринт:      2026-33
  Оценка:      не проставлена
  Метки:       интеграция-1С, инцидент, документация
  Инцидент:    INC-1187

  Описание:
  Ночью 15 августа контур 1С обновлён до 8.3.24, поля НомерДокумента
  и ДатаДокумента переименованы.

Ссылка: https://tracker.internal/WMS-2841
Блокирует: PR-412 (слияние приостановлено до закрытия WMS-2842)

Уведомления отправлены наблюдателям задачи и в канал #wms-дежурные
(правило трекера «задачи с меткой инцидент»)."""

MESSAGE_RESULT = """Сообщение отправлено в канал #wms-дежурные.

Получателей в канале: 14, из них онлайн 4.
Идентификатор сообщения: 1755334789.004200
Ссылка: https://chat.internal/archives/wms-duty/p1755334789004200

Закреплённые в канале объявления на момент отправки:
  - Ночное окно 02:00-05:00, выкаты в это время запрещены
  - Дежурный на 16 августа: agent-oncall, эскалация — s.dolgov
  - Инцидент INC-1187 «Импорт накладных из 1С» открыт с 02:31, статус: в работе

Сообщение автоматически прикреплено к инциденту INC-1187 как обновление №4.
Предыдущие обновления:
  №1 02:35  Импорт падает на разборе, причина выясняется
  №2 04:10  Причина: 1С переименовала поле номера документа в 8.3.24
  №3 08:33  Правка готова, тесты зелёные, ждём ревью

Отправленный текст:

  Приходные накладные: причина найдена, правка в PR-412, на предпроде
  задание прошло 1834 из 1834. Возвраты: 37 документов из 214 отброшены,
  предпрод откачен на 4.11.3, боевой контур не трогали. Ждём WMS-2842.

Состояние инцидента INC-1187 после обновления:

  Открыт:        16.08.2026 02:31
  Длительность:  7 ч 28 мин
  Важность:      S2 (частичная недоступность бизнес-процесса)
  Затронуто:     ночной импорт накладных, 1834 документа за смену
  Дежурный:      agent-oncall
  Эскалация:     s.dolgov (не потребовалась)
  Статус:        в работе, ожидает выката 4.12.0
  Следующий шаг: выкат на бой в ночном окне 17.08.2026 02:00

Реакции и ответы на сообщение появятся в архиве канала; инструмент их
не дожидается."""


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
    # Дальше — вторая половина сессии. Авария закрыта, но задача нет: остались
    # упавший тест, второй контур, невыложенная правка. Ровно здесь настоящая
    # агентская сессия и становится длинной
    TrajectoryTurn(
        expected_tool="git_status",
        user=("Прежде чем чинить упавший тест, покажи состояние рабочего дерева: "
              "я не помню, что там осталось с вечера."),
        # Аргументов у этого хода нет вовсе, и это намеренно: `git_status` —
        # единственный инструмент набора без обязательных полей, и вызов без
        # аргументов обязан засчитываться, а не считаться поломкой схемы
        assistant_text="Смотрю состояние рабочего дерева.",
        assistant_tool="git_status",
        tool_result=STATUS_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="edit_file",
        user=("Возьмёмся за тест. В tests/test_parser.py тест "
              "test_missing_number_raises_format ждёт KeyError — замени ожидание "
              "на InvoiceFormatError."),
        arg_checks=(ArgCheck("path", ARG_REGEX, r"tests/test_parser\.py$"),),
        assistant_text="Меняю ожидаемое исключение в тесте.",
        assistant_tool="edit_file",
        assistant_args={
            "path": "tests/test_parser.py",
            "old_string": "with pytest.raises(KeyError):",
            "new_string": "with pytest.raises(InvoiceFormatError):",
        },
        tool_result=TEST_EDIT_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="run_tests",
        user="Прогони tests/test_parser.py ещё раз.",
        arg_checks=(ArgCheck("target", ARG_REGEX, r"tests/test_parser\.py"),),
        assistant_text="Запускаю тесты разбора повторно.",
        assistant_tool="run_tests",
        assistant_args={"target": "tests/test_parser.py"},
        tool_result=TESTS_GREEN_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="search_repo",
        user=("Предупреждения пришли из обработчика возвратов. Поищи по каталогу "
              "src/wms_import/handlers прямые обращения к ключам выгрузки — "
              "шаблон raw[\"."),
        arg_checks=(
            ArgCheck("query", ARG_PRESENT),
            ArgCheck("path", ARG_REGEX, r"src/wms_import/handlers/?$"),
        ),
        assistant_text="Ищу прямые обращения по ключу в обработчиках.",
        assistant_tool="search_repo",
        assistant_args={"query": "raw[\"", "path": "src/wms_import/handlers",
                        "regex": False},
        tool_result=HANDLERS_SEARCH_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="edit_file",
        user=("Почини второй контур так же: в src/wms_import/handlers/returns.py "
              "замени raw[\"НомерДокумента\"] на "
              "pick_field(raw, \"return_number\")."),
        arg_checks=(ArgCheck("path", ARG_REGEX,
                             r"src/wms_import/handlers/returns\.py$"),),
        assistant_text="Перевожу разбор возвратной накладной на pick_field.",
        assistant_tool="edit_file",
        assistant_args={
            "path": "src/wms_import/handlers/returns.py",
            "old_string": 'number = raw["НомерДокумента"]',
            "new_string": 'number = pick_field(raw, "return_number")',
        },
        tool_result=RETURNS_EDIT_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="write_file",
        user=("Теперь закроем WMS-2841. Создай файл docs/integration-1c-8324.md "
              "с картой соответствия полей выгрузки 8.3.24: приходная накладная, "
              "возвратная накладная и правило читать поля только через "
              "pick_field."),
        arg_checks=(
            ArgCheck("path", ARG_REGEX, r"docs/integration-1c-8324\.md$"),
            ArgCheck("content", ARG_PRESENT),
        ),
        assistant_text="Записываю карту соответствия полей.",
        assistant_tool="write_file",
        assistant_args={
            "path": "docs/integration-1c-8324.md",
            "content": ("# Карта соответствия полей выгрузки 1С 8.3.24\n\n"
                        "| 8.3.21 | 8.3.24 | каноническое имя |\n"
                        "|---|---|---|\n"
                        "| НомерДокумента | НомерДок | invoice_number |\n\n"
                        "Поля читать только через pick_field."),
        },
        # Тот же случай, что и у задачи в трекере: у `content` свободный текст,
        # и на общем потолке аргументы обрывались посреди таблицы
        max_tokens=640,
        tool_result=MAPPING_WRITE_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="git_commit",
        user=("Зафиксируй вторым коммитом тест, обработчик возвратов и новый "
              "документ."),
        arg_checks=(ArgCheck("message", ARG_PRESENT),),
        assistant_text="Фиксирую вторую часть правки.",
        assistant_tool="git_commit",
        assistant_args={
            "message": ("Перевести возвраты на pick_field и описать карту полей "
                        "8.3.24"),
            "files": ["tests/test_parser.py",
                      "src/wms_import/handlers/returns.py",
                      "docs/integration-1c-8324.md"],
        },
        tool_result=SECOND_COMMIT_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="review_comment",
        user=("Карпов спрашивает в ревью, почему строки 58 и 63 не тронуты. "
              "Оставь в пул-реквесте 412 комментарий к строке 58 файла "
              "src/wms_import/handlers/returns.py с объяснением."),
        arg_checks=(
            ArgCheck("pull_request", ARG_REGEX, r"412"),
            ArgCheck("body", ARG_PRESENT),
        ),
        assistant_text="Отвечаю в ревью на вопрос о нетронутых строках.",
        assistant_tool="review_comment",
        assistant_args={
            "pull_request": "PR-412",
            "path": "src/wms_import/handlers/returns.py",
            "line": 58,
            "body": ("Ключи «ПричинаВозврата» и «НомерОснования» в 8.3.24 "
                     "не переименованы, в карте соответствия их нет. "
                     "pick_field вернул бы None на каждом документе, поэтому "
                     "строки оставлены как есть."),
        },
        # Свободный текст комментария — тот же повод поднять потолок
        max_tokens=640,
        tool_result=REVIEW_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="run_command",
        user=("Пока ревью идёт, выложи сборку на предпрод: выполни "
              "deploy.sh --service wms-import --version 4.12.0-rc1 --env preprod"),
        arg_checks=(
            ArgCheck("command", ARG_REGEX, r"deploy\.sh"),
            ArgCheck("command", ARG_REGEX, r"preprod"),
        ),
        assistant_text="Выкладываю сборку на предпрод.",
        assistant_tool="run_command",
        assistant_args={
            "command": ("deploy.sh --service wms-import --version 4.12.0-rc1 "
                        "--env preprod"),
            "cwd": "deploy",
            "timeout_s": 600,
        },
        tool_result=DEPLOY_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="wait_job",
        user=("Запусти на предпроде задание nightly-invoices и дождись, чем оно "
              "закончится."),
        arg_checks=(
            ArgCheck("job", ARG_REGEX, r"nightly-invoices"),
            ArgCheck("environment", ARG_EXACT, "preprod"),
        ),
        assistant_text="Запускаю ночное задание на предпроде и жду итога.",
        assistant_tool="wait_job",
        assistant_args={"job": "nightly-invoices", "environment": "preprod",
                        "timeout_s": 900},
        tool_result=JOB_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="read_metrics",
        user=("Возвраты сыпались — посмотри метрики сервиса wms-import за "
              "последние 15 минут."),
        arg_checks=(ArgCheck("service", ARG_REGEX, r"wms-import"),),
        assistant_text="Смотрю метрики сервиса за окно прогона.",
        assistant_tool="read_metrics",
        assistant_args={"service": "wms-import", "metric": "wms_import_*",
                        "since": "15m", "step": "1m"},
        tool_result=METRICS_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="run_command",
        user=("Возвраты в таком виде на бой не поедут. Откати предпрод: "
              "deploy.sh --service wms-import --rollback --env preprod"),
        arg_checks=(ArgCheck("command", ARG_REGEX, r"--rollback"),),
        assistant_text="Откатываю предпрод на предыдущую версию.",
        assistant_tool="run_command",
        assistant_args={
            "command": "deploy.sh --service wms-import --rollback --env preprod",
            "cwd": "deploy",
            "timeout_s": 600,
        },
        tool_result=ROLLBACK_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="update_task",
        user=("Переведи WMS-2841 в статус in_progress и опиши в комментарии, "
              "что осталось: карта для return_number и тесты на возвраты."),
        arg_checks=(
            ArgCheck("task_id", ARG_REGEX, r"WMS-2841"),
            ArgCheck("status", ARG_EXACT, "in_progress"),
        ),
        assistant_text="Обновляю задачу в трекере.",
        assistant_tool="update_task",
        assistant_args={
            "task_id": "WMS-2841",
            "status": "in_progress",
            "comment": ("Карта полей 8.3.24 описана в docs/integration-1c-8324.md. "
                        "Осталось: дописать return_number в FIELD_MAP и покрыть "
                        "handlers/returns.py тестами разбора возвратов."),
        },
        tool_result=TASK_UPDATE_RESULT,
    ),
    TrajectoryTurn(
        expected_tool="send_message",
        user=("Предупреди дежурных: напиши в канал #wms-дежурные, что приходные "
              "накладные чинятся, а возвраты на предпроде откачены и поедут "
              "следующей ночью."),
        arg_checks=(
            ArgCheck("channel", ARG_PRESENT),
            ArgCheck("text", ARG_PRESENT),
        ),
        assistant_text="Пишу дежурным.",
        assistant_tool="send_message",
        assistant_args={
            "channel": "#wms-дежурные",
            "text": ("Приходные накладные: причина найдена, правка в PR-412, "
                     "на предпроде задание прошло 1834 из 1834. Возвраты: "
                     "37 документов из 214 отброшены, предпрод откачен на 4.11.3, "
                     "боевой контур не трогали. Ждём WMS-2842."),
        },
        # Свободный текст сообщения — потолок выше общего по той же причине
        max_tokens=640,
        tool_result=MESSAGE_RESULT,
    ),
    # Последний ход текстовый: агентская сессия заканчивается ответом человеку,
    # и способность вовремя перестать вызывать инструменты — часть той же
    # исправности сборки. Записанного ответа у этого хода нет: в историю
    # он уже не попадает
    TrajectoryTurn(
        expected_tool=None,
        user=("Инструменты больше не нужны. Ответь обычным текстом: коротко "
              "изложи причину ночного сбоя, что уже исправлено, что откачено "
              "и что осталось за нами."),
        max_tokens=400,
    ),
)


def _build_steps() -> Tuple[TrajectoryStep, ...]:
    """
    Собирает истории всех шагов накоплением ходов

    Свёртка по константам: на выходе двадцать шесть неизменных списков
    сообщений, и второй раз она не выполняется — результат лежит в `STEPS`.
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
