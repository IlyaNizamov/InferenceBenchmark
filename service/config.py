"""
Схема конфига прогона и настройки сервиса: всё, что не знает про HTTP

Всё, что приходит снаружи, проходит здесь. Правило простое: в конфиг
попадают только идентификаторы тестов из реестра и числа с границами.
Ни путей, ни команд, ни адресов — адрес движка задаётся при запуске
сервиса и клиентом не переопределяется. Иначе сервис превратился бы
в прокси, которым можно ходить по внутренней сети чужими руками.

Здесь же — настройки запуска, память о том, что движок рассказал о модели,
и тело ответа `/health`. Место выбрано не по смыслу «разное», а по одному
признаку: ничего из этого не должно ходить в сеть из обработчика запроса.

Модуль намеренно не знает про FastAPI: ту же схему проверяет самопроверка
`scripts/check_service_math.py`, которой зависимости сервиса не нужны.
"""

import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.context import MODE_LOCAL, RunConfig
from core.registry import METHODOLOGY_VERSION, TESTS
from version import __version__

logger = logging.getLogger(__name__)

# Тесты, которые можно выбрать снаружи. Реестр — единственный источник
# этого списка: тест без своего запуска (префилл) считается внутри соседнего,
# и включать его отдельно нельзя
SELECTABLE_TESTS: List[str] = [spec.id for spec in TESTS if spec.selectable]

# Имя модели уезжает в тело запроса к движку и больше никуда. Разрешены
# только символы, из которых состоят имена моделей у vLLM, Ollama
# и llama.cpp; всё остальное — повод отказать, а не почистить строку
MODEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,199}$")

# Идентификатор прогона попадает в анти-кэш-маркеры промптов и в имя
# задания. Тот же принцип: узкий алфавит вместо экранирования
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def check_model_name(value: str) -> str:
    """
    Проверяет имя модели и объясняет отказ по-русски

    Отдельно от регулярного выражения проверяется `..`: имя вида
    `models/../../etc/passwd` алфавиту удовлетворяет, а быть именем модели
    не должно. Сервис ничего не открывает по этому имени, но правило
    «наружу уходит только то, что мы понимаем» дешевле держать здесь,
    чем вспоминать при следующей правке.
    """
    value = (value or "").strip()
    if not value:
        raise ValueError("имя модели пустое")
    if ".." in value or value.startswith("/") or "\\" in value:
        raise ValueError(
            "имя модели похоже на путь: сервис принимает имя модели у движка, "
            "а не файл"
        )
    if not MODEL_PATTERN.match(value):
        raise ValueError(
            "в имени модели есть символы, которых у имён моделей не бывает: "
            "разрешены буквы, цифры и «. _ : / @ -»"
        )
    return value


def normalize_tests(value: List[str]) -> List[str]:
    """
    Проверяет идентификаторы тестов и раскладывает их в порядке реестра

    Отдельной функцией, потому что тот же список приходит и в теле обычного
    прогона, и в теле перебора конфигураций. Две копии проверки разошлись бы
    ровно тогда, когда в реестре появится новый тест.
    """
    unknown = [test_id for test_id in value if test_id not in SELECTABLE_TESTS]
    if unknown:
        raise ValueError(
            "неизвестные тесты: " + ", ".join(sorted(unknown))
            + ". Допустимы: " + ", ".join(SELECTABLE_TESTS)
        )
    asked = set(value)
    return [test_id for test_id in SELECTABLE_TESTS if test_id in asked]


class RunRequest(BaseModel):
    """
    Тело `POST /run`

    `extra="forbid"` здесь не педантизм: незнакомое поле означает, что клиент
    рассчитывает на поведение, которого у сервиса нет. Молча его проглотить —
    значит отдать замер, сделанный не по тому конфигу, о котором просили.
    """

    model_config = ConfigDict(extra="forbid")

    # Какие тесты гонять. Порядок в запросе значения не имеет: прогон идёт
    # в порядке реестра, иначе движок встретит запросы с другим состоянием
    # кэша, и числа разойдутся
    tests: List[str] = Field(min_length=1)
    # Замеров в блоках TTFT
    runs: int = Field(default=3, ge=1, le=10)
    # Одновременных запросов в параллельных тестах
    parallel: int = Field(default=10, ge=1, le=64)
    # Потолок длины ответа в блоке длинной генерации
    long_tokens: int = Field(default=300, ge=32, le=4096)
    # Бюджет времени на тест длины контекста, секунды
    context_budget_s: int = Field(default=20 * 60, ge=60, le=3 * 3600)
    # Заявленный потолок контекста: с ним сверяется прочитанный у движка.
    # Ради этой сверки и написан `core.environment`
    expected_context: Optional[int] = Field(default=None, ge=512, le=4_000_000)
    # Идентификатор прогона. Тот же идентификатор повторяет прогон байт
    # в байт — из него собираются анти-кэш-маркеры промптов
    run_id: Optional[str] = None
    # Имя модели, если на сервере их несколько. Пусто — берётся то, с которым
    # запущен сервис
    model: Optional[str] = None

    @field_validator("tests")
    @classmethod
    def _known_tests(cls, value: List[str]) -> List[str]:
        """Идентификаторы тестов — только из реестра, в порядке реестра"""
        return normalize_tests(value)

    @field_validator("run_id")
    @classmethod
    def _valid_run_id(cls, value: Optional[str]) -> Optional[str]:
        """Идентификатор прогона узким алфавитом"""
        if value is None:
            return None
        value = value.strip()
        if not RUN_ID_PATTERN.match(value):
            raise ValueError(
                "идентификатор прогона: буквы, цифры и «. _ -», не длиннее "
                "64 символов"
            )
        return value

    @field_validator("model")
    @classmethod
    def _valid_model(cls, value: Optional[str]) -> Optional[str]:
        """Имя модели по узкому алфавиту"""
        if value is None:
            return None
        return check_model_name(value)


@dataclass
class ServiceSettings:
    """
    Настройки самого сервиса: их задаёт тот, кто его запустил, а не клиент

    Адрес движка здесь не случайно. Если бы его присылал клиент, сервис стал
    бы средством ходить по внутренней сети сервера от его имени — и всё это
    ради поля, которое на GPU-сервере всегда одно и то же.
    """

    engine_url: str
    model: str
    # Имя модели, которое назвал сам движок при старте сервиса. От `model`
    # оно отличается тем, что `model` — это то, о чём сервис просит движок
    # (её задают ключом `--model`), а здесь — то, что движок держит на самом
    # деле. Пустая строка означает «движок не назвал»: подставлять сюда
    # настройку нельзя, иначе факт станет неотличим от ручного ввода
    engine_model: str = ""
    # Квантование, снятое с движка при старте сервиса. Руками оно не задаётся
    # вовсе: это факт, а не настройка, и пустая строка означает «движок
    # не сказал», а не «модель без квантования»
    quantization: str = ""
    inference: str = "llama.cpp"
    api_key: str = "local"
    host: str = "0.0.0.0"
    port: int = 8712
    token: str = ""
    # Разрешён ли перебор конфигураций. Флаг выставляет человек на сервере
    # осознанно: с ним сервис получает право останавливать и запускать
    # процесс движка, а это уже удалённое выполнение кода. Без флага
    # эндпоинты перебора не регистрируются вовсе
    allow_engine_control: bool = False
    # Путь к белому списку конфигураций на самой машине сервиса. По сети
    # приходит только идентификатор из этого файла
    engine_configs: str = ""
    # Файл, в который пишет лог движок, поднятый не сервисом. Задаётся ключом
    # `--engine-log-file` и означает ровно одно: сервису разрешено этот файл
    # читать. Пути по сети сервис не принимает ни здесь, ни где-либо ещё, а без
    # настройки чтение лога чужого движка невозможно — не запрещено, а нечем
    engine_log_file: str = ""
    # Сколько строк такого лога держать в памяти. У движка, поднятого сервисом,
    # то же число берётся из белого списка (`log_lines`), а здесь белого списка
    # может не быть вовсе
    engine_log_lines: int = 2000
    # Мерить ли пропускную способность ОЗУ при старте. Замер идёт один раз,
    # его результат попадает в каждый прогон: память за время работы сервиса
    # не меняется, а гонять его перед каждым замером означало бы нагружать
    # машину ровно тогда, когда на ней меряют движок
    memory_bench: bool = True


# Как часто повторять попытку снять факты о модели, если движок при старте
# промолчал. Спрашивать его на каждый `/health` незачем — `/health` дёргают
# часто, — но и запоминать неудачу навсегда нельзя: движок поднимается
# минутами и сервис обязан это заметить сам
FACTS_RETRY_S = 60.0


class ModelFacts:
    """
    Модель и квантование, снятые с движка: память, а не запрос

    Спрашивать их у движка прямо в обработчике `/health` нельзя.
    `read_model_facts` перебирает три источника подряд — `/props`,
    `/v1/models`, `/api/show`, — и у каждого свой таймаут в десяток секунд.
    На движке, который соединение принял, но отвечать перестал, это
    складывается почти в полминуты внутри одного `/health`. Клиент к тому
    моменту уже отваливается по своему таймауту, и человек видит мёртвым
    сервис, хотя мёртв движок. Проверкой порта такое не ловится: порт-то
    открыт, молчит именно HTTP.

    Поэтому здесь только чтение из памяти. Кладёт туда факты старт сервиса —
    он и так спрашивает движок, чтобы узнать имя модели, — и обновляет `/env`,
    куда человек идёт сам и подождать готов. Если при старте движок промолчал,
    факты добирает фоновый поток, не чаще раза в `retry_s`: ответ обработчика
    он не задерживает, а на следующий запрос значение уже может быть готово.
    """

    def __init__(self, model: str = "", quantization: str = "",
                 reader: Optional[Callable[[], Dict[str, str]]] = None,
                 retry_s: float = FACTS_RETRY_S):
        """
        Args:
            model: имя модели, названное движком при старте сервиса
            quantization: снятое там же квантование
            reader: чем добирать факты, если при старте движок промолчал.
                Передаётся снаружи: этот модуль про сеть не знает, а без
                читателя объект просто помнит то, что ему дали
            retry_s: не чаще раза в столько секунд повторять попытку
        """
        self._facts: Dict[str, str] = {}
        self._reader = reader
        self._retry_s = retry_s
        self._lock = threading.Lock()
        self._asked_at: Optional[float] = None
        self._busy = False
        self.remember(model, quantization)

    @property
    def known(self) -> bool:
        """Назвал ли движок хоть что-то о модели"""
        with self._lock:
            return bool(self._facts)

    @property
    def refreshing(self) -> bool:
        """Идёт ли прямо сейчас фоновая попытка спросить движок"""
        with self._lock:
            return self._busy

    def remember(self, model: str = "", quantization: str = ""):
        """
        Запоминает то, что движок уже назвал

        Пустое значение известное не затирает: молчание движка на втором
        запросе не отменяет того, что он сказал на первом.
        """
        with self._lock:
            for key, value in (("model", model), ("quantization", quantization)):
                if value:
                    self._facts[key] = value

    def snapshot(self) -> Dict[str, str]:
        """
        Что известно прямо сейчас — мгновенно, без единого запроса по сети

        Returns:
            словарь с ключами `model` и `quantization`; того, чего движок
            не называл, в словаре нет вовсе
        """
        with self._lock:
            facts = dict(self._facts)
            ask = not facts and self._may_ask()
        if ask:
            threading.Thread(target=self._refresh, name="model-facts",
                             daemon=True).start()
        return facts

    def _may_ask(self) -> bool:
        """Пора ли повторять попытку; вызывается под уже взятым замком"""
        if self._reader is None or self._busy:
            return False
        now = time.monotonic()
        if self._asked_at is not None and now - self._asked_at < self._retry_s:
            return False
        self._asked_at = now
        self._busy = True
        return True

    def _refresh(self):
        """
        Тело фонового потока: спросить движок и запомнить, если ответил

        Исключение здесь роняет только сам поток и пишется в лог: справочный
        запрос не имеет права уронить сервис, который в остальном жив.
        """
        try:
            facts = self._reader() or {}
            self.remember(facts.get("model", ""), facts.get("quantization", ""))
        except Exception as e:  # noqa: BLE001 — справка не должна ронять сервис
            logger.warning("Факты о модели не снялись: %s: %s",
                           type(e).__name__, e)
        finally:
            with self._lock:
                self._busy = False


def health_payload(settings: ServiceSettings, facts: Dict[str, str],
                   busy: bool = False, current_run_id: str = "",
                   memory_bandwidth=None) -> Dict[str, object]:
    """
    Тело ответа `/health`: версии, движок и то, что о нём известно

    Собирается из настроек и памяти, без единого запроса по сети. Версию
    сверяет клиент: сервис и настольное приложение обязаны иметь один `core`,
    иначе числа разойдутся незаметно.

    Факты о модели здесь необязательны. Движок может молчать, а сервис при
    этом жив, и `/health` обязан ответить быстро и без отказа — иначе
    молчащий движок неотличим от упавшего сервиса. Поле `model` остаётся тем,
    с которым сервис запущен: по нему видно, о чём сервис просит движок,
    а по `engine_model` — что движок держит на самом деле. Пустая строка
    означает «движок не назвал», а не «совпадает с настройкой».

    Args:
        settings: настройки запуска; из них же берутся факты, снятые при старте
        facts: снимок `ModelFacts` — что известно о модели прямо сейчас
        busy: идёт ли прогон
        current_run_id: идентификатор идущего прогона, если он есть
        memory_bandwidth: замер скорости ОЗУ, снятый при старте
    """
    return {
        "status": "ok",
        "version": __version__,
        "methodology_version": METHODOLOGY_VERSION,
        "measure_mode": MODE_LOCAL,
        "inference": settings.inference,
        "model": settings.model,
        "engine_model": facts.get("model", ""),
        "quantization": facts.get("quantization", ""),
        "engine_url": settings.engine_url,
        # Откуда сервис вообще способен взять лог движка: `process` — движок
        # поднимает он сам и владеет его stdout, `file` — дочитывается файл,
        # указанный при запуске. Пустой список означает, что лога не будет
        # никакого, и клиенту это нужно знать раньше запроса лога: причина
        # тогда в ключах запуска сервиса, а не в молчащем движке
        "engine_log": [name for name, on in
                       (("process", settings.allow_engine_control),
                        ("file", bool(settings.engine_log_file))) if on],
        "busy": busy,
        "current_run_id": current_run_id,
        # Скорость ОЗУ снята при старте: по ней видно, что сервис
        # действительно её померил, и какой машине принадлежат числа
        "memory_bandwidth": (memory_bandwidth.to_dict()
                             if memory_bandwidth else None),
    }


def build_run_config(request: RunRequest, settings: ServiceSettings) -> RunConfig:
    """
    Разворачивает проверенный запрос в конфиг прогона ядра

    Флаги тестов проставляются по всему реестру, а не только по присланным:
    ключ, которого нет в словаре, ядро читает как «выключен», и отсутствие
    явного `False` разошлось бы с тем, что видит пользователь в ответе.
    """
    flags: Dict[str, bool] = {spec.id: False for spec in TESTS}
    for test_id in request.tests:
        flags[test_id] = True

    return RunConfig(
        inference=settings.inference,
        model=request.model or settings.model,
        base_url=settings.engine_url,
        api_key=settings.api_key,
        parallel=request.parallel,
        runs=request.runs,
        long_tokens=request.long_tokens,
        context_budget_s=request.context_budget_s,
        run_id=request.run_id,
        tests=flags,
        # Замер идёт на самой машине с движком — это и есть смысл сервиса.
        # Разностная методика префилла делает такую строку сопоставимой
        # с сетевой, но знать, чем она снята, обязательно
        measure_mode=MODE_LOCAL,
    )
