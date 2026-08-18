"""
Два транспорта одного и того же прогона

Логика замеров одна — она в `core` и `runner`. Меняется только исполнитель:

- `LocalTransport` — приложение само ходит к движку по сети;
- `ServiceTransport` — конфиг уезжает сервису из плана 06, а обратно приходит
  готовый результат вместе с окружением сервера.

Числа двух режимов сопоставимы не по доброй воле, а из-за разностной методики
префилла: постоянная составляющая (сеть, очередь, токенизация, первый декод)
вычитается в обоих случаях. Поэтому строки обоих режимов живут в одной
таблице, а чем снята строка — записано в колонке «Режим замера».

Qt здесь нет намеренно: транспорт обязан быть проверяем без окна, а поток
и сигналы живут в `app.worker`. Клиент к сервису написан на `requests` —
он уже есть в зависимостях; FastAPI и uvicorn нужны только самому сервису
и в настольную сборку не попадают.
"""

import json
import logging
import re
import socket
import time
from typing import Callable, Dict, List, Optional

import requests

from core.context import MODE_LOCAL, MODE_NETWORK, RunConfig
from core.environment import (
    collect_environment,
    engine_facts,
    host_port,
    is_local_host,
)
from core.registry import METHODOLOGY_VERSION, TESTS_BY_ID
from runner.result import RunResult
from runner.run import run_benchmark_safe
from version import __version__

logger = logging.getLogger(__name__)


# Заголовок с токеном — тот же, что проверяет `service/auth.py`
TOKEN_HEADER = "X-Benchmark-Token"

# Порт сервиса по умолчанию: не 8000 и не 8080, там обычно стоит сам движок
DEFAULT_SERVICE_URL = "http://127.0.0.1:8712"

# Короткие запросы (`/health`, `/env`, постановка прогона) обязаны отвечать
# быстро: если сервиса нет, пользователь должен узнать это сразу, а не через
# минуту молчания
SHORT_TIMEOUT = 15.0

# Чтение SSE-потока. Сервис шлёт keep-alive раз в 15 секунд, поэтому молчание
# дольше минуты означает оборванный туннель, а не долгий тест
STREAM_READ_TIMEOUT = 60.0

# Сколько раз переподключаться к потоку прогресса. Прогон при обрыве связи
# не прекращается — он идёт на сервере, и результат всегда можно дочитать
# обычным `GET /run/{id}`
MAX_RECONNECTS = 5
RECONNECT_PAUSE_S = 2.0

# Имя модели уезжает в тело `POST /run`, а сервис принимает его по узкому
# алфавиту. Правило продублировано здесь сознательно: настольное приложение
# не должно импортировать код сервиса — сервис живёт на GPU-сервере, и в
# сборке exe его нет. Имя, не прошедшее проверку, просто не отправляется:
# сервис возьмёт ту модель, с которой запущен
MODEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,199}$")

# Статус задания на стороне сервиса
JOB_RUNNING = "running"
JOB_DONE = "done"


class TransportError(RuntimeError):
    """
    Транспорт не смог довести прогон до результата

    Отдельный тип нужен, чтобы окно отличало «сервис недоступен» от падения
    самого замера: первое чинится адресом и туннелем, второе — движком.
    """


# Сколько ждать TCP-соединения с движком, прежде чем считать адрес молчащим.
# Проверка нужна ровно затем, чтобы не ждать таймаутов всех справочных
# запросов подряд: на неотвечающем адресе они складываются в минуты
CONNECT_PROBE_S = 2.5


def _port_open(host: str, port: Optional[int]) -> bool:
    """Принимает ли адрес движка соединение — дешёвая проверка до сбора фактов"""
    if not host or not port:
        return False
    try:
        with socket.create_connection((host, port), timeout=CONNECT_PROBE_S):
            return True
    except OSError:
        return False


def _tests_of(config: RunConfig) -> List[str]:
    """
    Выбранные тесты, у которых есть собственный запуск

    Тест без запуска (префилл) считается внутри соседнего, и сервис такой
    идентификатор не примет: включив его отдельно, мы изменили бы порядок
    запросов к движку, а с ним и содержимое кэша.
    """
    return [
        test_id for test_id, enabled in config.tests.items()
        if enabled and test_id in TESTS_BY_ID and TESTS_BY_ID[test_id].selectable
    ]


class Transport:
    """Общий интерфейс: проверка связи до прогона и сам прогон"""

    # Что попадёт в колонку «Режим замера»
    mode: str = MODE_NETWORK
    # Подпись в интерфейсе и в логе
    title: str = ""

    def preflight(self) -> str:
        """
        Проверка перед запуском: вернуть текст для пользователя или упасть

        Вызывается до первого запроса к движку, а не после прогона: разъезд
        версий клиента и сервиса иначе обнаружился бы на готовых числах,
        которые уже никуда не годятся.

        Raises:
            TransportError: прогон запускать нельзя
        """
        raise NotImplementedError

    def facts(self, config: Optional[RunConfig] = None) -> Dict[str, object]:
        """
        Что удалось снять с движка замером: модель, квантование, версия, карты

        Окну всё равно, какой транспорт выбран, поэтому подпись у обоих
        одинаковая. Ключи — те же, что у `core.environment.engine_facts`;
        поля, которое снять не удалось, в словаре нет вовсе, и оно остаётся
        за человеком.

        Args:
            config: конфиг с адресом движка. Нужен локальному транспорту:
                сервис адрес движка знает сам, а приложение — только из формы
        """
        raise NotImplementedError

    def run(self, config: RunConfig,
            progress: Optional[Callable[[str], None]] = None) -> RunResult:
        """Прогоняет выбранные тесты и возвращает схему результата"""
        raise NotImplementedError


class LocalTransport(Transport):
    """Замер по сети: приложение само ходит к движку, как и до плана 07"""

    mode = MODE_NETWORK
    title = "замер по сети из приложения"

    def preflight(self) -> str:
        """
        Проверять нечего: движок ответит или не ответит уже на прогреве

        Отдельный запрос «жив ли ты» тут был бы вреден — он ушёл бы в движок
        первым и оплатил бы CUDA-графы вместо прогревочного, а прогрев
        методика считает своей частью.
        """
        return ("Замер пойдёт по сети из приложения. Карты и командная строка "
                "движка в такой строке останутся пустыми — по сети их не "
                "видно, — но модель, квантование и версию сборки приложение "
                "спросит у самого движка.")

    @staticmethod
    def _environment(config: RunConfig,
                     progress: Optional[Callable[[str], None]] = None
                     ) -> Dict[str, object]:
        """
        Собирает окружение перед прогоном; отказ сбора прогон не роняет

        Сбор ходит по сети и на неотвечающем движке стоит секунды. Замер
        из-за справочных запросов падать не имеет права: он и без окружения
        остаётся замером, а причина пустоты пишется в `notes` — там же, где
        её ищет отчёт.

        Паспорт машины намеренно не снимается, а карты — только когда движок
        стоит на этой же машине: приложение работает на столе, а движок обычно
        на сервере, и плата, процессор и видеокарты стола рассказали бы
        не про ту машину. Модель, квантование и версия сборки при этом
        снимаются всегда: их движок сообщает о себе по сети.
        """
        host, port = host_port(config.base_url)
        if not _port_open(host, port):
            # Справочные запросы к молчащему адресу складываются в минуты
            # ожидания, а прогон всё равно упадёт на прогреве. Пусть падает
            # сразу и по своей причине
            note = (f"движок по адресу {config.base_url} не принимает "
                    "соединение: окружение не собиралось, модель и квантование "
                    "остались теми, что заданы руками")
            logger.warning(note)
            return {"notes": [note]}

        try:
            local_engine = is_local_host(host)
            env = collect_environment(config.base_url, config.api_key,
                                      config.model, with_hardware=False,
                                      with_gpus=local_engine)
            return env.to_dict()
        except Exception as e:  # noqa: BLE001 — справка не должна ронять замер
            logger.warning("Окружение движка не собралось: %s: %s",
                           type(e).__name__, e)
            if progress:
                progress(f"Окружение движка не собралось ({type(e).__name__}), "
                         "прогон идёт без него.")
            return {"notes": [
                f"окружение движка собрать не удалось: {type(e).__name__}: {e}. "
                "Модель, квантование и версия сборки остались теми, "
                "что заданы руками"
            ]}

    def facts(self, config: Optional[RunConfig] = None) -> Dict[str, object]:
        """Спрашивает движок о модели, квантовании и версии сборки"""
        if config is None:
            raise TransportError(
                "локальному транспорту нужен адрес движка: факты снимаются "
                "у него самого"
            )
        return engine_facts(self._environment(config))

    def run(self, config: RunConfig,
            progress: Optional[Callable[[str], None]] = None) -> RunResult:
        """Тот же `runner.run`, но с окружением: факты важнее ручного ввода"""
        config.measure_mode = MODE_NETWORK
        environment = self._environment(config, progress)
        for reason in (environment.get("environment_mismatch") or []):
            if progress:
                progress(f"Внимание, окружение расходится с заявленным: {reason}")
        result, error = run_benchmark_safe(config, progress, environment)
        if result is None:
            raise TransportError(error)
        return result


class ServiceTransport(Transport):
    """
    Замер через агент на сервере: конфиг туда, результат с окружением обратно

    Адрес движка в теле запроса не уезжает — его задаёт тот, кто запустил
    сервис. Иначе сервис стал бы способом ходить по внутренней сети сервера
    чужими руками.
    """

    mode = MODE_LOCAL
    title = "замер через агент на сервере"

    def __init__(self, base_url: str, token: str,
                 timeout: float = SHORT_TIMEOUT):
        self.base_url = (base_url or "").strip().rstrip("/")
        self.token = (token or "").strip()
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({TOKEN_HEADER: self.token})

    # --- Запросы -------------------------------------------------------------

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _explain(self, error: Exception) -> str:
        """
        Отказ сети — человеческим текстом с адресом

        Голый текст исключения requests содержит трассировку пула соединений
        и не отвечает на единственный вопрос пользователя: куда стучались
        и что делать.
        """
        if isinstance(error, requests.ConnectTimeout):
            return (f"сервис по адресу {self.base_url} не ответил за "
                    f"{self.timeout:.0f} с. Проверьте, что порт открыт "
                    "в сети, а если ходите через туннель — что он поднят")
        if isinstance(error, requests.ConnectionError):
            return (f"к сервису по адресу {self.base_url} не удалось "
                    "подключиться. Он запущен? Адрес и порт верные? Сервис "
                    "слушает наружу только с ключом --host, иначе он виден "
                    "лишь на самом сервере")
        if isinstance(error, requests.ReadTimeout):
            return f"сервис по адресу {self.base_url} замолчал на середине ответа"
        return f"обращение к {self.base_url} не удалось: {error}"

    def _check_ready(self):
        """
        Проверяет то, без чего запрос не имеет смысла отправлять

        Отдельно проверяется алфавит токена. HTTP-заголовки передаются
        в latin-1, и токен с кириллицей роняет http.client изнутри requests
        обычным `UnicodeEncodeError` — не `RequestException`, поэтому мимо
        разбора сетевых отказов он прошёл бы наружу трассировкой. На той же
        грабле в сервисе уже стояли: там `hmac.compare_digest` падал
        на не-ASCII, и отказ превращался в пятисотую ошибку.

        Raises:
            TransportError: адреса, токена нет или токен непередаваем
        """
        if not self.base_url:
            raise TransportError("не задан адрес сервиса замеров")
        if not self.token:
            raise TransportError(
                "не задан токен сервиса: без него сервис отвечает 401"
            )
        try:
            self.token.encode("latin-1")
        except UnicodeEncodeError:
            raise TransportError(
                "в токене есть буквы вне латиницы. Заголовок HTTP такое "
                "не передаёт — токен должен состоять из латинских букв, "
                "цифр и знаков препинания"
            ) from None

    def _request(self, method: str, path: str, **kwargs) -> Dict[str, object]:
        """Один запрос к сервису с разбором отказа в понятный текст"""
        self._check_ready()

        kwargs.setdefault("timeout", self.timeout)
        try:
            response = self._session.request(method, self._url(path), **kwargs)
        except requests.RequestException as e:
            raise TransportError(self._explain(e)) from e

        if response.status_code == 401:
            raise TransportError(
                "сервис не принял токен. Он задаётся переменной "
                "BENCHMARK_TOKEN при запуске сервиса и должен совпадать"
            )
        if response.status_code == 409:
            raise TransportError(
                f"сервис занят другим прогоном: {self._detail(response)}. "
                "Замеры нельзя вести параллельно — они исказят друг друга "
                "через очередь движка и кэш префикса"
            )
        if response.status_code >= 400:
            raise TransportError(
                f"сервис ответил {response.status_code}: {self._detail(response)}"
            )

        try:
            return response.json()
        except ValueError as e:
            raise TransportError(
                f"по адресу {self.base_url} отвечает не сервис замеров: "
                "ответ не разобрался как JSON"
            ) from e

    @staticmethod
    def _detail(response: requests.Response) -> str:
        """Текст отказа из тела ответа; не разобралось — первые строки как есть"""
        try:
            body = response.json()
        except ValueError:
            return (response.text or "").strip()[:200]
        detail = body.get("detail") if isinstance(body, dict) else body
        if isinstance(detail, dict):
            return json.dumps(detail, ensure_ascii=False)
        return str(detail)

    # --- Проверка связи и окружение ------------------------------------------

    def preflight(self) -> str:
        """
        `GET /health` и сверка версий до первого замера

        Версия методики расходится — прогон не начинается вовсе: сервис
        посчитает метрики по другой формуле, и строка окажется несравнимой
        с уже накопленными. Версия приложения расходится — это предупреждение:
        методика та же, разъехалось окно.

        Raises:
            TransportError: сервиса нет, токен не принят или методики разные
        """
        health = self._request("GET", "/health")
        service_methodology = health.get("methodology_version")
        if service_methodology != METHODOLOGY_VERSION:
            raise TransportError(
                f"версия методики сервиса {service_methodology}, "
                f"а у приложения {METHODOLOGY_VERSION}. Метрики считаются "
                "по разным формулам, и строку из такого прогона нельзя было бы "
                "положить рядом с остальными. Обновите сервис или приложение "
                "до одной версии"
            )

        notes = [
            f"Сервис на связи: версия {health.get('version') or 'неизвестна'}, "
            f"методика {service_methodology}.",
            f"Движок сервиса: {health.get('engine_url') or 'не сообщён'}, "
            f"модель {health.get('model') or 'не сообщена'}.",
        ]

        # Что движок сказал о себе сам. Именно это уйдёт в результат вместо
        # набранного в полях формы, и увидеть его человек должен до прогона,
        # а не после
        engine_model = health.get("engine_model") or ""
        quantization = health.get("quantization") or ""
        if engine_model or quantization:
            notes.append(
                "Движок сообщает: модель "
                f"{engine_model or 'не назвал'}, квантование "
                f"{quantization or 'не назвал'}. Эти значения попадут "
                "в результат вместо введённых руками."
            )

        if health.get("version") != __version__:
            # Не отказ: методика совпала, значит числа сопоставимы. Но знать
            # о разъезде надо — расхождение версий однажды станет расхождением
            # формул, и заметить это лучше заранее
            notes.append(
                f"Внимание: версия приложения {__version__} не совпадает "
                f"с версией сервиса {health.get('version')}."
            )

        if health.get("busy"):
            notes.append(
                f"Сервис сейчас занят прогоном {health.get('current_run_id')} — "
                "новый он не примет."
            )

        return "\n".join(notes)

    def environment(self) -> Dict[str, object]:
        """
        `GET /env`: карты, драйвер, ОС, движок и его командная строка

        Ради этого запроса сервис и появился: то, что на «Параметрах»
        вбивается руками, здесь читается с самой машины.
        """
        return self._request("GET", "/env")

    def facts(self, config: Optional[RunConfig] = None) -> Dict[str, object]:
        """
        Готовый блок фактов с сервиса: модель, квантование, версия, карты

        Сервис присылает его вместе с окружением; старый сервис такого блока
        не знает, и тогда факты вынимаются из самого окружения тем же
        `engine_facts` — версия методики при этом совпадает, ронять прогон
        не из-за чего.
        """
        environment = self.environment()
        facts = environment.get("facts")
        if isinstance(facts, dict) and facts:
            return dict(facts)
        return engine_facts(environment)

    # --- Прогон --------------------------------------------------------------

    def _start(self, config: RunConfig) -> str:
        """Ставит прогон и возвращает его идентификатор"""
        tests = _tests_of(config)
        if not tests:
            raise TransportError("не выбрано ни одного теста с собственным запуском")

        body: Dict[str, object] = {
            "tests": tests,
            "runs": config.runs,
            "parallel": config.parallel,
            "long_tokens": config.long_tokens,
            "context_budget_s": config.context_budget_s,
        }
        if config.run_id:
            body["run_id"] = config.run_id
        if config.model and MODEL_PATTERN.match(config.model):
            body["model"] = config.model

        answer = self._request("POST", "/run", json=body)
        run_id = str(answer.get("run_id") or "")
        if not run_id:
            raise TransportError("сервис не вернул идентификатор прогона")
        return run_id

    def _state(self, run_id: str) -> Dict[str, object]:
        """Состояние задания: статус, ошибка и результат"""
        return self._request("GET", f"/run/{run_id}")

    def _state_or_none(self, run_id: str) -> Optional[Dict[str, object]]:
        """То же, но молча: вызывается там, где связь уже подводила"""
        try:
            return self._state(run_id)
        except TransportError:
            return None

    def _stream(self, run_id: str, after: int,
                report: Callable[[str], None]) -> int:
        """
        Читает SSE-поток прогресса и возвращает номер последнего события

        Байты декодируются вручную: у `text/event-stream` в ответе нет
        charset, и requests по RFC считает такой текст latin-1 — русские
        сообщения о ходе прогона превратились бы в мусор.
        """
        self._check_ready()
        last = after
        url = self._url(f"/run/{run_id}/events")
        with self._session.get(url, params={"after": after}, stream=True,
                               timeout=(self.timeout, STREAM_READ_TIMEOUT)) as response:
            if response.status_code >= 400:
                raise TransportError(
                    f"поток прогресса недоступен ({response.status_code}): "
                    f"{self._detail(response)}"
                )
            for raw in response.iter_lines():
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="replace")
                # Комментарий-пустышка: сервис держит соединение живым,
                # пока лестница префилла молчит на длинной точке
                if line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                try:
                    payload = json.loads(line[len("data:"):].strip())
                except ValueError:
                    continue
                index = payload.get("index")
                message = payload.get("message")
                if index is None or message is None:
                    # Событие `status`: прогон закончился, и хвост потока
                    # дочитывать больше нечего
                    break
                last = max(last, int(index))
                report(str(message))
        return last

    def _follow(self, run_id: str, report: Callable[[str], None]) -> Dict[str, object]:
        """
        Ведёт прогон до конца, переподключаясь к потоку прогресса

        Долгоживущее соединение через SSH-туннель рвётся, и это не повод
        терять прогон: он идёт на сервере, а переподключение дочитывает
        пропущенные события по их номеру.
        """
        last = 0
        attempts = 0

        while True:
            try:
                last = self._stream(run_id, last, report)
                attempts = 0
            except (requests.RequestException, TransportError) as e:
                state = self._state_or_none(run_id)
                if state is not None and state.get("status") != JOB_RUNNING:
                    return state
                attempts += 1
                if attempts > MAX_RECONNECTS:
                    raise TransportError(
                        f"связь с сервисом потеряна: {e}. Прогон {run_id} "
                        "мог продолжиться на сервере — результат забирается "
                        f"запросом GET /run/{run_id}"
                    ) from e
                report(f"Связь с сервисом оборвалась ({e}), "
                       f"переподключаюсь ({attempts} из {MAX_RECONNECTS})...")

            # Статус спрашиваем мягко: если связь ещё не восстановилась,
            # это не повод бросать прогон — он идёт на сервере
            state = self._state_or_none(run_id)
            if state is not None and state.get("status") != JOB_RUNNING:
                return state
            time.sleep(RECONNECT_PAUSE_S)

    def run(self, config: RunConfig,
            progress: Optional[Callable[[str], None]] = None) -> RunResult:
        """Отправляет конфиг сервису и возвращает пришедший оттуда результат"""

        def report(message: str):
            if progress:
                progress(message)

        run_id = self._start(config)
        report(f"Сервис принял прогон {run_id}, замер идёт на сервере.")

        state = self._follow(run_id, report)
        status = state.get("status")
        payload = state.get("result")

        if status != JOB_DONE or not isinstance(payload, dict):
            error = state.get("error") or "сервис не объяснил причину"
            raise TransportError(f"прогон {run_id} завершился со статусом "
                                 f"«{status}»: {error}")

        result = RunResult.from_dict(payload)
        # Режим замера приходит от сервиса, а не проставляется здесь: строку
        # пометил тот, кто её посчитал
        report(f"Прогон {run_id} завершён, результат получен от сервиса.")
        return result
