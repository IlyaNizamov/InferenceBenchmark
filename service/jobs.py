"""
Задания сервиса: ровно один прогон за раз

Замеры нельзя выполнять параллельно — они исказят друг друга через очередь
движка и через кэш префикса. Поэтому второй запрос при занятости получает
`409` с идентификатором текущего прогона, а очереди нет вовсе: очередь
создаёт иллюзию, что можно поставить несколько прогонов и уйти, а результаты
разъедутся по времени и по состоянию сервера.

Прогресс копится в самом задании и раздаётся подписчикам по номеру
последнего полученного события. Так подписчик, у которого оборвалось
SSE-соединение через SSH-туннель, переподключается и дочитывает пропущенное,
а не начинает с начала.

FastAPI сюда не заходит: то же состояние проверяет самопроверка
`scripts/check_service_math.py`, которой зависимости сервиса не нужны.
"""

import logging
import threading
from collections import OrderedDict
from datetime import datetime
from typing import Callable, Dict, List, Optional

from core.context import RunConfig
from runner.run import run_benchmark_safe

logger = logging.getLogger(__name__)


STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"

# Сколько завершённых прогонов помнить. История здесь вспомогательная:
# постоянное место результатов — CSV настольного приложения, а сервису
# хватает последних, чтобы клиент успел забрать результат после обрыва связи
HISTORY_LIMIT = 20


class RunBusy(RuntimeError):
    """Сервис занят другим прогоном; `run_id` — тот, что идёт сейчас"""

    def __init__(self, run_id: str):
        super().__init__(f"прогон {run_id} ещё идёт")
        self.run_id = run_id


class RunCancelled(RuntimeError):
    """Прогон остановлен по запросу — не сбой, а решение клиента"""


class Job:
    """Одно задание: конфиг, поток прогона, накопленный прогресс и результат"""

    def __init__(self, run_id: str, config: RunConfig):
        self.run_id = run_id
        self.config = config
        self.status = STATUS_RUNNING
        self.created_at = datetime.now().isoformat(timespec="seconds")
        self.finished_at = ""
        self.result: Optional[Dict[str, object]] = None
        self.error = ""
        # Условная переменная сторожит и список событий, и статус: подписчик
        # SSE ждёт на ней вместо опроса в цикле
        self._condition = threading.Condition()
        self._events: List[Dict[str, object]] = []
        self._cancel = False

    # --- Прогресс ------------------------------------------------------------

    def report(self, message: str):
        """
        Колбэк прогресса для runner

        Здесь же срабатывает остановка: своего механизма прерывания у прогона
        нет, и единственная честная точка — очередное сообщение о ходе дела.
        Запрос, который уже ушёл в движок, дойдёт до конца; следующий тест
        не начнётся.
        """
        if self._cancel:
            raise RunCancelled("прогон остановлен по запросу клиента")
        with self._condition:
            self._events.append({
                "index": len(self._events) + 1,
                "time": datetime.now().isoformat(timespec="seconds"),
                "message": message,
            })
            self._condition.notify_all()

    def events_since(self, index: int) -> List[Dict[str, object]]:
        """Все события с номерами больше указанного — без ожидания"""
        with self._condition:
            return [event for event in self._events if event["index"] > index]

    def wait_for_events(self, index: int, timeout: float) -> List[Dict[str, object]]:
        """
        Ждёт новых событий после указанного номера

        Пустой список означает, что за отведённое время ничего не случилось:
        подписчику пора отправить keep-alive, иначе соединение через туннель
        закроют по бездействию.
        """
        with self._condition:
            if not any(event["index"] > index for event in self._events):
                if self.status == STATUS_RUNNING:
                    self._condition.wait(timeout)
            return [event for event in self._events if event["index"] > index]

    @property
    def finished(self) -> bool:
        """Прогон закончился — успешно, с ошибкой или остановкой"""
        return self.status != STATUS_RUNNING

    def cancel(self):
        """Просит прогон остановиться на ближайшем сообщении о прогрессе"""
        self._cancel = True

    @property
    def cancel_requested(self) -> bool:
        """Остановку уже просили"""
        return self._cancel

    def finish(self, status: str, result: Optional[Dict[str, object]] = None,
               error: str = ""):
        """Проставляет итог и будит всех подписчиков"""
        with self._condition:
            self.status = status
            self.result = result
            self.error = error
            self.finished_at = datetime.now().isoformat(timespec="seconds")
            self._condition.notify_all()

    def to_dict(self, with_result: bool = True) -> Dict[str, object]:
        """Состояние задания для ответа сервиса"""
        state: Dict[str, object] = {
            "run_id": self.run_id,
            "status": self.status,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "events": len(self._events),
            "error": self.error,
            "cancel_requested": self._cancel,
        }
        if with_result:
            state["result"] = self.result
        return state


class JobManager:
    """Один прогон за раз плюс короткая память о завершённых"""

    def __init__(self, history_limit: int = HISTORY_LIMIT):
        self._lock = threading.Lock()
        self._current: Optional[Job] = None
        self._history: "OrderedDict[str, Job]" = OrderedDict()
        self._history_limit = history_limit

    # --- Состояние -----------------------------------------------------------

    @property
    def busy(self) -> bool:
        """Идёт ли прогон прямо сейчас"""
        with self._lock:
            return self._current is not None and not self._current.finished

    @property
    def current(self) -> Optional[Job]:
        """Текущее задание или None"""
        with self._lock:
            if self._current is not None and not self._current.finished:
                return self._current
            return None

    def get(self, run_id: str) -> Optional[Job]:
        """Задание по идентификатору: текущее или из короткой истории"""
        with self._lock:
            if self._current is not None and self._current.run_id == run_id:
                return self._current
            return self._history.get(run_id)

    def _next_run_id(self, requested: Optional[str]) -> str:
        """
        Идентификатор прогона: заданный клиентом или момент запуска

        Совпадение с уже известным идентификатором разводится суффиксом:
        по идентификатору ищут результат, и два разных прогона под одним
        именем сделали бы поиск невозможным.
        """
        base = requested or datetime.now().strftime("%Y%m%d-%H%M%S")
        run_id = base
        suffix = 2
        while run_id in self._history or (
                self._current is not None and self._current.run_id == run_id):
            run_id = f"{base}-{suffix}"
            suffix += 1
        return run_id

    # --- Запуск --------------------------------------------------------------

    def start(self, config: RunConfig,
              environment: Optional[Callable[[], Dict[str, object]]] = None,
              after: Optional[Callable[[Dict[str, object]], None]] = None) -> Job:
        """
        Ставит прогон на исполнение в отдельном потоке

        Args:
            config: конфиг прогона, уже проверенный схемой
            environment: сбор окружения перед прогоном; возвращает объект
                для схемы результата. Собирает его вызывающий: только он
                знает, где исполняется сервис
            after: досбор окружения по окончании — снимок загрузки карт,
                по которому видно, грелась ли карта соседней нагрузкой

        Raises:
            RunBusy: другой прогон ещё идёт
        """
        with self._lock:
            if self._current is not None and not self._current.finished:
                raise RunBusy(self._current.run_id)

            run_id = self._next_run_id(config.run_id)
            # Идентификатор уходит в конфиг: из него собираются анти-кэш-маркеры
            # промптов, и прогон с тем же идентификатором повторяется байт в байт
            config.run_id = run_id
            job = Job(run_id, config)
            self._current = job
            self._remember(job)

        thread = threading.Thread(target=self._execute, name=f"run-{run_id}",
                                  args=(job, environment, after), daemon=True)
        thread.start()
        return job

    def _remember(self, job: Job):
        """Кладёт задание в короткую историю, вытесняя самое старое"""
        self._history[job.run_id] = job
        while len(self._history) > self._history_limit:
            self._history.popitem(last=False)

    def _execute(self, job: Job,
                 environment: Optional[Callable[[], Dict[str, object]]],
                 after: Optional[Callable[[Dict[str, object]], None]]):
        """Тело потока прогона; исключения наружу не выпускает"""
        try:
            env: Dict[str, object] = {}
            if environment is not None:
                job.report("Сбор окружения: карты, драйвер, параметры движка...")
                env = environment() or {}
                mismatch = env.get("environment_mismatch") or []
                for reason in mismatch:
                    job.report(f"Внимание, окружение расходится с заявленным: {reason}")

            result, error = run_benchmark_safe(job.config, job.report, env)

            if result is not None and after is not None:
                # Снимок карт после прогона: дополняет уже собранное окружение
                after(result.environment)

            if job.cancel_requested:
                job.finish(STATUS_CANCELLED,
                            result.to_dict() if result is not None else None,
                            error or "прогон остановлен по запросу клиента")
            elif result is None:
                job.finish(STATUS_FAILED, None, error)
            else:
                job.finish(STATUS_DONE, result.to_dict(), error)
        except RunCancelled as e:
            job.finish(STATUS_CANCELLED, None, str(e))
        except Exception as e:  # noqa: BLE001 — поток не имеет права умереть молча
            logger.exception("Прогон %s упал вне обработчика", job.run_id)
            job.finish(STATUS_FAILED, None, f"{type(e).__name__}: {e}")
