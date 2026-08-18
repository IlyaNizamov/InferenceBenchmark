"""
Процесс движка под управлением сервиса: запуск, готовность, остановка

Это единственное место во всём проекте, которое запускает посторонний
процесс. Правила здесь жёстче, чем везде: аргументы приходят готовым списком
из белого списка на диске, `shell` не используется никогда, командная строка
не собирается конкатенацией. Ни одна строка из HTTP-запроса сюда не доходит —
снаружи приходит только идентификатор конфигурации.

Остановка идёт лестницей сигналов и это не перестраховка. Зависший процесс
движка держит VRAM, и следующая конфигурация упадёт с `cudaMalloc failed:
out of memory` — а в таблице это будет выглядеть свойством конфигурации,
хотя виноват предыдущий запуск. Поэтому после мягкого сигнала процесс
дожидается с таймаутом и добивается жёстким, а освобождение памяти
проверяется отдельно, по `nvidia-smi`.
"""

import logging
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from core.engine_info import read_engine_info
from core.environment import read_engine_props, read_usage
from service.engine_log import LogRing, warning_summary

logger = logging.getLogger(__name__)


# Сколько ждать мягкого завершения на каждой ступени лестницы сигналов.
# Десять секунд — это время, за которое llama-server успевает выгрузить
# веса и освободить карты при штатном завершении
DEFAULT_GRACE_S = 10.0

# Сколько ждать готовности движка после запуска. Загрузка 27B в Q8 с диска
# занимает минуты, поэтому потолок большой; ждать всё это время придётся
# только один раз на конфигурацию
DEFAULT_READY_TIMEOUT_S = 300.0

# Как часто спрашивать движок, поднялся ли он
READY_POLL_S = 1.0

# Сколько ждать освобождения VRAM после остановки и с какого остатка считать
# память свободной. Драйвер отдаёт память не мгновенно, а сотни мегабайт
# на карте держит и сам X-сервер
VRAM_RELEASE_TIMEOUT_S = 60.0
VRAM_FREE_MB = 1024.0


@dataclass
class ReadyReport:
    """Чем закончилось ожидание готовности движка"""

    ready: bool
    elapsed_s: float
    n_slots: Optional[int] = None
    n_ctx: Optional[int] = None
    build: str = ""
    reason: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "ready": self.ready,
            "elapsed_s": round(self.elapsed_s, 2),
            "n_slots": self.n_slots,
            "n_ctx": self.n_ctx,
            "build": self.build,
            "reason": self.reason,
        }


@dataclass
class StopReport:
    """Как останавливался процесс: что сработало и на какой ступени"""

    stopped: bool
    elapsed_s: float
    # Ступень, после которой процесс исчез: «сам», «SIGINT», «SIGKILL»…
    stopped_by: str = ""
    exit_code: Optional[int] = None
    # Пройденные ступени с исходом каждой — по ним видно, зависал ли движок
    steps: List[str] = field(default_factory=list)
    vram_note: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "stopped": self.stopped,
            "elapsed_s": round(self.elapsed_s, 2),
            "stopped_by": self.stopped_by,
            "exit_code": self.exit_code,
            "steps": list(self.steps),
            "vram_note": self.vram_note,
        }


class EngineStartError(RuntimeError):
    """Процесс движка не запустился: неверный путь, нет прав, нет файла"""


class EngineProcess:
    """
    Один процесс движка, запущенный сервисом

    Владеет его stdout: строки читаются отдельным потоком и складываются
    в кольцевой буфер. Без этого потока труба переполнится на первых тысячах
    строк, и движок встанет на записи в неё — это не гипотеза, а стандартное
    поведение процесса с неразобранным stdout.
    """

    def __init__(self, binary: str, args: Sequence[str], log: LogRing,
                 config_id: str = ""):
        self.binary = binary
        # Копия списка: аргументы приходят из общего белого списка, и правка
        # на месте испортила бы конфигурацию для следующих переборов
        self.args: List[str] = [str(arg) for arg in args]
        self.log = log
        self.config_id = config_id
        self.started_at: float = 0.0
        # Номер последней строки лога до запуска: по нему предупреждения
        # этого запуска отделяются от предупреждений предыдущего
        self.log_index_at_start: int = 0
        self._process: Optional[subprocess.Popen] = None
        self._reader: Optional[threading.Thread] = None

    # --- Запуск --------------------------------------------------------------

    def start(self) -> None:
        """
        Запускает движок списком аргументов, без оболочки

        Raises:
            EngineStartError: файла нет, нет прав на исполнение, ОС отказала
        """
        command = [self.binary, *self.args]
        self.log_index_at_start = self.log.total
        self.log.append(f"=== сервис запускает движок: {' '.join(command)} ===")

        # Отдельная группа процессов нужна дважды: чтобы Ctrl+C в терминале
        # сервиса не убивал движок мимо лестницы остановки, и чтобы мягкий
        # сигнал было куда послать
        extra: Dict[str, object] = {}
        if os.name == "nt":
            extra["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            extra["start_new_session"] = True

        try:
            self._process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                # Движки пишут диагностику в stderr вперемешку с stdout,
                # и разделять их значило бы потерять порядок строк
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **extra,
            )
        except (OSError, ValueError) as e:
            raise EngineStartError(
                f"движок {self.binary} не запустился: {type(e).__name__}: {e}"
            ) from e

        self.started_at = time.time()
        self._reader = threading.Thread(target=self._pump, name="engine-log",
                                        daemon=True)
        self._reader.start()
        logger.info("Движок запущен: pid %s, конфигурация «%s»",
                    self._process.pid, self.config_id or "без имени")

    def _pump(self) -> None:
        """Читает stdout движка до конца и складывает строки в буфер"""
        process = self._process
        if process is None or process.stdout is None:
            return
        try:
            for line in process.stdout:
                self.log.append(line)
        except (OSError, ValueError):
            # Труба закрыта вместе с процессом — обычное завершение чтения
            pass

    # --- Состояние -----------------------------------------------------------

    @property
    def pid(self) -> Optional[int]:
        """Номер процесса или None, если он ещё не запускался"""
        return self._process.pid if self._process is not None else None

    @property
    def alive(self) -> bool:
        """Процесс ещё жив"""
        return self._process is not None and self._process.poll() is None

    @property
    def exit_code(self) -> Optional[int]:
        """Код возврата или None, пока процесс жив"""
        return self._process.poll() if self._process is not None else None

    def warnings(self):
        """Предупреждения только этого запуска, без наследства предыдущего"""
        return self.log.warnings(self.log_index_at_start)

    # --- Готовность ----------------------------------------------------------

    def wait_ready(self, engine_url: str, api_key: str = "local", model: str = "",
                   timeout: float = DEFAULT_READY_TIMEOUT_S,
                   poll_s: float = READY_POLL_S) -> ReadyReport:
        """
        Ждёт, пока движок начнёт отвечать, и читает у него слоты и контекст

        Умерший процесс ждать бессмысленно: цикл прерывается сразу, а причина
        берётся из лога — там уже лежит `error loading model` или `cudaMalloc
        failed`. Без этой ветки перебор на сломанной конфигурации простаивал бы
        полный таймаут на каждой попытке.
        """
        started = time.time()
        while True:
            if not self.alive:
                elapsed = time.time() - started
                found = warning_summary(self.warnings())
                return ReadyReport(
                    ready=False, elapsed_s=elapsed,
                    reason=(f"процесс движка завершился с кодом {self.exit_code} "
                            f"через {elapsed:.1f} с" +
                            (f"; лог: {found}" if found else "")),
                )

            info = read_engine_info(engine_url, api_key, model)
            if info.known or info.slots is not None:
                props = read_engine_props(engine_url)
                slots = info.slots
                if slots is None:
                    total = props.get("total_slots")
                    slots = total if isinstance(total, int) else None
                build = str(props.get("build_info") or "")
                return ReadyReport(
                    ready=True, elapsed_s=time.time() - started,
                    n_slots=slots, n_ctx=info.context_limit, build=build,
                )

            if time.time() - started >= timeout:
                return ReadyReport(
                    ready=False, elapsed_s=time.time() - started,
                    reason=(f"движок не ответил за {timeout:.0f} с: "
                            + ("; ".join(info.tried) or "источники молчат")),
                )
            time.sleep(poll_s)

    # --- Остановка -----------------------------------------------------------

    def _signal_ladder(self) -> List[tuple]:
        """
        Лестница сигналов от мягкого к жёсткому

        На Linux это SIGINT → SIGTERM → SIGKILL: первые два движок может
        обработать и выгрузить веса по-человечески, последний не обрабатывается
        никак. На Windows аналог мягкого сигнала — CTRL_BREAK группе процессов;
        его тоже можно проигнорировать, а `TerminateProcess` уже нельзя.
        """
        if os.name == "nt":
            return [
                ("CTRL_BREAK", lambda: os.kill(self._process.pid,
                                               signal.CTRL_BREAK_EVENT)),
                ("TerminateProcess", self._process.terminate),
                ("TerminateProcess повторно", self._process.kill),
            ]
        return [
            ("SIGINT", lambda: self._process.send_signal(signal.SIGINT)),
            ("SIGTERM", self._process.terminate),
            ("SIGKILL", self._process.kill),
        ]

    def stop(self, grace_s: float = DEFAULT_GRACE_S) -> StopReport:
        """
        Останавливает движок, поднимаясь по лестнице сигналов до результата

        Args:
            grace_s: сколько ждать на каждой ступени

        Returns:
            отчёт с пройденными ступенями: по нему видно, зависал ли движок
        """
        started = time.time()
        if self._process is None:
            return StopReport(stopped=True, elapsed_s=0.0,
                              stopped_by="процесс не запускался")

        if self._process.poll() is not None:
            return StopReport(stopped=True, elapsed_s=0.0, stopped_by="сам",
                              exit_code=self._process.returncode,
                              steps=["процесс уже был завершён"])

        steps: List[str] = []
        for name, send in self._signal_ladder():
            try:
                send()
            except (OSError, ProcessLookupError, ValueError) as e:
                steps.append(f"{name}: отправить не удалось ({type(e).__name__})")
                continue
            try:
                code = self._process.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                steps.append(f"{name}: процесс не завершился за {grace_s:.1f} с")
                logger.warning("Движок не отреагировал на %s, поднимаем сигнал", name)
                continue
            steps.append(f"{name}: процесс завершился, код {code}")
            self.log.append(f"=== движок остановлен ({name}), код {code} ===")
            return StopReport(stopped=True, elapsed_s=time.time() - started,
                              stopped_by=name, exit_code=code, steps=steps)

        # Лестница пройдена целиком, а процесс жив: дальше сервису делать
        # нечего, но и молчать нельзя — VRAM занята, и следующая конфигурация
        # упадёт с OOM не по своей вине
        steps.append("лестница сигналов пройдена целиком, процесс всё ещё жив")
        logger.error("Движок pid %s не удалось остановить", self._process.pid)
        return StopReport(stopped=False, elapsed_s=time.time() - started,
                          stopped_by="", exit_code=self._process.poll(), steps=steps)


def wait_vram_release(timeout_s: float = VRAM_RELEASE_TIMEOUT_S,
                      free_mb: float = VRAM_FREE_MB,
                      poll_s: float = 1.0) -> str:
    """
    Ждёт, пока карты отдадут память после остановки движка

    Возвращает заметку для протокола, а не исключение: машина без `nvidia-smi`
    (например, разработка на ноутбуке) обязана переживать перебор, просто без
    этой проверки. Молча пропускать её тоже нельзя — читатель отчёта должен
    видеть, проверяли VRAM или было нечем.
    """
    started = time.time()
    while True:
        usage = read_usage()
        if not usage:
            return ("nvidia-smi недоступен: освобождение VRAM проверить нечем, "
                    "перебор идёт дальше")
        busiest = max((card.get("memory_used_mb") or 0.0) for card in usage)
        if busiest <= free_mb:
            return f"карты свободны: занято не больше {busiest:.0f} МБ"
        if time.time() - started >= timeout_s:
            return (f"за {timeout_s:.0f} с VRAM не освободилась: занято "
                    f"{busiest:.0f} МБ. Следующая конфигурация может упасть "
                    "с нехваткой памяти не по своей вине")
        time.sleep(poll_s)
