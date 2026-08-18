"""
HTTP-эндпоинты сервиса замеров

Тонкая обёртка над тем же `core` и `runner`, которыми пользуется настольное
приложение. Своей логики замеров здесь нет и быть не должно: две копии
неизбежно разъедутся в мелочах, а сравнивать числа надо между режимами,
а не между реализациями.

Чего сервис не делает по умолчанию: он не запускает и не перезапускает
движок, не читает и не пишет файлы по присланным путям, не ходит по адресам
из запроса. Всё, что он умеет, — прогнать выбранные тесты по движку, адрес
которого задан при запуске, и рассказать про окружение.

Право перезапускать движок появляется только с флагом `--allow-engine-control`
и только по конфигурациям из файла на самой машине сервиса. Без флага
эндпоинты перебора не регистрируются вовсе: их нет ни по своим путям,
ни в схеме OpenAPI. Это не «403 на всякий случай», а отсутствие кода,
который мог бы что-то запустить.
"""

import json
import logging
from typing import Dict, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from core.environment import (
    apply_facts,
    collect_environment,
    engine_facts,
    read_model_facts,
    read_usage,
)
from core.hardware import PcieLinkWatcher, apply_observed
from service.auth import HEADER_NAME, token_ok
from service.config import (
    ModelFacts,
    RunRequest,
    ServiceSettings,
    build_run_config,
    health_payload,
)
from service.jobs import Job, JobManager, RunBusy
from version import __version__

logger = logging.getLogger(__name__)


# Как часто SSE-поток отправляет комментарий-пустышку, если прогресса нет.
# Лестница префилла на длинной точке молчит десятками секунд, а туннель
# и обратные прокси закрывают соединение по бездействию
KEEPALIVE_S = 15.0


def require_token(request: Request) -> str:
    """
    Проверка токена в заголовке; без него — 401 и никакого исполнения

    Проверяются все эндпоинты, включая `/health`: сервис не должен
    подтверждать постороннему даже сам факт, что он тут стоит.
    """
    settings: ServiceSettings = request.app.state.settings
    provided = request.headers.get(HEADER_NAME)
    if not token_ok(provided, settings.token):
        raise HTTPException(
            status_code=401,
            detail=f"нужен верный токен в заголовке {HEADER_NAME}",
        )
    return provided


def _environment_hooks(settings: ServiceSettings, model: str,
                       expected_context: Optional[int], config,
                       bandwidth=None):
    """
    Пара замыканий вокруг прогона: собрать окружение до и дополнить после

    Сбор идёт секунды: `nvidia-smi`, `dmidecode`, `/props`, поиск владельца
    порта. Держать на них ответ `POST /run` незачем — клиент ждёт
    идентификатор прогона, а не отчёт о машине.

    Между вызовами живёт наблюдатель за линком PCIe. Он здесь не ради
    полноты: на простое карта уходит в Gen1 ради энергосбережения, и паспорт,
    снятый до прогона, сообщил бы «PCIe 1.0 x16» про машину с Gen4 x16.
    Правду о шине знает только замер под нагрузкой.

    Returns:
        (сбор до прогона, досбор после)
    """
    watcher = PcieLinkWatcher()

    def collect() -> Dict[str, object]:
        env = collect_environment(
            settings.engine_url, settings.api_key, model,
            expected_context=expected_context).with_memory_bandwidth(bandwidth)

        # Ради этого сервис и появился: карты, командную строку, версию сборки
        # и квантование он снимает с машины, а не переписывает из полей формы.
        # Наложение идёт одной функцией, той же, что и в runner: два места,
        # где факт побеждает ручной ввод, разъехались бы при первой правке
        facts = engine_facts(env)
        manual = {
            "model": config.model,
            "quantization": getattr(config, "quantization", "") or "",
            "inference": getattr(config, "inference", "") or "",
            "inference_version": config.inference_version or "",
            "launch_args": config.launch,
            "gpu_models": list(config.gpu_models),
            "gpu_count": config.gpu_count,
        }
        merged = apply_facts(manual, facts)
        config.gpu_models = list(merged.get("gpu_models") or [])
        config.gpu_count = int(merged.get("gpu_count") or 0)
        config.launch = str(merged.get("launch_args") or "")
        # Движок опознан самим замером — по тому, какой справочный путь ответил.
        # Клиент мог прислать «llama.cpp» просто потому, что это значение по
        # умолчанию, а на порту оказаться vLLM
        if merged.get("inference"):
            config.inference = str(merged["inference"])
        config.inference_version = str(merged.get("inference_version") or "")
        # Имя модели в самом конфиге остаётся тем, о котором просил клиент:
        # оно уезжает в тело запроса к движку, а у Ollama и сервера
        # с несколькими весами лишний тег меняет то, что реально считается.
        # Факт при этом не теряется — он ляжет в шапку результата и, если
        # разошёлся с заявленным, будет назван словами в `environment_mismatch`
        if merged.get("model") and merged["model"] != config.model:
            logger.info("Движок называет модель «%s», в конфиге прогона "
                        "«%s»: в результат уйдёт имя движка",
                        merged["model"], config.model)

        if env.hardware.gpus:
            watcher.start()
        return env.to_dict()

    def after(environment: Dict[str, object]):
        """
        Досбор после прогона: снимок карт и наблюдавшийся максимум линка

        По разнице снимков видно, грелась ли карта соседней нагрузкой. Прогон
        на занятой карте сравнивать с обычным нельзя, и решать это должен
        читатель таблицы, а не сервис.
        """
        usage = read_usage()
        if usage:
            environment["gpus_after"] = usage
        peak = watcher.stop()
        if peak:
            apply_observed(environment.get("hardware") or {}, peak)

    return collect, after


def _sse(event: str, payload: Dict[str, object]) -> str:
    """Одно событие SSE: имя и JSON-тело"""
    body = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {body}\n\n"


def _stream_events(job: Job, after: int):
    """
    Генератор SSE-потока по одному заданию

    Синхронный намеренно: ожидание прогресса блокирующее, и FastAPI унесёт
    такой генератор в пул потоков вместо того, чтобы застопорить цикл событий.
    """
    last = after
    # Всё, что уже случилось, отдаётся сразу: клиент после обрыва туннеля
    # переподключается с номером последнего события и дочитывает пропущенное
    for event in job.events_since(last):
        last = int(event["index"])
        yield _sse("progress", event)

    while not job.finished:
        events = job.wait_for_events(last, KEEPALIVE_S)
        if not events:
            yield ": keepalive\n\n"
            continue
        for event in events:
            last = int(event["index"])
            yield _sse("progress", event)

    # Хвост: события, добежавшие между последним ожиданием и завершением
    for event in job.events_since(last):
        yield _sse("progress", event)

    yield _sse("status", job.to_dict(with_result=False))


def create_app(settings: ServiceSettings, whitelist=None,
               memory_bandwidth=None) -> FastAPI:
    """
    Собирает приложение с уже проверенными настройками запуска

    Args:
        settings: настройки сервиса; в них же лежит признак разрешённого
            управления движком
        whitelist: разобранный белый список конфигураций. Читает его тот,
            кто запускает сервис, — падать на кривом файле надо при старте,
            а не в середине перебора
        memory_bandwidth: скорость ОЗУ, измеренная при старте. Приходит
            готовой, а не меряется здесь: приложение собирается и в проверках,
            и занимать под них гигабайты незачем
    """
    app = FastAPI(
        title="Inference Benchmark Service",
        version=__version__,
        # Публичной документации у сервиса нет: она подтверждала бы
        # постороннему, что за портом стоит именно он. Схема при этом
        # никуда не девается — она отдаётся по токену ниже
        docs_url=None, redoc_url=None, openapi_url=None,
    )
    app.state.settings = settings
    app.state.jobs = JobManager()
    app.state.engine = None
    app.state.sweeps = None
    app.state.memory_bandwidth = memory_bandwidth
    # Модель и квантование, снятые с движка. Читает их старт сервиса — он
    # и так спрашивает движок, чтобы узнать имя модели, — и второй раз
    # за тем же самым сюда никто не ходит: два чтения разъехались бы, а
    # `/health` из-за молчащего движка вставал бы на десятки секунд.
    # Если при старте движок промолчал, факты доберёт фоновый поток
    app.state.model_facts = ModelFacts(
        model=settings.engine_model,
        quantization=settings.quantization,
        reader=lambda: read_model_facts(settings.engine_url, settings.api_key,
                                        settings.model),
    )

    @app.get("/openapi.json")
    def schema(_: str = Depends(require_token)) -> Dict[str, object]:
        """
        Схема сервиса — по токену, как и всё остальное

        Она нужна не для красоты: по ней проверяется главное свойство
        плана 08 — без `--allow-engine-control` эндпоинтов перебора нет
        не только по своим путям, но и в описании сервиса.
        """
        return app.openapi()

    @app.get("/health")
    def health(_: str = Depends(require_token)) -> Dict[str, object]:
        """
        Живость и версии — ответ из памяти, без единого запроса к движку

        Ходить отсюда к движку нельзя ни за чем. `/health` — это ответ
        на вопрос «жив ли сервис», и молчащий движок не имеет права делать
        его похожим на «нет»: справочные запросы на таком адресе стоят
        десятки секунд, а клиент ждёт пятнадцать и объявляет мёртвым сервис.

        Тело собирается в `config.health_payload`: оно ничего не знает
        про HTTP и потому проверяется без сети.
        """
        current = app.state.jobs.current
        return health_payload(
            settings,
            app.state.model_facts.snapshot(),
            busy=current is not None,
            current_run_id=current.run_id if current else "",
            memory_bandwidth=app.state.memory_bandwidth,
        )

    @app.get("/env")
    def environment(_: str = Depends(require_token)) -> Dict[str, object]:
        """
        Окружение: карты, драйвер, ОС, движок и его командная строка

        Кроме полного снимка отдаётся блок `facts` — только то, что снято
        замером и потому не нуждается в ручном вводе. Окно подставляет его
        в поля формы по кнопке проверки связи: ключа, который снять
        не удалось, в блоке нет вовсе, и такое поле остаётся за человеком.
        """
        env = collect_environment(
            settings.engine_url, settings.api_key,
            settings.model).with_memory_bandwidth(app.state.memory_bandwidth)
        snapshot = env.to_dict()
        snapshot["facts"] = engine_facts(env)
        # Раз уж движок ответил, запомним модель и квантование: `/health`
        # спрашивают чаще, а ходить за ними оттуда нельзя вовсе. Сюда
        # человек приходит сам и ждать готов — здесь сбор и стоит
        app.state.model_facts.remember(env.engine_model, env.engine_quantization)
        return snapshot

    @app.post("/run", status_code=202)
    def start_run(request: RunRequest,
                  _: str = Depends(require_token)) -> Dict[str, object]:
        """
        Запускает прогон и сразу отдаёт его идентификатор

        Занятость — не ошибка клиента и не сбой: второй прогон исказил бы
        оба замера через очередь движка и кэш префикса. Поэтому `409`
        с идентификатором того прогона, который сейчас идёт.
        """
        # Перебор конфигураций перезапускает движок между тестами: прогон,
        # начатый в это время, померил бы две разные сборки подряд
        sweeps = app.state.sweeps
        if sweeps is not None and sweeps.busy:
            raise HTTPException(status_code=409, detail={
                "error": "идёт перебор конфигураций, движок перезапускается",
                "sweep_id": sweeps.current.sweep_id if sweeps.current else "",
            })

        config = build_run_config(request, settings)
        model = config.model
        collector, after = _environment_hooks(settings, model,
                                              request.expected_context, config,
                                              app.state.memory_bandwidth)
        try:
            job = app.state.jobs.start(config, collector, after)
        except RunBusy as busy:
            raise HTTPException(status_code=409, detail={
                "error": "сервис занят другим прогоном",
                "run_id": busy.run_id,
            }) from busy

        logger.info("Прогон %s запущен: тесты %s", job.run_id,
                    ", ".join(request.tests))
        return {
            "run_id": job.run_id,
            "status": job.status,
            "tests": list(request.tests),
            "model": model,
            "engine_url": settings.engine_url,
        }

    @app.get("/run/{run_id}")
    def run_state(run_id: str, _: str = Depends(require_token)) -> Dict[str, object]:
        """Статус и результат прогона по схеме `runner.result`"""
        job = app.state.jobs.get(run_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"прогон {run_id} неизвестен")
        return job.to_dict()

    @app.get("/run/{run_id}/events")
    def run_events(run_id: str, after: int = 0,
                   _: str = Depends(require_token)) -> StreamingResponse:
        """
        Прогресс через SSE — тот же текст, что уходит в колбэк runner

        Параметр `after` — номер последнего полученного события. Соединение
        через SSH-туннель рвётся, и переподключение обязано дочитывать
        пропущенное, а не начинать заново.
        """
        job = app.state.jobs.get(run_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"прогон {run_id} неизвестен")
        return StreamingResponse(
            _stream_events(job, max(0, after)),
            media_type="text/event-stream",
            # Прокси, буферизующий ответ, превращает поток прогресса
            # в один пакет по окончании прогона
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.delete("/run/{run_id}")
    def cancel_run(run_id: str, _: str = Depends(require_token)) -> Dict[str, object]:
        """
        Просит прогон остановиться

        Останов кооперативный: запрос, уже ушедший в движок, дойдёт до конца,
        а следующий тест не начнётся. Убивать процесс движка сервис не умеет
        и уметь не должен — это план 08.
        """
        job = app.state.jobs.get(run_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"прогон {run_id} неизвестен")
        if job.finished:
            return {"run_id": run_id, "status": job.status,
                    "note": "прогон уже завершён, останавливать нечего"}
        job.cancel()
        logger.info("Прогон %s остановлен по запросу клиента", run_id)
        return {"run_id": run_id, "status": job.status,
                "note": "остановка произойдёт на ближайшем шаге прогона"}

    # Ниже — эндпоинты перебора конфигураций. Условие обязано остаться
    # условием регистрации, а не проверкой внутри обработчика: пока флаг
    # не выставлен, кода, который запускает процессы, в приложении нет
    if settings.allow_engine_control and whitelist is not None:
        _register_engine_control(app, settings, whitelist)

    return app


def _register_engine_control(app: FastAPI, settings: ServiceSettings, whitelist):
    """
    Подключает перебор конфигураций и чтение лога движка

    Вызывается только при `--allow-engine-control`. Всё, что здесь есть,
    опирается на белый список: снаружи приходит идентификатор конфигурации,
    аргументы запуска берутся с диска сервиса.
    """
    from service.sweep import (
        EngineController,
        SweepBusy,
        SweepManager,
        SweepRequest,
        foreign_engine_running,
        unknown_configs,
    )

    controller = EngineController(whitelist)
    app.state.engine = controller
    app.state.sweeps = SweepManager(controller, settings)

    def _require_own_engine():
        """
        Отказ, если движок поднят не сервисом

        У чужого процесса stdout не перехватить, и честный ответ здесь —
        «лога нет». Пустой список означал бы «движок ничего не написал»,
        а это неправда.
        """
        if not controller.owns_engine:
            raise HTTPException(status_code=409, detail={
                "error": "лога нет: движок запущен не сервисом",
                "note": ("stdout чужого процесса перехватить нельзя. Лог "
                         "появится, когда движок поднимет сам сервис — "
                         "перебором конфигураций"),
            })

    @app.get("/sweep/configs")
    def sweep_configs(_: str = Depends(require_token)) -> Dict[str, object]:
        """Белый список конфигураций: что разрешено запускать на этой машине"""
        return {
            "engine": whitelist.engine,
            "binary": whitelist.binary,
            "common_args": list(whitelist.common_args),
            "baseline": whitelist.baseline,
            "source": whitelist.path,
            "notes": list(whitelist.notes),
            "configs": [config.to_dict() for config in whitelist.configs],
        }

    @app.post("/sweep", status_code=202)
    def start_sweep(request: SweepRequest,
                    _: str = Depends(require_token)) -> Dict[str, object]:
        """
        Запускает перебор по выбранным идентификаторам

        Идентификатор, которого нет в белом списке, — отказ с перечислением
        известных. Аргументов запуска в теле нет и быть не может: схема
        запрещает незнакомые поля.
        """
        missing = unknown_configs(request.configs, whitelist)
        if missing:
            raise HTTPException(status_code=404, detail={
                "error": "таких конфигураций нет в белом списке: "
                         + ", ".join(missing),
                "known": whitelist.ids,
                "note": ("сервис запускает только то, что перечислено в файле "
                         "конфигураций на его машине"),
            })

        if not request.confirm_restart:
            raise HTTPException(status_code=400, detail={
                "error": "перебор перезапускает движок и выключит сервер "
                         "на всё время работы",
                "note": "подтвердите полем confirm_restart",
            })

        if app.state.jobs.busy:
            raise HTTPException(status_code=409, detail={
                "error": "идёт обычный прогон: перезапускать под ним движок нельзя",
                "run_id": app.state.jobs.current.run_id if app.state.jobs.current else "",
            })

        if foreign_engine_running(controller, settings.engine_url):
            raise HTTPException(status_code=409, detail={
                "error": f"на {settings.engine_url} отвечает движок, "
                         "запущенный не сервисом",
                "note": ("чужой процесс сервис не останавливает: им может "
                         "кто-то пользоваться. Остановите его руками, и перебор "
                         "поднимет движок сам"),
            })

        configs = [whitelist.get(config_id) for config_id in request.configs]
        try:
            job = app.state.sweeps.start(request, configs)
        except SweepBusy as busy:
            raise HTTPException(status_code=409, detail={
                "error": "сервис уже перебирает конфигурации",
                "sweep_id": busy.sweep_id,
            }) from busy

        logger.info("Перебор %s запущен: конфигурации %s, тесты %s",
                    job.sweep_id, ", ".join(request.configs), ", ".join(request.tests))
        return {
            "sweep_id": job.sweep_id,
            "status": job.status,
            "configs": list(request.configs),
            "tests": list(request.tests),
            "baseline": whitelist.baseline,
        }

    @app.get("/sweep/{sweep_id}")
    def sweep_state(sweep_id: str, after: int = 0,
                    _: str = Depends(require_token)) -> Dict[str, object]:
        """
        Прогресс и накопленная таблица

        `after` — номер последнего полученного сообщения о ходе дела. Перебор
        идёт часами, и клиент читает его не одним запросом.
        """
        job = app.state.sweeps.get(sweep_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"перебор {sweep_id} неизвестен")
        state = job.to_dict()
        state["progress"] = job.events_since(max(0, after))
        return state

    @app.delete("/sweep/{sweep_id}")
    def cancel_sweep(sweep_id: str,
                     _: str = Depends(require_token)) -> Dict[str, object]:
        """
        Прерывает перебор

        Текущая конфигурация доигрывает до ближайшего шага, следующая
        не начинается, а движок всё равно возвращается на исходную
        конфигурацию: оборванный перебор не имеет права оставить сервер
        на проверочных флагах.
        """
        job = app.state.sweeps.get(sweep_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"перебор {sweep_id} неизвестен")
        if job.finished:
            return {"sweep_id": sweep_id, "status": job.status,
                    "note": "перебор уже завершён, останавливать нечего"}
        job.cancel()
        logger.info("Перебор %s остановлен по запросу клиента", sweep_id)
        return {"sweep_id": sweep_id, "status": job.status,
                "note": ("остановка произойдёт на ближайшем шаге; движок "
                         "вернётся на исходную конфигурацию")}

    @app.get("/engine/log")
    def engine_log(lines: int = Query(default=200, ge=1, le=5000),
                   _: str = Depends(require_token)) -> Dict[str, object]:
        """Хвост лога движка, запущенного сервисом"""
        _require_own_engine()
        # Только строки текущего процесса: буфер общий на весь перебор, и
        # хвост целиком показал бы вперемешку лог предыдущей конфигурации
        own = controller.log.since(controller.process.log_index_at_start)
        tail = own[-lines:]
        return {
            "config_id": controller.config_id,
            "pid": controller.process.pid if controller.process else None,
            "alive": controller.process.alive if controller.process else False,
            "total_lines": controller.log.total,
            "capacity": controller.log.capacity,
            "file": controller.log.path or "",
            "lines": [line.to_dict() for line in tail],
        }

    @app.get("/engine/warnings")
    def engine_warnings(_: str = Depends(require_token)) -> Dict[str, object]:
        """Разобранные предупреждения текущего запуска движка"""
        _require_own_engine()
        found = controller.process.warnings() if controller.process else []
        return {
            "config_id": controller.config_id,
            "warnings": [warning.to_dict() for warning in found],
            "blocking": [warning.to_dict() for warning in found if warning.blocking],
        }

    logger.warning("Управление движком разрешено флагом --allow-engine-control: "
                   "сервис вправе останавливать и запускать %s по %d конфигурациям "
                   "из %s", whitelist.binary, len(whitelist.configs), whitelist.path)
