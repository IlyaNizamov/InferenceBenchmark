"""
Оркестрация прогона: пройти по реестру и собрать результат

Порядок тестов берётся из реестра и не зависит от того, в каком порядке
пользователь расставил галочки. Это часть методики: движок держит состояние
между запросами (очередь, кэш префикса, прогретые CUDA-графы), и прогон,
собранный в другом порядке, даст другие числа.
"""

import logging
import traceback
from datetime import datetime
from typing import Callable, Dict, Optional

from core.context import RunConfig, RunContext
from core.environment import apply_facts, engine_alive, engine_facts
from core.launch_flags import parse_launch
from core.registry import (
    METHODOLOGY_VERSION,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_SKIPPED,
    TESTS,
    TestOutcome,
    TestSpec,
)
from core.sampling import DEFAULT_SEED, SamplingProfile, engine_defaults
from runner.result import RunResult

logger = logging.getLogger(__name__)


def _outcome_for(spec: TestSpec, context: RunContext,
                 done: Dict[str, TestOutcome]) -> TestOutcome:
    """
    Считает один тест реестра

    Тест, уже посчитанный внутри соседнего, забирается из его `nested` — так
    устроен префилл. Дальше решает галочка: снятая даёт пропуск без причины,
    она и так очевидна. Выбранный тест может оказаться бессмысленным в этой
    конфигурации прогона (параллельный при параллельности 1) — тогда причина
    обязана уехать в результат: пустая колонка без объяснения читается как
    сбой замера. Тест без своего запуска, за который никто не посчитал
    метрики, — это пропускная способность без параллельного прогона.
    """
    for outcome in done.values():
        if spec.id in outcome.nested:
            return outcome.nested[spec.id]

    if not context.enabled(spec.id):
        return TestOutcome(status=STATUS_SKIPPED)

    reason = spec.skip_reason(context) if spec.skip_reason else ""
    if reason:
        logger.info("Тест «%s» пропущен: %s", spec.name, reason)
        context.report(f"Тест «{spec.name}» пропущен — {reason}")
        return TestOutcome(status=STATUS_SKIPPED, reason=reason)

    if spec.run is not None:
        return spec.run(context)

    return TestOutcome(status=STATUS_OK)


def _redistribute(outcomes: Dict[str, TestOutcome]):
    """
    Раскладывает метрики по тестам, которые их объявили

    Тест вправе посчитать чужую метрику: пропускная способность снимается
    с тех же параллельных запросов, что и средняя скорость, а гонять их второй
    раз нельзя — это была бы другая нагрузка на движок. В схеме результата
    метрика при этом обязана лежать у своего теста, иначе искать её придётся
    перебором.
    """
    measured: Dict[str, object] = {}
    for outcome in outcomes.values():
        measured.update(outcome.metrics)

    for spec in TESTS:
        outcome = outcomes[spec.id]
        outcome.metrics = {
            metric.key: measured[metric.key]
            for metric in spec.metrics
            if metric.key in measured
        }


def _determinism(outcomes: Dict[str, TestOutcome],
                 sampling: Optional[SamplingProfile] = None) -> Dict[str, object]:
    """
    Гарантирован ли детерминизм прогона и чем он держится

    Единственный тест, который сегодня сообщает об отказе движка принять
    `seed`, — лестница префилла: она проходит через `StreamClient` и видит
    откат на минимальное тело запроса. Если лестница не гонялась, признак
    остаётся положительным, но подтверждать его нечем — об этом сказано
    в заметках.

    Профиль сэмплирования кладётся сюда же, а не в шапку прогона: он и есть
    условие воспроизводимости. С версии методики 3 значения задаёт движок
    из настроек модели, и прогон, про который неизвестно, чем он сэмплировал,
    сравнивать не с чем — поэтому в результат уходит и источник значений.
    """
    notes = []
    guaranteed = True

    prefill = outcomes.get('prefill')
    reported = prefill.details.get('determinism_guaranteed') if prefill else None

    if reported is False:
        guaranteed = False
        notes.append("движок не принял seed, запрос ушёл без него: "
                     "строку нельзя сравнивать с прогонами, где seed прошёл")
    elif reported is None:
        notes.append("лестница префилла не гонялась, поддержку seed движком "
                     "проверить было нечем")

    if prefill and prefill.details.get('cache_polluted'):
        notes.append("движок переиспользовал KV на точках лестницы: "
                     "анти-кэш-маркер не сработал, префилл занижен")

    # Тест длины контекста ходит по собственному клиенту и об отказе движка
    # принять seed узнаёт отдельно. Без этой ветки прогон, где гонялся только
    # он, молча деградировал бы до «детерминизм гарантирован»
    scaling = outcomes.get('context_scaling')
    if scaling and scaling.details.get('determinism_guaranteed') is False:
        guaranteed = False
        if not any("seed" in note for note in notes):
            notes.append("движок не принял seed на тесте длины контекста: "
                         "вердикты по иголке могут разойтись между прогонами")

    # Проверка исправности сборки ходит по своим клиентам и об отказе движка
    # принять seed узнаёт отдельно. Для неё это не мелочь: без seed блок
    # повторяемости пропускается, и знать почему должен читатель таблицы
    quality = outcomes.get('quality')
    if quality and quality.details.get('determinism_guaranteed') is False:
        guaranteed = False
        if not any("seed" in note for note in notes):
            notes.append("движок не принял seed на проверке исправности сборки: "
                         "блок повторяемости пропущен")

    # Агентская траектория ходит по собственному клиенту: `tools` в теле —
    # рискованное поле, и движок, не понявший его, роняет весь набор
    # необязательных полей вместе с seed
    trajectory = outcomes.get('agent_trajectory')
    if trajectory and trajectory.details.get('determinism_guaranteed') is False:
        guaranteed = False
        if not any("seed" in note for note in notes):
            notes.append("движок не принял seed на агентской траектории: "
                         "вердикты по ходам могут разойтись между прогонами")

    # Клиент langchain откатывается на минимальное тело так же, как SSE-клиент:
    # движок, ругнувшийся на необязательное поле, получает повтор без всех
    # сразу — вместе с `seed`. Замеры скорости после такого отката несопоставимы
    # с остальными, и молчать об этом нельзя
    speeds = [outcomes.get(test_id)
              for test_id in ('seq_no_so', 'seq_so', 'par_no_so', 'par_so')]
    if any(outcome is not None
           and outcome.details.get('determinism_guaranteed') is False
           for outcome in speeds):
        guaranteed = False
        if not any("seed" in note for note in notes):
            notes.append("движок не принял необязательные поля тела на замерах "
                         "скорости: запросы ушли без seed, повторить их байт "
                         "в байт нельзя")

    profile = sampling or engine_defaults()
    if not profile.explicit:
        notes.append("значения сэмплирования движок о себе не сообщает: применены "
                     "его собственные, то есть настройки модели. Сравнивать этот "
                     "прогон можно только с прогоном на той же сборке")

    return {
        "seed": profile.seed if profile.seed is not None else DEFAULT_SEED,
        "guaranteed": guaranteed,
        "notes": notes,
        "sampling": {
            "temperature": profile.temperature,
            "top_p": profile.top_p,
            "top_k": profile.top_k,
            "source": profile.source,
            "summary": profile.describe(),
        },
    }


def run_benchmark(config: RunConfig,
                  progress: Optional[Callable[[str], None]] = None,
                  environment: Optional[Dict[str, object]] = None) -> RunResult:
    """
    Прогоняет выбранные тесты и собирает схему результата

    Args:
        config: что и на чём мерить, какие тесты выбраны
        progress: колбэк для сообщений о ходе прогона
        environment: окружение сервера от `core.environment`. Собирает его
            тот, кто знает, где исполняется прогон: по сети карт и командной
            строки движка всё равно не видно, и пустой объект там честнее
            выдуманного. Отсюда же берутся факты о движке — они перекрывают
            введённое руками в шапке результата

    Returns:
        RunResult со статусом каждого теста реестра
    """
    context = RunContext(config, progress)

    logger.info("=" * 80)
    logger.info("ЗАПУСК БЕНЧМАРКА")
    logger.info("Модель: %s", config.model)
    logger.info("Инференс: %s", config.inference)
    logger.info("URL: %s", config.base_url)
    logger.info("GPU: %s", config.gpu_models)
    logger.info("=" * 80)
    # По идентификатору прогон воспроизводится: из него собираются
    # анти-кэш-маркеры, а значит и промпты всех холодных замеров
    logger.info("Идентификатор прогона: %s", context.run_id)

    started_at = datetime.now().isoformat(timespec="seconds")
    outcomes: Dict[str, TestOutcome] = {}

    # Движок, упавший посреди прогона, не оживёт сам: оставшиеся тесты будут
    # по очереди ждать своих таймаутов, и прогон растянется на десятки минут
    # стука в мёртвый порт. Поэтому после провалившегося теста движок
    # проверяется одним дешёвым запросом, и остаток прогона честно
    # пропускается с указанием, на чём именно движок отвалился
    engine_lost = ""

    try:
        context.warmup()
        for spec in TESTS:
            if engine_lost:
                outcomes[spec.id] = TestOutcome(status=STATUS_SKIPPED,
                                                reason=engine_lost)
                continue

            outcomes[spec.id] = _outcome_for(spec, context, outcomes)

            if (outcomes[spec.id].status == STATUS_FAILED
                    and not engine_alive(config.base_url, config.api_key)):
                engine_lost = (f"движок перестал отвечать на тесте «{spec.name}»: "
                               "остаток прогона пропущен")
                logger.error("=" * 80)
                logger.error("ДВИЖОК НЕ ОТВЕЧАЕТ ПОСЛЕ ТЕСТА «%s» (%s)",
                             spec.name, config.base_url)
                logger.error("Прогон прерван: остальные тесты ждали бы своих "
                             "таймаутов впустую")
                logger.error("=" * 80)
                context.report(
                    f"Движок не отвечает после теста «{spec.name}». "
                    "Остаток прогона пропущен — смотрите лог самого движка."
                )
    finally:
        context.close()

    _redistribute(outcomes)

    # Тесты, которые запускали, но данных они не дали: об этом должен знать
    # и лог, и пользователь — иначе пустые колонки в CSV читаются
    # как «движок так умеет», а не как «замер не состоялся»
    failed = [spec.name for spec in TESTS
              if outcomes[spec.id].status == STATUS_FAILED]

    if failed:
        logger.warning("=" * 80)
        logger.warning("БЕНЧМАРК ЗАВЕРШЁН, НО ЧАСТЬ ТЕСТОВ НЕ ДАЛА ДАННЫХ: %s",
                       ", ".join(failed))
        logger.warning("Проверьте, жив ли движок инференса: %s", config.base_url)
        logger.warning("=" * 80)
        context.report(
            f"Внимание: не дали результата — {', '.join(failed)}. "
            "Проверьте состояние движка инференса."
        )
    else:
        logger.info("=" * 80)
        logger.info("БЕНЧМАРК ЗАВЕРШЁН УСПЕШНО")
        logger.info("=" * 80)

    errors = [f"{spec.name}: {outcomes[spec.id].error}"
              for spec in TESTS if outcomes[spec.id].error]

    # Условия замера целиком: отчёт строится из этого JSON и должен читаться
    # сам по себе — в том числе из файла, у которого рядом нет ни базы,
    # ни настроек приложения
    target: Dict[str, object] = {
        "inference": config.inference,
        "model": config.model,
        "base_url": config.base_url,
        "launch_args": config.launch,
        "inference_version": config.inference_version or "",
        "description": config.description,
        "gpu_count": config.gpu_count,
        "gpu_models": list(config.gpu_models),
        "parallel": config.parallel,
        "runs": config.runs,
        "long_tokens": config.long_tokens,
        "is_docker": config.is_docker,
        # Квантование руками нигде не вводится: либо его назвал движок, либо
        # поля в результате не будет. Ключ создаётся здесь, чтобы отчёт и база
        # не гадали, куда он подевался у прогонов без фактов
        "quantization": getattr(config, "quantization", "") or "",
    }
    # Разобранная строка запуска: слоты, тип KV-кэша, спекуляция, карт
    # в реплике. Часть этого движок не сообщает ни по одному эндпоинту,
    # а без них прогоны с разной настройкой выглядят сравнимыми
    launch = parse_launch(config.launch)
    if not launch.empty:
        target["launch_facts"] = launch.to_dict()
    # Факт главнее ручного ввода: в поле формы ошибаются, движок о себе
    # не врёт. Чего движок не сказал — остаётся ручным и помечено «user»
    environment = dict(environment or {})
    info = context.cached_engine_info
    recorded_kv = environment.get("engine_kv_cache") or {}
    assumed_ollama_dtype = not recorded_kv.get("dtype") and str(recorded_kv.get("source", "")).startswith("/api/show")
    if info and info.kv_cache and (not recorded_kv or (assumed_ollama_dtype and info.kv_cache.dtype)):
        environment["engine_kv_cache"] = info.kv_cache.to_dict()
    if info and info.spec_decode and not environment.get("engine_spec_decode"):
        environment["engine_spec_decode"] = {"enabled": True, "draft_length": info.spec_decode.draft_length,
                                             "source": "/metrics → vllm:spec_decode_*"}
    if launch.kv_cache_dtype and not environment.get("engine_kv_cache"):
        environment["engine_kv_cache"] = {"dtype": launch.kv_cache_dtype, "source": "строка запуска"}
    if launch.speculative and not environment.get("engine_spec_decode"):
        environment["engine_spec_decode"] = {"enabled": True, "method": launch.speculative_method,
                                             "draft_length": launch.speculative_tokens, "source": "строка запуска"}
    kv = environment.get("engine_kv_cache") or {}
    if (launch.kv_cache_dtype and kv.get("dtype") and kv["dtype"] != launch.kv_cache_dtype
            and kv["dtype"] != "auto" and launch.kv_cache_dtype != "auto"):
        environment.setdefault("environment_mismatch", []).append(
            f"Тип KV в строке запуска {launch.kv_cache_dtype}, движок сообщил {kv['dtype']}")
    target = apply_facts(target, engine_facts(environment))

    # Те же два поля кладутся в конфиг: история сохраняется из него, а не
    # из шапки результата, и без этого квантование с пометками осталось бы
    # только в JSON прогона. Имя модели при этом не подменяется — конфиг
    # ещё может уехать в следующий прогон, а лишний тег у Ollama меняет то,
    # что реально считается
    try:
        config.quantization = str(target.get("quantization") or "")
        config.meta_sources = dict(target.get("sources") or {})
    except AttributeError:
        # Конфиг с фиксированным набором полей — не беда: шапка результата
        # всё равно несёт и то, и другое
        logger.info("Конфиг не принимает поля фактов: они остались в шапке "
                    "результата")

    return RunResult(
        run_id=context.run_id,
        started_at=started_at,
        finished_at=datetime.now().isoformat(timespec="seconds"),
        methodology_version=METHODOLOGY_VERSION,
        measure_mode=config.measure_mode,
        target=target,
        environment=environment,
        determinism=_determinism(outcomes, context.sampling),
        tests=outcomes,
        errors=errors,
    )


def run_benchmark_safe(config: RunConfig,
                       progress: Optional[Callable[[str], None]] = None,
                       environment: Optional[Dict[str, object]] = None):
    """
    То же, но с разбором исключения в текст

    Returns:
        (результат, текст ошибки). Ровно одно из двух заполнено.
    """
    try:
        return run_benchmark(config, progress, environment), ""
    except Exception as e:
        logger.error("=" * 80)
        logger.error("ОШИБКА ПРИ ВЫПОЛНЕНИИ БЕНЧМАРКА")
        logger.error("Тип ошибки: %s", type(e).__name__)
        logger.error("Сообщение: %s", str(e))
        logger.error("-" * 80)
        logger.error(traceback.format_exc())
        logger.error("=" * 80)
        return None, str(e)
