# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "fastapi>=0.115",
#     "uvicorn>=0.30",
#     "requests>=2.32",
#     "pydantic>=2.9",
#     "langchain-openai>=1.1",
#     "langchain-ollama>=1.0",
#     "pyyaml>=6.0",
# ]
# ///
"""
Точка входа сервиса замеров на GPU-сервере

Запускается одной командой, без venv и без Docker:

    BENCHMARK_TOKEN=... uv run service/serve.py --engine http://127.0.0.1:8000/v1

Зависимости объявлены прямо здесь по PEP 723 — `uv` поднимет их сам во
временном окружении. В `requirements.txt` проекта их нет намеренно:
настольное приложение и сборка exe от FastAPI зависеть не должны.

Проброс GPU в контейнер ради `nvidia-smi` не окупается, поэтому Docker
не предлагается даже как опция.

По умолчанию сервис слушает `127.0.0.1` — с этим умолчанием открытый в сеть
порт на машине с картами не появится по недосмотру. Принимать запросы
из локальной сети он начинает только по явной просьбе:

    ... --host 0.0.0.0 --port 8712

Защита на этом порту одна — токен, а с `--allow-engine-control` тот же токен
даёт право перезапускать движок. Порт стоит открывать своей подсети, а не всем.
Развёртывание пошагово — в `docs/deploy-service.md`.
"""

import argparse
import logging
import sys
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русские
# сообщения об ошибках запуска превращаются в мусор. На сервере это не нужно,
# но разрабатывают сервис на Windows — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# Сервис живёт рядом с исходниками приложения и пользуется тем же `core`:
# копия логики замеров разошлась бы с настольной версией в мелочах, а
# сравнивать надо режимы, а не реализации
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from core.engine_info import read_engine_info  # noqa: E402
from core.environment import read_model_facts  # noqa: E402
from service.auth import ENV_VAR, TokenError, load_token  # noqa: E402
from service.config import ServiceSettings  # noqa: E402

logger = logging.getLogger("service")


# Порт сервиса. Не 8000 и не 8080: там обычно уже стоит сам движок
DEFAULT_PORT = 8712
# Белый список конфигураций лежит рядом с сервисом, на его машине. По сети
# приходит только идентификатор из этого файла — ни аргументов, ни путей
DEFAULT_CONFIGS_NAME = "engine_configs.yaml"
# По умолчанию слушаем только петлю: открытый в сеть порт на GPU-сервере —
# это доступ к машине с картами, и умолчанием такое быть не должно. Выйти
# наружу можно, но исключительно попросив явно ключом `--host`
BIND_HOST = "127.0.0.1"
# Адрес «слушать все интерфейсы». Вынесен константой, потому что упоминается
# и в справке, и в предупреждении при запуске
ANY_HOST = "0.0.0.0"


def parse_args(argv=None) -> argparse.Namespace:
    """Разбор аргументов запуска: порт, адрес движка, токен"""
    parser = argparse.ArgumentParser(
        prog="serve.py",
        description="Сервис замеров производительности LLM на GPU-сервере",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"порт сервиса (по умолчанию {DEFAULT_PORT})")
    parser.add_argument("--host", default=BIND_HOST,
                        help=f"на каком адресе слушать (по умолчанию {BIND_HOST} — "
                             f"только с самой машины). Чтобы принимать запросы "
                             f"из локальной сети, укажите {ANY_HOST}")
    parser.add_argument("--engine", default="http://127.0.0.1:8000/v1",
                        help="адрес API движка инференса")
    parser.add_argument("--model", default="",
                        help="имя модели; пусто — сервис спросит у самого движка")
    parser.add_argument("--inference", default="llama.cpp",
                        help="название движка: от него зависит выбор клиента")
    parser.add_argument("--api-key", default="local",
                        help="ключ API движка, у локальных сборок произвольный")
    parser.add_argument("--token-file", default="",
                        help=f"файл с токеном доступа (права 600); "
                             f"иначе берётся из переменной {ENV_VAR}")
    parser.add_argument("--log-level", default="info",
                        choices=("debug", "info", "warning", "error"))
    # Перебор конфигураций — единственная возможность сервиса запускать
    # процессы. Флаг выставляется на сервере руками и осознанно: без него
    # эндпоинты перебора не регистрируются вовсе, и это видно в схеме OpenAPI
    parser.add_argument("--allow-engine-control", action="store_true",
                        help="разрешить перебор конфигураций: сервис получит "
                             "право останавливать и запускать движок по белому "
                             "списку из --engine-configs")
    parser.add_argument("--engine-configs", default="",
                        help=f"файл белого списка конфигураций (права 600); "
                             f"по умолчанию {DEFAULT_CONFIGS_NAME} рядом с сервисом")
    # Замер пропускной способности ОЗУ идёт один раз при старте, до того как
    # сервис начнёт принимать запросы: память за время его работы не меняется,
    # а нагружать машину в момент замера движка нельзя
    parser.add_argument("--no-memory-bench", dest="memory_bench",
                        action="store_false",
                        help="не мерить пропускную способность ОЗУ при старте "
                             "(по умолчанию замер идёт и его результат "
                             "попадает в каждый прогон)")
    parser.set_defaults(memory_bench=True)
    return parser.parse_args(argv)


def build_settings(args: argparse.Namespace) -> ServiceSettings:
    """
    Собирает настройки сервиса и падает, если чего-то не хватает

    Модель и квантование спрашиваются у движка: сервис затем и написан, чтобы
    в результат уходило снятое с машины, а не набранное в поле формы. Заданное
    ключом `--model` имя при этом остаётся тем, о чём сервис просит движок:
    у Ollama и у сервера с несколькими весами лишний тег меняет то, что
    реально считается.

    Спрашивается всё это ровно один раз, здесь. Раньше `/health` читал факты
    у движка второй раз и своим чтением: значения могли разойтись, а на
    молчащем движке такой запрос вешал ответ на десятки секунд. Теперь
    снятое при старте едет в настройки и оттуда же отдаётся клиенту.
    """
    token = load_token(args.token_file or None)

    facts = read_model_facts(args.engine, args.api_key, args.model)
    model = args.model or facts.get("model", "")
    if not model:
        raise SystemExit(
            f"Движок по адресу {args.engine} не ответил, и имя модели взять "
            "неоткуда. Поднимите движок или задайте --model."
        )

    configs = args.engine_configs or str(Path(__file__).resolve().parent
                                         / DEFAULT_CONFIGS_NAME)

    return ServiceSettings(
        engine_url=args.engine,
        model=model,
        # Имя, названное самим движком, — отдельно от того, о котором просят:
        # клиенту важно и то и другое, а `/health` не имеет права выдавать
        # настройку за факт
        engine_model=facts.get("model", ""),
        quantization=facts.get("quantization", ""),
        inference=args.inference,
        api_key=args.api_key,
        host=args.host,
        port=args.port,
        token=token,
        allow_engine_control=bool(args.allow_engine_control),
        engine_configs=configs,
        memory_bench=bool(args.memory_bench),
    )


def main(argv=None) -> int:
    """Поднимает сервис; без токена не стартует вовсе"""
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        settings = build_settings(args)
    except TokenError as e:
        # Без токена сервис не поднимается: значения по умолчанию нет,
        # и «временно без пароля» здесь не предусмотрено
        print(f"Сервис не запущен: {e}", file=sys.stderr)
        return 2

    info = read_engine_info(settings.engine_url, settings.api_key, settings.model)
    logger.info("Движок: %s, модель %s, квантование %s", settings.engine_url,
                settings.model, settings.quantization or "движок не назвал")
    logger.info("Контекст движка: %s (%s), слотов: %s",
                info.context_limit or "неизвестен", info.source or "источник не ответил",
                info.slots if info.slots is not None else "неизвестно")

    whitelist = None
    if settings.allow_engine_control:
        # Кривой белый список обязан ронять запуск, а не выясняться в середине
        # перебора: к тому моменту движок уже будет остановлен
        from service.sweep import WhitelistError, load_whitelist
        try:
            whitelist = load_whitelist(settings.engine_configs)
        except WhitelistError as e:
            print(f"Сервис не запущен: {e}", file=sys.stderr)
            return 3
        logger.warning("Перебор конфигураций разрешён: %d конфигураций из %s, "
                       "исходная — «%s»", len(whitelist.configs),
                       settings.engine_configs, whitelist.baseline)
        for note in whitelist.notes:
            logger.warning("Белый список: %s", note)

    # Скорость памяти меряется один раз, до того как сервис начнёт принимать
    # запросы. Ради этого замер и переехал в старт: он занимает несколько
    # секунд и гигабайты, а во время прогона движка такая нагрузка испортила
    # бы сам прогон. Память за время работы сервиса не меняется, поэтому
    # результат подставляется в каждый замер как есть
    bandwidth = None
    if settings.memory_bench:
        from core.memory_bench import scan_thread_scaling

        logger.info("Замер скорости ОЗУ (несколько секунд, до приёма запросов)...")
        # Развёртка по числу потоков, а не один замер на всех ядрах: пики
        # у операций разные — копирование упирается в контроллер раньше
        # чтения, и снятая целиком «лучшая по копированию» попытка занижала
        # чтение. Заодно по форме кривой видно число каналов памяти. Стоит
        # это секунды: точек пять-шесть, и каждая укладывается в секунду
        bandwidth = scan_thread_scaling()
        if bandwidth.error:
            logger.warning("Скорость ОЗУ не измерена: %s. Прогоны пойдут "
                           "без неё", bandwidth.error)
        else:
            logger.info("Скорость ОЗУ: %s", bandwidth.title)
    else:
        logger.info("Замер скорости ОЗУ выключен ключом --no-memory-bench")

    import uvicorn

    from service.app import create_app

    if settings.host == BIND_HOST:
        logger.info("Сервис слушает http://%s:%d — только с этой машины. "
                    "Чтобы принимать запросы из сети, запустите с --host %s",
                    settings.host, settings.port, ANY_HOST)
    else:
        # Об открытом порте на машине с картами человек должен узнать при
        # запуске, а не когда к сервису придёт кто-то посторонний
        logger.warning("Сервис слушает http://%s:%d и принимает запросы из сети. "
                       "Единственная защита — токен%s. Порт стоит открыть только "
                       "своей подсети", settings.host, settings.port,
                       ", а он же даёт право перезапускать движок"
                       if settings.allow_engine_control else "")
    uvicorn.run(create_app(settings, whitelist, memory_bandwidth=bandwidth),
                host=settings.host, port=settings.port,
                log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
