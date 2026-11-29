"""
Окружение замера: карты, драйвер, движок и его фактическая командная строка

Числа замера без окружения читаются неправильно. «45 ток/сек» ничего не
значит, пока неизвестно, влезла модель в VRAM целиком или частью ушла
в системную память, и с какими флагами поднят движок. Раньше параметры
запуска вбивались руками — и врали при первой же невнимательности:
показательный замер «2087.70 t/s» получился на сервере, где сломанный
скрипт запуска убрал `--ctx-size` и поднял четыре слота вместо одного.
Ровно это ловит `environment_mismatch`.

Модуль работает и на самом GPU-сервере, и по сети из настольного
приложения — просто по сети большая часть полей окажется пустой.
Отсутствие `nvidia-smi`, чужие права на `/proc`, движок на другой машине —
не ошибки: поле остаётся пустым, а причина записывается в `notes`. Замер
из-за окружения падать не должен, он и без него остаётся замером.

Внешние команды вызываются фиксированными списками аргументов, без `shell`
и без единой строки, пришедшей от пользователя: модуль исполняется в том
числе внутри сервиса, принимающего запросы по HTTP.

Отсюда же берутся «факты» — то, что снято с движка и потому не нуждается
в ручном вводе: имя модели, квантование, версия сборки, командная строка,
карты и потолок контекста. Собирает их `engine_facts`, накладывает на шапку
прогона `apply_facts`. Правило одно: факт главнее введённого руками, а
поле, которое снять не удалось, остаётся ручным — и помечено как ручное.
Ошибиться в поле формы легко, и молча выдавать ошибку за замер нельзя.
"""

import logging
import os
import platform
import re
import socket
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import requests

from core.engine_info import EngineInfo, read_engine_info, root_url
from core.launch_flags import parse_launch
from core.hardware import Hardware, collect_hardware

logger = logging.getLogger(__name__)


# Поля `nvidia-smi`. Разделены на постоянные (карта, драйвер, объём памяти)
# и меняющиеся к моменту замера (занятая память, загрузка, мощность,
# температура, троттлинг): вторые снимаются до и после прогона, и по разнице
# видно, грелась ли карта соседней нагрузкой
SMI_STATIC = ("index", "name", "driver_version", "memory.total")
SMI_USAGE = ("index", "memory.used", "utilization.gpu", "power.draw",
             "power.limit", "temperature.gpu", "clocks_throttle_reasons.active")

# Справочный запрос перед замером: движок, не ответивший за десять секунд,
# не ответит и позже, а держать из-за него прогон незачем
PROBE_TIMEOUT = 10.0
# Столько же на внешнюю команду. `nvidia-smi` на здоровой машине отвечает
# за десятые доли секунды, а на больной висит бесконечно
COMMAND_TIMEOUT = 10.0

# Адреса, по которым движок заведомо крутится на этой же машине. Всё
# остальное проверяется через адреса самого хоста: командную строку чужого
# сервера читать неоткуда, и выдумывать её нельзя
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", ""})


@dataclass
class GpuCard:
    """Одна карта: что за неё сказал `nvidia-smi`"""

    index: int
    name: str = ""
    # Мегабайты; None — поле не пришло или пришло «[N/A]»
    memory_total_mb: Optional[float] = None
    memory_used_mb: Optional[float] = None
    utilization_pct: Optional[float] = None
    power_w: Optional[float] = None
    power_limit_w: Optional[float] = None
    temperature_c: Optional[float] = None
    # Битовая маска причин троттлинга. «0x0000000000000000» означает, что
    # карта не сбрасывала частоты, и это тоже надо знать: замер на греющейся
    # карте несопоставим с замером на холодной
    throttle: str = ""


@dataclass
class Environment:
    """Всё, что удалось узнать о машине и движке до начала замеров"""

    gpus: List[GpuCard] = field(default_factory=list)
    driver_version: str = ""
    cuda_version: str = ""
    os_name: str = ""
    kernel: str = ""
    hostname: str = ""
    # Фактическая командная строка движка из `/proc`. Пустая строка означает
    # «прочитать не удалось», а не «движок запущен без флагов»
    engine_command: str = ""
    # Что движок рассказал о себе сам: потолок контекста, слоты, модель
    engine_version: str = ""
    # Какой это движок — llama.cpp, vLLM, Ollama или SGLang. Опознаётся по
    # тому, какой из справочных эндпоинтов ответил: путь у каждого свой.
    # Пустая строка — «опознать не удалось», и в форме останется выбранное
    # руками: неверно названный движок в истории хуже пустого поля
    engine_kind: str = ""
    engine_context_limit: Optional[int] = None
    engine_slots: Optional[int] = None
    engine_context_source: str = ""
    engine_props: Dict[str, object] = field(default_factory=dict)
    # KV-кэш и спекулятивный декодинг, как их описал движок в `/metrics`.
    # Оба меняют числа замера: прогон с fp8-кэшем и прогон с fp16 или
    # со спекуляцией и без неё класть на один график без пометки нельзя.
    # Пустой словарь — движок не сказал, а не «выключено»
    engine_kv_cache: Dict[str, object] = field(default_factory=dict)
    engine_spec_decode: Dict[str, object] = field(default_factory=dict)
    # Модель и квантование так, как их назвал сам движок. Пустая строка —
    # «снять не удалось»; подставлять сюда введённое руками нельзя, иначе
    # факт станет неотличим от ошибки в поле формы
    engine_model: str = ""
    engine_quantization: str = ""
    # Крутится ли движок на этой же машине. От этого зависит, можно ли считать
    # фактами о движке местные карты и командную строку: при замере по сети
    # из настольного приложения карты принадлежат столу, а не серверу
    engine_local: bool = True
    # Паспорт машины: плата, процессор, память и шина PCIe. Заполняется там же,
    # где карты, — на самом сервере; по сети остаётся пустым с заметкой внутри
    hardware: Hardware = field(default_factory=Hardware)
    # Причины, по которым прогон нельзя считать чистым: слотов больше одного,
    # контекст меньше заявленного. Пустой список — расхождений не нашли
    mismatch: List[str] = field(default_factory=list)
    # Почему то или иное поле осталось пустым. Без этого «карт нет»
    # неотличимо от «nvidia-smi не установлен»
    notes: List[str] = field(default_factory=list)

    def with_memory_bandwidth(self, bandwidth) -> "Environment":
        """
        Кладёт в паспорт готовый замер скорости ОЗУ и отдаёт себя же

        Замер снимается один раз — при старте сервиса, — а не перед каждым
        прогоном: память за время его работы не меняется, зато нагрузка
        от замера пришлась бы ровно на то время, когда на машине меряют
        движок. Поэтому во всех прогонах одного сервиса лежит одно и то же
        число, и это правда о машине, а не о моменте.

        Пустой замер поле не трогает: «не измеряли» и «измерили ноль» —
        разные вещи.
        """
        if bandwidth is not None:
            self.hardware.memory.bandwidth = bandwidth
        return self

    @property
    def has_mismatch(self) -> bool:
        """Окружение расходится с заявленным — прогон помечается"""
        return bool(self.mismatch)

    def to_dict(self) -> Dict[str, object]:
        """JSON-совместимое представление для схемы результата"""
        return {
            "hostname": self.hostname,
            "os": self.os_name,
            "kernel": self.kernel,
            "driver_version": self.driver_version,
            "cuda_version": self.cuda_version,
            "gpus": [
                {
                    "index": card.index,
                    "name": card.name,
                    "memory_total_mb": card.memory_total_mb,
                    "memory_used_mb": card.memory_used_mb,
                    "utilization_pct": card.utilization_pct,
                    "power_w": card.power_w,
                    "power_limit_w": card.power_limit_w,
                    "temperature_c": card.temperature_c,
                    "throttle": card.throttle,
                }
                for card in self.gpus
            ],
            "engine_command": self.engine_command,
            "engine_version": self.engine_version,
            "engine_kind": self.engine_kind,
            "engine_context_limit": self.engine_context_limit,
            "engine_slots": self.engine_slots,
            "engine_context_source": self.engine_context_source,
            "engine_props": dict(self.engine_props),
            "engine_kv_cache": dict(self.engine_kv_cache),
            "engine_spec_decode": dict(self.engine_spec_decode),
            "engine_model": self.engine_model,
            "engine_quantization": self.engine_quantization,
            "engine_local": self.engine_local,
            "hardware": self.hardware.to_dict(),
            "environment_mismatch": list(self.mismatch),
            "notes": list(self.notes),
        }

    def gpu_names(self) -> List[str]:
        """Имена карт — тем же списком, каким их ждёт конфиг прогона"""
        return [card.name for card in self.gpus if card.name]


# --- Разбор вывода nvidia-smi ------------------------------------------------
#
# Разбор отделён от вызова: на машине без карты проверить его иначе нечем,
# а формат вывода — единственное, что здесь можно сломать.


def parse_number(value: str) -> Optional[float]:
    """
    Число из ячейки `nvidia-smi` или None

    «[N/A]», «[Not Supported]» и пустая ячейка — обычное дело: часть карт
    не отдаёт мощность, часть не отдаёт температуру. Это не повод потерять
    остальные поля строки.
    """
    text = (value or "").strip()
    if not text or text.startswith("["):
        return None
    # `nounits` убирает единицы не везде: у мощности остаётся « W»
    match = re.match(r"^-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    return float(match.group(0))


def parse_smi_csv(text: str, fields: Sequence[str]) -> List[Dict[str, str]]:
    """
    Строки CSV без заголовка в словари по именам запрошенных полей

    Строка с другим числом колонок отбрасывается целиком: сдвиг на одно поле
    превратил бы температуру в объём памяти, а такое молча пропускать нельзя.
    """
    rows: List[Dict[str, str]] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != len(fields):
            logger.warning("Строка nvidia-smi не разобрана: колонок %d, ждали %d",
                           len(parts), len(fields))
            continue
        rows.append(dict(zip(fields, parts)))
    return rows


def _card_index(row: Dict[str, str]) -> int:
    """Номер карты; неразобранный номер — минус один, а не исключение"""
    number = parse_number(row.get("index", ""))
    return int(number) if number is not None else -1


def cards_from_rows(static_rows: Sequence[Dict[str, str]],
                    usage_rows: Sequence[Dict[str, str]] = ()) -> List[GpuCard]:
    """Собирает карты из двух наборов строк: постоянного и снимка нагрузки"""
    usage_by_index = {_card_index(row): row for row in usage_rows}
    cards: List[GpuCard] = []
    for row in static_rows:
        index = _card_index(row)
        usage = usage_by_index.get(index, {})
        cards.append(GpuCard(
            index=index,
            name=row.get("name", ""),
            memory_total_mb=parse_number(row.get("memory.total", "")),
            memory_used_mb=parse_number(usage.get("memory.used", "")),
            utilization_pct=parse_number(usage.get("utilization.gpu", "")),
            power_w=parse_number(usage.get("power.draw", "")),
            power_limit_w=parse_number(usage.get("power.limit", "")),
            temperature_c=parse_number(usage.get("temperature.gpu", "")),
            throttle=usage.get("clocks_throttle_reasons.active", ""),
        ))
    return cards


# --- Вызовы наружу -----------------------------------------------------------


def _run(command: Sequence[str], timeout: float = COMMAND_TIMEOUT) -> Optional[str]:
    """
    Внешняя команда фиксированным списком аргументов; беда — None

    Ни `shell=True`, ни склейки строк: модуль исполняется внутри сервиса,
    который принимает запросы по сети, и единственная безопасная форма
    вызова здесь — список неизменяемых аргументов.
    """
    try:
        proc = subprocess.run(list(command), capture_output=True, text=True,
                              timeout=timeout, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError) as e:
        logger.info("Команда %s недоступна: %s", command[0], type(e).__name__)
        return None
    if proc.returncode != 0:
        logger.info("Команда %s вернула код %d", command[0], proc.returncode)
        return None
    return proc.stdout


def _query_smi(fields: Sequence[str]) -> List[Dict[str, str]]:
    """Один запрос к `nvidia-smi` по списку полей"""
    out = _run(["nvidia-smi", f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader,nounits"])
    if out is None:
        return []
    return parse_smi_csv(out, fields)


def read_gpus() -> Tuple[List[GpuCard], str, str]:
    """
    Карты, версия драйвера и версия CUDA

    Returns:
        (карты, версия драйвера, заметка о том, почему список пуст)
    """
    static_rows = _query_smi(SMI_STATIC)
    if not static_rows:
        return [], "", ("nvidia-smi не отвечает: карты, VRAM и драйвер "
                        "остались неизвестны")

    # Снимок нагрузки — отдельным запросом: часть полей поддерживают не все
    # карты, и отказ по одному полю не должен унести с собой имя и объём VRAM
    usage_rows = _query_smi(SMI_USAGE)
    note = "" if usage_rows else "nvidia-smi не отдал загрузку и мощность карт"

    driver = ""
    for row in static_rows:
        if row.get("driver_version"):
            driver = row["driver_version"]
            break

    return cards_from_rows(static_rows, usage_rows), driver, note


def read_usage() -> List[Dict[str, object]]:
    """
    Повторный снимок нагрузки карт — тем же вызовом, что и до прогона

    Разница «до» и «после» показывает, грелась ли карта соседней нагрузкой:
    прогон на карте, занятой чужой задачей, сравнивать с обычным нельзя.
    """
    snapshot = []
    for row in _query_smi(SMI_USAGE):
        snapshot.append({
            "index": _card_index(row),
            "memory_used_mb": parse_number(row.get("memory.used", "")),
            "utilization_pct": parse_number(row.get("utilization.gpu", "")),
            "power_w": parse_number(row.get("power.draw", "")),
            "temperature_c": parse_number(row.get("temperature.gpu", "")),
            "throttle": row.get("clocks_throttle_reasons.active", ""),
        })
    return snapshot


def read_cuda_version() -> str:
    """Версия CUDA из шапки `nvidia-smi`; не нашли — пустая строка"""
    out = _run(["nvidia-smi"])
    if not out:
        return ""
    match = re.search(r"CUDA Version:\s*([0-9.]+)", out)
    return match.group(1) if match else ""


def read_os() -> Tuple[str, str]:
    """
    Название ОС и ядро

    На Linux человекочитаемое имя лежит в `/etc/os-release`; `platform` там
    отдаёт только «Linux», а по нему дистрибутив не восстановить.
    """
    kernel = f"{platform.system()} {platform.release()} {platform.machine()}".strip()
    name = ""
    try:
        with open("/etc/os-release", encoding="utf-8") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    name = line.split("=", 1)[1].strip().strip('"')
                    break
    except OSError:
        name = ""
    if not name:
        name = f"{platform.system()} {platform.release()}".strip()
    return name, kernel


# --- Командная строка движка -------------------------------------------------


def host_port(base_url: str) -> Tuple[str, Optional[int]]:
    """Хост и порт из адреса движка; порт по умолчанию берётся из схемы"""
    parsed = urlparse(base_url if "://" in base_url else f"http://{base_url}")
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    return (parsed.hostname or ""), port


def is_local_host(host: str) -> bool:
    """
    Крутится ли движок на этой же машине

    Проверка обязательна: `/proc` расскажет только про свои процессы, и
    командная строка, прочитанная по номеру порта у чужого адреса, была бы
    командной строкой постороннего процесса.
    """
    if (host or "").lower() in LOOPBACK_HOSTS:
        return True
    try:
        own = {info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None)}
        asked = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except (socket.gaierror, OSError, UnicodeError):
        return False
    return bool(own & asked)


def _listening_inode(port: int) -> Optional[str]:
    """Inode слушающего сокета на порту по данным `/proc/net/tcp`"""
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(path, encoding="utf-8") as f:
                lines = f.readlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 10:
                continue
            local = parts[1]
            state = parts[3]
            # 0A — LISTEN. Установленные соединения на том же порту сюда
            # тоже попадают, а их inode принадлежит клиенту, не движку
            if state != "0A" or ":" not in local:
                continue
            try:
                local_port = int(local.rsplit(":", 1)[1], 16)
            except ValueError:
                continue
            if local_port == port:
                return parts[9]
    return None


def _pid_by_inode(inode: str) -> Optional[int]:
    """Процесс, которому принадлежит сокет с этим inode"""
    target = f"socket:[{inode}]"
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    for entry in entries:
        if not entry.isdigit():
            continue
        fd_dir = f"/proc/{entry}/fd"
        try:
            handles = os.listdir(fd_dir)
        except OSError:
            # Чужой процесс: прочитать его дескрипторы не дали. Это штатная
            # ситуация, а не ошибка — идём дальше
            continue
        for handle in handles:
            try:
                if os.readlink(f"{fd_dir}/{handle}") == target:
                    return int(entry)
            except OSError:
                continue
    return None


def read_engine_command(base_url: str) -> Tuple[str, str]:
    """
    Фактическая командная строка движка по владельцу порта

    Returns:
        (командная строка, заметка о причине пустого результата)
    """
    host, port = host_port(base_url)
    if not port:
        return "", "в адресе движка нет порта: владельца найти не по чему"
    if not is_local_host(host):
        return "", (f"движок на {host}, а не на этой машине: командную строку "
                    "чужого процесса прочитать неоткуда")
    if platform.system() != "Linux":
        return "", "командная строка процесса читается только на Linux, через /proc"

    inode = _listening_inode(port)
    if inode is None:
        return "", f"слушающего сокета на порту {port} в /proc/net/tcp нет"

    pid = _pid_by_inode(inode)
    if pid is None:
        return "", (f"владелец порта {port} не найден: дескрипторы чужих "
                    "процессов читать не дали")

    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read()
    except OSError:
        return "", f"/proc/{pid}/cmdline недоступен: не хватает прав"

    parts = [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]
    if parts and os.path.basename(parts[0]) == "ollama":
        try:
            with open(f"/proc/{pid}/environ", "rb") as stream:
                variables = stream.read().split(b"\0")
            for value in variables:
                if re.fullmatch(rb"OLLAMA_(?:KV_CACHE_TYPE=[a-zA-Z0-9_]+|NUM_PARALLEL=[0-9]+)", value):
                    parts.insert(0, value.decode("ascii"))
        except OSError:
            pass
    return " ".join(parts), ""


# Веб-серверы общего назначения. Их имя в заголовке `Server` говорит о том,
# на чём написан HTTP-слой, а не о сборке движка: vLLM и SGLang стоят на
# uvicorn, и он отвечает своим именем даже на 404 от несуществующего `/props`.
# Ровно так «uvicorn» и уезжало в поле версии движка вместо номера сборки
GENERIC_SERVERS = frozenset({
    "uvicorn", "gunicorn", "hypercorn", "granian", "daphne", "waitress",
    "werkzeug", "nginx", "apache", "openresty", "caddy", "envoy",
    "istio-envoy", "cloudflare", "litespeed", "python",
    # http.server из стандартной библиотеки: «BaseHTTP/0.6 Python/3.12.15».
    # Так отвечает Strata — и это версия Python, а не движка
    "basehttp",
})


def engine_version_from_header(header: str) -> str:
    """
    Версия движка из заголовка `Server` — или пусто, если там веб-сервер

    Имя сверяется по первому слову: заголовок бывает и «nginx/1.25.3».
    """
    text = (header or "").strip()
    name = text.split("/", 1)[0].strip().lower()
    return "" if not name or name in GENERIC_SERVERS else text


def read_engine_server_header(base_url: str) -> str:
    """
    Версия сборки движка из заголовка `Server`

    llama.cpp кладёт туда своё имя, часть сборок — ещё и номер. Отдельного
    эндпоинта версии у него нет, а знать сборку надо: числа одной и той же
    модели расходятся между сборками движка сильнее, чем между прогонами.

    Последний источник, а не первый: заголовок ставит веб-слой, и у половины
    движков он к движку отношения не имеет вовсе.
    """
    try:
        resp = requests.get(f"{root_url(base_url)}/props", timeout=PROBE_TIMEOUT)
        return engine_version_from_header(resp.headers.get("Server", ""))
    except requests.RequestException:
        return ""


# Канонические названия движков — ровно те, которыми справочник наполняется
# по умолчанию (`storage/references.DEFAULT_INFERENCES`). Определённое имя
# подставляется в форму и заводит запись справочника, поэтому написание должно
# совпадать буква в букву: иначе рядом заведётся второй «vllm» строчными
ENGINE_LLAMA_CPP = "llama.cpp"
ENGINE_VLLM = "vLLM"
ENGINE_OLLAMA = "Ollama"
ENGINE_SGLANG = "SGLang"

# Опознание по своему эндпоинту: путь, движок и ключи, под которыми там лежит
# номер версии. Порядок важен — сначала пути, которые есть ровно у одного
# движка, и лишь потом общий `/version`: его держит и vLLM, и часть сборок
# SGLang, и по нему одному их не различить
ENGINE_PROBES: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("/api/version", ENGINE_OLLAMA, ("version",)),
    ("/get_server_info", ENGINE_SGLANG, ("version", "sglang_version",
                                         "server_version")),
    ("/version", ENGINE_VLLM, ("version",)),
)

# Слова, по которым движок узнаётся в командной строке запуска. Проверяется
# по подстроке: `vllm serve`, `python -m vllm.entrypoints.openai.api_server`
# и `/opt/venv/bin/vllm` — всё это один и тот же движок
ENGINE_COMMAND_MARKS: Tuple[Tuple[str, str], ...] = (
    ("sglang", ENGINE_SGLANG),
    ("vllm", ENGINE_VLLM),
    ("ollama", ENGINE_OLLAMA),
    ("llama-server", ENGINE_LLAMA_CPP),
    ("llama_server", ENGINE_LLAMA_CPP),
    ("llama.cpp", ENGINE_LLAMA_CPP),
    ("llama-cpp", ENGINE_LLAMA_CPP),
)


def engine_kind_from_command(command: str) -> str:
    """
    Движок по командной строке запуска — или пусто, если её нечем узнать

    Строка снимается с самого процесса, поэтому источник надёжнее любых
    признаков по HTTP. Порядок важен: `sglang.launch_server` запускается
    питоном, у которого в пути может встретиться и слово vllm.
    """
    text = (command or "").lower()
    if not text:
        return ""
    for mark, engine in ENGINE_COMMAND_MARKS:
        if mark in text:
            return engine
    return ""


def engine_kind_from_props(props: Optional[Dict[str, object]]) -> str:
    """
    llama.cpp по ответу `/props` — единственный движок, у которого он есть

    Пустой словарь значит «`/props` не ответил», а не «движок без полей»:
    у vLLM и SGLang этого пути нет вовсе, и они отвечают на него 404.
    """
    return ENGINE_LLAMA_CPP if props else ""


def read_engine_identity(base_url: str, api_key: str = "local",
                         props: Optional[Dict[str, object]] = None,
                         command: str = "") -> Tuple[str, str]:
    """
    Движок и версия его сборки, снятые с самого движка

    Спрашивают все по-разному: у vLLM это `GET /version` (`{"version":
    "0.27.1"}`), у Ollama — `/api/version`, SGLang держит номер в
    `/get_server_info`, а у llama.cpp своего эндпоинта нет вовсе — там
    `build_info` из `/props`. Раз путь у каждого свой, ответивший путь
    заодно и называет движок: догадка тут не нужна.

    Args:
        base_url: адрес API движка
        api_key: ключ API
        props: уже прочитанный `/props`, чтобы не спрашивать его второй раз
        command: командная строка запуска, если её удалось снять

    Returns:
        `(движок, версия)`; любая половина может остаться пустой — движок
        молчит или отвечает не тем. Выдумывать нельзя: неверно названный
        движок в истории хуже пустого поля
    """
    root = root_url(base_url)

    engine = engine_kind_from_props(props)
    version = _fact_text((props or {}).get("build_info"))
    if engine and version:
        return engine, version

    for path, kind, keys in ENGINE_PROBES:
        data = _get_json(f"{root}{path}", api_key)
        if not isinstance(data, dict):
            continue
        for key in keys:
            text = _fact_text(data.get(key))
            if text:
                logger.info("Движок назвал себя: %s %s (%s)", kind, text, path)
                return engine or kind, version or text
        # Путь ответил, но номера в нём нет: движок всё равно опознан
        engine = engine or kind

    # Заголовок `Server` — последняя надежда: llama.cpp пишет туда своё имя,
    # а имена веб-серверов отброшены ещё в `engine_version_from_header`
    header = read_engine_server_header(base_url)
    if header and not version:
        version = header
    if not engine and header.lower().startswith("llama"):
        engine = ENGINE_LLAMA_CPP

    # Командная строка вернее всего, но она есть только у движка на этой же
    # машине — по сети из настольного приложения её не снять
    return engine or engine_kind_from_command(command), version


def read_engine_version(base_url: str, api_key: str = "local") -> str:
    """Только версия сборки: движок при этом опознаётся тем же опросом"""
    return read_engine_identity(base_url, api_key)[1]


def engine_alive(base_url: str, api_key: str = "local",
                 timeout: float = 5.0) -> bool:
    """
    Отвечает ли движок вообще — один дешёвый запрос, без разбора содержимого

    Нужно ровно для одного вопроса: продолжать прогон или он уже бессмысленен.
    Движок, упавший на длинном промпте, не оживёт сам, а каждый следующий тест
    будет ждать своего таймаута — полчаса стука в мёртвый порт вместо честного
    «движок отвалился на таком-то тесте».

    Проверяются два пути: `/health` есть у llama.cpp, vLLM и SGLang,
    а `/v1/models` — у всех, включая Ollama. Любой ответ, даже 404, означает,
    что порт слушает живой процесс; беда — только отказ соединения и таймаут.
    """
    root = root_url(base_url)
    for path in ("/health", "/v1/models"):
        try:
            requests.get(f"{root}{path}",
                         headers={"Authorization": f"Bearer {api_key}"},
                         timeout=timeout)
            return True
        except requests.RequestException:
            continue
    return False


def read_engine_props(base_url: str) -> Dict[str, object]:
    """
    Полезные поля `/props` llama.cpp: модель, квантизация, слоты, контекст

    Ответ целиком в результат не кладём: там лежит весь jinja-шаблон чата
    на десяток килобайт, и в схеме результата ему не место.
    """
    try:
        resp = requests.get(f"{root_url(base_url)}/props", timeout=PROBE_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}

    props: Dict[str, object] = {}
    for key in ("model_alias", "model_path", "model_ftype", "total_slots",
                "chat_template_kwargs", "build_info", "model_size"):
        if key in data:
            props[key] = data[key]

    settings = data.get("default_generation_settings")
    if isinstance(settings, dict) and "n_ctx" in settings:
        props["n_ctx"] = settings["n_ctx"]
    return props


# --- Факты о модели: имя и квантование ---------------------------------------
#
# Ровно то, что владелец сегодня вбивает руками и в чём проще всего ошибиться.
# Разбор отделён от сети: числовой код `model_ftype`, имя файла GGUF и флаги
# командной строки — чистые функции над строками, и проверяются они без движка.


# Числовые коды `model_ftype` из llama.cpp (`enum llama_ftype`). Часть сборок
# отдаёт в `/props` не строку «Q4_K_M», а её номер, и номер этот не выдумать:
# 15 — не «пятнадцать бит», а вполне определённая схема квантования
FTYPE_CODES: Dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_1_SOME_F16",
    7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
    12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S",
    17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
    22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S",
    27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M",
    32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE",
}

# Обозначение квантования внутри имени файла или модели. Требование цифры
# после «Q» здесь не косметика: без него «Qwen3-32B» превратился бы
# в квантование «Qwen3»
QUANT_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])("
    r"IQ\d+(?:_[A-Za-z0-9]+)*"
    r"|Q\d+(?:_[A-Za-z0-9]+)*"
    r"|UD-Q\d+(?:_[A-Za-z0-9]+)*"
    r"|BF16|FP16|FP8(?:_[A-Za-z0-9]+)*|F16|F32"
    r"|MXFP4(?:_[A-Za-z0-9]+)*|TQ\d_\d"
    r"|AWQ|GPTQ|INT8|INT4|W8A8|W4A16"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Флаги, которыми квантование задаётся движку из командной строки: так его
# называют vLLM и SGLang, у которых в весах отдельного поля нет
QUANT_FLAGS = ("--quantization", "--quant", "-q")

# Расширения весов: в имени модели им не место, а в `model_path` они всегда
MODEL_EXTENSIONS = (".gguf", ".safetensors", ".bin", ".pt", ".pth")


def parse_quantization(value: Any) -> str:
    """
    Квантование из `model_ftype`: строкой или числовым кодом

    Сборки llama.cpp отдают это поле по-разному — «Q4_K_M», «MOSTLY_Q4_K_M»
    и просто 15. Неизвестный код даёт пустую строку: выдуманное обозначение
    хуже отсутствующего, потому что его нельзя отличить от замеренного.
    """
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, int):
        return FTYPE_CODES.get(value, "")
    if isinstance(value, float):
        return FTYPE_CODES.get(int(value), "") if value.is_integer() else ""

    text = str(value).strip()
    if not text:
        return ""
    # Целое числом в строке — тот же код, просто приехавший текстом
    if re.fullmatch(r"-?\d+", text):
        return FTYPE_CODES.get(int(text), "")
    # «MOSTLY_Q4_K_M», «mostly Q4_K_M - Medium» — приставка и хвост описания
    # к делу не относятся
    text = re.sub(r"^(?:MOSTLY|LLAMA_FTYPE_MOSTLY|ALL)[ _]", "", text,
                  flags=re.IGNORECASE)
    text = text.split(" - ")[0].strip()
    match = QUANT_PATTERN.search(text)
    return match.group(1).upper() if match else ""


def quantization_from_name(name: str) -> str:
    """
    Квантование из имени файла или модели: `...-Q4_K_M.gguf` → `Q4_K_M`

    Имя весов почти всегда содержит схему квантования, и это единственный
    источник, когда движок своего поля не отдаёт вовсе. Берётся последнее
    совпадение: в `Qwen3-Q8-repack-Q4_K_M.gguf` схема — та, что ближе к концу.
    """
    text = (name or "").strip()
    if not text:
        return ""
    for extension in MODEL_EXTENSIONS:
        if text.lower().endswith(extension):
            text = text[: -len(extension)]
            break
    found = QUANT_PATTERN.findall(text)
    if not found:
        return ""
    # `UD-Q4_K_XL` — приставка каталога unsloth, обозначение начинается с «Q»
    return found[-1].upper().replace("UD-", "")


def quantization_from_command(command: str) -> str:
    """
    Квантование из командной строки движка: `--quantization awq`, `-q gptq`

    У vLLM и SGLang схема задаётся флагом запуска, а не лежит в весах.
    Читается это только вместе с фактической командной строкой — то есть
    там, где движок поднят на той же машине.
    """
    parts = (command or "").split()
    for index, part in enumerate(parts):
        name, _, inline = part.partition("=")
        if name not in QUANT_FLAGS:
            continue
        value = inline or (parts[index + 1] if index + 1 < len(parts) else "")
        value = value.strip().strip("\"'")
        if value and not value.startswith("-"):
            return value.upper()
    return ""


def model_name_from_path(path: str) -> str:
    """Имя модели из пути к весам: без каталогов и без расширения"""
    text = (path or "").strip().replace("\\", "/")
    if not text:
        return ""
    text = text.rsplit("/", 1)[-1]
    for extension in MODEL_EXTENSIONS:
        if text.lower().endswith(extension):
            return text[: -len(extension)]
    return text


def _get_json(url: str, api_key: str = "local",
              body: Optional[Dict[str, object]] = None) -> Optional[Dict]:
    """Справочный запрос к движку с разбором JSON; любая беда — None"""
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        if body is None:
            resp = requests.get(url, headers=headers, timeout=PROBE_TIMEOUT)
        else:
            resp = requests.post(url, json=body, headers=headers,
                                 timeout=PROBE_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _facts_from_props(props: Dict[str, object]) -> Tuple[str, str]:
    """Имя и квантование из `/props` llama.cpp"""
    alias = props.get("model_alias")
    path = props.get("model_path")

    name = str(alias).strip() if isinstance(alias, str) else ""
    if not name and isinstance(path, str):
        name = model_name_from_path(path)

    quantization = parse_quantization(props.get("model_ftype"))
    if not quantization and isinstance(path, str):
        quantization = quantization_from_name(path)
    if not quantization and name:
        quantization = quantization_from_name(name)
    return name, quantization


def _facts_from_models(base_url: str, api_key: str, model: str, props=None) -> Tuple[str, str]:
    """
    Имя и квантование из `/v1/models` — так отвечают vLLM и SGLang

    Берётся запись запрошенной модели, а не первая попавшаяся: сервер
    с несколькими весами вернул бы квантование соседней.
    """
    data = _get_json(f"{root_url(base_url)}/v1/models", api_key)
    entries = (data or {}).get("data")
    if not isinstance(entries, list) or not entries:
        return "", ""

    chosen = None
    for entry in entries:
        if isinstance(entry, dict) and model and entry.get("id") == model:
            chosen = entry
            break
    if chosen is None:
        chosen = entries[0] if isinstance(entries[0], dict) else None
    if chosen is None:
        return "", ""

    name = str(chosen.get("id") or "").strip()
    meta = chosen.get("meta")
    if props is not None and isinstance(meta, dict) and (len(entries) == 1 or name == model):
        size = meta.get("size")
        if type(size) is int and size > 0:
            props.setdefault("model_size", size)
    quantization = ""
    for key in ("quantization", "quantization_method", "quant_method"):
        value = chosen.get(key)
        if isinstance(value, str) and value.strip():
            quantization = value.strip().upper()
            break
    config = chosen.get("quantization_config")
    if not quantization and isinstance(config, dict):
        value = config.get("quant_method") or config.get("quantization")
        if isinstance(value, str) and value.strip():
            quantization = value.strip().upper()
    if not quantization and name:
        quantization = quantization_from_name(name)
    return name, quantization


def _quantization_from_ollama(base_url: str, api_key: str, model: str) -> str:
    """
    Квантование у Ollama: `details.quantization_level` из `/api/show`

    Имя модели оттуда не берётся намеренно: `/api/show` отвечает про тот тег,
    о котором спросили, и вернуть его как «факт» значило бы выдать ручной
    ввод за замер.
    """
    if not model:
        return ""
    data = _get_json(f"{root_url(base_url)}/api/show", api_key, {"model": model})
    details = (data or {}).get("details")
    if isinstance(details, dict):
        level = details.get("quantization_level")
        if isinstance(level, str) and level.strip():
            return level.strip().upper()
    info = (data or {}).get("model_info")
    if isinstance(info, dict):
        return parse_quantization(info.get("general.file_type"))
    return ""


def read_model_facts(base_url: str, api_key: str = "local", model: str = "",
                     props: Optional[Dict[str, object]] = None,
                     command: str = "") -> Dict[str, str]:
    """
    Что движок сам говорит о модели: точное имя и схема квантования

    Источники перебираются по очереди, до заполнения обоих полей: `/props`
    llama.cpp, `/v1/models` vLLM и SGLang, `/api/show` Ollama, а в самом
    конце — флаги фактической командной строки движка.

    Returns:
        словарь с ключами `model` и `quantization`; ключа, который снять
        не удалось, в словаре нет вовсе
    """
    if props is None:
        props = read_engine_props(base_url)

    name, quantization = _facts_from_props(props or {})

    if not name or not quantization or (props and not props.get("model_size")):
        other_name, other_quantization = _facts_from_models(base_url, api_key, model, props)
        name = name or other_name
        quantization = quantization or other_quantization

    if not quantization:
        quantization = _quantization_from_ollama(base_url, api_key, model)

    if not quantization and command:
        quantization = quantization_from_command(command)

    facts: Dict[str, str] = {}
    if name:
        facts["model"] = name
    if quantization:
        facts["quantization"] = quantization
    return facts


# --- Проверка расхождений ----------------------------------------------------


def normalize_model_name(name: str) -> str:
    """
    Имя модели, приведённое к сравнимому виду

    Одну и ту же модель называют по-разному: `Qwen3-32B` в поле формы и
    `qwen3-32b-instruct-q4_k_m.gguf` на диске сервера. Сравнивать такие
    строки посимвольно бессмысленно, поэтому убирается всё, что о самой
    модели не говорит: каталоги, расширение весов, суффикс квантования,
    регистр и разделители.
    """
    text = (name or "").strip().replace("\\", "/")
    if not text:
        return ""
    text = text.rsplit("/", 1)[-1]
    for extension in MODEL_EXTENSIONS:
        if text.lower().endswith(extension):
            text = text[: -len(extension)]
            break
    # Суффикс квантования — часть имени файла, а не имени модели: одна и та же
    # модель в Q4_K_M и Q8_0 остаётся одной моделью
    text = QUANT_PATTERN.sub("", text)
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def model_mismatch(declared: str, actual: str) -> str:
    """
    Расхождение заявленной модели с фактической — словами или пустая строка

    Сравнение намеренно мягкое. Придираться к записи имени нельзя: движок
    отдаёт то имя файла, то алиас, то путь, и жалоба на каждый такой случай
    приучила бы не читать предупреждения вовсе. Ругаемся только на явное
    расхождение — когда ни одно имя не вложено в другое.
    """
    left = normalize_model_name(declared)
    right = normalize_model_name(actual)
    if not left or not right:
        return ""
    if left == right or left in right or right in left:
        return ""
    return (f"в конфиге заявлена модель «{declared}», а движок отдаёт "
            f"«{actual}»: замер сделан не на той модели, о которой строка "
            "рассказывает")


def environment_mismatch(slots: Optional[int], context_limit: Optional[int],
                         expected_context: Optional[int] = None,
                         declared_model: str = "",
                         actual_model: str = "") -> List[str]:
    """
    Расхождения окружения с заявленным — то, ради чего написан модуль

    Чистая функция без сети: именно эти случаи испортили замер
    в исследовании, и проверять их надо на синтетических данных, а не
    поднимая движок с четырьмя слотами.

    Args:
        slots: сколько слотов у движка (`total_slots` в `/props`)
        context_limit: потолок контекста, прочитанный у движка
        expected_context: потолок, заявленный в конфиге прогона
        declared_model: модель, названная человеком в конфиге
        actual_model: модель, которую назвал сам движок

    Returns:
        список причин; пустой список означает «расхождений нет»
    """
    reasons: List[str] = []

    if slots is not None and slots > 1:
        reasons.append(
            f"движок запущен с {slots} слотами: заявленный контекст делится "
            "между ними, и замер идёт не на том контексте, что указан в конфиге"
        )

    if expected_context and context_limit and context_limit < expected_context:
        reasons.append(
            f"движок держит {context_limit} ток. контекста при заявленных "
            f"{expected_context}: сборка поднялась не с теми флагами"
        )

    if expected_context and not context_limit:
        reasons.append(
            "потолок контекста у движка прочитать не удалось: заявленные "
            f"{expected_context} ток. проверить нечем"
        )

    model_reason = model_mismatch(declared_model, actual_model)
    if model_reason:
        reasons.append(model_reason)

    return reasons


# --- Факты и их приоритет над ручным вводом ----------------------------------


# Чем заполнено поле шапки прогона. Разница между «замерили» и «человек
# написал» важнее самого значения: первому можно верить, второе стоит
# перепроверить, и читатель таблицы должен видеть, что перед ним
SOURCE_ENGINE = "engine"   # снято замером у движка
SOURCE_USER = "user"       # введено человеком в интерфейсе

# Какой факт какое поле шапки прогона перекрывает. Имена по обе стороны
# исторические и переименованию не подлежат: по левым ключам окно подставляет
# значения в форму, по правым база и отчёт читают уже готовые прогоны
FACT_FIELDS: Dict[str, str] = {
    "model": "model",
    "quantization": "quantization",
    "engine": "inference",
    "engine_version": "inference_version",
    "launch": "launch_args",
    "gpu_models": "gpu_models",
    "gpu_count": "gpu_count",
}

# Значения, которые фактом не являются, как бы они ни выглядели. «Неизвестно»
# в поле — это отсутствие данных, и подставлять его вместо введённого руками
# было бы потерей, а не уточнением
NOT_A_FACT = frozenset({"", "неизвестно", "unknown", "n/a", "none", "-"})


def _fact_text(value: object) -> str:
    """Строковый факт или пустая строка, если сниматься было нечему"""
    if not isinstance(value, str):
        return ""
    text = value.strip()
    return "" if text.lower() in NOT_A_FACT else text


def _meaningful(value: object) -> bool:
    """Есть ли в поле хоть что-то, кроме пустоты и нуля"""
    if isinstance(value, str):
        return bool(_fact_text(value))
    if isinstance(value, (list, tuple, dict)):
        return bool(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return value is not None


def engine_facts(env) -> Dict[str, object]:
    """
    Факты о движке, снятые замером: то, что не надо вводить руками

    Args:
        env: `Environment` или его словарь (`to_dict`)

    Returns:
        словарь с ключами `model`, `quantization`, `engine`, `engine_version`,
        `launch`, `gpu_models` (список), `gpu_count` (int) и `context_limit`.
        Ключа, который снять не удалось, в словаре нет вовсе — пустая строка
        и «неизвестно» сюда не попадают
    """
    data = env.to_dict() if hasattr(env, "to_dict") else dict(env or {})
    facts: Dict[str, object] = {}

    for key, source in (("model", "engine_model"),
                        ("quantization", "engine_quantization"),
                        ("engine", "engine_kind"),
                        ("engine_version", "engine_version")):
        text = _fact_text(data.get(source))
        if text:
            facts[key] = text

    # Карты и командная строка — факты о машине, где стоит движок. При замере
    # по сети из приложения здесь были бы карты рабочего стола, а это не
    # уточнение, а подмена: такое поле остаётся ручным
    if data.get("engine_local", True):
        launch = _fact_text(data.get("engine_command"))
        if launch:
            facts["launch"] = launch

        names = [_fact_text(card.get("name")) for card in (data.get("gpus") or [])
                 if isinstance(card, dict)]
        names = [name for name in names if name]
        if names:
            facts["gpu_models"] = names
            facts["gpu_count"] = len(names)

    limit = data.get("engine_context_limit")
    if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
        facts["context_limit"] = limit

    return facts


def apply_facts(target: Dict, facts: Dict) -> Dict:
    """
    Накладывает факты на шапку прогона

    Факт всегда главнее ручного ввода: человек ошибается в поле формы, движок
    о себе не врёт. Если факта нет — остаётся ручное значение, но помеченное
    как ручное, чтобы в отчёте было видно, чему верить.

    Returns:
        НОВЫЙ словарь; рядом с полями лежит `sources` — по каждому затронутому
        полю `SOURCE_ENGINE` или `SOURCE_USER`
    """
    merged = dict(target or {})
    sources: Dict[str, str] = dict(merged.get("sources") or {})
    facts = dict(facts or {})

    for fact_key, field_name in FACT_FIELDS.items():
        value = facts.get(fact_key)
        if _meaningful(value):
            merged[field_name] = value
            sources[field_name] = SOURCE_ENGINE
        elif _meaningful(merged.get(field_name)):
            sources[field_name] = SOURCE_USER

    merged["sources"] = sources
    return merged


def collect_environment(base_url: str, api_key: str = "local", model: str = "",
                        expected_context: Optional[int] = None,
                        engine_info: Optional[EngineInfo] = None,
                        with_hardware: bool = True,
                        memory_bench: bool = False,
                        with_gpus: bool = True) -> Environment:
    """
    Собирает окружение целиком; наружу не выпускает ни одного исключения

    Каждый источник деградирует сам по себе: нет `nvidia-smi` — пусты карты,
    нет прав на `/proc` — пуста командная строка, движок на другой машине —
    пусто и то и другое. Замер идёт в любом случае, а причины пустоты лежат
    в `notes`.

    Args:
        base_url: адрес API движка
        api_key: ключ API
        model: имя модели — нужно Ollama и серверу с несколькими весами
        expected_context: заявленный в конфиге потолок контекста
        engine_info: уже прочитанные параметры движка, если они есть
        with_hardware: снимать ли паспорт машины. Сбор идёт секунды и зовёт
            `dmidecode`, поэтому справочные вызовы вроде проверки связи
            вправе от него отказаться
        memory_bench: мерить ли пропускную способность ОЗУ. По умолчанию нет:
            замер сам нагружает машину, а рядом идёт замер движка. Включать
            его имеет смысл до прогона, а не во время
        with_gpus: снимать ли карты этой машины. Отключается там, где движок
            крутится на другом сервере: карты рабочего стола к его замеру
            отношения не имеют, а в отчёте выглядели бы картами сервера
    """
    env = Environment()
    env.hostname = platform.node()
    env.os_name, env.kernel = read_os()

    if with_hardware:
        env.hardware = collect_hardware(memory_bench=memory_bench)

    if with_gpus:
        cards, driver, note = read_gpus()
        env.gpus = cards
        env.driver_version = driver
        if note:
            env.notes.append(note)
        if cards:
            env.cuda_version = read_cuda_version()
    else:
        env.notes.append("карты не снимались: движок на другой машине, "
                         "а карты этой к его замеру отношения не имеют")

    # Параметры движка читает план 03 — второго такого чтения быть не должно
    env.engine_command, command_note = read_engine_command(base_url)
    if command_note:
        env.notes.append(command_note)
    dtype = parse_launch(env.engine_command).kv_cache_dtype
    info = engine_info or read_engine_info(base_url, api_key, model, **({"kv_dtype": dtype} if dtype else {}))
    env.engine_context_limit = info.context_limit
    env.engine_slots = info.slots
    env.engine_context_source = info.source
    if info.kv_cache:
        env.engine_kv_cache = info.kv_cache.to_dict()
    if info.spec_decode:
        # Только конфигурация: накопленные счётчики — это статистика чужого
        # трафика на машине, а снимок окружения уходит на публичный портал.
        # Долю принятых на своих запросах лестница параллельности считает
        # по разности снимков и кладёт в свои детали
        env.engine_spec_decode = {
            "enabled": True,
            "draft_length": info.spec_decode.draft_length,
            "source": "/metrics → vllm:spec_decode_*",
        }
    if not info.known and info.tried:
        env.notes.append("потолок контекста не прочитан: " + "; ".join(info.tried))

    env.engine_props = read_engine_props(base_url)
    # Номер сборки важнее имени движка: числа одной и той же модели расходятся
    # между сборками сильнее, чем между прогонами. `build_info` есть не везде,
    # и тогда остаётся заголовок `Server`
    build = env.engine_props.get("build_info")
    # Командную строку читаем до опроса: по ней движок узнаётся вернее всего,
    # и она же остаётся последним доводом, когда справочные пути молчат

    # У vLLM, Ollama и SGLang номер версии лежит в своём эндпоинте, а `/props`
    # нет вовсе — и заголовок `Server` от их веб-слоя даёт «uvicorn». Тем же
    # опросом опознаётся и сам движок: путь, который ответил, у каждого свой
    env.engine_kind, probed_version = read_engine_identity(
        base_url, api_key, props=env.engine_props, command=env.engine_command)
    env.engine_version = str(build) if build else probed_version
    if not env.engine_kind:
        env.notes.append("движок не опознан: ни один справочный путь не ответил, "
                         "и в результат уйдёт выбранный руками")
    # `/props` знает про слоты даже тогда, когда потолок контекста прочитан
    # из другого источника и `slots` остался пустым
    if env.engine_slots is None:
        slots = env.engine_props.get("total_slots")
        if isinstance(slots, int) and not isinstance(slots, bool):
            env.engine_slots = slots

    env.engine_local = is_local_host(host_port(base_url)[0])

    # Имя модели и квантование — то, что сегодня вбивается руками и врёт чаще
    # всего. Спрашиваем движок; ответа нет — поля остаются пустыми, и наверх
    # уйдёт ручной ввод с пометкой «ручной».
    # К молчащему движку второй раз не ходим: каждый источник ждёт своего
    # таймаута, и на неотвечающем адресе они складываются в минуты ожидания
    # перед прогоном, который всё равно упадёт на прогреве
    engine_answered = bool(env.engine_props) or info.known or info.slots is not None
    if engine_answered:
        model_facts = read_model_facts(base_url, api_key, model, env.engine_props,
                                       env.engine_command)
    else:
        model_facts = {}
        quantization = quantization_from_command(env.engine_command)
        if quantization:
            model_facts["quantization"] = quantization
    env.engine_model = model_facts.get("model", "")
    env.engine_quantization = model_facts.get("quantization", "")
    if not env.engine_model:
        env.notes.append("движок не назвал модель: в результат уйдёт та, "
                         "что задана руками")
    if not env.engine_quantization:
        env.notes.append("квантование у движка прочитать не удалось: ни "
                         "model_ftype, ни имени весов, ни флага запуска")

    env.mismatch = environment_mismatch(env.engine_slots, env.engine_context_limit,
                                        expected_context,
                                        declared_model=model,
                                        actual_model=env.engine_model)
    if env.mismatch:
        logger.warning("Окружение расходится с заявленным: %s", "; ".join(env.mismatch))

    return env
