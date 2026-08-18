"""
Тайминги из контроллера памяти AMD (UMC)

SPD рассказывает, на что модуль рассчитан. Контроллер памяти знает, как он
работает на самом деле: сюда попадают и включённый профиль XMP, и правки,
набранные в BIOS руками, и то, что плата не потянула и урезала сама. Это
последняя инстанция — дальше только сама шина.

Читается всё через SMN — внутреннюю шину процессора. Прямого адреса у неё
нет: в конфигурационном пространстве корневого устройства PCI (0000:00:00.0)
есть пара регистров, индексный и данных. В индексный кладётся адрес внутри
SMN, из второго читается значение. Так же это делает и ядро Linux
(`amd_smn_read`), и Ryzen Master, и ZenTimings — другого пути нет.

Раскладка регистров UMC описана не AMD, а разобрана сообществом; здесь взята
из открытого `ZenStates-Core` (проект ZenTimings, MIT), и слепо ей доверять
нельзя. Поэтому у прочитанного есть три проверки: множитель памяти обязан
дать частоту из ряда DDR, тайминги — попасть в мыслимые пределы, а итоговая
частота — сойтись с той, что показывает SMBIOS. Не сошлось — значит читаем
не то, и в паспорт не идёт ничего.

Две оговорки про сам доступ. Первая: он требует root — конфигурационное
пространство PCI пишет только он. Вторая: индексный регистр один на всю
машину, и ядро пользуется им же (`k10temp` читает через него температуру).
Между записью адреса и чтением данных кто-то может вклиниться, поэтому
каждое значение читается дважды и принимается только совпавшее.

Модуль ничего не решает за паспорт: он отдаёт тайминги и заметку о том,
почему их нет. Разбор регистров — чистая арифметика над числами, и потому
проверяется без единого процессора AMD.
"""

import json
import logging
import os
import re
import struct
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


# Корневое устройство PCI, через которое идёт доступ к SMN, и пара регистров
# в его конфигурационном пространстве: адрес и данные
PCI_ROOT_CONFIG = "/sys/bus/pci/devices/0000:00:00.0/config"
SMN_INDEX_REG = 0x60
SMN_DATA_REG = 0x64

# Контроллеров памяти в процессоре несколько, и их регистры разнесены по SMN
# с шагом в мегабайт адресов. Больше восьми не бывает даже на серверных
UMC_CHANNEL_STEP = 1 << 20
UMC_MAX_CHANNELS = 8

# Регистры канала: признак самого канала и признак установленной планки.
# Пустой канал отвечает мусором, и без этой проверки мусор попал бы в паспорт
UMC_CHANNEL_PRESENT = 0x50DF0
UMC_DIMM1_PRESENT = 0x50000
UMC_DIMM2_PRESENT = 0x50008

# Множитель частоты памяти. У DDR4 он хранится третями, у DDR5 — сотыми
UMC_RATIO_REG = 0x50200

# Опорная частота. Разгон по ней встречается редко и виден по расхождению
# с частотой из SMBIOS
BCLK_MHZ = 100.0

# Регистр режима обновления: из него берётся тип и делитель tRFC
UMC_REFRESH_MODE = 0x5012C

# Регистры tRFC. Их несколько, и заполнен из них не всякий: незанятый
# отвечает одним и тем же числом, которое к таймингам отношения не имеет
DDR4_TRFC_REGS = (0x50260, 0x50264)
DDR4_TRFC_EMPTY = 0x21060138
DDR5_TRFC_REGS = (0x50260, 0x50264, 0x50268, 0x5026C)
DDR5_TRFC_EMPTY = 0x00C00138


# Поля таймингов: «адрес регистра → (имя, старший бит, младший бит)».
# Раскладка DDR4 и DDR5 совпала бы целиком, если бы не первый регистр:
# у DDR5 переехали и множитель, и признаки командной скорости
_COMMON_FIELDS: Dict[int, Tuple[Tuple[str, int, int], ...]] = {
    # tRCD в контроллере разделён на чтение и запись; в классической записи
    # «18-22-22-42» стоит именно tRCD на чтение, он и зовётся здесь `trcd`
    0x50204: (("cl", 5, 0), ("tras", 14, 8), ("trcd", 21, 16),
              ("trcd_wr", 29, 24)),
    0x50208: (("trc", 7, 0), ("trp", 21, 16)),
    0x5020C: (("trrd_s", 4, 0), ("trrd_l", 12, 8), ("trtp", 28, 24)),
    0x50210: (("tfaw", 7, 0),),
    0x50214: (("cwl", 5, 0), ("twtr_s", 12, 8), ("twtr_l", 22, 16)),
    0x50218: (("twr", 7, 0),),
    0x50230: (("trefi", 15, 0),),
}

DDR4_FIELDS: Dict[int, Tuple[Tuple[str, int, int], ...]] = {
    **_COMMON_FIELDS,
    0x50200: (("command_rate_2t", 10, 10), ("gdm", 11, 11)),
}

DDR5_FIELDS: Dict[int, Tuple[Tuple[str, int, int], ...]] = {
    **_COMMON_FIELDS,
    0x50200: (("command_rate_2t", 17, 17), ("gdm", 18, 18)),
}


def registers_to_read(kind: str) -> Tuple[int, ...]:
    """Все адреса, нужные для одного канала: и поля, и отдельные регистры"""
    fields = DDR5_FIELDS if _is_ddr5(kind) else DDR4_FIELDS
    trfc = DDR5_TRFC_REGS if _is_ddr5(kind) else DDR4_TRFC_REGS
    return tuple(sorted(set(fields) | set(trfc)
                        | {UMC_RATIO_REG, UMC_REFRESH_MODE}))


def _is_ddr5(kind: str) -> bool:
    return "5" in (kind or "")


def bit_slice(value: int, high: int, low: int) -> int:
    """Кусок числа с младшего бита по старший включительно"""
    return (value >> low) & ((1 << (high - low + 1)) - 1)


@dataclass
class ControllerTimings:
    """
    Тайминги, выставленные в контроллере памяти

    Считать их вторым мнением к SPD нельзя: SPD — это пожелание модуля,
    а здесь то, чем машина работает. Расходятся они ровно тогда, когда
    тайминги правили руками, — и правда в этом случае здесь.
    """

    kind: str = ""
    channel: Optional[int] = None
    speed_mts: Optional[int] = None
    cl: Optional[int] = None
    trcd: Optional[int] = None
    trcd_wr: Optional[int] = None
    trp: Optional[int] = None
    tras: Optional[int] = None
    trc: Optional[int] = None
    tfaw: Optional[int] = None
    trrd_s: Optional[int] = None
    trrd_l: Optional[int] = None
    twr: Optional[int] = None
    twtr_s: Optional[int] = None
    twtr_l: Optional[int] = None
    trtp: Optional[int] = None
    cwl: Optional[int] = None
    trfc: Optional[int] = None
    trefi: Optional[int] = None
    # «1T» или «2T»: за сколько тактов отдаётся команда. На разгоне это
    # заметная разница, и в SPD её нет вовсе — решает плата
    command_rate: str = ""
    # Gear Down Mode: половинная скорость шины команд ради устойчивости
    gdm: Optional[bool] = None

    @property
    def known(self) -> bool:
        """Разбор дал главное: частоту и первые четыре тайминга"""
        return bool(self.speed_mts and self.cl and self.trcd
                    and self.trp and self.tras)

    @property
    def tck_ns(self) -> Optional[float]:
        """Такт памяти в наносекундах: частота вдвое выше тактовой"""
        if not self.speed_mts:
            return None
        return 2000.0 / self.speed_mts

    @property
    def trfc_ns(self) -> Optional[float]:
        """tRFC в наносекундах: в тактах его не сравнить между частотами"""
        tck = self.tck_ns
        if not self.trfc or not tck:
            return None
        return round(self.trfc * tck, 1)

    @property
    def title(self) -> str:
        """Тайминги строкой: «3600 CL18-22-22-42»"""
        if not self.known:
            return ""
        numbers = "-".join(str(v) for v in (self.cl, self.trcd, self.trp,
                                            self.tras))
        return f"{self.speed_mts} CL{numbers}"

    def to_dict(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "channel": self.channel,
            "speed_mts": self.speed_mts,
            "cl": self.cl,
            "trcd": self.trcd,
            "trcd_wr": self.trcd_wr,
            "trp": self.trp,
            "tras": self.tras,
            "trc": self.trc,
            "tfaw": self.tfaw,
            "trrd_s": self.trrd_s,
            "trrd_l": self.trrd_l,
            "twr": self.twr,
            "twtr_s": self.twtr_s,
            "twtr_l": self.twtr_l,
            "trtp": self.trtp,
            "cwl": self.cwl,
            "trfc": self.trfc,
            "trfc_ns": self.trfc_ns,
            "trefi": self.trefi,
            "command_rate": self.command_rate,
            "gdm": self.gdm,
            "title": self.title,
        }


# Пределы правдоподобия. Ловят не тонкую ошибку в раскладке, а грубую:
# пустой канал, чужой регистр, сбитый доступ к SMN. Всё это даёт числа,
# которых у работающей памяти быть не может
_MIN_SPEED_MTS = 800
_MAX_SPEED_MTS = 12800
_MIN_CL = 5
_MAX_CL = 100
_MAX_TRAS = 127
_MAX_TRC = 255

# Ответ несуществующего устройства на шине: единицы во всех разрядах
NO_RESPONSE = 0xFFFFFFFF


def decode_timings(registers: Mapping[int, int], kind: str,
                   bclk_mhz: float = BCLK_MHZ) -> Optional[ControllerTimings]:
    """
    Разбирает прочитанные регистры одного канала UMC

    Args:
        registers: «адрес в SMN → значение», без смещения канала
        kind: тип памяти («DDR4» или «DDR5») — от него зависит раскладка
        bclk_mhz: опорная частота; разгон по ней виден расхождением
                  с частотой из SMBIOS

    Returns:
        Тайминги или None, если прочитанное не похоже на работающую память
    """
    ddr5 = _is_ddr5(kind)
    fields = DDR5_FIELDS if ddr5 else DDR4_FIELDS

    ratio_raw = registers.get(UMC_RATIO_REG)
    if not ratio_raw or ratio_raw == NO_RESPONSE:
        return None
    # Единицы во всех разрядах — это не значение, а признак «шина не
    # ответила»: так отвечает и отсутствующее устройство PCI, и SMN, когда
    # доступ к нему сорвался. Разобрать это можно во что угодно
    if set(registers.values()) == {NO_RESPONSE}:
        return None
    # Множитель тактовой частоты памяти: у DDR4 он в третях, у DDR5 в сотых
    if ddr5:
        ratio = bit_slice(ratio_raw, 15, 0) / 100.0
    else:
        ratio = bit_slice(ratio_raw, 6, 0) / 3.0
    if ratio <= 0:
        return None
    # Два трансфера на такт: 18 × 100 МГц даёт DDR4-3600
    speed_mts = int(round(ratio * bclk_mhz * 2))

    timings = ControllerTimings(kind="DDR5" if ddr5 else "DDR4",
                                speed_mts=speed_mts)
    for address, definitions in fields.items():
        value = registers.get(address)
        if value is None:
            continue
        for name, high, low in definitions:
            piece = bit_slice(value, high, low)
            if name == "command_rate_2t":
                timings.command_rate = "2T" if piece else "1T"
            elif name == "gdm":
                timings.gdm = bool(piece)
            else:
                setattr(timings, name, piece)

    timings.trfc = _decode_trfc(registers, ddr5)
    return timings if plausible(timings) else None


def _decode_trfc(registers: Mapping[int, int], ddr5: bool) -> Optional[int]:
    """
    tRFC из первого заполненного регистра

    Их несколько, и незанятые отвечают одним и тем же числом — тем самым,
    что стоит в константе «пусто». Оно не тайминг, а признак «здесь ничего».
    """
    addresses = DDR5_TRFC_REGS if ddr5 else DDR4_TRFC_REGS
    empty = DDR5_TRFC_EMPTY if ddr5 else DDR4_TRFC_EMPTY
    for address in addresses:
        value = registers.get(address)
        if value and value != empty:
            return bit_slice(value, 15, 0) if ddr5 else bit_slice(value, 10, 0)
    return None


def plausible(timings: Optional[ControllerTimings]) -> bool:
    """Похоже ли прочитанное на настоящие тайминги работающей памяти"""
    if timings is None or not timings.known:
        return False
    if not _MIN_SPEED_MTS <= (timings.speed_mts or 0) <= _MAX_SPEED_MTS:
        return False
    for value in (timings.cl, timings.trcd, timings.trp):
        if value is None or not _MIN_CL <= value <= _MAX_CL:
            return False
    if not _MIN_CL <= (timings.tras or 0) <= _MAX_TRAS:
        return False
    if timings.trc is not None and timings.trc > _MAX_TRC:
        return False
    # tRAS короче tRCD не бывает физически: строка не может закрыться раньше,
    # чем открылась. Такое сочетание — верный признак, что читается не то
    if timings.tras and timings.trcd and timings.tras < timings.trcd:
        return False
    return True


# --- Чтение с машины ---------------------------------------------------------


# Семейства процессоров с такой раскладкой UMC: Zen первого поколения и
# новее. У Bulldozer и старше контроллер устроен иначе, и лезть туда нельзя
AMD_FAMILIES = (0x17, 0x19, 0x1A)


def read_cpu_family(text: str) -> Tuple[str, Optional[int]]:
    """
    Вендор и семейство процессора из текста `/proc/cpuinfo`

    Returns:
        («AuthenticAMD», 23) или («», None), если не разобралось
    """
    vendor = ""
    family: Optional[int] = None
    for line in (text or "").splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "vendor_id" and not vendor:
            vendor = value
        elif key == "cpu family" and family is None:
            match = re.match(r"\d+", value)
            if match:
                family = int(match.group())
        if vendor and family is not None:
            break
    return vendor, family


def supported_platform(vendor: str, family: Optional[int],
                       kind: str) -> Tuple[bool, str]:
    """
    Умеем ли читать контроллер этой машины

    Returns:
        (умеем, причина отказа) — заполнено ровно одно
    """
    if vendor != "AuthenticAMD":
        return False, ("тайминги из контроллера памяти читаются пока только "
                       "на процессорах AMD Zen: у Intel регистры контроллера "
                       "лежат по другим адресам и зависят от поколения")
    if family not in AMD_FAMILIES:
        return False, (f"семейство процессора AMD {family} старше Zen: "
                       "раскладка регистров контроллера у него другая")
    if kind and not _is_ddr5(kind) and "4" not in kind:
        return False, (f"тип памяти «{kind}» не DDR4 и не DDR5: "
                       "разбор регистров контроллера для него не сделан")
    return True, ""


class SmnReader:
    """
    Чтение SMN через конфигурационное пространство корневого устройства PCI

    Индексный регистр один на всю машину, и ядро пользуется им же. Поэтому
    каждое значение читается дважды: совпали — берём, разошлись — пробуем
    ещё раз. Совпасть дважды подряд при чужом вмешательстве нереально.
    """

    def __init__(self, path: str = PCI_ROOT_CONFIG, attempts: int = 3):
        self.path = path
        self.attempts = attempts
        self._fd: Optional[int] = None

    def __enter__(self) -> "SmnReader":
        self._fd = os.open(self.path, os.O_RDWR)
        return self

    def __exit__(self, *exc_info) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def _read_once(self, address: int) -> int:
        assert self._fd is not None
        os.pwrite(self._fd, struct.pack("<I", address), SMN_INDEX_REG)
        return struct.unpack("<I", os.pread(self._fd, 4, SMN_DATA_REG))[0]

    def read(self, address: int) -> Optional[int]:
        """Значение регистра или None, если два чтения подряд разошлись"""
        previous: Optional[int] = None
        for _ in range(self.attempts):
            value = self._read_once(address)
            if value == previous:
                return value
            previous = value
        logger.info("SMN %#x: значения не сошлись за %d попыток",
                    address, self.attempts)
        return None


def _channel_used(reader: SmnReader, offset: int) -> bool:
    """Есть ли в этом канале контроллера хоть одна планка"""
    present = reader.read(offset | UMC_CHANNEL_PRESENT)
    if present is None or bit_slice(present, 19, 19) != 0:
        return False
    for address in (UMC_DIMM1_PRESENT, UMC_DIMM2_PRESENT):
        value = reader.read(offset | address)
        if value is not None and value & 1:
            return True
    return False


def read_channels(kind: str, reader: SmnReader,
                  max_channels: int = UMC_MAX_CHANNELS
                  ) -> List[ControllerTimings]:
    """Тайминги всех занятых каналов контроллера"""
    found: List[ControllerTimings] = []
    addresses = registers_to_read(kind)
    for index in range(max_channels):
        offset = index * UMC_CHANNEL_STEP
        if not _channel_used(reader, offset):
            continue
        registers: Dict[int, int] = {}
        for address in addresses:
            value = reader.read(offset | address)
            if value is not None:
                registers[address] = value
        timings = decode_timings(registers, kind)
        if timings:
            timings.channel = index
            found.append(timings)
    return found


# Куда кладут копию этого файла, чтобы сервис мог позвать её через `sudo -n`.
# Своё место у неё потому, что правило sudoers указывает путь дословно:
# скрипт, лежащий в домашнем каталоге пользователя, тот же пользователь может
# и подменить — а это уже не «читалка регистров», а раздача root
HELPER_PATH = "/usr/local/sbin/benchmark-read-umc.py"

# Сколько ждать читалку. Она делает несколько десятков чтений по шине и
# укладывается в доли секунды; всё, что дольше, — это что-то не то
HELPER_TIMEOUT_S = 10


def _sudo_note(kind: str) -> str:
    """Заметка о том, какого правила не хватает для чтения контроллера"""
    return ("тайминги из контроллера памяти не прочитаны: писать в "
            "конфигурационное пространство PCI может только root. Нужна "
            f"копия «core/umc.py» в «{HELPER_PATH}» (владелец root) и правило "
            f"sudoers на «{sys.executable or 'python3'} {HELPER_PATH} {kind}»")


def read_via_sudo(kind: str, helper: str = HELPER_PATH
                  ) -> Tuple[Optional[ControllerTimings], str]:
    """
    Зовёт читалку регистров через `sudo -n`

    Тот же приём, что и с `dmidecode`: сам сервис от root не работает,
    а привилегия нужна ровно на одно действие. Пароль не спрашивается —
    нет правила, значит нет и таймингов, и это нормальный исход.

    Returns:
        (тайминги, заметка)
    """
    if not os.path.exists(helper):
        return None, _sudo_note(kind)

    command = ["sudo", "-n", sys.executable or "python3", helper, kind]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=HELPER_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as e:
        logger.info("читалка регистров не запустилась: %s", type(e).__name__)
        return None, _sudo_note(kind)

    if result.returncode != 0 or not result.stdout.strip():
        return None, _sudo_note(kind)

    try:
        payload = json.loads(result.stdout)
    except ValueError:
        return None, ("тайминги из контроллера памяти не прочитаны: читалка "
                      "ответила не JSON")

    if payload.get("note"):
        return None, str(payload["note"])
    return timings_from_dict(payload.get("timings")), ""


def timings_from_dict(data: Optional[Mapping[str, object]]
                      ) -> Optional[ControllerTimings]:
    """Собирает тайминги обратно из словаря: так они приезжают от читалки"""
    if not data:
        return None
    timings = ControllerTimings()
    for name in vars(timings):
        if name in data:
            setattr(timings, name, data[name])
    return timings if timings.known else None


def read_controller_timings(kind: str, cpuinfo: str = "",
                            path: str = PCI_ROOT_CONFIG,
                            helper: str = HELPER_PATH
                            ) -> Tuple[Optional[ControllerTimings], str]:
    """
    Тайминги контроллера памяти этой машины

    Сначала пробуется прямое чтение — оно сработает, если сервис и так
    запущен от root. Не хватило прав — зовётся читалка через `sudo -n`.

    Args:
        kind: тип памяти из SMBIOS — от него зависит раскладка регистров
        cpuinfo: содержимое `/proc/cpuinfo`; пустое читается само
        path: конфигурационное пространство корневого устройства PCI
        helper: копия этого файла, которую разрешено звать через sudo

    Returns:
        (тайминги первого занятого канала, заметка о том, почему их нет)
    """
    if not os.path.exists(path):
        return None, ""

    if not cpuinfo:
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8",
                      errors="ignore") as f:
                cpuinfo = f.read()
        except OSError:
            cpuinfo = ""

    vendor, family = read_cpu_family(cpuinfo)
    supported, reason = supported_platform(vendor, family, kind)
    if not supported:
        return None, reason

    try:
        with SmnReader(path) as reader:
            channels = read_channels(kind, reader)
    except PermissionError:
        return read_via_sudo(kind, helper)
    except OSError as e:
        logger.info("контроллер памяти не прочитан: %s", e)
        return None, ("тайминги из контроллера памяти не прочитаны: "
                      f"{type(e).__name__} при обращении к {path}")

    if not channels:
        return None, ("тайминги из контроллера памяти не прочитаны: ни один "
                      "канал не ответил правдоподобными значениями")

    # Каналы на одной машине настроены одинаково — контроллер иначе
    # не умеет, — поэтому в паспорт идёт первый занятый
    return channels[0], ""


def verify_speed(timings: ControllerTimings,
                 configured_mts: Optional[int],
                 tolerance: float = 0.02) -> str:
    """
    Сверяет частоту из контроллера с той, что показывает SMBIOS

    Это проверка не памяти, а самого чтения: раскладка регистров UMC взята
    из разобранного сообществом описания, и совпадение двух независимых
    источников — единственное подтверждение, что читается то самое место.

    Returns:
        заметка о расхождении или пустая строка
    """
    if not configured_mts or not timings.speed_mts:
        return ""
    if abs(timings.speed_mts - configured_mts) <= configured_mts * tolerance:
        return ""
    return (f"частота из контроллера памяти ({timings.speed_mts} MT/s) "
            f"разошлась с частотой из SMBIOS ({configured_mts} MT/s): "
            "либо разогнана опорная частота, либо регистры контроллера "
            "прочитаны неверно — тайминги показаны из SPD")


def matching_profile(timings: ControllerTimings,
                     profiles: Sequence[object]) -> str:
    """
    Ищет профиль SPD, который совпал с тем, что выставлено в контроллере

    Нужно ровно для подписи: «контроллер памяти (= XMP 1)» означает, что
    в BIOS включили профиль и ничего не трогали, а «контроллер памяти» без
    приписки — что тайминги набраны руками.

    Returns:
        имя профиля или пустая строка
    """
    for profile in profiles:
        if not getattr(profile, "known", False):
            continue
        same = (getattr(profile, "speed_mts", None) == timings.speed_mts
                and getattr(profile, "cl", None) == timings.cl
                and getattr(profile, "trcd", None) == timings.trcd
                and getattr(profile, "trp", None) == timings.trp
                and getattr(profile, "tras", None) == timings.tras)
        if same:
            return str(getattr(profile, "source", "") or "")
    return ""


# --- Работа отдельной читалкой под sudo --------------------------------------
#
# Этот же файл кладут в /usr/local/sbin и зовут из-под root. Своей логики
# у режима читалки нет: он делает ровно то же прямое чтение и печатает
# результат словарём — просто с теми правами, которых у сервиса нет.
# Зависимостей за пределами стандартной библиотеки в модуле нет намеренно:
# копия должна работать одним файлом, без разложенного рядом проекта.


def main(argv: Sequence[str]) -> int:
    """Печатает тайминги контроллера в JSON: `python3 umc.py DDR4`"""
    kind = argv[1] if len(argv) > 1 else "DDR4"
    timings, note = read_controller_timings(kind, helper="")
    payload = {
        "timings": timings.to_dict() if timings else None,
        "note": note,
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if timings else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
