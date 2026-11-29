"""
Паспорт машины: плата, процессор, память, карты и шина

Числа замера читаются неправильно не только без командной строки движка,
но и без машины под ним. «Префилл 2300 ток/сек» ничего не значит, пока
неизвестно, стоит карта в слоте x16 или в x4 от чипсета, и не делят ли две
карты одну линию. Раньше это писалось руками в поле «Описание» —
`Ryzen 5 3600, 64Gb G.Skill 3600, PCIe 4` — и врало ровно так же, как врали
параметры запуска до плана 06.

Модуль устроен по тем же правилам, что и `core.environment`: каждый источник
деградирует сам по себе, недоступный оставляет поле пустым и пишет причину
в `notes`, наружу не выпускается ни одного исключения. Разбор отделён от
вызовов: на машине без карт и без SMBIOS проверить формат иначе нечем.

Внешние команды вызываются фиксированными списками аргументов, без `shell`
и без единой строки, пришедшей от пользователя: модуль исполняется внутри
сервиса, принимающего запросы по HTTP.

Про `dmidecode`. Тип и частота модулей памяти лежат только в SMBIOS, и читать
их может один root. Сервис зовёт `sudo -n` — без пароля и без интерактивности:
нет правила в sudoers, значит нет и данных, а не зависший на вводе пароля
прогон.

Про PCIe. Текущее поколение линка на простое врёт: карта уходит в Gen1 ради
энергосбережения и поднимается под нагрузкой. Поэтому линк снимается и до
прогона, и во время него (`PcieLinkWatcher`), а рядом лежат предельные
значения карты и слота. Наблюдавшийся максимум — единственная величина,
отвечающая на вопрос «на какой скорости карта работала на самом деле».
"""

import glob
import logging
import os
import platform
import re
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from core.memory_bench import MemoryBandwidth, measure_memory_bandwidth
from core.spd import (
    MemoryTimings,
    PciNames,
    match_profiles,
    parse_pci_ids,
    parse_profiles,
    pick_profile,
)
from core.umc import (
    ControllerTimings,
    matching_profile,
    read_controller_timings,
    verify_speed,
)

logger = logging.getLogger(__name__)


# Столько же, сколько в `core.environment`: здоровая команда отвечает за
# доли секунды, больная висит бесконечно
COMMAND_TIMEOUT = 10.0

# Где лежит SMBIOS, доступный без root. Прав хватает на плату, BIOS и вендора
# системы; серийные номера и UUID ядро закрывает, и читать их незачем
DMI_PATH = "/sys/class/dmi/id"

# Поля `nvidia-smi`, которые есть у всех сборок драйвера
SMI_HARDWARE = ("index", "name", "uuid", "serial", "vbios_version",
                "pci.bus_id", "memory.total", "power.limit")

# Линк PCIe: текущее и предельное. Эти четыре поля драйвер отдаёт давно
SMI_LINK = ("index", "pcie.link.gen.current", "pcie.link.gen.max",
            "pcie.link.width.current", "pcie.link.width.max")

# Предел со стороны карты и со стороны платы — поля новее, и драйвер, который
# их не знает, роняет весь запрос целиком. Поэтому отдельным вызовом
SMI_LINK_EXTRA = ("index", "pcie.link.gen.gpumax", "pcie.link.gen.hostmax")

# Пропускная способность одной линии PCIe по поколениям, ГТ/с. Нужна и в обе
# стороны: из `16.0 GT/s` в sysfs получается поколение, из поколения —
# человекочитаемая подпись
PCIE_GEN_BY_GTS = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}


@dataclass
class Board:
    """Материнская плата и BIOS — то, что о себе рассказывает SMBIOS"""

    vendor: str = ""
    name: str = ""
    version: str = ""
    bios_vendor: str = ""
    bios_version: str = ""
    bios_date: str = ""
    system_vendor: str = ""
    product_name: str = ""

    @property
    def known(self) -> bool:
        """Хоть что-то про плату известно"""
        return bool(self.vendor or self.name or self.product_name)

    def to_dict(self) -> Dict[str, object]:
        return {
            "vendor": self.vendor,
            "name": self.name,
            "version": self.version,
            "bios_vendor": self.bios_vendor,
            "bios_version": self.bios_version,
            "bios_date": self.bios_date,
            "system_vendor": self.system_vendor,
            "product_name": self.product_name,
        }


@dataclass
class Cpu:
    """Процессор: модель и то, сколько его на самом деле"""

    model: str = ""
    vendor: str = ""
    sockets: Optional[int] = None
    cores: Optional[int] = None
    threads: Optional[int] = None
    max_mhz: Optional[float] = None
    numa_nodes: Optional[int] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "model": self.model,
            "vendor": self.vendor,
            "sockets": self.sockets,
            "cores": self.cores,
            "threads": self.threads,
            "max_mhz": self.max_mhz,
            "numa_nodes": self.numa_nodes,
        }


@dataclass
class MemoryModule:
    """Один модуль памяти по данным SMBIOS"""

    locator: str = ""
    size_mb: Optional[int] = None
    kind: str = ""
    # Паспортная частота модуля и та, на которой он работает: разгон, XMP
    # и «плата не потянула» видны только по разнице между ними
    speed_mts: Optional[int] = None
    configured_mts: Optional[int] = None
    manufacturer: str = ""
    part_number: str = ""
    rank: Optional[int] = None
    # Тайминги, по которым модуль работает: тот профиль SPD, чья частота
    # совпала с рабочей. Пусто, если не совпал ни один — значит тайминги
    # набраны в BIOS руками, и SPD про них ничего не знает
    timings: Optional[MemoryTimings] = None
    # Все профили из SPD: обязательный JEDEC и разгонные следом. Нужны
    # и сами по себе — видно, на что модуль рассчитан и что из этого включено
    profiles: List[MemoryTimings] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "locator": self.locator,
            "size_mb": self.size_mb,
            "kind": self.kind,
            "speed_mts": self.speed_mts,
            "configured_mts": self.configured_mts,
            "manufacturer": self.manufacturer,
            "part_number": self.part_number,
            "rank": self.rank,
            "timings": self.timings.to_dict() if self.timings else None,
            "profiles": [p.to_dict() for p in self.profiles],
        }


@dataclass
class Memory:
    """Оперативная память: сколько всего и чем набрано"""

    total_mb: Optional[int] = None
    modules: List[MemoryModule] = field(default_factory=list)
    slots_total: Optional[int] = None
    # Замеренная пропускная способность. Снимается по требованию: это
    # единственная часть паспорта, которая нагружает машину, и делать её
    # обязательной нельзя
    bandwidth: Optional[MemoryBandwidth] = None
    # Тайминги из контроллера памяти: последняя инстанция. SPD говорит, на что
    # модуль рассчитан, контроллер — как машина работает на самом деле
    controller: Optional[ControllerTimings] = None
    # Чем подписаны тайминги в паспорте: профилем SPD или контроллером
    timings_source_title: str = ""

    @property
    def slots_used(self) -> int:
        """Занятые слоты — те, где стоит модуль"""
        return len(self.modules)

    @property
    def kind(self) -> str:
        """Тип памяти, если все модули одного типа"""
        kinds = {m.kind for m in self.modules if m.kind}
        return kinds.pop() if len(kinds) == 1 else ""

    @property
    def configured_mts(self) -> Optional[int]:
        """
        Рабочая частота, если она одна на все модули

        Разные частоты в одной машине — не мелочь: контроллер выравнивает
        их по младшей, и «3600» в описании оказывается неправдой. Поэтому
        одно число только там, где оно и правда одно.
        """
        speeds = {m.configured_mts for m in self.modules if m.configured_mts}
        return speeds.pop() if len(speeds) == 1 else None

    @property
    def timings_title(self) -> str:
        """
        Рабочие тайминги машины: «3600 CL18-22-22-42»

        Контроллер важнее SPD: в SPD написано, на что модуль рассчитан,
        а в контроллере — что выставлено. Расходятся они там, где тайминги
        правили руками, и правда в этом случае у контроллера.
        """
        if self.controller and self.controller.known:
            return self.controller.title
        titles = {m.timings.title for m in self.modules
                  if m.timings and m.timings.title}
        return titles.pop() if len(titles) == 1 else ""

    @property
    def timings_source(self) -> str:
        """
        Откуда тайминги: «контроллер памяти (= XMP 1)», «XMP 1», «JEDEC»

        Показывается рядом с числами и молчанием быть не может: одни и те же
        планки с включённым и выключенным разгонным профилем — это разная
        по скорости машина, и в сравнении прогонов разница видна.
        """
        if self.controller and self.controller.known:
            return self.timings_source_title or "контроллер памяти"
        sources = {m.timings.source for m in self.modules
                   if m.timings and m.timings.source}
        return sources.pop() if len(sources) == 1 else ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_mb": self.total_mb,
            "kind": self.kind,
            "configured_mts": self.configured_mts,
            "slots_total": self.slots_total,
            "slots_used": self.slots_used,
            "timings": self.timings_title,
            "timings_source": self.timings_source,
            "controller": self.controller.to_dict() if self.controller else None,
            "bandwidth": self.bandwidth.to_dict() if self.bandwidth else None,
            "modules": [m.to_dict() for m in self.modules],
        }


@dataclass
class PcieLink:
    """
    Линк PCIe одной карты

    Текущие значения снимаются несколько раз: на простое карта уходит в Gen1,
    и один снимок «до прогона» рассказал бы про энергосбережение, а не про
    шину. `observed_gen` и `observed_width` — максимум, увиденный за прогон.
    """

    gen_current: Optional[int] = None
    gen_max: Optional[int] = None
    gen_gpu_max: Optional[int] = None
    gen_host_max: Optional[int] = None
    width_current: Optional[int] = None
    width_max: Optional[int] = None
    observed_gen: Optional[int] = None
    observed_width: Optional[int] = None
    # Возможности слота: предел родительского порта из sysfs. Карта Gen5
    # в слоте Gen4 работает на Gen4, и видно это только отсюда
    slot_max_gen: Optional[int] = None
    slot_max_width: Optional[int] = None

    def observe(self, gen: Optional[int], width: Optional[int]):
        """Запоминает увиденное, если оно больше прежнего максимума"""
        if gen is not None and (self.observed_gen is None or gen > self.observed_gen):
            self.observed_gen = gen
        if width is not None and (self.observed_width is None
                                  or width > self.observed_width):
            self.observed_width = width

    @property
    def limited_by_slot(self) -> bool:
        """
        Карта упирается в плату, а не в себя

        Ровно тот случай, ради которого всё это снимается: карта Gen4 x16
        в слоте x4 от чипсета даёт вчетверо меньшую скорость загрузки весов
        и заметно худший префилл на нескольких картах.
        """
        if self.gen_gpu_max and self.slot_max_gen and self.slot_max_gen < self.gen_gpu_max:
            return True
        return bool(self.width_max and self.slot_max_width
                    and self.slot_max_width < self.width_max)

    def to_dict(self) -> Dict[str, object]:
        return {
            "gen_current": self.gen_current,
            "gen_max": self.gen_max,
            "gen_gpu_max": self.gen_gpu_max,
            "gen_host_max": self.gen_host_max,
            "width_current": self.width_current,
            "width_max": self.width_max,
            "observed_gen": self.observed_gen,
            "observed_width": self.observed_width,
            "slot_max_gen": self.slot_max_gen,
            "slot_max_width": self.slot_max_width,
            "limited_by_slot": self.limited_by_slot,
        }


@dataclass
class GpuHardware:
    """Карта целиком: чем является и как подключена"""

    index: int
    name: str = ""
    uuid: str = ""
    serial: str = ""
    vbios: str = ""
    pci_bus_id: str = ""
    memory_total_mb: Optional[float] = None
    power_limit_w: Optional[float] = None
    link: PcieLink = field(default_factory=PcieLink)
    # Активные линии NVLink и их суммарная пропускная способность
    nvlink_links: Optional[int] = None
    nvlink_gbps: Optional[float] = None
    # Кто спаял плату и что это за модель. `nvidia-smi` называет только чип —
    # «NVIDIA GeForce RTX 4090»; ASUS это, Palit или Gigabyte, знает PCI
    pci: Optional[PciNames] = None
    # Идентификаторы устройства и подсистемы: «10de:2684 1043:88bc». Нужны,
    # когда pci.ids на машине нет — по ним карту опознают вручную
    pci_ids: str = ""

    @property
    def full_name(self) -> str:
        """Полное имя карты вместе с производителем платы"""
        board = self.pci.board if self.pci else ""
        if board and self.name:
            return f"{self.name} ({board})"
        return board or self.name

    def to_dict(self) -> Dict[str, object]:
        return {
            "index": self.index,
            "name": self.name,
            "full_name": self.full_name,
            "uuid": self.uuid,
            "serial": self.serial,
            "vbios": self.vbios,
            "pci_bus_id": self.pci_bus_id,
            "pci_ids": self.pci_ids,
            "pci": self.pci.to_dict() if self.pci else None,
            "memory_total_mb": self.memory_total_mb,
            "power_limit_w": self.power_limit_w,
            "nvlink_links": self.nvlink_links,
            "nvlink_gbps": self.nvlink_gbps,
            "link": self.link.to_dict(),
        }


class SetupNote(str):
    """
    Заметка о настройке стенда: чего на машине не хватает, чтобы снимок был полнее

    Заметки паспорта бывают двух родов, и путать их нельзя. «Тайминги ОЗУ
    неизвестны: модуль работает на 3266 MT/s, а в SPD такого профиля нет» —
    факт о машине: он объясняет пустое поле и уместен везде, где показан сам
    паспорт. «Нужна копия `core/umc.py` в `/usr/local/sbin` и правило sudoers
    на …» — записка владельцу стенда: она называет пути его машины, команды,
    которые надо выполнить, и никому, кроме него, не адресована.

    Разница стала важной, когда снимок поехал на портал: прогон там публичный,
    и инструкция по настройке чужой машины на витрине бенчмарка оказалась зря.
    Помечает заметку тот, кто её пишет, — разбирать готовый текст поиском
    подстрок нельзя: «sudoers» встречается и в объяснении, и в самой
    инструкции, а формулировки правятся.

    Остаётся обычной строкой: её печатают, склеивают и кладут в JSON наравне
    с прочими, и ни один потребитель об этом типе знать не обязан.
    """


def split_notes(notes: Sequence[str]) -> Tuple[List[str], List[str]]:
    """
    Разводит заметки на факты о стенде и инструкции его владельцу

    Returns:
        (факты, инструкции) — в исходном порядке внутри каждого списка
    """
    facts: List[str] = []
    setup: List[str] = []
    for note in notes:
        (setup if isinstance(note, SetupNote) else facts).append(note)
    return facts, setup


@dataclass
class Hardware:
    """Паспорт машины целиком"""

    board: Board = field(default_factory=Board)
    cpu: Cpu = field(default_factory=Cpu)
    memory: Memory = field(default_factory=Memory)
    gpus: List[GpuHardware] = field(default_factory=list)
    # Почему то или иное поле осталось пустым. Без этого «частота ОЗУ
    # неизвестна» неотличимо от «правила sudo для dmidecode нет»
    notes: List[str] = field(default_factory=list)
    # Что доустановить или настроить на самой машине, чтобы снимок стал полнее
    # (см. `SetupNote`). Держатся отдельно от фактов: наружу, на портал, едут
    # только факты — инструкция с путями чужой машины читателю ни к чему
    setup_notes: List[str] = field(default_factory=list)

    def gpu_by_index(self, index: int) -> Optional[GpuHardware]:
        """Карта по номеру `nvidia-smi` или None"""
        for card in self.gpus:
            if card.index == index:
                return card
        return None

    def to_dict(self) -> Dict[str, object]:
        """JSON-совместимое представление для схемы результата"""
        return {
            "board": self.board.to_dict(),
            "cpu": self.cpu.to_dict(),
            "memory": self.memory.to_dict(),
            "gpus": [card.to_dict() for card in self.gpus],
            "notes": list(self.notes),
            "setup_notes": list(self.setup_notes),
        }


# --- Разбор ------------------------------------------------------------------
#
# Всё, что ниже, — чистые функции над текстом. Формат вывода `dmidecode`,
# `lscpu` и sysfs — единственное, что здесь можно сломать, и проверяется он
# на синтетических данных, а не на живом сервере с картами.


def to_int(value: object) -> Optional[int]:
    """
    Целое из чего угодно или None; «[N/A]» и мусор — это None

    Ноль здесь — обычное значение, а не пустота: у первой карты номер ноль,
    и `value or ""` превратил бы её в «номер неизвестен».
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.startswith("["):
        return None
    match = re.match(r"^-?\d+", text)
    return int(match.group(0)) if match else None


def to_float(value: object) -> Optional[float]:
    """Дробное из чего угодно или None; ноль — значение, а не пустота"""
    if value is None:
        return None
    text = str(value).strip().replace(",", ".")
    if not text or text.startswith("["):
        return None
    match = re.match(r"^-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def gen_from_speed(text: str) -> Optional[int]:
    """
    Поколение PCIe из строки sysfs вида «16.0 GT/s PCIe»

    Незнакомая скорость даёт None, а не догадку: новое поколение появится
    раньше, чем сюда допишут строчку, и лучше пустое поле, чем неправда.
    """
    gts = to_float(text)
    if gts is None:
        return None
    for known, gen in PCIE_GEN_BY_GTS.items():
        if abs(gts - known) < 0.01:
            return gen
    return None


def parse_dmi_sections(text: str) -> List[Dict[str, str]]:
    """
    Вывод `dmidecode` в список секций

    Секция — это «Handle …», заголовок типа и строки «ключ: значение».
    Заголовок кладётся под ключом `_type`: по нему секции и отбираются.
    Многострочные перечисления (характеристики BIOS, поддерживаемые типы
    памяти) пропускаются — в паспорте машины им места нет.
    """
    sections: List[Dict[str, str]] = []
    current: Optional[Dict[str, str]] = None

    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            current = None
            continue
        if stripped.startswith("Handle "):
            current = {"_handle": stripped}
            sections.append(current)
            continue
        if current is None:
            continue
        if "_type" not in current:
            current["_type"] = stripped
            continue
        # Только строки первого уровня вложенности: у элементов перечисления
        # отступ глубже, и двоеточия в них нет
        if not line.startswith(("\t", "    ")) or ":" not in stripped:
            continue
        if line.startswith(("\t\t", "        ")):
            continue
        key, _, value = stripped.partition(":")
        current[key.strip()] = value.strip()

    return [section for section in sections if "_type" in section]


def board_from_dmi(sections: Sequence[Dict[str, str]]) -> Board:
    """Плата, BIOS и вендор системы из секций `dmidecode`"""
    board = Board()
    for section in sections:
        kind = section.get("_type", "")
        if kind == "Base Board Information":
            board.vendor = section.get("Manufacturer", "")
            board.name = section.get("Product Name", "")
            board.version = section.get("Version", "")
        elif kind == "BIOS Information":
            board.bios_vendor = section.get("Vendor", "")
            board.bios_version = section.get("Version", "")
            board.bios_date = section.get("Release Date", "")
        elif kind == "System Information":
            board.system_vendor = section.get("Manufacturer", "")
            board.product_name = section.get("Product Name", "")
    return board


def _size_to_mb(text: str) -> Optional[int]:
    """Объём модуля из «32 GB», «16384 MB» или «No Module Installed»"""
    value = to_int(text)
    if value is None:
        return None
    lowered = (text or "").lower()
    if " gb" in lowered:
        return value * 1024
    if " tb" in lowered:
        return value * 1024 * 1024
    return value


def memory_from_dmi(sections: Sequence[Dict[str, str]]) -> Tuple[List[MemoryModule], int]:
    """
    Модули памяти и общее число слотов

    Пустой слот («No Module Installed») в список модулей не попадает, но
    в число слотов входит: «64 ГБ в двух планках из четырёх слотов» и
    «64 ГБ в четырёх» — разные машины по пропускной способности памяти.
    """
    modules: List[MemoryModule] = []
    slots = 0

    for section in sections:
        if section.get("_type") != "Memory Device":
            continue
        slots += 1
        size_mb = _size_to_mb(section.get("Size", ""))
        if not size_mb:
            continue
        modules.append(MemoryModule(
            locator=section.get("Locator", ""),
            size_mb=size_mb,
            kind=section.get("Type", ""),
            speed_mts=to_int(section.get("Speed", "")),
            configured_mts=to_int(section.get("Configured Memory Speed", "")
                                  or section.get("Configured Clock Speed", "")),
            manufacturer=section.get("Manufacturer", ""),
            part_number=section.get("Part Number", ""),
            rank=to_int(section.get("Rank", "")),
        ))

    return modules, slots


def cpu_from_dmi(sections: Sequence[Dict[str, str]]) -> Dict[str, object]:
    """Процессор из SMBIOS: модель, ядра и потоки одного сокета"""
    for section in sections:
        if section.get("_type") != "Processor Information":
            continue
        if (section.get("Status", "").lower().startswith("unpopulated")):
            continue
        return {
            "model": section.get("Version", ""),
            "vendor": section.get("Manufacturer", ""),
            "cores": to_int(section.get("Core Count", "")),
            "threads": to_int(section.get("Thread Count", "")),
            "max_mhz": to_float(section.get("Max Speed", "")),
        }
    return {}


def parse_lscpu(text: str) -> Dict[str, str]:
    """Вывод `lscpu` в словарь; ключи как есть, значения без отступов"""
    values: Dict[str, str] = {}
    for line in (text or "").splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        values[key.strip()] = value.strip()
    return values


def cpu_from_lscpu(text: str) -> Cpu:
    """
    Процессор по данным `lscpu`

    Потоки считаются перемножением, а не берутся из «CPU(s)»: у машины
    с выключенными ядрами эти числа расходятся, и правдой является
    произведение сокетов, ядер и потоков на ядро.
    """
    values = parse_lscpu(text)
    sockets = to_int(values.get("Socket(s)"))
    cores_per_socket = to_int(values.get("Core(s) per socket"))
    threads_per_core = to_int(values.get("Thread(s) per core"))

    cores = None
    if sockets and cores_per_socket:
        cores = sockets * cores_per_socket

    threads = to_int(values.get("CPU(s)"))
    if cores and threads_per_core:
        threads = cores * threads_per_core

    return Cpu(
        model=values.get("Model name", ""),
        vendor=values.get("Vendor ID", ""),
        sockets=sockets,
        cores=cores,
        threads=threads,
        max_mhz=to_float(values.get("CPU max MHz")),
        numa_nodes=to_int(values.get("NUMA node(s)")),
    )


def cpu_from_cpuinfo(text: str) -> Cpu:
    """
    Процессор по `/proc/cpuinfo` — запасной путь, если `lscpu` не установлен

    Ядра считаются по уникальным парам «физический сокет, номер ядра»:
    гипертрединг иначе удвоил бы их число.
    """
    model = ""
    vendor = ""
    threads = 0
    physical: set = set()
    cores: set = set()
    current_socket = ""

    for line in (text or "").splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "model name":
            model = model or value
            threads += 1
        elif key == "vendor_id":
            vendor = vendor or value
        elif key == "physical id":
            current_socket = value
            physical.add(value)
        elif key == "core id":
            cores.add((current_socket, value))

    return Cpu(
        model=model,
        vendor=vendor,
        sockets=len(physical) or None,
        cores=len(cores) or None,
        threads=threads or None,
    )


def parse_meminfo(text: str) -> Optional[int]:
    """Объём ОЗУ в мегабайтах из `/proc/meminfo`"""
    for line in (text or "").splitlines():
        if line.startswith("MemTotal:"):
            kb = to_int(line.partition(":")[2])
            return round(kb / 1024) if kb else None
    return None


def sysfs_bus_id(smi_bus_id: str) -> str:
    """
    Адрес карты в том виде, в каком его знает sysfs

    `nvidia-smi` печатает домен восемью цифрами (`00000000:01:00.0`),
    а `/sys/bus/pci/devices` — четырьмя. Без приведения путь не найдётся,
    и линк остался бы пустым на ровном месте.
    """
    parts = (smi_bus_id or "").strip().lower().split(":")
    if len(parts) != 3:
        return ""
    domain, bus, slot = parts
    return f"{domain[-4:]:>04}:{bus}:{slot}"


def parse_nvlink(text: str) -> Dict[int, Tuple[int, float]]:
    """
    Вывод `nvidia-smi nvlink -s` в «номер карты → (активных линий, ГБ/с)»

    Неактивные линии в счёт не идут: сумма пропускной способности по живым
    линиям и есть то, ради чего NVLink спрашивают.
    """
    result: Dict[int, Tuple[int, float]] = {}
    current: Optional[int] = None

    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        gpu = re.match(r"^GPU (\d+):", stripped)
        if gpu:
            current = int(gpu.group(1))
            result.setdefault(current, (0, 0.0))
            continue
        if current is None:
            continue
        link = re.match(r"^Link \d+:\s*(.+)$", stripped)
        if not link:
            continue
        speed = to_float(link.group(1))
        if speed is None:
            continue
        links, total = result[current]
        result[current] = (links + 1, round(total + speed, 3))

    return {index: value for index, value in result.items() if value[0]}


# --- Вызовы наружу -----------------------------------------------------------


def _run(command: Sequence[str], timeout: float = COMMAND_TIMEOUT) -> Optional[str]:
    """
    Внешняя команда фиксированным списком аргументов; беда — None

    Локаль сбрасывается в C: `lscpu` на русской системе печатает «Модель:»,
    и разбор по английским ключам молча дал бы пустой процессор.
    """
    env = dict(os.environ, LC_ALL="C", LANG="C")
    try:
        proc = subprocess.run(list(command), capture_output=True, text=True,
                              timeout=timeout, encoding="utf-8", errors="replace",
                              env=env)
    except (OSError, subprocess.SubprocessError) as e:
        logger.info("Команда %s недоступна: %s", command[0], type(e).__name__)
        return None
    if proc.returncode != 0:
        logger.info("Команда %s вернула код %d", command[0], proc.returncode)
        return None
    return proc.stdout


def _read_file(path: str) -> str:
    """Содержимое файла или пустая строка; отсутствие файла — норма"""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return ""


def read_dmi_files() -> Board:
    """
    Плата и BIOS из `/sys/class/dmi/id` — без root и без `dmidecode`

    Этого хватает на всё, кроме памяти: имя платы, вендор и версия BIOS
    лежат в файлах, читаемых кем угодно.
    """
    return Board(
        vendor=_read_file(f"{DMI_PATH}/board_vendor"),
        name=_read_file(f"{DMI_PATH}/board_name"),
        version=_read_file(f"{DMI_PATH}/board_version"),
        bios_vendor=_read_file(f"{DMI_PATH}/bios_vendor"),
        bios_version=_read_file(f"{DMI_PATH}/bios_version"),
        bios_date=_read_file(f"{DMI_PATH}/bios_date"),
        system_vendor=_read_file(f"{DMI_PATH}/sys_vendor"),
        product_name=_read_file(f"{DMI_PATH}/product_name"),
    )


# Единственная команда, которую модуль зовёт через sudo. Аргументы зашиты
# здесь целиком: ни путей, ни строк из сети в неё не попадает, и правило
# в sudoers пишется ровно на неё
DMIDECODE_ARGS = ["dmidecode", "-t", "memory", "-t", "baseboard",
                  "-t", "bios", "-t", "processor"]


def read_dmidecode() -> Tuple[str, str]:
    """
    Вывод `dmidecode` и заметка о том, почему его нет

    Сначала пробуем без sudo — сервис могли запустить и от root. Потом
    `sudo -n`: без правила в sudoers команда просто откажет, а не станет
    ждать пароль, которого никто не введёт.

    Returns:
        (вывод, заметка). Заполнено ровно одно.
    """
    out = _run(DMIDECODE_ARGS)
    if out:
        return out, ""

    out = _run(["sudo", "-n"] + DMIDECODE_ARGS)
    if out:
        return out, ""

    return "", SetupNote(
        "dmidecode недоступен: тип, частота и раскладка модулей ОЗУ "
        "остались неизвестны. Читать SMBIOS может только root — нужно "
        f"правило sudoers на команду «{' '.join(DMIDECODE_ARGS)}»")


def read_spd_dumps() -> Tuple[List[bytes], str]:
    """
    Дампы SPD всех найденных модулей памяти

    Файлы появляются, когда загружен драйвер микросхемы SPD: `ee1004` для
    DDR4, `spd5118` для DDR5. Ни того, ни другого может не быть — тогда
    таймингов просто нет, и это нормальный исход, а не сбой.

    Returns:
        (дампы, заметка о том, почему их нет)
    """
    paths = sorted(glob.glob("/sys/bus/i2c/drivers/ee1004/*/eeprom")
                   + glob.glob("/sys/bus/i2c/drivers/spd5118/*/eeprom"))
    if not paths:
        return [], SetupNote(
            "тайминги ОЗУ не прочитаны: нет ни одного файла SPD. "
            "Нужен драйвер микросхемы модуля — «modprobe ee1004» "
            "для DDR4 или «modprobe spd5118» для DDR5")

    dumps: List[bytes] = []
    denied = False
    for path in paths:
        try:
            with open(path, "rb") as f:
                dumps.append(f.read())
        except PermissionError:
            denied = True
        except OSError as e:
            logger.info("SPD %s не прочитан: %s", path, type(e).__name__)

    if not dumps and denied:
        return [], SetupNote(
            "тайминги ОЗУ не прочитаны: файлы SPD доступны только "
            "root, а сервис запущен от обычного пользователя")
    return dumps, ""


def read_memory_profiles() -> Tuple[List[List[MemoryTimings]], List[str]]:
    """
    Профили всех модулей, у которых удалось прочитать SPD

    На каждый модуль — свой список: обязательный JEDEC и разгонные следом.
    Какой из них работает, здесь неизвестно: это решает BIOS, и опознаётся
    профиль позже, по рабочей частоте из SMBIOS.

    Заметки возвращаются списком, а не склеенной строкой: среди них бывает и
    факт о памяти, и записка владельцу стенда (`SetupNote`), а склейка через
    разделитель обе превращает в одну безымянную строку.

    Returns:
        (профили по модулям, заметки)
    """
    dumps, note = read_spd_dumps()
    profile_sets: List[List[MemoryTimings]] = []
    notes = [note] if note else []
    for dump in dumps:
        profiles, dump_note = parse_profiles(dump)
        if profiles:
            profile_sets.append(profiles)
        if dump_note and dump_note not in notes:
            notes.append(dump_note)

    if dumps and not profile_sets:
        notes.append("SPD прочитан, но не разобран: тип памяти в дампе "
                     "не DDR4 и не DDR5")
    return profile_sets, notes


def apply_controller_timings(memory: Memory) -> List[str]:
    """
    Читает контроллер памяти и делает его тайминги главными в паспорте

    Прочитанному верят не на слово: частота из регистров обязана сойтись
    с частотой из SMBIOS. Это две независимые дороги к одному числу, и если
    они разошлись, значит регистры прочитаны не те — тогда контроллер
    отбрасывается целиком, а в паспорте остаются тайминги из SPD.

    Returns:
        заметки о том, почему контроллер не прочитан или чем он не совпал
    """
    notes: List[str] = []
    timings, note = read_controller_timings(memory.kind)
    if note:
        # `core/umc.py` живёт на стандартной библиотеке и про `SetupNote` не
        # знает намеренно: он же работает самостоятельной читалкой под sudo.
        # Заметка оттуда всегда одна по смыслу — чего не хватает, чтобы
        # прочитать регистры, — и помечается здесь
        notes.append(SetupNote(note))
    if timings is None:
        return notes

    mismatch = verify_speed(timings, memory.configured_mts)
    if mismatch:
        notes.append(mismatch)
        return notes

    memory.controller = timings

    # Совпадение с профилем SPD — не проверка, а объяснение: видно, включили
    # в BIOS готовый профиль или набрали тайминги руками
    profiles: List[MemoryTimings] = []
    for module in memory.modules:
        profiles.extend(module.profiles)
    source = matching_profile(timings, profiles)
    if source:
        memory.timings_source_title = f"контроллер памяти, профиль {source}"
    elif profiles:
        memory.timings_source_title = "контроллер памяти, настройка вручную"
    else:
        memory.timings_source_title = "контроллер памяти"
    return notes


def apply_memory_profiles(modules: Sequence[MemoryModule]) -> List[str]:
    """
    Проставляет модулям рабочий профиль из их SPD

    Профиль опознаётся по рабочей частоте — той, что показывает SMBIOS.
    Модуль, чья частота не совпала ни с одним профилем, остаётся без
    таймингов: показывать вместо них паспортные значило бы приписать
    машине память, которой в ней нет.

    Returns:
        заметки — по одной на каждую причину, без повторов
    """
    notes: List[str] = []
    for module in modules:
        if not module.profiles:
            continue
        module.timings, note = pick_profile(module.profiles,
                                            module.configured_mts)
        if note:
            where = f"{module.locator}: " if module.locator else ""
            text = f"{where}{note}"
            # Планки в машине одинаковые, и заметка у них выходит одна и та же
            if note not in [n.split(": ", 1)[-1] for n in notes]:
                notes.append(text)
    return notes


# Где дистрибутивы держат таблицу имён PCI. Файл читается целиком один раз
# на прогон: он мегабайтный, но лежит на диске, а не в сети
PCI_IDS_PATHS = (
    "/usr/share/hwdata/pci.ids",
    "/usr/share/misc/pci.ids",
    "/usr/share/pci.ids",
    "/var/lib/pciutils/pci.ids",
)


def read_pci_ids() -> str:
    """Таблица имён PCI или пустая строка, если её на машине нет"""
    for path in PCI_IDS_PATHS:
        text = _read_file(path)
        if text:
            return text
    return ""


def read_pci_device_ids(bus_id: str) -> Dict[str, str]:
    """
    Идентификаторы устройства и его подсистемы из sysfs

    Подсистема — это и есть производитель платы: у одного и того же чипа
    NVIDIA подсистемы у ASUS и Palit разные.
    """
    if not bus_id:
        return {}
    device = f"/sys/bus/pci/devices/{bus_id}"
    return {
        "vendor": _read_file(f"{device}/vendor"),
        "device": _read_file(f"{device}/device"),
        "subsystem_vendor": _read_file(f"{device}/subsystem_vendor"),
        "subsystem_device": _read_file(f"{device}/subsystem_device"),
    }


def read_cpu() -> Tuple[Cpu, str]:
    """Процессор: `lscpu`, а без него — `/proc/cpuinfo`"""
    out = _run(["lscpu"])
    if out:
        cpu = cpu_from_lscpu(out)
        if cpu.model:
            return cpu, ""

    cpuinfo = _read_file("/proc/cpuinfo")
    if cpuinfo:
        return cpu_from_cpuinfo(cpuinfo), ""

    return Cpu(), "процессор не прочитан: нет ни lscpu, ни /proc/cpuinfo"


def read_memory_total() -> Optional[int]:
    """Объём ОЗУ в мегабайтах"""
    return parse_meminfo(_read_file("/proc/meminfo"))


def _query_smi(fields: Sequence[str]) -> List[Dict[str, str]]:
    """
    Один запрос к `nvidia-smi` по списку полей

    Разбор тот же, что в `core.environment`: строка с другим числом колонок
    отбрасывается целиком — сдвиг превратил бы серийник в объём памяти.
    """
    out = _run(["nvidia-smi", f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader,nounits"])
    if out is None:
        return []

    rows: List[Dict[str, str]] = []
    for line in out.splitlines():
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


def read_slot_limits(bus_id: str) -> Tuple[Optional[int], Optional[int]]:
    """
    Предел слота: что может родительский порт платы

    Карта Gen5 x16 в слоте, разведённом на x4 от чипсета, работает на x4 —
    и `nvidia-smi` покажет предел карты, а не платы. Разница видна только
    здесь, у родительского порта в дереве PCI.

    Returns:
        (поколение, ширина); None там, где sysfs недоступен
    """
    if not bus_id:
        return None, None
    device = f"/sys/bus/pci/devices/{bus_id}"
    try:
        parent = os.path.dirname(os.path.realpath(device))
    except OSError:
        return None, None
    gen = gen_from_speed(_read_file(f"{parent}/max_link_speed"))
    width = to_int(_read_file(f"{parent}/max_link_width"))
    return gen, width


def read_link_from_sysfs(bus_id: str) -> Dict[str, Optional[int]]:
    """Текущий и предельный линк карты по данным sysfs"""
    if not bus_id:
        return {}
    device = f"/sys/bus/pci/devices/{bus_id}"
    return {
        "gen_current": gen_from_speed(_read_file(f"{device}/current_link_speed")),
        "gen_max": gen_from_speed(_read_file(f"{device}/max_link_speed")),
        "width_current": to_int(_read_file(f"{device}/current_link_width")),
        "width_max": to_int(_read_file(f"{device}/max_link_width")),
    }


def read_link_snapshot() -> Dict[int, Tuple[Optional[int], Optional[int]]]:
    """
    Мгновенный снимок линка всех карт: «номер → (поколение, ширина)»

    Этим же вызовом пользуется фоновый наблюдатель во время прогона.
    """
    snapshot: Dict[int, Tuple[Optional[int], Optional[int]]] = {}
    for row in _query_smi(SMI_LINK):
        index = to_int(row.get("index"))
        if index is None:
            continue
        snapshot[index] = (to_int(row.get("pcie.link.gen.current")),
                           to_int(row.get("pcie.link.width.current")))
    return snapshot


def read_gpus() -> Tuple[List[GpuHardware], List[str]]:
    """
    Карты со всем, что о них известно до прогона

    Returns:
        (карты, заметки о том, чего узнать не удалось)
    """
    notes: List[str] = []
    rows = _query_smi(SMI_HARDWARE)
    if not rows:
        return [], ["nvidia-smi не отвечает: карты, VRAM и шина остались неизвестны"]

    links = {}
    for row in _query_smi(SMI_LINK):
        index = to_int(row.get("index"))
        if index is not None:
            links[index] = row

    # Предел карты и предел хоста драйвер отдаёт не всякой версии, и запрос
    # с незнакомым полем падает целиком — поэтому отдельным вызовом
    extra = {}
    for row in _query_smi(SMI_LINK_EXTRA):
        index = to_int(row.get("index"))
        if index is not None:
            extra[index] = row
    if not extra:
        notes.append("nvidia-smi не знает pcie.link.gen.gpumax: предел карты "
                     "и предел платы разделить нечем, останется общий максимум")

    nvlink = parse_nvlink(_run(["nvidia-smi", "nvlink", "-s"]) or "")

    # Таблица имён PCI читается один раз на все карты: файл мегабайтный,
    # а карт в машине бывает восемь
    pci_ids_text = read_pci_ids()
    if not pci_ids_text:
        notes.append("pci.ids на машине нет: производитель платы карты "
                     "не расшифрован, в паспорте останутся идентификаторы")

    cards: List[GpuHardware] = []
    for row in rows:
        index = to_int(row.get("index"))
        if index is None:
            continue
        bus_id = sysfs_bus_id(row.get("pci.bus_id", ""))
        link_row = links.get(index, {})
        extra_row = extra.get(index, {})

        link = PcieLink(
            gen_current=to_int(link_row.get("pcie.link.gen.current")),
            gen_max=to_int(link_row.get("pcie.link.gen.max")),
            gen_gpu_max=to_int(extra_row.get("pcie.link.gen.gpumax")),
            gen_host_max=to_int(extra_row.get("pcie.link.gen.hostmax")),
            width_current=to_int(link_row.get("pcie.link.width.current")),
            width_max=to_int(link_row.get("pcie.link.width.max")),
        )

        # sysfs добирает то, чего не сказал драйвер: на части сборок пустует
        # ширина, на части — текущее поколение
        from_sysfs = read_link_from_sysfs(bus_id)
        for name, value in from_sysfs.items():
            if getattr(link, name) is None and value is not None:
                setattr(link, name, value)

        link.slot_max_gen, link.slot_max_width = read_slot_limits(bus_id)
        # Снимок «до прогона» — тоже наблюдение: на нагруженной карте он
        # окажется верхним, на простаивающей его перебьёт наблюдатель
        link.observe(link.gen_current, link.width_current)

        # Кто спаял плату: чип называет драйвер, производителя — только PCI
        ids = read_pci_device_ids(bus_id)
        pci_names = None
        pci_ids_line = ""
        if ids.get("vendor"):
            pci_names = parse_pci_ids(pci_ids_text, ids.get("vendor", ""),
                                      ids.get("device", ""),
                                      ids.get("subsystem_vendor", ""),
                                      ids.get("subsystem_device", ""))
            pci_ids_line = _pci_ids_line(ids)

        links_count, gbps = nvlink.get(index, (None, None))
        cards.append(GpuHardware(
            index=index,
            name=row.get("name", ""),
            uuid=row.get("uuid", ""),
            serial=row.get("serial", "") if not row.get("serial", "").startswith("[") else "",
            vbios=row.get("vbios_version", ""),
            pci_bus_id=bus_id or row.get("pci.bus_id", ""),
            memory_total_mb=to_float(row.get("memory.total")),
            power_limit_w=to_float(row.get("power.limit")),
            link=link,
            nvlink_links=links_count,
            nvlink_gbps=gbps,
            pci=pci_names,
            pci_ids=pci_ids_line,
        ))

    if any(card.link.gen_current is None for card in cards):
        notes.append("поколение PCIe прочитать не удалось ни у драйвера, "
                     "ни в /sys/bus/pci")

    return cards, notes


def _pci_ids_line(ids: Dict[str, str]) -> str:
    """Идентификаторы строкой «10de:2684 1043:88bc» — на случай, когда имён нет"""
    from core.spd import normalize_id

    device = f"{normalize_id(ids.get('vendor'))}:{normalize_id(ids.get('device'))}"
    subsystem_vendor = normalize_id(ids.get("subsystem_vendor"))
    subsystem_device = normalize_id(ids.get("subsystem_device"))
    if subsystem_vendor and subsystem_vendor != "0000":
        return f"{device} {subsystem_vendor}:{subsystem_device}"
    return device


def collect_hardware(memory_bench: bool = False,
                     bench_options: Optional[Dict[str, object]] = None) -> Hardware:
    """
    Собирает паспорт машины целиком; наружу не выпускает ни одного исключения

    По сети из настольного приложения этот сбор бессмысленен: карты, плата
    и память принадлежат серверу, а не машине с окном. Поэтому зовёт его
    сервис, а в сетевом режиме паспорт остаётся пустым с заметкой.

    Args:
        memory_bench: гонять ли замер пропускной способности памяти. По
            умолчанию нет: это единственная часть паспорта, которая сама
            нагружает машину, и включать её в каждый прогон нельзя —
            замер движка идёт рядом
        bench_options: параметры замера памяти (`buffer_mb`, `repeats`,
            `threads`)
    """
    hardware = Hardware()

    # Заметки копятся одним списком и разводятся по двум в самом конце:
    # помечает их источник (`SetupNote`), а раскладка — дело одного места
    notes: List[str] = []

    if platform.system() != "Linux":
        hardware.notes.append(
            f"паспорт железа снимается на Linux, а здесь {platform.system()}: "
            "плата, память и шина PCIe остались неизвестны"
        )
        return hardware

    hardware.board = read_dmi_files()

    dmi_text, dmi_note = read_dmidecode()
    if dmi_note:
        notes.append(dmi_note)

    sections = parse_dmi_sections(dmi_text) if dmi_text else []
    if sections:
        # SMBIOS полнее файлов sysfs: там, где он доступен, верить надо ему
        from_dmi = board_from_dmi(sections)
        if from_dmi.known:
            hardware.board = from_dmi
        modules, slots = memory_from_dmi(sections)
        hardware.memory.modules = modules
        hardware.memory.slots_total = slots or None

    hardware.memory.total_mb = read_memory_total()
    if hardware.memory.total_mb is None:
        notes.append("объём ОЗУ не прочитан: /proc/meminfo недоступен")

    # Тайминги лежат в SPD самого модуля, и в SMBIOS их нет вовсе. Сопоставление
    # идёт по партномеру: слот знает SMBIOS, шину i2c — драйвер SPD, и связать
    # их напрямую нечем
    profile_sets, timings_notes = read_memory_profiles()
    notes.extend(timings_notes)
    if profile_sets:
        matched = match_profiles(hardware.memory.modules, profile_sets)
        if matched:
            for module in hardware.memory.modules:
                module.profiles = matched.get((module.part_number or "").strip(),
                                              [])
        else:
            # Планки прочитались, но с модулями SMBIOS не сошлись: показать
            # их всё равно надо — это те же планки, просто ключ не совпал
            notes.append(
                f"SPD прочитан у {len(profile_sets)} модул(ей), но партномера "
                "не совпали с SMBIOS: тайминги показаны без привязки к слотам")
            for module, profiles in zip(hardware.memory.modules, profile_sets):
                module.profiles = list(profiles)

        # Какой из профилей SPD включён в BIOS, знает только рабочая частота
        notes.extend(apply_memory_profiles(hardware.memory.modules))

    # Последняя инстанция — сам контроллер памяти: в нём видно и включённый
    # профиль, и правки руками, и то, что плата урезала сама
    notes.extend(apply_controller_timings(hardware.memory))

    if memory_bench:
        options = dict(bench_options or {})
        hardware.memory.bandwidth = measure_memory_bandwidth(**options)
        if hardware.memory.bandwidth.error:
            notes.append("замер пропускной способности памяти "
                         f"не состоялся: {hardware.memory.bandwidth.error}")

    hardware.cpu, cpu_note = read_cpu()
    if cpu_note:
        notes.append(cpu_note)
    # SMBIOS знает про сокет то, чего не знает ядро: паспортную максимальную
    # частоту и вендора платы для процессора
    for name, value in cpu_from_dmi(sections).items():
        if getattr(hardware.cpu, name, None) in (None, "") and value:
            setattr(hardware.cpu, name, value)

    cards, gpu_notes = read_gpus()
    hardware.gpus = cards
    notes.extend(gpu_notes)

    hardware.notes, hardware.setup_notes = split_notes(notes)

    return hardware


class PcieLinkWatcher:
    """
    Фоновый наблюдатель за линком карт на время прогона

    Существует ровно потому, что снимок до прогона врёт: карта на простое
    уходит в Gen1 x16 ради энергосбережения, и «PCIe 1.0» в паспорте машины
    с Gen4 x16 было бы неправдой, которую никто не заметил бы. Наблюдатель
    раз в несколько секунд спрашивает драйвер и держит максимум.

    Стоит это одного вызова `nvidia-smi` в интервал — на фоне замера, где
    каждый запрос к движку идёт секунды, величина незаметная.
    """

    def __init__(self, interval_s: float = 2.0):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._peak: Dict[int, Tuple[Optional[int], Optional[int]]] = {}

    def _tick(self):
        """Один опрос: обновляет максимум по каждой карте"""
        snapshot = read_link_snapshot()
        with self._lock:
            for index, (gen, width) in snapshot.items():
                best_gen, best_width = self._peak.get(index, (None, None))
                if gen is not None and (best_gen is None or gen > best_gen):
                    best_gen = gen
                if width is not None and (best_width is None or width > best_width):
                    best_width = width
                self._peak[index] = (best_gen, best_width)

    def _loop(self):
        """Тело потока; исключения наружу не выпускает — это фон"""
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception:  # noqa: BLE001 — наблюдатель не имеет права уронить прогон
                logger.exception("Наблюдатель за линком PCIe оступился")
            self._stop.wait(self.interval_s)

    def start(self) -> "PcieLinkWatcher":
        """Запускает наблюдение; повторный вызов ничего не делает"""
        if self._thread is not None:
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="pcie-link-watch",
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self) -> Dict[int, Tuple[Optional[int], Optional[int]]]:
        """
        Останавливает наблюдение и отдаёт увиденные максимумы

        Returns:
            «номер карты → (поколение, ширина)»
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s * 2)
            self._thread = None
        with self._lock:
            return dict(self._peak)

    @property
    def peak(self) -> Dict[int, Tuple[Optional[int], Optional[int]]]:
        """Что увидено на данный момент, не останавливая наблюдение"""
        with self._lock:
            return dict(self._peak)


def apply_observed(hardware: Dict[str, object],
                   peak: Dict[int, Tuple[Optional[int], Optional[int]]]):
    """
    Проставляет наблюдавшийся максимум линка в уже собранный паспорт

    Работает со словарём, а не с объектом: к моменту вызова паспорт уже лежит
    в схеме результата, которая уедет по сети, и разворачивать её обратно
    в датаклассы ради двух чисел незачем.
    """
    if not hardware or not peak:
        return
    for card in hardware.get("gpus") or []:
        index = to_int(card.get("index"))
        if index is None or index not in peak:
            continue
        gen, width = peak[index]
        link = card.get("link") or {}
        if gen is not None and (link.get("observed_gen") is None
                                or gen > link["observed_gen"]):
            link["observed_gen"] = gen
        if width is not None and (link.get("observed_width") is None
                                  or width > link["observed_width"]):
            link["observed_width"] = width
        card["link"] = link
