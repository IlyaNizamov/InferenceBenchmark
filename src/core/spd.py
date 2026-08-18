"""
Тайминги ОЗУ из SPD и полное имя карты из идентификаторов PCI

Два разных вопроса, но природа у них одна: и то, и другое лежит в двоичных
данных, которые SMBIOS и `nvidia-smi` не показывают.

Про память. `dmidecode` знает объём, тип и частоту модуля, но не знает
таймингов: в SMBIOS их нет вовсе. А разница между 3200 CL16 и 3200 CL22 —
это разница в латентности памяти на треть, и на префилле с выгрузкой части
слоёв в ОЗУ она видна. Тайминги лежат в SPD — маленькой микросхеме на самом
модуле, которую Linux отдаёт файлом `eeprom`, если загружен драйвер
(`ee1004` для DDR4, `spd5118` для DDR5). Формат описан JEDEC, разбор
арифметический, и потому проверяется без единой планки памяти.

Но профиль в SPD не один. Первый, обязательный по JEDEC, — это гарантия
производителя на паспортном напряжении: у планки, продающейся как
«DDR4-3600 CL18», он обычно 2666 CL19. Рядом лежат разгонные профили —
XMP у Intel, EXPO у AMD, — и в BIOS включают как раз их. Поэтому один
базовый профиль показывать нельзя: он описывает не ту память, которая
работает. Какой профиль применён на самом деле, SPD не знает — это решение
BIOS, — зато рабочую частоту знает SMBIOS («Configured Memory Speed»).
По ней профиль и опознаётся: совпала частота — совпали и тайминги. Не
совпала ни с одним профилем — значит тайминги правили руками, и тогда
честный ответ «неизвестно», а не красивое число из паспорта модуля.

Про карты. `nvidia-smi` называет чип: «NVIDIA GeForce RTX 4090». Кто спаял
плату — ASUS, Palit или Gigabyte — знает только PCI: у устройства есть
идентификатор подсистемы, и он расшифровывается по файлу `pci.ids`, который
лежит в любом дистрибутиве. Оттуда и берётся полное имя вида
«ASUSTeK Computer Inc. TUF Gaming GeForce RTX 4090 OC».

Модуль ничего не запускает и никуда не ходит: на вход ему дают байты и текст,
на выходе — разобранные структуры. Чтением файлов занимается `core.hardware`.
"""

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


# Тип памяти в третьем байте SPD
SPD_DDR3 = 0x0B
SPD_DDR4 = 0x0C
SPD_DDR5 = 0x12

SPD_KIND_TITLES = {SPD_DDR3: "DDR3", SPD_DDR4: "DDR4", SPD_DDR5: "DDR5"}

# Базовая единица времени DDR4 — 125 пикосекунд, поправка идёт в пикосекундах
# со знаком. У DDR5 всё проще: время сразу лежит в пикосекундах
DDR4_MTB_PS = 125


# Названия источников профиля. JEDEC лежит в SPD обязательно, остальные —
# разгонные: их пишет производитель модуля, а включает пользователь в BIOS
SOURCE_JEDEC = "JEDEC"
SOURCE_XMP = "XMP"
SOURCE_EXPO = "EXPO"


@dataclass
class MemoryTimings:
    """
    Тайминги одного профиля памяти

    Классическая запись «16-18-18-36» — это CL-tRCD-tRP-tRAS. Она и есть
    ответ на вопрос «быстрая ли память», которого не даёт одна частота:
    на равной частоте модуль с меньшими таймингами отвечает заметно быстрее.

    Профилей у модуля несколько, и они описывают разную память: `source`
    говорит, чей это профиль, и без него число в паспорте ничего не значит.
    """

    kind: str = ""
    # Частота, посчитанная из такта: она же паспортная для этого профиля SPD
    speed_mts: Optional[int] = None
    cl: Optional[int] = None
    trcd: Optional[int] = None
    trp: Optional[int] = None
    tras: Optional[int] = None
    trc: Optional[int] = None
    # Такт в наносекундах — из него считаются все тайминги в тактах
    tck_ns: Optional[float] = None
    part_number: str = ""
    manufacturer: str = ""
    # Откуда профиль: «JEDEC», «XMP 1», «EXPO 2». Разгонные профили идут
    # с номером — их в модуле бывает несколько, и BIOS включает один
    source: str = SOURCE_JEDEC
    # Напряжение профиля в вольтах: разгонный профиль почти всегда требует
    # больше паспортных 1.2 В, и это часть ответа на «почему не завелось»
    voltage_v: Optional[float] = None

    @property
    def known(self) -> bool:
        """Разбор дал хоть что-то полезное"""
        return self.cl is not None and self.tck_ns is not None

    @property
    def overclocked(self) -> bool:
        """Профиль разгонный, а не обязательный по JEDEC"""
        return not self.source.startswith(SOURCE_JEDEC)

    @property
    def title(self) -> str:
        """Тайминги строкой: «3200 CL16-18-18-36»"""
        if not self.known:
            return ""
        numbers = "-".join(str(value) for value in
                           (self.cl, self.trcd, self.trp, self.tras)
                           if value is not None)
        speed = f"{self.speed_mts} " if self.speed_mts else ""
        return f"{speed}CL{numbers}" if numbers else ""

    @property
    def full_title(self) -> str:
        """Тайминги с источником: «3600 CL18-22-22-42 (XMP 1)»"""
        if not self.title:
            return ""
        return f"{self.title} ({self.source})" if self.source else self.title

    def to_dict(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "speed_mts": self.speed_mts,
            "cl": self.cl,
            "trcd": self.trcd,
            "trp": self.trp,
            "tras": self.tras,
            "trc": self.trc,
            "tck_ns": self.tck_ns,
            "part_number": self.part_number,
            "manufacturer": self.manufacturer,
            "source": self.source,
            "voltage_v": self.voltage_v,
            "title": self.title,
            "full_title": self.full_title,
        }


def _signed(value: int) -> int:
    """Байт со знаком: поправки таймингов бывают отрицательными"""
    return value - 256 if value > 127 else value


# Шаг ряда частот DDR — треть сотни: 1600, 1866⅔, 2133⅓, 2400, 2666⅔ и так
# далее до 6400. Ряд именно такой, потому что опорная частота 100 МГц делится
# на три, и все «некруглые» профили — это её трети
SPEED_STEP_MTS = 100 / 3


def _speed_mts(tck_ps: float) -> Optional[int]:
    """
    Частота модуля из длительности такта, два трансфера на такт

    Приведение к ряду намеренное: SPD хранит такт целым числом пикосекунд,
    и у DDR5-6000 это 333 пс, из которых честное деление даёт 6006 MT/s.
    Такого профиля не существует — число берётся из ошибки округления
    в самом SPD, и показывать его как измеренное было бы враньём.

    Округлять до сотни при этом нельзя: половина ряда на сотню не делится,
    и DDR4-2666 превращался бы в «2700» — профиль, которого не бывает.
    Поэтому шаг ряда — треть сотни, а дробная часть отбрасывается: планка
    маркируется «2666», а не «2667».
    """
    if tck_ps <= 0:
        return None
    exact = 2_000_000 / tck_ps
    steps = round(exact / SPEED_STEP_MTS)
    if steps <= 0:
        return None
    # Деление целых даёт точное значение там, где оно целое: 96 * 100 / 3
    # это ровно 3200.0, и floor не превратит его в 3199
    return math.floor(steps * 100 / 3 + 1e-9)


# Допуск при переводе времени в такты, доля такта. Нужен потому, что SPD
# хранит длительность такта целым числом пикосекунд: у DDR5-6000 настоящий
# такт 333.33 пс, а в дампе лежит 333, и деление 10000 пс на него даёт 30.03
# такта вместо ровно тридцати. Округление вверх без допуска превратило бы
# CL30 в CL31 — то есть в тайминги, которых на модуле нет
TICK_TOLERANCE = 0.005


def _ticks(time_ps: Optional[float], tck_ps: Optional[float]) -> Optional[int]:
    """
    Тайминг в тактах из времени и длительности такта

    JEDEC требует округления вверх: тайминг — это «не раньше, чем», и
    округление вниз дало бы значение, которого контроллер не выставит.
    """
    if not time_ps or not tck_ps:
        return None
    return int(math.ceil(time_ps / tck_ps * (1 - TICK_TOLERANCE)))


def _ascii(data: Sequence[int], start: int, end: int) -> str:
    """Печатаемая строка из куска SPD; мусор отбрасывается целиком"""
    if end > len(data):
        return ""
    raw = bytes(data[start:end]).decode("ascii", errors="ignore").strip()
    text = "".join(ch for ch in raw if ch.isprintable()).strip()
    # Незаполненное поле SPD — это пробелы или 0xFF: в первом случае строка
    # пустая, во втором в ней остаётся мусор, который в паспорт пускать нельзя
    if len(text) < 3 or not any(ch.isalnum() for ch in text):
        return ""
    return text


def _best_ascii(data: Sequence[int], ranges: Sequence[Tuple[int, int]]) -> str:
    """
    Первая осмысленная строка из нескольких вариантов расположения

    У DDR5 расположение партномера разошлось между редакциями JESD400-5 и
    реализациями производителей. Гадать по редакции нечем — сам модуль версию
    спецификации не сообщает, — поэтому проверяются оба места и берётся то,
    где лежит печатаемый текст.
    """
    for start, end in ranges:
        text = _ascii(data, start, end)
        if text:
            return text
    return ""


def parse_spd(data: bytes) -> Optional[MemoryTimings]:
    """
    Разбирает дамп SPD: тип памяти определяется по третьему байту

    Returns:
        MemoryTimings или None, если это не SPD или тип неизвестен
    """
    if not data or len(data) < 64:
        return None

    kind = data[2]
    if kind == SPD_DDR4:
        return _parse_ddr4(data)
    if kind == SPD_DDR5:
        return _parse_ddr5(data)
    if kind == SPD_DDR3:
        # DDR3 на машинах с современными картами не встречается, а раскладка
        # у него своя. Тип назвать можем, тайминги — нет
        return MemoryTimings(kind="DDR3")
    logger.info("SPD неизвестного типа: байт 2 = 0x%02X", kind)
    return None


def _parse_ddr4(data: bytes) -> Optional[MemoryTimings]:
    """
    DDR4: время в единицах по 125 пс плюс поправка в пикосекундах со знаком

    Поправки лежат в конце первой сотни байт и обязательны: без них такт
    0.625 нс превращается в 0.625, а 3200 MT/s — в 3200, но у профилей вроде
    3600 ошибка уводит частоту на сотню мегатрансферов, и CL считается мимо.
    """
    if len(data) < 128:
        return None

    tck_ps = data[18] * DDR4_MTB_PS + _signed(data[125])
    if tck_ps <= 0:
        return None

    taa_ps = data[24] * DDR4_MTB_PS + _signed(data[123])
    trcd_ps = data[25] * DDR4_MTB_PS + _signed(data[122])
    trp_ps = data[26] * DDR4_MTB_PS + _signed(data[121])
    # Старшие полубайты tRAS и tRC лежат в одном байте: младший полубайт —
    # у tRAS, старший — у tRC
    tras_ps = (((data[27] & 0x0F) << 8) | data[28]) * DDR4_MTB_PS
    trc_ps = ((((data[27] & 0xF0) >> 4) << 8) | data[29]) * DDR4_MTB_PS

    timings = MemoryTimings(
        kind="DDR4",
        speed_mts=_speed_mts(tck_ps),
        cl=_ticks(taa_ps, tck_ps),
        trcd=_ticks(trcd_ps, tck_ps),
        trp=_ticks(trp_ps, tck_ps),
        tras=_ticks(tras_ps, tck_ps),
        trc=_ticks(trc_ps, tck_ps),
        tck_ns=tck_ps / 1000.0,
        part_number=_ascii(data, 329, 349),
    )
    return timings


def _parse_ddr5(data: bytes) -> Optional[MemoryTimings]:
    """DDR5: время сразу в пикосекундах, по два байта на величину"""
    if len(data) < 64:
        return None

    def word(offset: int) -> int:
        return data[offset] | (data[offset + 1] << 8)

    tck_ps = word(20)
    if tck_ps <= 0:
        return None

    return MemoryTimings(
        kind="DDR5",
        speed_mts=_speed_mts(tck_ps),
        cl=_ticks(word(30), tck_ps),
        trcd=_ticks(word(32), tck_ps),
        trp=_ticks(word(34), tck_ps),
        tras=_ticks(word(36), tck_ps),
        trc=_ticks(word(38), tck_ps),
        tck_ns=tck_ps / 1000.0,
        part_number=_best_ascii(data, ((552, 582), (521, 551))),
    )


# --- Разгонные профили: XMP у Intel, EXPO у AMD ------------------------------

# Опознавательные байты профиля. У XMP это 0x0C 0x4A в обеих редакциях,
# у EXPO — четыре буквы названия
XMP_MAGIC = (0x0C, 0x4A)
EXPO_MAGIC = tuple(b"EXPO")

# DDR4, XMP 2.0: заголовок с 384-го байта, следом два профиля по 47 байт.
# Первый начинается с 393-го — между заголовком и им лежат общие параметры
XMP2_HEADER = 0x180
XMP2_PROFILE_SIZE = 0x2F
XMP2_PROFILES = (0x189, 0x189 + XMP2_PROFILE_SIZE)

# DDR5: XMP 3.0 занимает блоки по 64 байта с 0x280 (первый из них —
# заголовок), EXPO — 128 байт с 0x340
XMP3_HEADER = 0x280
EXPO_HEADER = 0x340

# Смещения внутри профиля XMP 2.0. Раскладка та же по смыслу, что и в основном
# SPD: целая часть в единицах по 125 пс, поправка в пикосекундах со знаком —
# но лежит всё в других байтах, и общего кода у разборов нет
_XMP2_VOLTAGE = 0x00
_XMP2_TCK = 0x03
_XMP2_CL = 0x08
_XMP2_TRCD = 0x09
_XMP2_TRP = 0x0A
_XMP2_TRAS_TRC_HIGH = 0x0B
_XMP2_TRAS = 0x0C
_XMP2_TRC = 0x0D
_XMP2_TRC_FINE = 0x22
_XMP2_TRP_FINE = 0x23
_XMP2_TRCD_FINE = 0x24
_XMP2_CL_FINE = 0x25
_XMP2_TCK_FINE = 0x26


def _has_magic(data: bytes, offset: int, magic: Sequence[int]) -> bool:
    """Стоят ли по смещению опознавательные байты профиля"""
    if len(data) < offset + len(magic):
        return False
    return tuple(data[offset:offset + len(magic)]) == tuple(magic)


def _xmp2_voltage(value: int) -> Optional[float]:
    """
    Напряжение профиля: старший бит — целые вольты, младшие семь — сотые

    1.35 В хранится как 0xA3: единица в старшем бите и 35 сотых в остальных.
    """
    volts = ((value >> 7) & 1) + (value & 0x7F) / 100.0
    return volts if 0.9 <= volts <= 2.3 else None


def _parse_xmp2_profile(data: bytes, start: int,
                        number: int) -> Optional[MemoryTimings]:
    """
    Один профиль XMP 2.0 из дампа DDR4

    Незаполненный профиль — это нули или 0xFF: у первого нулевой такт,
    у второго такт и тайминги вылезают за любые мыслимые пределы. И то,
    и другое отсеивается проверкой правдоподобия в конце.
    """
    if len(data) < start + XMP2_PROFILE_SIZE:
        return None

    def whole(offset: int) -> int:
        return data[start + offset]

    def fine(offset: int) -> int:
        return _signed(data[start + offset])

    tck_ps = whole(_XMP2_TCK) * DDR4_MTB_PS + fine(_XMP2_TCK_FINE)
    if tck_ps <= 0:
        return None

    taa_ps = whole(_XMP2_CL) * DDR4_MTB_PS + fine(_XMP2_CL_FINE)
    trcd_ps = whole(_XMP2_TRCD) * DDR4_MTB_PS + fine(_XMP2_TRCD_FINE)
    trp_ps = whole(_XMP2_TRP) * DDR4_MTB_PS + fine(_XMP2_TRP_FINE)
    high = whole(_XMP2_TRAS_TRC_HIGH)
    tras_ps = (((high & 0x0F) << 8) | whole(_XMP2_TRAS)) * DDR4_MTB_PS
    trc_ps = ((((high & 0xF0) >> 4) << 8) | whole(_XMP2_TRC)) * DDR4_MTB_PS \
        + fine(_XMP2_TRC_FINE)

    timings = MemoryTimings(
        kind="DDR4",
        speed_mts=_speed_mts(tck_ps),
        cl=_ticks(taa_ps, tck_ps),
        trcd=_ticks(trcd_ps, tck_ps),
        trp=_ticks(trp_ps, tck_ps),
        tras=_ticks(tras_ps, tck_ps),
        trc=_ticks(trc_ps, tck_ps),
        tck_ns=tck_ps / 1000.0,
        source=f"{SOURCE_XMP} {number}",
        voltage_v=_xmp2_voltage(whole(_XMP2_VOLTAGE)),
    )
    return timings if _plausible(timings) else None


# Границы правдоподобия профиля. Ловят не опечатку в раскладке, а пустой
# слот профиля: заполненный нулями или единицами кусок SPD разбирается
# во что угодно, и без проверки в паспорт уехала бы «DDR4-32 CL2»
_MIN_SPEED_MTS = 800
_MAX_SPEED_MTS = 12800
_MIN_CL = 5
_MAX_CL = 80


def _plausible(timings: Optional[MemoryTimings]) -> bool:
    """Похоже ли разобранное на настоящий профиль памяти"""
    if timings is None or not timings.known or not timings.speed_mts:
        return False
    if not _MIN_SPEED_MTS <= timings.speed_mts <= _MAX_SPEED_MTS:
        return False
    if not _MIN_CL <= (timings.cl or 0) <= _MAX_CL:
        return False
    # tRCD и tRP меньше CL не бывают, а нулями и 0xFF заполненный слот
    # профиля именно это и даёт
    for value in (timings.trcd, timings.trp):
        if value is not None and not _MIN_CL <= value <= _MAX_CL:
            return False
    return True


def parse_overclock_profiles(data: bytes) -> Tuple[List[MemoryTimings], str]:
    """
    Разгонные профили модуля: XMP у Intel, EXPO у AMD

    Разбирается пока только XMP 2.0 — тот, что в модулях DDR4. У DDR5
    профили лежат по другим адресам и в другой раскладке; их наличие видно
    по опознавательным байтам, и об этом честно говорится в заметке, чтобы
    паспортный профиль JEDEC не выдавался за рабочий.

    Returns:
        (профили, заметка о том, чего разбор не умеет)
    """
    if not data:
        return [], ""

    kind = data[2] if len(data) > 2 else 0

    if kind == SPD_DDR4:
        if not _has_magic(data, XMP2_HEADER, XMP_MAGIC):
            return [], ""
        profiles = []
        for number, start in enumerate(XMP2_PROFILES, start=1):
            profile = _parse_xmp2_profile(data, start, number)
            if profile:
                profiles.append(profile)
        return profiles, ""

    if kind == SPD_DDR5:
        marks = []
        if _has_magic(data, XMP3_HEADER, XMP_MAGIC):
            marks.append("XMP 3.0")
        if _has_magic(data, EXPO_HEADER, EXPO_MAGIC):
            marks.append("EXPO")
        if not marks:
            return [], ""
        return [], (f"в SPD модуля есть разгонный профиль ({', '.join(marks)}), "
                    "но разбор профилей DDR5 пока не сделан: показан "
                    "паспортный профиль JEDEC")

    return [], ""


def parse_profiles(data: bytes) -> Tuple[List[MemoryTimings], str]:
    """
    Все профили модуля: обязательный JEDEC и разгонные следом

    Партномер и производитель лежат в общей части SPD, а не в профиле, —
    поэтому проставляются всем одинаково.

    Returns:
        (профили, заметка)
    """
    base = parse_spd(data)
    profiles: List[MemoryTimings] = []
    if base is not None and base.known:
        profiles.append(base)

    overclock, note = parse_overclock_profiles(data)
    for profile in overclock:
        if base is not None:
            profile.part_number = base.part_number
            profile.manufacturer = base.manufacturer
        profiles.append(profile)
    return profiles, note


# Допуск при сверке частоты профиля с рабочей, доля. Нужен потому, что
# считают их по-разному: SMBIOS показывает 2667 там, где из такта SPD
# выходит 2666, и на 3600 расхождение доходит до пары мегатрансферов
SPEED_TOLERANCE = 0.01


def pick_profile(profiles: Sequence[MemoryTimings],
                 configured_mts: Optional[int]
                 ) -> Tuple[Optional[MemoryTimings], str]:
    """
    Профиль, по которому память работает на самом деле

    Опознаётся по рабочей частоте из SMBIOS: какой профиль BIOS включил,
    в SPD не записано, а частоту он менять не станет — она и есть подпись
    профиля. Совпадений может не быть вовсе: тайминги, набранные в BIOS
    руками, не совпадают ни с одним профилем, и выдавать за них паспортные
    нельзя.

    Returns:
        (профиль или None, заметка о том, почему его нет)
    """
    known = [p for p in profiles if p and p.known]
    if not known:
        return None, ""

    if not configured_mts:
        base = next((p for p in known if not p.overclocked), known[0])
        return base, ("рабочая частота ОЗУ неизвестна: SMBIOS не отдал "
                      "«Configured Memory Speed», и какой профиль SPD включён "
                      "в BIOS, опознать нечем — показан " + base.source)

    matched = [p for p in known
               if p.speed_mts
               and abs(p.speed_mts - configured_mts)
               <= max(1.0, configured_mts * SPEED_TOLERANCE)]
    if matched:
        # Разгонный профиль перебивает JEDEC: если частоты совпали у обоих,
        # значит модуль работает на паспортной частоте, но включён мог быть
        # любой — а разгонный на той же частоте всегда туже по таймингам
        matched.sort(key=lambda p: (p.overclocked,
                                    -abs((p.speed_mts or 0) - configured_mts)))
        return matched[-1], ""

    listed = ", ".join(f"{p.source} {p.speed_mts}" for p in known if p.speed_mts)
    return None, (f"тайминги ОЗУ неизвестны: память работает на "
                  f"{configured_mts} MT/s, а в SPD таких профилей нет "
                  f"({listed}) — частоту и тайминги задали в BIOS вручную")


# --- Идентификаторы PCI ------------------------------------------------------


@dataclass
class PciNames:
    """Расшифровка идентификаторов устройства PCI"""

    vendor: str = ""
    device: str = ""
    # Кто спаял плату: у видеокарты это ASUS, Palit, Gigabyte
    subsystem_vendor: str = ""
    subsystem_device: str = ""

    @property
    def board(self) -> str:
        """Полное имя платы или пусто, если подсистема не расшифровалась"""
        parts = [part for part in (self.subsystem_vendor, self.subsystem_device)
                 if part]
        return " ".join(parts)

    def to_dict(self) -> Dict[str, str]:
        return {
            "vendor": self.vendor,
            "device": self.device,
            "subsystem_vendor": self.subsystem_vendor,
            "subsystem_device": self.subsystem_device,
            "board": self.board,
        }


def normalize_id(value: object) -> str:
    """
    Идентификатор PCI в виде четырёх шестнадцатеричных цифр

    Sysfs пишет «0x10de», `nvidia-smi` — «0x268410DE» (устройство и вендор
    одним числом). Приводим к общему виду, иначе поиск по `pci.ids` промахнётся.
    """
    text = str(value or "").strip().lower()
    if text.startswith("0x"):
        text = text[2:]
    text = re.sub(r"[^0-9a-f]", "", text)
    if not text:
        return ""
    return text[-4:].rjust(4, "0")


def parse_pci_ids(text: str, vendor: str, device: str,
                  subsystem_vendor: str = "",
                  subsystem_device: str = "") -> PciNames:
    """
    Ищет имена в файле `pci.ids`

    Формат файла — три уровня отступов: вендор без отступа, устройство под
    одним табулятором, подсистема под двумя. Разбор идёт одним проходом и
    прекращается, как только пройден нужный вендор: файл длинный (несколько
    мегабайт), и читать его целиком незачем.
    """
    vendor = normalize_id(vendor)
    device = normalize_id(device)
    subsystem_vendor = normalize_id(subsystem_vendor)
    subsystem_device = normalize_id(subsystem_device)
    names = PciNames()
    if not text or not vendor:
        return names

    in_vendor = False
    in_device = False
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if not line.startswith("\t"):
            if in_vendor:
                # Вендор кончился: всё, что нужно, уже собрано
                break
            code, _, title = line.partition(" ")
            if normalize_id(code) == vendor:
                in_vendor = True
                names.vendor = title.strip()
            continue

        if not in_vendor:
            continue

        if line.startswith("\t\t"):
            if not in_device or not subsystem_vendor:
                continue
            parts = line.strip().split(None, 2)
            if len(parts) == 3 and normalize_id(parts[0]) == subsystem_vendor \
                    and normalize_id(parts[1]) == subsystem_device:
                names.subsystem_device = parts[2].strip()
            continue

        code, _, title = line.strip().partition(" ")
        in_device = normalize_id(code) == device
        if in_device:
            names.device = title.strip()

    if subsystem_vendor:
        names.subsystem_vendor = _vendor_name(text, subsystem_vendor)
    return names


def _vendor_name(text: str, vendor: str) -> str:
    """Имя вендора верхнего уровня: производитель платы — тоже вендор PCI"""
    for line in text.splitlines():
        if not line or line.startswith(("#", "\t")):
            continue
        code, _, title = line.partition(" ")
        if normalize_id(code) == vendor:
            return title.strip()
    return ""


def match_profiles(modules: Sequence[object],
                   profile_sets: Sequence[Sequence[MemoryTimings]]
                   ) -> Dict[str, List[MemoryTimings]]:
    """
    Сопоставляет прочитанные SPD с модулями SMBIOS по партномеру

    Другого надёжного ключа нет: SMBIOS знает слот («DIMM_A1»), SPD — шину
    i2c, и связать одно с другим напрямую нельзя. Партномер же лежит и там,
    и там, и на машине с одинаковыми планками промах не страшен: профили
    у них тоже одинаковые.

    Args:
        modules: модули SMBIOS
        profile_sets: по набору профилей на каждый прочитанный SPD

    Returns:
        «партномер → профили»; модули без совпадения сюда не попадают
    """
    by_part: Dict[str, List[MemoryTimings]] = {}
    for profiles in profile_sets:
        part = next((p.part_number.strip() for p in profiles
                     if p and p.part_number), "")
        if part:
            by_part.setdefault(part, [p for p in profiles if p])

    matched: Dict[str, List[MemoryTimings]] = {}
    for module in modules:
        part = str(getattr(module, "part_number", "") or "").strip()
        if part and part in by_part:
            matched[part] = by_part[part]
    return matched
