"""
Самопроверка паспорта железа — без сети, без карт и без root

Проверяется то, что нельзя отсмотреть глазами и дорого чинить постфактум:
разбор `dmidecode`, `lscpu`, `/proc/cpuinfo`, `/proc/meminfo`, вывода
`nvidia-smi` и sysfs; деградация каждого источника по отдельности; логика
«наблюдавшийся максимум линка», ради которой всё это и снимается.

Ни одна внешняя команда не запускается: на вход подаётся текст, какой эти
команды печатают на живом сервере.

    .venv/Scripts/python.exe scripts/check_hardware_math.py
"""

import sys
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from core.hardware import (  # noqa: E402
    Hardware,
    PcieLink,
    apply_observed,
    board_from_dmi,
    cpu_from_cpuinfo,
    cpu_from_dmi,
    cpu_from_lscpu,
    gen_from_speed,
    memory_from_dmi,
    parse_dmi_sections,
    parse_meminfo,
    parse_nvlink,
    sysfs_bus_id,
)

checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


# --- Данные, какие печатают настоящие команды --------------------------------

DMIDECODE = """# dmidecode 3.3
Getting SMBIOS data from sysfs.
SMBIOS 3.3.0 present.

Handle 0x0000, DMI type 0, 26 bytes
BIOS Information
\tVendor: American Megatrends Inc.
\tVersion: 3604
\tRelease Date: 08/12/2024
\tCharacteristics:
\t\tPCI is supported
\t\tBIOS is upgradeable

Handle 0x0001, DMI type 1, 27 bytes
System Information
\tManufacturer: ASUS
\tProduct Name: System Product Name
\tVersion: System Version

Handle 0x0002, DMI type 2, 15 bytes
Base Board Information
\tManufacturer: ASUSTeK COMPUTER INC.
\tProduct Name: PRIME X570-P
\tVersion: Rev X.0x

Handle 0x0004, DMI type 4, 48 bytes
Processor Information
\tSocket Designation: AM4
\tManufacturer: Advanced Micro Devices, Inc.
\tVersion: AMD Ryzen 5 3600 6-Core Processor
\tMax Speed: 4200 MHz
\tCore Count: 6
\tThread Count: 12
\tStatus: Populated, Enabled

Handle 0x0030, DMI type 17, 84 bytes
Memory Device
\tArray Handle: 0x002F
\tSize: 32 GB
\tForm Factor: DIMM
\tLocator: DIMM_A1
\tBank Locator: P0 CHANNEL A
\tType: DDR4
\tType Detail: Synchronous Unbuffered (Unregistered)
\tSpeed: 3600 MT/s
\tManufacturer: G.Skill
\tPart Number: F4-3600C16-32GVKC
\tRank: 2
\tConfigured Memory Speed: 3600 MT/s

Handle 0x0031, DMI type 17, 84 bytes
Memory Device
\tArray Handle: 0x002F
\tSize: 32 GB
\tLocator: DIMM_B1
\tType: DDR4
\tSpeed: 3600 MT/s
\tManufacturer: G.Skill
\tPart Number: F4-3600C16-32GVKC
\tRank: 2
\tConfigured Memory Speed: 3200 MT/s

Handle 0x0032, DMI type 17, 84 bytes
Memory Device
\tArray Handle: 0x002F
\tSize: No Module Installed
\tLocator: DIMM_A2
\tType: Unknown

Handle 0x0033, DMI type 17, 84 bytes
Memory Device
\tArray Handle: 0x002F
\tSize: No Module Installed
\tLocator: DIMM_B2
\tType: Unknown
"""

LSCPU = """Architecture:            x86_64
CPU op-mode(s):          32-bit, 64-bit
CPU(s):                  12
Vendor ID:               AuthenticAMD
Model name:              AMD Ryzen 5 3600 6-Core Processor
Thread(s) per core:      2
Core(s) per socket:      6
Socket(s):               1
CPU max MHz:             4208.2031
NUMA node(s):            1
"""

CPUINFO = """processor\t: 0
vendor_id\t: AuthenticAMD
model name\t: AMD Ryzen 5 3600 6-Core Processor
physical id\t: 0
core id\t\t: 0

processor\t: 1
vendor_id\t: AuthenticAMD
model name\t: AMD Ryzen 5 3600 6-Core Processor
physical id\t: 0
core id\t\t: 0

processor\t: 2
vendor_id\t: AuthenticAMD
model name\t: AMD Ryzen 5 3600 6-Core Processor
physical id\t: 0
core id\t\t: 1
"""

MEMINFO = """MemTotal:       65779340 kB
MemFree:         2117836 kB
SwapTotal:       8388604 kB
"""

NVLINK = """GPU 0: NVIDIA RTX 6000 Ada Generation (UUID: GPU-aaaa)
\t Link 0: 26.562 GB/s
\t Link 1: 26.562 GB/s
\t Link 2: <inactive>
GPU 1: NVIDIA RTX 6000 Ada Generation (UUID: GPU-bbbb)
\t Link 0: 26.562 GB/s
"""

NVLINK_UNSUPPORTED = """GPU 0: NVIDIA GeForce RTX 5090 (UUID: GPU-cccc)
\t NVML: Not Supported
"""


print("Разбор dmidecode")

sections = parse_dmi_sections(DMIDECODE)
kinds = [section["_type"] for section in sections]
assert kinds.count("Memory Device") == 4, kinds
assert "Base Board Information" in kinds and "BIOS Information" in kinds
ok(f"вывод разобран на {len(sections)} секций, все четыре слота памяти видны")

# Строки-перечисления под «Characteristics:» не должны становиться полями:
# у них другой отступ и другой смысл
bios = next(s for s in sections if s["_type"] == "BIOS Information")
assert "PCI is supported" not in bios, bios
assert bios["Version"] == "3604" and bios["Release Date"] == "08/12/2024"
ok("перечисления с двойным отступом не попали в поля секции")

board = board_from_dmi(sections)
assert board.vendor == "ASUSTeK COMPUTER INC." and board.name == "PRIME X570-P"
assert board.bios_version == "3604" and board.system_vendor == "ASUS"
assert board.known
ok(f"плата прочитана: {board.vendor} {board.name}, BIOS {board.bios_version}")

modules, slots = memory_from_dmi(sections)
assert slots == 4, slots
assert len(modules) == 2, [m.locator for m in modules]
assert modules[0].size_mb == 32 * 1024, modules[0].size_mb
assert modules[0].kind == "DDR4" and modules[0].speed_mts == 3600
assert modules[0].manufacturer == "G.Skill" and modules[0].rank == 2
ok(f"модули памяти: занято {len(modules)} слотов из {slots}, "
   f"{modules[0].size_mb // 1024} ГБ {modules[0].kind} {modules[0].speed_mts} MT/s")

# Пустой слот не модуль, но слот: «64 ГБ в двух планках из четырёх» и
# «64 ГБ в четырёх» — разные машины по пропускной способности памяти
assert all(m.locator not in ("DIMM_A2", "DIMM_B2") for m in modules)
ok("пустые слоты не стали модулями, но сосчитаны в общем числе слотов")

memory = Hardware().memory
memory.modules = modules
memory.slots_total = slots
assert memory.kind == "DDR4" and memory.slots_used == 2
# Модули работают на разной частоте: 3600 и 3200. Одного числа здесь нет,
# и выдумывать его нельзя — контроллер выравнивает по младшей
assert memory.configured_mts is None, memory.configured_mts
ok("при разной рабочей частоте модулей общая частота не выдумывается")

memory.modules[1].configured_mts = 3600
assert memory.configured_mts == 3600
ok("одинаковая рабочая частота модулей даёт одно число: 3600 MT/s")

from_dmi = cpu_from_dmi(sections)
assert from_dmi["model"] == "AMD Ryzen 5 3600 6-Core Processor"
assert from_dmi["cores"] == 6 and from_dmi["threads"] == 12
assert from_dmi["max_mhz"] == 4200.0
ok("процессор из SMBIOS: ядра, потоки и паспортная частота")


print()
print("Процессор, память и ядро")

cpu = cpu_from_lscpu(LSCPU)
assert cpu.model == "AMD Ryzen 5 3600 6-Core Processor"
assert cpu.sockets == 1 and cpu.cores == 6 and cpu.threads == 12
assert cpu.max_mhz and abs(cpu.max_mhz - 4208.2) < 0.1
assert cpu.numa_nodes == 1
ok(f"lscpu разобран: {cpu.cores} ядер, {cpu.threads} потоков, "
   f"{cpu.max_mhz:.0f} МГц")

# Потоки — произведение, а не «CPU(s)»: у машины с выключенными ядрами
# эти числа расходятся
half = LSCPU.replace("CPU(s):                  12", "CPU(s):                  8")
assert cpu_from_lscpu(half).threads == 12, "потоки считаются перемножением"
ok("число потоков выводится из сокетов, ядер и потоков на ядро")

fallback = cpu_from_cpuinfo(CPUINFO)
assert fallback.model == "AMD Ryzen 5 3600 6-Core Processor"
assert fallback.threads == 3 and fallback.sockets == 1
# Два потока с одним core id — это одно ядро, а не два
assert fallback.cores == 2, fallback.cores
ok("без lscpu процессор читается из /proc/cpuinfo, гипертрединг не удваивает ядра")

assert parse_meminfo(MEMINFO) == round(65779340 / 1024)
assert parse_meminfo("") is None
ok(f"объём ОЗУ из /proc/meminfo: {parse_meminfo(MEMINFO)} МБ")


print()
print("Шина PCIe")

assert gen_from_speed("16.0 GT/s PCIe") == 4
assert gen_from_speed("2.5 GT/s PCIe") == 1
assert gen_from_speed("32.0 GT/s PCIe") == 5
# Незнакомая скорость даёт пусто, а не догадку: новое поколение появится
# раньше, чем сюда допишут строчку
assert gen_from_speed("128.0 GT/s") is None
assert gen_from_speed("") is None
ok("поколение PCIe выводится из скорости линии, незнакомая скорость — пусто")

assert sysfs_bus_id("00000000:01:00.0") == "0000:01:00.0"
assert sysfs_bus_id("00000000:C1:00.0") == "0000:c1:00.0"
assert sysfs_bus_id("мусор") == ""
ok("адрес карты приведён к виду sysfs: домен из восьми цифр становится четырьмя")

# Главное свойство: снимок на простое не должен становиться правдой о шине
link = PcieLink(gen_current=1, gen_max=4, width_current=16, width_max=16)
link.observe(link.gen_current, link.width_current)
assert link.observed_gen == 1
link.observe(4, 16)
assert link.observed_gen == 4 and link.observed_width == 16
link.observe(1, 8)
assert link.observed_gen == 4 and link.observed_width == 16, \
    "наблюдатель держит максимум, а не последнее значение"
ok("наблюдавшийся максимум линка не сбрасывается при уходе карты в Gen1")

# Карта Gen4 x16 в слоте, разведённом на x4: именно это надо увидеть,
# и видно это только по родительскому порту
narrow = PcieLink(gen_gpu_max=4, width_max=16, slot_max_gen=4, slot_max_width=4)
assert narrow.limited_by_slot
wide = PcieLink(gen_gpu_max=4, width_max=16, slot_max_gen=4, slot_max_width=16)
assert not wide.limited_by_slot
old_slot = PcieLink(gen_gpu_max=5, width_max=16, slot_max_gen=3, slot_max_width=16)
assert old_slot.limited_by_slot
ok("карта, упирающаяся в плату по ширине или поколению, помечается")

# Пустые данные не должны выглядеть как «ограничения нет»
assert not PcieLink().limited_by_slot
ok("без данных о слоте вывод об ограничении не делается")


print()
print("NVLink")

nvlink = parse_nvlink(NVLINK)
assert nvlink[0][0] == 2, nvlink
assert abs(nvlink[0][1] - 53.124) < 0.001, nvlink
assert nvlink[1] == (1, 26.562), nvlink
ok(f"NVLink разобран: у карты 0 линий {nvlink[0][0]}, {nvlink[0][1]} ГБ/с")

assert parse_nvlink(NVLINK_UNSUPPORTED) == {}
assert parse_nvlink("") == {}
ok("карта без NVLink не попадает в результат вовсе")


print()
print("Наблюдение за линком под нагрузкой")

# Паспорт к этому моменту уже уехал в схему результата — значит и правка
# приезжает в словарь, а не в датакласс
hardware = {
    "gpus": [
        {"index": 0, "name": "RTX 6000", "link": {"gen_current": 1, "observed_gen": 1,
                                                  "width_current": 16,
                                                  "observed_width": 16}},
        {"index": 1, "name": "RTX 6000", "link": {"gen_current": 1, "observed_gen": 1,
                                                  "width_current": 4,
                                                  "observed_width": 4}},
    ]
}
apply_observed(hardware, {0: (4, 16), 1: (4, 4)})
assert hardware["gpus"][0]["link"]["observed_gen"] == 4
assert hardware["gpus"][1]["link"]["observed_width"] == 4
ok("максимум, увиденный за прогон, проставлен в уже собранный паспорт")

apply_observed(hardware, {0: (1, 8)})
assert hardware["gpus"][0]["link"]["observed_gen"] == 4, "меньшее значение не затирает"
ok("повторное наблюдение меньшего значения максимум не портит")

apply_observed({}, {0: (4, 16)})
apply_observed(hardware, {})
ok("пустой паспорт и пустое наблюдение обрабатываются без исключений")


print()
print("Деградация источников")

# Ничего нет: ни dmidecode, ни lscpu, ни карт. Паспорт обязан остаться
# паспортом, а не превратиться в исключение
empty = Hardware()
assert empty.to_dict()["board"]["vendor"] == ""
assert empty.to_dict()["gpus"] == [] and empty.to_dict()["memory"]["modules"] == []
ok("пустой паспорт сериализуется целиком, без пропущенных ключей")

assert parse_dmi_sections("") == []
assert board_from_dmi([]).known is False
assert memory_from_dmi([]) == ([], 0)
assert cpu_from_dmi([]) == {}
assert cpu_from_lscpu("").model == ""
ok("каждый разбор на пустом входе отдаёт пустое, а не падает")

# На машине без Linux паспорт не снимается вовсе, и это должно быть сказано
import platform  # noqa: E402

from core.hardware import collect_hardware  # noqa: E402

if platform.system() != "Linux":
    snapshot = collect_hardware()
    assert snapshot.notes and "Linux" in snapshot.notes[0], snapshot.notes
    assert not snapshot.gpus and not snapshot.board.known
    ok(f"на {platform.system()} паспорт пуст и объяснён: {snapshot.notes[0]}")

# Причина пустоты обязана называть команду и правило, которого не хватает:
# «частота ОЗУ неизвестна» без объяснения неотличимо от «модулей нет»
from core.hardware import DMIDECODE_ARGS  # noqa: E402

assert DMIDECODE_ARGS[0] == "dmidecode" and "-t" in DMIDECODE_ARGS
assert "memory" in DMIDECODE_ARGS and "baseboard" in DMIDECODE_ARGS
ok("команда dmidecode зашита списком аргументов: строк из сети в ней нет")


print()
print("Тайминги ОЗУ из SPD")

from core.hardware import MemoryModule, apply_memory_profiles  # noqa: E402
from core.spd import (  # noqa: E402
    match_profiles,
    normalize_id,
    parse_pci_ids,
    parse_profiles,
    parse_spd,
    pick_profile,
)


def ddr4_spd(*, tck_ps: int, taa_ps: int, trcd_ps: int, trp_ps: int,
             tras_ps: int, trc_ps: int, part: str) -> bytes:
    """
    Дамп SPD модуля DDR4 по заданным временам

    Собран ровно по JEDEC: целая часть в единицах по 125 пс, остаток —
    поправкой в пикосекундах со знаком в конце первой сотни байт.
    """
    data = bytearray(512)
    data[2] = 0x0C

    def split(value: int) -> tuple:
        whole = value // 125
        fine = value - whole * 125
        if fine > 62:
            whole += 1
            fine = value - whole * 125
        return whole, fine & 0xFF

    data[18], data[125] = split(tck_ps)
    data[24], data[123] = split(taa_ps)
    data[25], data[122] = split(trcd_ps)
    data[26], data[121] = split(trp_ps)

    tras_units = tras_ps // 125
    trc_units = trc_ps // 125
    data[27] = ((trc_units >> 8) << 4) | (tras_units >> 8)
    data[28] = tras_units & 0xFF
    data[29] = trc_units & 0xFF

    encoded = part.encode("ascii").ljust(20)[:20]
    data[329:349] = encoded
    return bytes(data)


# Обычная планка DDR4-3200 CL16-18-18-36: такт 0.625 нс, и все тайминги
# делятся на него нацело
ddr4 = parse_spd(ddr4_spd(tck_ps=625, taa_ps=10000, trcd_ps=11250, trp_ps=11250,
                          tras_ps=22500, trc_ps=32500, part="TESTPART-3200C16"))
assert ddr4 is not None and ddr4.kind == "DDR4", ddr4
assert (ddr4.speed_mts, ddr4.cl, ddr4.trcd, ddr4.trp, ddr4.tras) == \
    (3200, 16, 18, 18, 36), ddr4
assert ddr4.trc == 52, ddr4.trc
assert ddr4.title == "3200 CL16-18-18-36", ddr4.title
assert ddr4.part_number == "TESTPART-3200C16", ddr4.part_number
ok(f"DDR4 разобран: {ddr4.title}, tRC {ddr4.trc}, партномер прочитан")

# Профиль 3600: такт 555 пс не делится на 125 нацело, и без поправки
# частота ушла бы на сотню мегатрансферов, а CL — на такт
xmp = parse_spd(ddr4_spd(tck_ps=555, taa_ps=9990, trcd_ps=9990, trp_ps=9990,
                         tras_ps=15000, trc_ps=24000, part="XMP-3600-CL18"))
assert xmp.speed_mts == 3600, xmp.speed_mts
assert xmp.cl == 18 and xmp.trcd == 18, (xmp.cl, xmp.trcd)
ok(f"поправка в пикосекундах учтена: {xmp.title} вместо ошибки на целый такт")

# Ряд частот DDR — трети сотни, и половина профилей на сотню не делится.
# Округление до сотни превращало DDR4-2666 в «2700»: профиль, которого нет
half = parse_spd(ddr4_spd(tck_ps=750, taa_ps=14250, trcd_ps=14250, trp_ps=14250,
                          tras_ps=24000, trc_ps=38250, part="JEDEC-2666"))
assert half.speed_mts == 2666, half.speed_mts
assert parse_spd(ddr4_spd(tck_ps=938, taa_ps=13125, trcd_ps=13125, trp_ps=13125,
                          tras_ps=24000, trc_ps=37125, part="X")).speed_mts == 2133
ok(f"частота ложится на ряд: {half.speed_mts} и 2133 вместо «2700» и «2100»")


def ddr5_spd(*, tck_ps: int, taa_ps: int, trcd_ps: int, trp_ps: int,
             tras_ps: int, trc_ps: int, part: str) -> bytes:
    """Дамп SPD модуля DDR5: время сразу в пикосекундах, по два байта"""
    data = bytearray(1024)
    data[2] = 0x12

    def put(offset: int, value: int):
        data[offset] = value & 0xFF
        data[offset + 1] = (value >> 8) & 0xFF

    put(20, tck_ps)
    put(30, taa_ps)
    put(32, trcd_ps)
    put(34, trp_ps)
    put(36, tras_ps)
    put(38, trc_ps)
    data[552:582] = part.encode("ascii").ljust(30)[:30]
    return bytes(data)


ddr5 = parse_spd(ddr5_spd(tck_ps=333, taa_ps=10000, trcd_ps=12667, trp_ps=12667,
                          tras_ps=32000, trc_ps=44667, part="DDR5-6000-CL30"))
assert ddr5.kind == "DDR5" and ddr5.speed_mts == 6000, (ddr5.kind, ddr5.speed_mts)
assert (ddr5.cl, ddr5.trcd, ddr5.trp, ddr5.tras) == (30, 38, 38, 96), ddr5
assert ddr5.part_number == "DDR5-6000-CL30", ddr5.part_number
ok(f"DDR5 разобран: {ddr5.title}")

# Такт 333 пс — это 6006 MT/s при честном делении. Профиля 6006 не бывает:
# число берётся из округления в самом SPD, и показывать его нельзя
assert 2_000_000 / 333 > 6005, "проверка потеряла смысл, если деление даёт ровно 6000"
assert ddr5.speed_mts == 6000
ok("частота ложится на ряд: 6006 из деления превратились бы в несуществующий профиль")

assert parse_spd(b"") is None and parse_spd(bytes(512)) is None
assert parse_spd(bytes([0, 0, 0x0B]) + bytes(509)).kind == "DDR3"
ok("пустой дамп и незнакомый тип памяти разбор не роняют")

modules = [MemoryModule(locator="DIMM_A1", part_number="TESTPART-3200C16"),
           MemoryModule(locator="DIMM_B1", part_number="ДРУГАЯ ПЛАНКА")]
matched = match_profiles(modules, [[ddr4]])
assert matched.get("TESTPART-3200C16") == [ddr4]
assert "ДРУГАЯ ПЛАНКА" not in matched
ok("SPD привязывается к слоту SMBIOS по партномеру, чужая планка не подхватывается")


print()
print("Разгонный профиль: какой из профилей SPD включён в BIOS")


def with_xmp(data: bytes, *, number: int, tck_ps: int, taa_ps: int,
             trcd_ps: int, trp_ps: int, tras_ps: int, trc_ps: int,
             voltage_v: float = 1.35) -> bytes:
    """
    Дописывает в дамп DDR4 разгонный профиль XMP 2.0

    Раскладка та же по смыслу, что у JEDEC — целые единицы по 125 пс плюс
    поправка со знаком, — но лежит в другом месте дампа и в другом порядке.
    """
    out = bytearray(data)
    out[0x180], out[0x181] = 0x0C, 0x4A
    out[0x182] = 0x01 if number == 1 else 0x02      # какой профиль включён
    out[0x183] = 0x20                               # редакция XMP 2.0
    start = 0x189 + (number - 1) * 0x2F

    def split(value: int) -> tuple:
        whole = round(value / 125)
        return whole & 0xFF, (value - whole * 125) & 0xFF

    hundredths = round(voltage_v * 100)
    out[start] = (0x80 if hundredths >= 100 else 0) | (hundredths - 100
                                                       if hundredths >= 100
                                                       else hundredths)
    out[start + 0x03], out[start + 0x26] = split(tck_ps)
    out[start + 0x08], out[start + 0x25] = split(taa_ps)
    out[start + 0x09], out[start + 0x24] = split(trcd_ps)
    out[start + 0x0A], out[start + 0x23] = split(trp_ps)
    tras_units, trc_units = tras_ps // 125, trc_ps // 125
    out[start + 0x0B] = ((trc_units >> 8) << 4) | (tras_units >> 8)
    out[start + 0x0C] = tras_units & 0xFF
    out[start + 0x0D] = trc_units & 0xFF
    out[start + 0x22] = (trc_ps - trc_units * 125) & 0xFF
    return bytes(out)


# Планка, какой её продают: «DDR4-3600 CL18». JEDEC в ней — 2666 CL19,
# и ровно его показывал паспорт до появления разбора XMP
gskill = with_xmp(
    ddr4_spd(tck_ps=750, taa_ps=14250, trcd_ps=14250, trp_ps=14250,
             tras_ps=24000, trc_ps=38250, part="F4-3600C18-32GVK"),
    number=1, tck_ps=555, taa_ps=9990, trcd_ps=12210, trp_ps=12210,
    tras_ps=23310, trc_ps=35520, voltage_v=1.35)

profiles, spd_note = parse_profiles(gskill)
assert not spd_note, spd_note
assert len(profiles) == 2, [p.title for p in profiles]
jedec, xmp1 = profiles
assert (jedec.source, jedec.title) == ("JEDEC", "2666 CL19-19-19-32"), jedec
assert xmp1.source == "XMP 1", xmp1.source
assert xmp1.title == "3600 CL18-22-22-42", xmp1.title
assert xmp1.voltage_v == 1.35, xmp1.voltage_v
assert xmp1.part_number == "F4-3600C18-32GVK", xmp1.part_number
ok(f"XMP разобран: {jedec.full_title} в паспорте модуля и {xmp1.full_title} "
   f"при {xmp1.voltage_v} В")

# Профиль опознаётся по рабочей частоте: её знает SMBIOS, а какой профиль
# включён в BIOS — не знает никто, включая сам SPD
picked, note = pick_profile(profiles, 3600)
assert picked is xmp1 and not note, (picked, note)
ok(f"память работает на 3600 MT/s — показан {picked.full_title}")

picked, note = pick_profile(profiles, 2667)
assert picked is jedec and not note, (picked, note)
ok("на паспортной частоте показан JEDEC, и разница SMBIOS 2667 против SPD "
   "2666 разбору не мешает")

# Ручной разгон: частоты 3800 нет ни в одном профиле, и подставлять вместо
# неё паспортные тайминги нельзя — это была бы выдумка
picked, note = pick_profile(profiles, 3800)
assert picked is None, picked
assert "вручную" in note and "3800" in note, note
ok(f"ручные тайминги не подменяются паспортными: {note}")

picked, note = pick_profile(profiles, None)
assert picked is jedec and "неизвестна" in note, (picked, note)
ok("без рабочей частоты профиль не опознать, и об этом сказано прямо")

# Пустые слоты профилей — нули и 0xFF — разбираются во что угодно, и без
# проверки правдоподобия в паспорт уехала бы несуществующая планка
empty = bytearray(ddr4_spd(tck_ps=750, taa_ps=14250, trcd_ps=14250,
                           trp_ps=14250, tras_ps=24000, trc_ps=38250,
                           part="EMPTY-XMP"))
empty[0x180], empty[0x181] = 0x0C, 0x4A
assert parse_profiles(bytes(empty))[0][1:] == [], "пустой профиль подхватился"
empty[0x189:0x189 + 0x2F] = b"\xFF" * 0x2F
assert parse_profiles(bytes(empty))[0][1:] == [], "профиль из 0xFF подхватился"
ok("незаполненный слот профиля отбрасывается: ни нули, ни 0xFF в паспорт не идут")

# У DDR5 профили лежат по другим адресам и в другой раскладке. Пока разбора
# нет, важно не выдать JEDEC за рабочий профиль молча
ddr5_expo = bytearray(ddr5_spd(tck_ps=417, taa_ps=13333, trcd_ps=13333,
                               trp_ps=13333, tras_ps=32000, trc_ps=45333,
                               part="EXPO-6000-CL30"))
ddr5_expo[0x340:0x344] = b"EXPO"
_, ddr5_note = parse_profiles(bytes(ddr5_expo))
assert "EXPO" in ddr5_note and "JEDEC" in ddr5_note, ddr5_note
ok(f"разгонный профиль DDR5 замечен и назван: {ddr5_note}")

# Всё вместе: два одинаковых модуля, у обоих включён XMP — заметок нет,
# тайминги проставлены обоим
slots = [MemoryModule(locator="DIMM_A2", part_number="F4-3600C18-32GVK",
                      configured_mts=3600, profiles=list(profiles)),
         MemoryModule(locator="DIMM_B2", part_number="F4-3600C18-32GVK",
                      configured_mts=3600, profiles=list(profiles))]
assert apply_memory_profiles(slots) == []
assert all(m.timings and m.timings.source == "XMP 1" for m in slots)
ok("оба модуля получили рабочий профиль, а не паспортный")

manual = [MemoryModule(locator="DIMM_A2", part_number="F4-3600C18-32GVK",
                       configured_mts=3800, profiles=list(profiles)),
          MemoryModule(locator="DIMM_B2", part_number="F4-3600C18-32GVK",
                       configured_mts=3800, profiles=list(profiles))]
notes = apply_memory_profiles(manual)
assert len(notes) == 1 and notes[0].startswith("DIMM_A2: "), notes
assert all(m.timings is None for m in manual)
ok("одинаковые планки дают одну заметку, а не по одной на слот")


print()
print("Полное имя видеокарты по идентификаторам PCI")

PCI_IDS = """\
# комментарий, который разбор обязан пропустить
1043  ASUSTeK Computer Inc.
\t8000  какая-то плата
10de  NVIDIA Corporation
\t2684  AD102 [GeForce RTX 4090]
\t\t1043 88bc  TUF Gaming GeForce RTX 4090 OC
\t\t1462 5110  MSI GeForce RTX 4090 SUPRIM
\t26b1  AD102GL [RTX 6000 Ada Generation]
8086  Intel Corporation
\t2684  чужое устройство с тем же кодом
"""

names = parse_pci_ids(PCI_IDS, "0x10de", "0x2684", "0x1043", "0x88bc")
assert names.vendor == "NVIDIA Corporation", names
assert names.device == "AD102 [GeForce RTX 4090]", names
assert names.subsystem_vendor == "ASUSTeK Computer Inc.", names
assert names.subsystem_device == "TUF Gaming GeForce RTX 4090 OC", names
assert names.board == "ASUSTeK Computer Inc. TUF Gaming GeForce RTX 4090 OC"
ok(f"плата опознана целиком: {names.board}")

other = parse_pci_ids(PCI_IDS, "0x10de", "0x2684", "0x1462", "0x5110")
assert other.subsystem_device == "MSI GeForce RTX 4090 SUPRIM", other
ok("тот же чип у другого производителя опознаётся своей подсистемой")

unknown = parse_pci_ids(PCI_IDS, "0x10de", "0x26b1", "0x10de", "0x16a1")
assert unknown.device == "AD102GL [RTX 6000 Ada Generation]"
assert unknown.subsystem_device == "", "неизвестной подсистемы в файле нет"
assert unknown.subsystem_vendor == "NVIDIA Corporation"
ok("карта без записи о подсистеме называет хотя бы чип и вендора")

assert parse_pci_ids("", "0x10de", "0x2684").vendor == ""
assert parse_pci_ids(PCI_IDS, "", "").vendor == ""
ok("без файла pci.ids или без идентификатора разбор молчит, а не выдумывает")

assert normalize_id("0x10DE") == "10de" and normalize_id("0x268410DE") == "10de"
assert normalize_id(None) == "" and normalize_id("88bc") == "88bc"
ok("идентификаторы приводятся к общему виду: sysfs и nvidia-smi пишут их по-разному")


print()
print("Замер пропускной способности памяти")

from core.memory_bench import measure_memory_bandwidth  # noqa: E402

# Буфер намеренно маленький: проверяется механика замера, а не память машины
bandwidth = measure_memory_bandwidth(buffer_mb=16, repeats=1, threads=2)
assert not bandwidth.error, bandwidth.error
assert bandwidth.copy_gbps and bandwidth.copy_gbps > 0, bandwidth
assert bandwidth.read_gbps and bandwidth.write_gbps, bandwidth
assert bandwidth.threads == 2 and bandwidth.buffer_mb == 16
ok(f"замер прошёл в два потока: {bandwidth.title}")

assert "ГБ/с" in bandwidth.title and bandwidth.to_dict()["copy_gbps"]
ok("результат сериализуется для схемы прогона и подписан по-русски")

huge = measure_memory_bandwidth(buffer_mb=1024 * 1024, repeats=1, threads=1)
assert huge.error and not huge.known, huge
assert "выделить" in huge.error, huge.error
ok(f"нехватка памяти под буфер объяснена, а не уронила сбор: {huge.error[:60]}…")


print()
print("Тайминги из контроллера памяти AMD")

from core.hardware import Memory, apply_controller_timings  # noqa: E402
from core.spd import MemoryTimings  # noqa: E402
from core.umc import (  # noqa: E402
    ControllerTimings,
    SmnReader,
    bit_slice,
    decode_timings,
    matching_profile,
    read_channels,
    read_controller_timings,
    read_cpu_family,
    read_via_sudo,
    registers_to_read,
    supported_platform,
    timings_from_dict,
    verify_speed,
)


def umc_registers(*, ratio_thirds: int, cl: int, tras: int, trcd_rd: int,
                  trcd_wr: int, trp: int, trc: int, trfc: int,
                  two_t: bool = True, gdm: bool = True) -> dict:
    """
    Значения регистров UMC, какими их отдал бы контроллер DDR4

    Собраны обратной укладкой битов: если разбор ошибётся хоть в одном поле,
    обратно выйдет не то число.
    """
    return {
        0x50200: (ratio_thirds & 0x7F) | (int(two_t) << 10) | (int(gdm) << 11),
        0x50204: cl | (tras << 8) | (trcd_rd << 16) | (trcd_wr << 24),
        0x50208: trc | (trp << 16),
        0x5020C: 4 | (6 << 8) | (12 << 24),          # tRRDS, tRRDL, tRTP
        0x50210: 16,                                  # tFAW
        0x50214: 16 | (4 << 8) | (12 << 16),          # CWL, tWTRS, tWTRL
        0x50218: 24,                                  # tWR
        0x50230: 13000,                               # tREFI
        0x50260: trfc,
        0x50264: 0x21060138,                          # незанятый регистр tRFC
        0x5012C: 0,
    }


# Та же машина, что и в проверке SPD: DDR4-3600 CL18-22-22-42 на Ryzen.
# Множитель хранится третями: 54 трети — это 18, то есть 1800 МГц и 3600 MT/s
regs = umc_registers(ratio_thirds=54, cl=18, tras=42, trcd_rd=22, trcd_wr=22,
                     trp=22, trc=64, trfc=630)
umc = decode_timings(regs, "DDR4")
assert umc is not None and umc.title == "3600 CL18-22-22-42", umc
assert (umc.trcd_wr, umc.trc, umc.cwl, umc.twr) == (22, 64, 16, 24), umc
assert umc.command_rate == "2T" and umc.gdm is True, umc
assert umc.trfc == 630 and umc.trfc_ns == 350.0, (umc.trfc, umc.trfc_ns)
ok(f"регистры DDR4 разобраны: {umc.title}, {umc.command_rate}, "
   f"tRC {umc.trc}, tRFC {umc.trfc_ns} нс")

# tRFC в тактах между частотами несравним: 630 тактов на 3600 и на 3200 —
# это разное время, а деградация памяти зависит именно от времени
slow = decode_timings(umc_registers(ratio_thirds=48, cl=16, tras=36,
                                    trcd_rd=18, trcd_wr=18, trp=18, trc=54,
                                    trfc=630), "DDR4")
assert slow.speed_mts == 3200 and slow.trfc_ns == 393.8, (slow.speed_mts,
                                                          slow.trfc_ns)
ok(f"тот же tRFC на 3200 MT/s — это {slow.trfc_ns} нс вместо {umc.trfc_ns}")

# У DDR5 множитель хранится сотыми, а признаки командной скорости переехали
# в другие биты того же регистра
ddr5_regs = {
    **umc_registers(ratio_thirds=0, cl=30, tras=96, trcd_rd=38, trcd_wr=38,
                    trp=38, trc=134, trfc=0),
    0x50200: 3000 | (1 << 17) | (0 << 18),
    0x50260: 0x00C00138,
    0x50264: 1200 | (600 << 16),
}
ddr5 = decode_timings(ddr5_regs, "DDR5")
assert ddr5 is not None and ddr5.title == "6000 CL30-38-38-96", ddr5
assert ddr5.command_rate == "2T" and ddr5.gdm is False, ddr5
assert ddr5.trfc == 1200, ddr5.trfc
ok(f"регистры DDR5 разобраны своей раскладкой: {ddr5.title}, tRFC {ddr5.trfc}")

# Пустой канал и сбитый доступ к SMN дают нули и единицы. Ни то, ни другое
# не должно превратиться в «память с таймингами»
assert decode_timings({}, "DDR4") is None
assert decode_timings({addr: 0 for addr in registers_to_read("DDR4")},
                      "DDR4") is None
assert decode_timings({addr: 0xFFFFFFFF for addr in registers_to_read("DDR4")},
                      "DDR4") is None
# tRAS короче tRCD физически невозможен: строка не закроется раньше, чем
# откроется. Такое сочетание значит, что читается не тот регистр
assert decode_timings(umc_registers(ratio_thirds=54, cl=18, tras=8,
                                    trcd_rd=22, trcd_wr=22, trp=22, trc=64,
                                    trfc=630), "DDR4") is None
ok("мусор из пустого канала отбрасывается: нули, единицы и невозможный tRAS")

# Частота из регистров сверяется с частотой из SMBIOS. Это единственная
# проверка, что читается то самое место: раскладку UMC AMD не публиковала
assert verify_speed(umc, 3600) == ""
assert verify_speed(umc, 3667) == "", "полпроцента расхождения — это округление"
mismatch = verify_speed(umc, 2666)
assert "разошлась" in mismatch and "2666" in mismatch, mismatch
ok(f"расхождение с SMBIOS ловится и объясняется: {mismatch[:72]}…")

vendor, family = read_cpu_family("vendor_id\t: AuthenticAMD\n"
                                 "cpu family\t: 23\nmodel\t\t: 113\n")
assert (vendor, family) == ("AuthenticAMD", 23), (vendor, family)
assert supported_platform("AuthenticAMD", 23, "DDR4") == (True, "")
assert supported_platform("GenuineIntel", 6, "DDR4")[0] is False
assert "Intel" in supported_platform("GenuineIntel", 6, "DDR4")[1]
assert supported_platform("AuthenticAMD", 21, "DDR4")[0] is False
ok("платформа проверяется до чтения: чужие регистры не трогаются вовсе")

assert read_controller_timings("DDR4", path=str(ROOT / "нет-такого-файла")) \
    == (None, "")
ok("машина без корневого устройства PCI молчит, а не сыплет заметками")


class FakeSmn(SmnReader):
    """Контроллер на бумаге: два канала, во втором планок нет"""

    def __init__(self, values: dict, flaky: bool = False):
        super().__init__(path="", attempts=3)
        self.values = values
        self.flaky = flaky
        self.reads = 0

    def _read_once(self, address: int) -> int:
        self.reads += 1
        # Чужое вмешательство в индексный регистр: каждое второе чтение
        # возвращает значение другого регистра
        if self.flaky and self.reads % 2 == 0:
            return 0xDEADBEEF
        return self.values.get(address, 0)


values = {0x50DF0: 0, 0x50000: 1, 0x50008: 0}
values.update(regs)
# Второй канал есть, но пуст: планок нет, и в паспорт он попасть не должен
values.update({(1 << 20) | 0x50DF0: 0, (1 << 20) | 0x50000: 0,
               (1 << 20) | 0x50008: 0})
channels = read_channels("DDR4", FakeSmn(values))
assert len(channels) == 1 and channels[0].channel == 0, channels
assert channels[0].title == "3600 CL18-22-22-42", channels[0]
ok("занятые каналы найдены, пустые пропущены")

# Индексный регистр один на всю машину, и ядро пользуется им же. Значение,
# не совпавшее в двух чтениях подряд, принимать нельзя
flaky = FakeSmn(values, flaky=True)
assert flaky.read(0x50204) is None
ok("значение, сбитое чужим обращением к SMN, отбрасывается, а не идёт в паспорт")

# Совпадение с профилем SPD — это объяснение, а не проверка: видно, включили
# в BIOS готовый профиль или набрали тайминги руками
xmp_profile = MemoryTimings(kind="DDR4", speed_mts=3600, cl=18, trcd=22,
                            trp=22, tras=42, tck_ns=0.555, source="XMP 1")
jedec_profile = MemoryTimings(kind="DDR4", speed_mts=2666, cl=19, trcd=19,
                              trp=19, tras=32, tck_ns=0.75, source="JEDEC")
assert matching_profile(umc, [jedec_profile, xmp_profile]) == "XMP 1"
tight = ControllerTimings(kind="DDR4", speed_mts=3600, cl=16, trcd=20,
                          trp=20, tras=38)
assert matching_profile(tight, [jedec_profile, xmp_profile]) == ""
ok("включённый профиль опознаётся, подкрученные вручную тайминги — нет")

# Контроллер главнее SPD: в паспорте видно то, чем машина работает
memory = Memory(total_mb=65536, modules=[
    MemoryModule(locator="DIMM_A2", kind="DDR4", configured_mts=3600,
                 timings=jedec_profile, profiles=[jedec_profile, xmp_profile]),
])
memory.controller = umc
memory.timings_source_title = "контроллер памяти, профиль XMP 1"
assert memory.timings_title == "3600 CL18-22-22-42", memory.timings_title
assert memory.timings_source == "контроллер памяти, профиль XMP 1"
assert memory.to_dict()["controller"]["trfc_ns"] == 350.0
ok(f"в паспорт идут тайминги контроллера: {memory.timings_title} "
   f"({memory.timings_source})")

# Машина без AMD Zen проходит прежним путём — по профилям SPD
plain = Memory(total_mb=65536, modules=[
    MemoryModule(locator="DIMM_A2", kind="DDR4", configured_mts=3600,
                 timings=xmp_profile, profiles=[jedec_profile, xmp_profile]),
])
notes = apply_controller_timings(plain)
assert plain.controller is None
assert plain.timings_title == "3600 CL18-22-22-42"
assert plain.timings_source == "XMP 1"
ok("без доступа к контроллеру паспорт остаётся на профилях SPD"
   + (f": {notes[0][:50]}…" if notes else ""))

assert bit_slice(0xABCD1234, 15, 8) == 0x12
ok("вырезка битов не съезжает на границах")

# Сервис работает не от root, поэтому регистры читает отдельная копия этого
# же файла через `sudo -n`. Её ответ — словарь, и он должен собираться обратно
restored = timings_from_dict(umc.to_dict())
assert restored is not None and restored.title == umc.title, restored
assert restored.trfc_ns == umc.trfc_ns, (restored.trfc_ns, umc.trfc_ns)
assert timings_from_dict(None) is None and timings_from_dict({}) is None
ok("ответ читалки собирается обратно в тайминги без потерь")

missing, note = read_via_sudo("DDR4", helper=str(ROOT / "нет-такой-читалки"))
assert missing is None and "sudoers" in note and "DDR4" in note, note
ok(f"без установленной читалки сказано, чего не хватает: …{note[-58:]}")


print()
print("Заметки: факт о стенде против инструкции его владельцу")

# Заметки паспорта бывают двух родов, и путать их нельзя. «Тайминги ОЗУ
# неизвестны: модуль работает на 3266 MT/s, а в SPD такого профиля нет» —
# факт о машине, он объясняет пустое поле и уместен где угодно. «Нужна копия
# core/umc.py в /usr/local/sbin и правило sudoers на …» — записка владельцу
# стенда: она называет пути его машины и никому, кроме него, не адресована.
# Портал публикует снимок целиком, и вторая на витрине оказалась зря
from core.hardware import (  # noqa: E402
    SetupNote,
    read_dmidecode,
    read_spd_dumps,
    split_notes,
)

assert isinstance(SetupNote("нужен modprobe ee1004"), str),     "заметка о настройке остаётся обычной строкой: её печатают и склеивают наравне"
ok("заметка о настройке — строка, а не отдельный тип для потребителей")

facts, setup = split_notes([
    "DIMM_A1: тайминги ОЗУ неизвестны: модуль работает на 3266 MT/s",
    SetupNote("нужно правило sudoers на команду «dmidecode»"),
    "объём ОЗУ не прочитан: /proc/meminfo недоступен",
])
assert facts == ["DIMM_A1: тайминги ОЗУ неизвестны: модуль работает на 3266 MT/s",
                 "объём ОЗУ не прочитан: /proc/meminfo недоступен"], facts
assert setup == ["нужно правило sudoers на команду «dmidecode»"], setup
ok("раскладка разводит факты и инструкции по своим спискам")

assert split_notes([]) == ([], [])
ok("пустой список раскладывается в два пустых")

# Источники: заметку помечает тот, кто её пишет. Проверять готовый текст
# поиском подстрок нельзя — «sudoers» встречается и в объяснении, и в тексте
# самой инструкции, а формулировки правятся
_, dmi_note = read_dmidecode()
assert isinstance(dmi_note, SetupNote),     f"нехватка прав на dmidecode — записка владельцу стенда: {dmi_note!r}"
ok("dmidecode: заметка о нехватке прав помечена как инструкция")

_, spd_note = read_spd_dumps()
assert not spd_note or isinstance(spd_note, SetupNote),     f"нехватка драйвера SPD — тоже записка владельцу: {spd_note!r}"
ok("SPD: заметка о недостающем драйвере помечена как инструкция")

# `core/umc.py` про пометку не знает намеренно — он работает и самостоятельной
# читалкой под sudo, где ничего, кроме стандартной библиотеки, нет. Значит
# пометить обязан тот, кто зовёт: подменяем чтение и смотрим, что вернулось
import core.hardware as hardware_module  # noqa: E402

original_read = hardware_module.read_controller_timings
hardware_module.read_controller_timings = lambda kind: (
    None, "тайминги из контроллера памяти не прочитаны: нужно правило sudoers")
try:
    controller_notes = apply_controller_timings(Memory(total_mb=65536))
finally:
    hardware_module.read_controller_timings = original_read

assert controller_notes and all(isinstance(note, SetupNote) for note in controller_notes),     f"нехватка читалки регистров — инструкция, а не факт: {controller_notes}"
ok("контроллер памяти: заметка про sudoers помечена как инструкция")

# Паспорт держит их порознь и отдаёт порознь: срез на границе портала иначе
# пришлось бы делать поиском по тексту
passport = Hardware()
passport.notes.append("объём ОЗУ не прочитан")
passport.setup_notes.append("нужен modprobe ee1004")
snapshot = passport.to_dict()
assert snapshot["notes"] == ["объём ОЗУ не прочитан"], snapshot["notes"]
assert snapshot["setup_notes"] == ["нужен modprobe ee1004"], snapshot["setup_notes"]
ok("паспорт отдаёт оба списка раздельно")


print()
print(f"Все проверки пройдены: {checks}")
