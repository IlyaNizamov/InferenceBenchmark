"""
Самопроверка базы прогонов — без сети, во временном файле

Проверяется главное, ради чего история переехала из CSV в SQLite: чтение
по имени вместо позиции, дописывание колонки новой метрикой, круговой путь
«прогон → база → результаты» без потерь, перезапись прогона поверх прежней
строки с сохранением её номера и связи с порталом, пометка отправки на портал,
паспорт железа по строке на карту и на модуль памяти, выгрузка в CSV
прежнего формата.

Настоящая база пользователя не трогается: всё идёт во временный каталог.

    .venv/Scripts/python.exe scripts/check_db_math.py
"""

import shutil
import sys
import tempfile
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import sqlite3  # noqa: E402

from core.context import MODE_LOCAL, MODE_NETWORK, RunConfig  # noqa: E402
from core.registry import (  # noqa: E402
    METHODOLOGY_VERSION,
    STATUS_OK,
    STATUS_SKIPPED,
    STATUS_UNRELIABLE,
    TestOutcome,
    all_metrics,
)
from runner.result import RunResult  # noqa: E402
from storage import db  # noqa: E402
from storage.csv_store import CSV_HEADER  # noqa: E402

checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


TEMP = Path(tempfile.mkdtemp(prefix="benchmark-db-check-"))
DB = TEMP / "benchmark.db"


# --- Прогон, какой отдаёт сервис на GPU-сервере ------------------------------

HARDWARE = {
    "board": {
        "vendor": "ASUSTeK COMPUTER INC.", "name": "PRIME X570-P",
        "version": "Rev X.0x", "bios_vendor": "American Megatrends Inc.",
        "bios_version": "3604", "bios_date": "08/12/2024",
        "system_vendor": "ASUS", "product_name": "System Product Name",
    },
    "cpu": {
        "model": "AMD Ryzen 5 3600 6-Core Processor", "vendor": "AuthenticAMD",
        "sockets": 1, "cores": 6, "threads": 12, "max_mhz": 4208.2,
        "numa_nodes": 1,
    },
    "memory": {
        "total_mb": 64238, "kind": "DDR4", "configured_mts": 3600,
        "slots_total": 4, "slots_used": 2,
        "modules": [
            {"locator": "DIMM_A1", "size_mb": 32768, "kind": "DDR4",
             "speed_mts": 3600, "configured_mts": 3600, "manufacturer": "G.Skill",
             "part_number": "F4-3600C16-32GVKC", "rank": 2},
            {"locator": "DIMM_B1", "size_mb": 32768, "kind": "DDR4",
             "speed_mts": 3600, "configured_mts": 3600, "manufacturer": "G.Skill",
             "part_number": "F4-3600C16-32GVKC", "rank": 2},
        ],
    },
    "gpus": [
        {"index": 0, "name": "NVIDIA RTX 6000 Ada Generation", "uuid": "GPU-aaaa",
         "serial": "1234", "vbios": "95.02.3c.00.01", "pci_bus_id": "0000:01:00.0",
         "memory_total_mb": 49140.0, "power_limit_w": 300.0,
         "nvlink_links": None, "nvlink_gbps": None,
         "link": {"gen_current": 1, "gen_max": 4, "gen_gpu_max": 4,
                  "gen_host_max": 4, "width_current": 16, "width_max": 16,
                  "observed_gen": 4, "observed_width": 16,
                  "slot_max_gen": 4, "slot_max_width": 16,
                  "limited_by_slot": False}},
        {"index": 1, "name": "NVIDIA RTX 6000 Ada Generation", "uuid": "GPU-bbbb",
         "serial": "5678", "vbios": "95.02.3c.00.01", "pci_bus_id": "0000:04:00.0",
         "memory_total_mb": 49140.0, "power_limit_w": 300.0,
         "nvlink_links": None, "nvlink_gbps": None,
         "link": {"gen_current": 1, "gen_max": 4, "gen_gpu_max": 4,
                  "gen_host_max": 4, "width_current": 4, "width_max": 16,
                  "observed_gen": 4, "observed_width": 4,
                  "slot_max_gen": 4, "slot_max_width": 4,
                  "limited_by_slot": True}},
    ],
    "notes": ["nvidia-smi не знает pcie.link.gen.gpumax"],
}

ENVIRONMENT = {
    "hostname": "gpu-node",
    "os": "Ubuntu 24.04.1 LTS",
    "kernel": "Linux 6.8.0-45-generic x86_64",
    "driver_version": "560.35.03",
    "cuda_version": "12.6",
    "engine_command": "llama-server -m /models/qwen.gguf --ctx-size 131072",
    "engine_version": "b6100",
    "engine_context_limit": 131072,
    "engine_slots": 1,
    "hardware": HARDWARE,
    "environment_mismatch": [],
    "notes": [],
}

RUN = RunResult(
    run_id="20260816-120000",
    started_at="2026-08-16T12:00:00",
    finished_at="2026-08-16T12:30:00",
    measure_mode=MODE_LOCAL,
    target={"inference": "llama.cpp", "model": "Qwen3-Coder-30B"},
    environment=ENVIRONMENT,
    determinism={"seed": 42, "guaranteed": True, "notes": []},
    tests={
        'latency': TestOutcome(status=STATUS_OK, metrics={
            'ttft_short': 0.12, 'ttft_prompt': 0.30,
            'gen_tps': 44.5, 'decode_tps': 51.2,
        }, details={'stats': {'ttft_short': {'median': 0.12, 'p95': 0.19}}}),
        'prefill': TestOutcome(status=STATUS_UNRELIABLE, metrics={
            'prefill_tps': 1980.0, 'prefill_overhead_s': 1.04, 'prefill_r2': 0.71,
        }, reason="точки не легли на прямую: R² 0.71 ниже порога 0.95"),
        'prefix_cache': TestOutcome(status=STATUS_SKIPPED),
    },
)

CONFIG = RunConfig(
    inference="llama.cpp", model="Qwen3-Coder-30B",
    base_url="http://10.10.1.32:8000/v1", description="проверка базы",
    launch="llama-server -m /models/qwen.gguf --ctx-size 131072",
    gpu_count=2, gpu_models=["NVIDIA RTX 6000 Ada Generation"] * 2,
    parallel=10, runs=3, inference_version="b6100", measure_mode=MODE_LOCAL,
    run_id="20260816-120000",
)


print("Схема из реестра")

with db.session(DB) as conn:
    metric_names = db.table_columns(conn, "metrics")
    tables = {row["name"] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'")}
    version = conn.execute("PRAGMA user_version").fetchone()[0]

expected_tables = {"runs", "metrics", "hardware", "hardware_gpus",
                   "memory_modules", "test_status"}
assert expected_tables <= tables, tables
ok(f"база создана, таблицы на месте: {', '.join(sorted(expected_tables))}")

declared = [metric.key for metric in all_metrics()]
missing = [key for key in declared if key not in metric_names]
assert not missing, missing
ok(f"каждая метрика реестра принесла свою колонку: {len(declared)} штук")

assert version == db.SCHEMA_VERSION
ok(f"версия схемы записана в базу: {version}")


print()
print("Прогон целиком: запись и чтение")

run_pk = db.save_run(CONFIG, RUN.flat_metrics(), RUN, path=DB,
                     timestamp="2026-08-16 12:30:00")
assert run_pk == 1, run_pk
ok(f"прогон сохранён под номером {run_pk}")

# Повторное сохранение того же прогона обязано отказать: два разных замера
# под одним идентификатором сделали бы поиск результата невозможным
try:
    db.save_run(CONFIG, RUN.flat_metrics(), RUN, path=DB)
except sqlite3.IntegrityError:
    ok("второй прогон с тем же идентификатором в базу не пускается")
else:
    raise AssertionError("идентификатор прогона обязан быть уникальным")

history = db.list_runs(DB)
assert len(history) == 1, history
item = history[0]
assert item['model'] == "Qwen3-Coder-30B" and item['inference'] == "llama.cpp"
assert item['prefill_tps'] == 1980.0 and item['ttft_short'] == 0.12
assert item['methodology_version'] == METHODOLOGY_VERSION
assert item['measure_mode'] == MODE_LOCAL and item['measure_mode_title'] == "на сервере"
assert item['gpu_models'] == "NVIDIA RTX 6000 Ada Generation, NVIDIA RTX 6000 Ada Generation"
ok("строка истории читается по именам полей: метрики, режим замера, карты")

# Незапущенный тест — это пусто, а не ноль: ноль читался бы как «померили
# и получилось ноль»
assert item['prefix_cache_gain'] is None, item['prefix_cache_gain']
ok("метрика непроведённого теста осталась пустой, а не нулевой")

results = db.results_of(run_pk, DB)
assert results['prefill_tps'] == 1980.0
assert results['methodology_version'] == METHODOLOGY_VERSION
assert results['measure_mode'] == MODE_LOCAL
# Этого в CSV не было и быть не могло: там лежали одни медианы
assert results['latency_stats'] == {'ttft_short': {'median': 0.12, 'p95': 0.19}}
assert "R²" in results['prefill_reason'], results['prefill_reason']
ok("из базы поднимаются и медианы, и разброс замеров, и причина недостоверности")

restored = db.run_result_of(run_pk, DB)
assert restored is not None and restored.run_id == RUN.run_id
assert restored.status_of('prefill') == STATUS_UNRELIABLE
assert restored.status_of('prefix_cache') == STATUS_SKIPPED
ok("полная схема прогона восстанавливается со статусами всех тестов")

config = db.config_of(run_pk, DB)
assert config['gpu_models'] == ["NVIDIA RTX 6000 Ada Generation"] * 2
assert config['inference_version'] == "b6100" and config['parallel'] == 10
assert config['portal_id'] is None
ok("конфиг прогона поднимается из базы — есть чем отправить строку на портал")


print()
print("Паспорт железа")

details = db.run_details(run_pk, DB)
hardware = details['hardware']
assert hardware['board_name'] == "PRIME X570-P"
assert hardware['cpu_model'].startswith("AMD Ryzen 5 3600")
assert hardware['ram_total_mb'] == 64238 and hardware['ram_kind'] == "DDR4"
assert hardware['ram_configured_mts'] == 3600
assert hardware['ram_slots_used'] == 2 and hardware['ram_slots_total'] == 4
assert hardware['engine_command'].startswith("llama-server")
ok(f"плата, процессор и память записаны: {hardware['board_name']}, "
   f"{hardware['ram_total_mb']} МБ {hardware['ram_kind']} "
   f"{hardware['ram_configured_mts']} MT/s")

assert len(details['gpus']) == 2, details['gpus']
first, second = details['gpus']
assert first['card_index'] == 0 and first['uuid'] == "GPU-aaaa"
assert first['link_observed_gen'] == 4 and first['link_observed_width'] == 16
# Ровно тот случай, ради которого линк и снимается: вторая карта стоит
# в слоте x4, и по одному «PCIe 4.0» этого было бы не видно
assert second['link_observed_width'] == 4 and second['limited_by_slot'] == 1
ok("по строке на карту: наблюдавшийся линк и пометка «упирается в плату»")

# Снимок на простое сохранён рядом с наблюдавшимся: разница между ними
# и есть доказательство, что энергосбережение не выдали за шину
assert first['link_gen_current'] == 1 and first['link_observed_gen'] == 4
ok("текущий и наблюдавшийся линк лежат порознь, одно не подменяет другое")

assert len(details['modules']) == 2
assert details['modules'][0]['part_number'] == "F4-3600C16-32GVKC"
assert details['modules'][0]['size_mb'] == 32768
ok("по строке на модуль памяти: слот, объём, частота, производитель")

assert details['tests']['prefill']['status'] == STATUS_UNRELIABLE
assert "R²" in details['tests']['prefill']['reason']
ok("статус и причина каждого теста лежат отдельной строкой")


print()
print("Отправка на портал")

payload = {"description": "проверка базы", "prefill_tps": 1980.0}
db.mark_sent(run_pk, 42, payload, path=DB, timestamp="2026-08-17 10:00:00")

item = db.list_runs(DB)[0]
assert item['portal_id'] == 42 and item['portal_state'] == "№42"
assert item['portal_sent_at']
ok(f"прогон помечен отправленным: {item['portal_state']}, {item['portal_sent_at']}")

first_hash = db.run_details(run_pk, DB)['run']['portal_hash']
assert first_hash and len(first_hash) == 64
assert db.payload_hash(payload) == first_hash
assert db.payload_hash({**payload, "prefill_tps": 2000.0}) != first_hash
ok("хэш отправленного payload записан: по нему видно, изменилось ли что-то")

assert db.config_of(run_pk, DB)['portal_id'] == 42
ok("поднятая из истории строка знает, что уже уехала на портал")


print()
print("Новая метрика реестра дописывает колонку")

# Ровно то, ради чего история и переехала: раньше новая метрика могла
# приехать только в конец файла, иначе сдвигалось чтение накопленного
with db.session(DB) as conn:
    conn.execute('ALTER TABLE metrics DROP COLUMN "prefill_r2"')
    assert "prefill_r2" not in db.table_columns(conn, "metrics")

with db.session(DB) as conn:
    db.init(conn)
    assert "prefill_r2" in db.table_columns(conn, "metrics")
ok("недостающая колонка дописана при открытии базы, остальные не тронуты")

# Накопленные строки после дописывания обязаны остаться на месте
after = db.list_runs(DB)[0]
assert after['prefill_tps'] == 1980.0 and after['model'] == "Qwen3-Coder-30B"
assert after['prefill_r2'] is None, "у старой строки новой метрики нет — это пусто"
ok("прежние значения не сдвинулись, у старой строки новая колонка пуста")


print()
print("Второй прогон, сортировка и удаление")

second_config = RunConfig(
    inference="vLLM", model="Qwen3-Coder-30B",
    base_url="http://10.10.1.32:8000/v1", description="сетевой прогон",
    gpu_count=1, gpu_models=["NVIDIA RTX 5090"], parallel=4,
    measure_mode=MODE_NETWORK, run_id="20260816-140000",
)
second_pk = db.save_run(second_config, {
    'seq_no_so': 90.0, 'methodology_version': METHODOLOGY_VERSION,
    'measure_mode': MODE_NETWORK,
}, None, path=DB, timestamp="2026-08-16 14:00:00")

history = db.list_runs(DB)
assert [row['id'] for row in history] == [second_pk, run_pk], \
    "новые прогоны идут первыми"
assert history[0]['portal_state'] == "", "неотправленный прогон помечен пусто"
ok("второй прогон встал первым, отправка на портал у него не отмечена")

# Прогон без схемы результата — строка, собранная из одних метрик. Так же
# выглядели все строки во времена CSV
assert db.run_result_of(second_pk, DB) is None
assert db.results_of(second_pk, DB)['seq_no_so'] == 90.0
ok("прогон без полной схемы читается по колонкам метрик")

db.delete_run(second_pk, DB)
assert db.count_runs(DB) == 1
with db.session(DB) as conn:
    left = conn.execute("SELECT COUNT(*) AS n FROM metrics").fetchone()["n"]
assert left == 1, "метрики удалённого прогона обязаны уйти вместе с ним"
ok("удаление прогона уносит его метрики, карты и статусы тестов")


print()
print("Выгрузка в CSV прежнего формата")

target = TEMP / "export.csv"
count = db.export_csv(target, DB)
assert count == 1, count

with open(target, encoding="utf-8") as f:
    lines = f.read().splitlines()

header = lines[0].split(";")
assert header == CSV_HEADER, header[:5]
ok(f"шапка выгрузки совпадает с прежней: {len(header)} колонок")

cells = lines[1].split(";")
by_name = dict(zip(header, cells))
assert by_name['Модель'] == "Qwen3-Coder-30B"
assert by_name['Prefill (ток/сек)'] == "1980"
assert by_name['Версия методики'] == str(METHODOLOGY_VERSION)
assert by_name['Режим замера'] == "на сервере"
assert by_name['Кэш префикса'] == "", "непроведённый тест выгружается пустым"
ok("значения выгрузки стоят под своими колонками, пропущенный тест пуст")


print()
print("Квантование, сборка движка и происхождение полей")

# Три поля шапки, которых раньше не было нигде: квантование тонуло внутри
# имени модели, версию сборки движок сообщал только в лог, а измеренное
# и введённое руками было неразличимо
third_config = RunConfig(
    inference="llama.cpp", model="Qwen3-Coder-30B",
    base_url="http://10.10.1.32:8000/v1", description="новые поля шапки",
    gpu_count=1, gpu_models=["NVIDIA RTX 5090"], parallel=1,
    inference_version="b6100", measure_mode=MODE_LOCAL,
    run_id="20260816-160000",
)
RUN_WITH_ENGINE = RunResult(
    run_id="20260816-160000",
    started_at="2026-08-16T16:00:00",
    finished_at="2026-08-16T16:10:00",
    measure_mode=MODE_LOCAL,
    target={"inference": "llama.cpp", "model": "Qwen3-Coder-30B"},
    environment=ENVIRONMENT,
)
SOURCES = {"model": "engine", "quantization": "user", "inference_version": "user"}
third_pk = db.save_run(third_config, {
    'quantization': "Q4_K_M",
    'meta_sources': SOURCES,
    'methodology_version': METHODOLOGY_VERSION,
    'measure_mode': MODE_LOCAL,
}, RUN_WITH_ENGINE, path=DB, timestamp="2026-08-16 16:00:00")

restored_config = db.config_of(third_pk, DB)
assert restored_config['quantization'] == "Q4_K_M", restored_config
ok("квантование сохранилось отдельным полем, а не внутри имени модели")

# Сборку сообщает сам движок — она приезжает в окружении прогона, а не
# из конфига, где версию инференса вводит человек
assert restored_config['engine_build'] == "b6100", restored_config
assert restored_config['inference_version'] == "b6100"
ok("версия сборки движка снята с окружения прогона и лежит отдельно "
   "от введённой человеком")

assert restored_config['meta_sources'] == SOURCES, restored_config['meta_sources']
ok("происхождение полей вернулось словарём: видно, что померено, а что введено")

row = next(item for item in db.list_runs(DB) if item['id'] == third_pk)
assert row['quantization'] == "Q4_K_M" and row['engine_build'] == "b6100"
ok("новые поля видны в истории — читаются по именам, как и всё остальное")

# Шапка выгрузки от новых полей не растёт: дописать их можно только в конец,
# а конец занят пометками о методике и режиме замера
second_export = TEMP / "export-2.csv"
db.export_csv(second_export, DB)
with open(second_export, encoding="utf-8") as f:
    exported = f.read().splitlines()[0].split(";")
assert exported == CSV_HEADER, exported[-4:]
assert 'Квантование' not in exported
ok(f"выгрузка осталась прежней: {len(exported)} колонок, порядок не сдвинулся")


print()
print("Перезапись прогона поверх прежней строки")

# Тот же стенд пересняли: карта осталась одна, числа другие, набор тестов
# другой. Строка в истории при этом должна остаться та же — вместе с номером
# на портале, иначе следующая отправка заведёт там дубль вместо обновления
AGAIN_ENVIRONMENT = {
    **ENVIRONMENT,
    "hardware": {**HARDWARE, "gpus": HARDWARE["gpus"][:1]},
}
AGAIN = RunResult(
    run_id="20260818-080000",
    started_at="2026-08-18T08:00:00",
    finished_at="2026-08-18T08:25:00",
    measure_mode=MODE_LOCAL,
    target={"inference": "llama.cpp", "model": "Qwen3-Coder-30B"},
    environment=AGAIN_ENVIRONMENT,
    determinism={"seed": 42, "guaranteed": True, "notes": []},
    tests={
        'latency': TestOutcome(status=STATUS_OK, metrics={
            'ttft_short': 0.10, 'gen_tps': 47.0,
        }),
        'prefill': TestOutcome(status=STATUS_OK, metrics={'prefill_tps': 2100.0}),
    },
)
AGAIN_CONFIG = RunConfig(
    inference="llama.cpp", model="Qwen3-Coder-30B",
    base_url="http://10.10.1.32:8000/v1", description="пересняли на одной карте",
    launch="llama-server -m /models/qwen.gguf --ctx-size 131072",
    gpu_count=1, gpu_models=["NVIDIA RTX 6000 Ada Generation"],
    parallel=10, runs=3, inference_version="b6200", measure_mode=MODE_LOCAL,
    run_id="20260818-080000",
)

before = db.count_runs(DB)
same_pk = db.update_run(run_pk, AGAIN_CONFIG, AGAIN.flat_metrics(), AGAIN,
                        path=DB, timestamp="2026-08-18 08:25:00")
assert same_pk == run_pk, (same_pk, run_pk)
assert db.count_runs(DB) == before, "перезапись не заводит вторую строку"
ok(f"замер лёг поверх строки №{run_pk}, прогонов в базе по-прежнему {before}")

item = next(row for row in db.list_runs(DB) if row['id'] == run_pk)
assert item['description'] == "пересняли на одной карте"
assert item['prefill_tps'] == 2100.0 and item['ttft_short'] == 0.10
assert item['gpu_models'] == "NVIDIA RTX 6000 Ada Generation"
ok("шапка и метрики строки заменились числами нового замера")

# Ровно то, ради чего перезапись и делается: связь с порталом переживает её.
# Потеряй мы номер — на портале появилась бы вторая карточка вместо правки
assert item['portal_id'] == 42 and item['portal_state'] == "№42"
assert db.config_of(run_pk, DB)['portal_id'] == 42
run_row = db.run_details(run_pk, DB)['run']
assert run_row['portal_sent_at'] and run_row['portal_hash'] == first_hash
ok("номер на портале, дата отправки и хэш отправленного не тронуты")

# По датам видно, что на портале лежат прежние числа: сохранили позже, чем
# отправляли. Окно по этому признаку и предлагает обновить карточку
assert run_row['saved_at'] > run_row['portal_sent_at'], run_row['saved_at']
ok("дата сохранения ушла вперёд даты отправки — перезапись после неё видна")

details = db.run_details(run_pk, DB)
assert len(details['gpus']) == 1, details['gpus']
assert len(details['modules']) == 2, details['modules']
assert set(details['tests']) == {'latency', 'prefill'}, details['tests']
assert details['tests']['prefill']['status'] == STATUS_OK
ok("карты, модули и статусы тестов переписаны начисто, а не задвоены")

restored = db.run_result_of(run_pk, DB)
assert restored is not None and restored.run_id == "20260818-080000"
assert db.results_of(run_pk, DB)['prefill_tps'] == 2100.0
assert db.results_of(run_pk, DB).get('prefill_r2') is None, \
    "метрика, которой у нового замера нет, обязана опустеть"
ok("полная схема прогона в базе — от нового замера, старых чисел не осталось")

try:
    db.update_run(999, AGAIN_CONFIG, AGAIN.flat_metrics(), AGAIN, path=DB)
except ValueError:
    ok("перезапись несуществующей строки отклонена с объяснением")
else:
    raise AssertionError("строки 999 в базе нет — перезаписывать нечего")

# Идентификатор прогона остаётся уникальным и после перезаписи: два разных
# замера под одним `run_id` сделали бы поиск результата невозможным
other_pk = db.save_run(second_config, {'seq_no_so': 90.0}, None, path=DB,
                       timestamp="2026-08-18 09:00:00")
try:
    db.update_run(other_pk, AGAIN_CONFIG, AGAIN.flat_metrics(), AGAIN, path=DB)
except sqlite3.IntegrityError:
    ok("перезапись чужим идентификатором прогона в базу не пускается")
else:
    raise AssertionError("идентификатор прогона обязан остаться уникальным")
db.delete_run(other_pk, DB)


print()
print("Скорость копирования памяти в накопленной базе")

# База версии 1 считала копирование по размеру буфера, а не по трафику
# контроллера, — вдвое меньше правильного. Открытие такой базы новой версией
# обязано подтянуть накопленные значения, иначе сравнение прогонов через
# границу исправления покажет скачок на ровном месте
OLD_DB = TEMP / "old-schema.db"
with db.session(OLD_DB) as conn:
    for number in (1, 2):
        conn.execute("INSERT INTO runs (id, run_id, saved_at) VALUES (?, ?, ?)",
                     (number, f"старый-{number}", "2026-08-01 10:00:00"))
    conn.execute("INSERT INTO hardware (run_pk, mem_copy_gbps) VALUES (1, 20.9)")
    conn.execute("INSERT INTO hardware (run_pk, mem_copy_gbps) VALUES (2, NULL)")
    conn.execute("PRAGMA user_version = 1")
    conn.commit()

with db.session(OLD_DB) as conn:
    rows = [row["mem_copy_gbps"] for row in conn.execute(
        "SELECT mem_copy_gbps FROM hardware ORDER BY run_pk")]
    version = conn.execute("PRAGMA user_version").fetchone()[0]
assert rows == [41.8, None], rows
assert version == db.SCHEMA_VERSION == 3, (version, db.SCHEMA_VERSION)
ok(f"копирование из старой базы приведено к трафику контроллера: {rows[0]} ГБ/с, "
   f"пустое осталось пустым, версия схемы {version}")

# Второе открытие ничего не удваивает повторно: миграция привязана к версии
with db.session(OLD_DB) as conn:
    again = conn.execute("SELECT mem_copy_gbps FROM hardware "
                         "WHERE run_pk = 1").fetchone()["mem_copy_gbps"]
assert again == 41.8, again
ok("повторное открытие базы значения не трогает")


print()
print("Базовая модель у накопленных сборок")

# База версии 2 знала только имена сборок. Открытие её новой версией обязано
# развести имена по базовым моделям — но только там, где угадано уверенно:
# ошибка здесь не выглядит ошибкой нигде в интерфейсе
PLAIN_DB = TEMP / "no-base-models.db"
OLD_NAMES = [
    "unsloth/Qwen3.6-27B-NVFP4",
    "nvidia/Qwen3.6-27B-NVFP4",
    "g0chu/Qwen3.6-27B-NVFP4-gguf",
    "qwen3.5:35b",
    "Qwen3.8-Flash-Next",       # размера в имени нет — решает человек
]
with db.session(PLAIN_DB) as conn:
    for name in OLD_NAMES:
        conn.execute("INSERT INTO ref_models (name, created_at) VALUES (?, ?)",
                     (name, "2026-08-01 10:00:00"))
    conn.execute("UPDATE ref_models SET base_model_id = NULL")
    conn.execute("PRAGMA user_version = 2")
    conn.commit()

with db.session(PLAIN_DB) as conn:
    migrated = {row["name"]: row["base"] for row in conn.execute(
        "SELECT m.name, b.name AS base FROM ref_models AS m "
        "LEFT JOIN ref_base_models AS b ON b.id = m.base_model_id")}
    version = conn.execute("PRAGMA user_version").fetchone()[0]

assert version == db.SCHEMA_VERSION == 3, (version, db.SCHEMA_VERSION)
assert migrated["unsloth/Qwen3.6-27B-NVFP4"] == "Qwen3.6-27B", migrated
assert migrated["nvidia/Qwen3.6-27B-NVFP4"] == "Qwen3.6-27B", migrated
assert migrated["g0chu/Qwen3.6-27B-NVFP4-gguf"] == "Qwen3.6-27B", migrated
ok("три сборки из накопленной базы сведены к одной базовой модели «Qwen3.6-27B»")

# Имя без размера базовой не получает: это может быть и сборка, и сами веса
assert migrated["Qwen3.8-Flash-Next"] is None, migrated
ok("неуверенно угаданное осталось пустым — его классифицирует человек")

# Написание выбирается по заглавным буквам, а Ollama пишет строчными: здесь
# другого написания в базе нет, и остаётся то, что есть
assert migrated["qwen3.5:35b"] == "qwen3.5-35b", migrated
ok("тег Ollama разобран: «qwen3.5:35b» → «qwen3.5-35b»")

# Повторное открытие ничего не переигрывает: миграция привязана к версии,
# а решение человека — заполненное поле — переписывать нельзя
with db.session(PLAIN_DB) as conn:
    conn.execute("INSERT INTO ref_models (name, created_at) VALUES (?, ?)",
                 ("unsloth/Qwen3.8-27B-GGUF", "2026-08-29 10:00:00"))
    conn.commit()
with db.session(PLAIN_DB) as conn:
    fresh = conn.execute(
        "SELECT base_model_id FROM ref_models WHERE name = ?",
        ("unsloth/Qwen3.8-27B-GGUF",)).fetchone()["base_model_id"]
    count = conn.execute(
        "SELECT COUNT(*) AS n FROM ref_base_models").fetchone()["n"]
assert fresh is None, fresh
assert count == 2, count
ok("на базе новой версии миграция не повторяется: новая сборка ждёт человека")


print()
print(f"Все проверки пройдены: {checks}")

shutil.rmtree(TEMP, ignore_errors=True)
