"""
Самопроверка снимка окружения, уезжающего на портал, без сети

Портал показывает железо стенда разобранным: плата и BIOS, процессор, память
с таймингами и замером пропускной, карты с шириной линка PCIe и телеметрией
до и после нагрузки. Всё это лежит в снимке `core.environment.Environment`,
и до сих пор снимок обрывался на границе портала — в тело POST он не попадал,
и карточка прогона оставалась без единого факта о железе.

Проверяется ровно эта граница: что уезжает, что срезается по дороге и как
выглядит прогон, снятый по сети, у которого окружения сервера нет вовсе.

Портал публичный, и его API отдаёт `environment` целиком любому желающему,
поэтому машину идентифицировать он не должен: имя хоста, `uuid` и серийные
номера карт остаются в локальной истории.

Pytest в окружении нет — скрипт запускается напрямую:

    .venv/Scripts/python.exe scripts/check_portal_environment.py
"""

import copy
import sys
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.context import RunConfig  # noqa: E402
from runner.result import RunResult  # noqa: E402
from storage.portal import (  # noqa: E402
    EXTENDED_METRIC_FIELDS,
    LOCAL_ENVIRONMENT_FIELDS,
    PRIVATE_ENVIRONMENT_FIELDS,
    PortalClient,
    environment_payload,
    environment_mismatch_payload,
)

checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


# Снимок в том виде, в каком его отдаёт `Environment.to_dict()` на стенде:
# урезанная копия настоящего прогона 25 (портальный 41), с тремя картами
SNAPSHOT = {
    "hostname": "ubuntu26",
    "os": "Ubuntu 26.04 LTS",
    "kernel": "Linux 7.0.0-30-generic x86_64",
    "driver_version": "595.71.05",
    "cuda_version": "13.2",
    "gpus": [
        {"index": 0, "name": "NVIDIA GeForce RTX 3090", "memory_total_mb": 24576.0,
         "memory_used_mb": 23092.0, "utilization_pct": 0.0, "power_w": 29.44,
         "power_limit_w": 370.0, "temperature_c": 45.0,
         "throttle": "0x0000000000000001"},
    ],
    "gpus_after": [
        {"index": 0, "memory_used_mb": 23130.0, "utilization_pct": 15.0,
         "power_w": 162.9, "temperature_c": 64.0,
         "throttle": "0x0000000000000000"},
    ],
    "engine_command": "./build/bin/llama-server -m /opt/model.gguf",
    "engine_version": "b10669-6c5afc86a",
    "engine_kind": "llama.cpp",
    "engine_context_limit": 262144,
    "engine_slots": 1,
    "engine_context_source": "/props → default_generation_settings.n_ctx",
    "engine_props": {"default_generation_settings": {"n_ctx": 262144}},
    "engine_model": "Qwen3.8-Flash-Next",
    "engine_quantization": "UD-Q3_K_XL",
    "engine_local": True,
    "hardware": {
        "board": {"vendor": "ASUSTeK COMPUTER INC.", "name": "ROG STRIX X570-F GAMING",
                  "bios_version": "5044", "bios_date": "01/04/2026"},
        "cpu": {"model": "AMD Ryzen 5 3600 6-Core Processor", "cores": 6, "threads": 12},
        "memory": {"total_mb": 78032, "kind": "DDR4", "configured_mts": 3266,
                   "slots_total": 4, "slots_used": 4,
                   "bandwidth": {"copy_gbps": 39.2, "title": "копирование 39.2 GB/s"}},
        "gpus": [
            {"index": 0, "name": "NVIDIA GeForce RTX 3090",
             "uuid": "GPU-3aa52b1e-48fe-3a28-4df5-5f408560fd38", "serial": "1234567890",
             "vbios": "94.02.42.00.F1", "pci_bus_id": "0000:04:00.0",
             "power_limit_w": 370.0, "memory_total_mb": 24576.0,
             "link": {"gen_max": 4, "width_current": 4, "width_max": 16,
                      "observed_gen": 4, "observed_width": 4, "limited_by_slot": True}},
        ],
        "notes": ["DIMM_A1: тайминги ОЗУ неизвестны: модуль работает на 3266 MT/s"],
        # Записка владельцу стенда: пути его машины и правило sudoers
        "setup_notes": ["тайминги из контроллера памяти не прочитаны: нужна копия "
                        "«core/umc.py» в «/usr/local/sbin/benchmark-read-umc.py» и "
                        "правило sudoers на «/home/ilya/.cache/uv/…»"],
    },
    "environment_mismatch": [],
    "notes": [],
}


def run_with(environment: dict) -> RunResult:
    """Прогон с одним лишь окружением — ровно то, что читает сборка payload"""
    return RunResult(run_id="проверка", started_at="", finished_at="",
                     environment=copy.deepcopy(environment))


print("Что уезжает на портал")

sent = environment_payload(run_with(SNAPSHOT))

assert sent is not None, "снимок есть — payload обязан его нести"
ok("снимок стенда доезжает до payload")

# Страница карточки собрана из этих полей (`utils/benchmarkEnvironment.js`):
# без любого из них соответствующий блок на портале молча исчезает
assert sent["hardware"]["cpu"]["model"] == "AMD Ryzen 5 3600 6-Core Processor"
assert sent["hardware"]["memory"]["bandwidth"]["title"] == "копирование 39.2 GB/s"
assert sent["hardware"]["board"]["bios_version"] == "5044"
assert sent["os"] and sent["kernel"] and sent["driver_version"] and sent["cuda_version"]
ok("плата, процессор, память с пропускной и система остаются")

card = sent["hardware"]["gpus"][0]
assert card["link"]["width_current"] == 4 and card["link"]["width_max"] == 16, card["link"]
assert card["vbios"] == "94.02.42.00.F1" and card["pci_bus_id"] == "0000:04:00.0"
ok("ширина линка PCIe, vBIOS и адрес на шине остаются — по ним и виден дефект стенда")

assert sent["gpus"][0]["temperature_c"] == 45.0
assert sent["gpus_after"][0]["temperature_c"] == 64.0
assert sent["gpus_after"][0]["throttle"] == "0x0000000000000000"
ok("телеметрия карт до и после нагрузки остаётся вместе с маской троттлинга")

assert sent["engine_kind"] == "llama.cpp" and sent["engine_slots"] == 1
assert sent["engine_context_source"], "источник потолка контекста подписан на странице"
ok("факты о движке остаются: чем он оказался на самом деле")

assert sent["hardware"]["notes"], "заметки объясняют пробелы снимка — без них они немы"
ok("заметки паспорта машины остаются")


print()
print("Чего на портале быть не должно")

assert "hostname" not in sent, "имя машины наружу не идёт — как ip_address у прогона"
ok("имя хоста срезано")

for card in sent["hardware"]["gpus"]:
    assert "uuid" not in card and "serial" not in card, card
ok("uuid и серийные номера карт срезаны")

assert set(PRIVATE_ENVIRONMENT_FIELDS) == {"hostname", "uuid", "serial"}, \
    "список приватных полей — часть протокола публикации, менять его молча нельзя"
ok("список срезаемых полей — ровно идентификаторы машины")

# Заметки о настройке стенда («нужна копия core/umc.py в /usr/local/sbin и
# правило sudoers на «/home/ilya/…») называют пути чужой машины и адресованы
# её владельцу. Читателю бенчмарка они не нужны — а на витрине уже висели
assert "setup_notes" not in sent["hardware"], list(sent["hardware"])
ok("инструкции владельцу стенда срезаны")

assert sent["hardware"]["notes"] == [
    "DIMM_A1: тайминги ОЗУ неизвестны: модуль работает на 3266 MT/s"], \
    "факт о памяти объясняет пустое поле таймингов и обязан остаться"
ok("факт о железе рядом с ними остался")

assert set(LOCAL_ENVIRONMENT_FIELDS) == {"setup_notes"}
ok("список локальных полей — ровно заметки о настройке")


print()
print("Локальная история не страдает")

run = run_with(SNAPSHOT)
environment_payload(run)
assert run.environment["hostname"] == "ubuntu26", \
    "payload обязан работать на копии: снимок остаётся в базе целиком"
assert "uuid" in run.environment["hardware"]["gpus"][0]
ok("исходный снимок прогона не тронут")


print()
print("Прогон без снимка")

assert environment_payload(run_with({})) is None, \
    "замер по сети окружения сервера не видит — пустой словарь значил бы «сняли пустое»"
assert environment_payload(None) is None
ok("нет снимка — поля в payload нет вовсе")

assert environment_mismatch_payload(run_with({})) is None
ok("нет снимка — нет и расхождений окружения")


print()
print("Расхождения окружения")

mismatched = dict(SNAPSHOT, environment_mismatch=["движок поднялся с 4 слотами"])
assert environment_mismatch_payload(run_with(mismatched)) == ["движок поднялся с 4 слотами"]
ok("расхождения уезжают отдельным полем — портал показывает их предупреждением")

assert environment_mismatch_payload(run_with(SNAPSHOT)) is None, \
    "пустой список значил бы «проверяли и ничего», а поле у прогона и так пустое"
ok("расхождений нет — поле не добавляется")


print()
print("Сборщики payload")

# Payload собирается в двух местах: здесь, в клиенте портала, и руками в окне
# («Результаты» → «Отправить на портал»). Оба обязаны знать про снимок — иначе
# железо доезжает только одним из двух путей, и какой сработал, снаружи не видно


class OfflinePortalClient(PortalClient):
    """Клиент портала без сети: справочники разрешаются заглушками"""

    def get_or_create_model_id(self, name):
        return 21

    def get_or_create_inference_id(self, name):
        return 7

    def get_or_create_inference_version_id(self, inference_id, version):
        return 13

    def get_or_create_gpu_model_ids(self, names):
        return [10]


config = RunConfig(inference="llama.cpp", model="Qwen3.8-Flash-Next",
                   base_url="http://127.0.0.1:8000", description="стенд",
                   gpu_models=["NVIDIA GeForce RTX 3090"])
payload = OfflinePortalClient().prepare_api_data(
    config, {}, run_with(dict(SNAPSHOT, environment_mismatch=["движок поднялся с 4 слотами"])))

assert payload["environment"]["hardware"]["cpu"]["model"]
assert "hostname" not in payload["environment"]
assert payload["environment_mismatch"] == ["движок поднялся с 4 слотами"]
ok("клиент портала кладёт снимок и расхождения в payload")

assert "environment" not in OfflinePortalClient().prepare_api_data(config, {}, run_with({})),     "прогон по сети снимка не имеет — поля быть не должно"
ok("прогон без снимка уезжает без поля")

# Второй сборщик живёт в GUI и без Qt не запускается: проверяем, что он о
# снимке знает вообще. Забыть его — ровно тот случай, ради которого проверка
# и стоит: отправка из окна и есть обычный путь публикации
window_source = (Path(__file__).resolve().parent.parent
                 / "src" / "app" / "window.py").read_text(encoding="utf-8")
for call in ("environment_payload(self.current_run)",
             "environment_mismatch_payload(self.current_run)"):
    assert call in window_source,         f"сборка payload в окне не зовёт {call} — из GUI железо не уедет"
ok("сборка payload в окне зовёт обе функции снимка")


print()
print("Совместимость со старым порталом")

for field in ("environment", "environment_mismatch"):
    assert field in EXTENDED_METRIC_FIELDS, \
        f"поле новое: портал прежней версии ответит 400, и {field} обязано отбрасываться с блоком"
ok("оба поля входят в блок, который откатывается по HTTP 400")


print()
print(f"Все проверки пройдены: {checks}")
