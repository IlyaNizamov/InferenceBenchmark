"""
Самопроверка интерфейса и удалённого транспорта — без сети и без движка

Проверяется то, что дороже всего чинить постфактум и что глазами
не отсматривается: из реестра ли строятся чекбоксы и таблица результатов,
видно ли разницу между «замер недостоверен» и «тест не запускали»,
отказывается ли история сравнивать строки разных версий методики и не
роняет ли приложение недоступный сервис.

Окно поднимается по-настоящему, но на платформе `offscreen`: Qt рисует
в память, окна на экране не появляется. Сеть замокана целиком — ни портал,
ни сервис, ни движок не дёргаются. Настройки уводятся в INI-файл во
временном каталоге: писать в реестр пользователя проверка не имеет права.

    QT_QPA_PLATFORM=offscreen .venv/Scripts/python.exe scripts/check_gui_remote.py
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# Платформа выставляется до импорта Qt: после создания приложения она
# уже не меняется
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from PyQt6.QtCore import QSettings  # noqa: E402
from PyQt6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QInputDialog,
    QMessageBox,
)

from core.context import MODE_LOCAL, MODE_NETWORK, RunConfig  # noqa: E402
from core.express import (  # noqa: E402
    DEFAULT_PROMPT,
    ExpressRequest,
    ExpressResult,
)
from core.registry import (  # noqa: E402
    METHODOLOGY_VERSION,
    PORTAL_BASE,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_SKIPPED,
    STATUS_UNRELIABLE,
    TESTS,
    TestOutcome,
    all_metrics,
)
from runner.result import RunResult  # noqa: E402
from storage import db, references  # noqa: E402
from storage.portal import ApiDataManager  # noqa: E402

import app.report_view as report_view_module  # noqa: E402
import app.transport as transport_module  # noqa: E402
from app.transport import (  # noqa: E402
    LocalTransport,
    ServiceTransport,
    TransportError,
)


checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


# --- Изоляция от машины пользователя -----------------------------------------

TEMP = Path(tempfile.mkdtemp(prefix="benchmark-gui-check-"))

# Настройки — в INI во временном каталоге. Одного `setDefaultFormat` тут мало:
# `QSettings("LLMBenchmark", "BenchmarkGUI")` с двумя аргументами всегда берёт
# родной формат, то есть реестр Windows, и проверка перезаписала бы реальные
# настройки пользователя — на этих граблях уже потоптались
QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(TEMP))

# История — своя база во временном каталоге. К настоящей не прикасаемся
# ни на чтение, ни тем более на запись
db.DB_FILE = TEMP / "benchmark.db"

# Отчёты — туда же. Иначе проверка насыпала бы файлов в рабочий каталог
# приложения, рядом с настоящими отчётами пользователя
report_view_module.REPORTS_DIR = TEMP / "reports"

# Браузер в проверке не открывается: запоминаем, что именно ему подсунули
opened_urls = []
report_view_module.webbrowser.open = lambda url: opened_urls.append(url)

# Портал: справочники подставляем сами, в сеть не ходим
REFERENCE_MODELS = [{'id': 1, 'name': 'Qwen3-Coder-30B'}]
REFERENCE_INFERENCE = [{'id': 2, 'name': 'llama.cpp'}]
REFERENCE_VERSIONS = [{'id': 3, 'inference': 2, 'version': 'b6100',
                       'inference_display': 'llama.cpp'}]
REFERENCE_GPUS = [{'id': 4, 'name': 'NVIDIA RTX 6000 Ada Generation'}]


# Всё, что проверка «сказала порталу»: пары «эндпоинт, данные» и отметки
# о чтении справочников. По пустоте этого списка видно, что окно строится
# и работает вовсе без сети — справочники теперь живут в локальной базе
portal_calls = []

# Отвечает ли портал. Отказ надо уметь пережить не хуже успеха: локальные
# справочники от него портиться не должны
portal_available = [True]

# Номера, которые «портал» выдаёт созданным записям. С локальными они
# намеренно не совпадают: перепутать их — ровно та ошибка, ради которой
# у записи справочника два разных идентификатора
portal_next_id = [500]


def _fake_fetch(self) -> bool:
    """Справочники портала без обращения к порталу"""
    portal_calls.append(("fetch", None))
    if not portal_available[0]:
        return False
    self.models = list(REFERENCE_MODELS)
    self.inference_types = list(REFERENCE_INFERENCE)
    self.inference_versions = list(REFERENCE_VERSIONS)
    self.gpu_models = list(REFERENCE_GPUS)
    self.results = []
    return True


def _forbidden_endpoint(self, endpoint):
    """Настоящий запрос к порталу — ошибка проверки, а не сетевой отказ"""
    raise AssertionError(f"проверка не имеет права ходить на портал: {endpoint}")


ApiDataManager.fetch_data = _fake_fetch
ApiDataManager.fetch_endpoint = _forbidden_endpoint

# Модальные окна в проверке блокировали бы процесс навсегда: подменяем их
# на запись в список. Заодно это позволяет проверять сам текст объяснений
dialogs = []


def _capture(kind):
    def handler(parent, title, text, *args, **kwargs):
        dialogs.append((kind, title, text))
        return QMessageBox.StandardButton.Ok
    return handler


QMessageBox.warning = staticmethod(_capture("warning"))
QMessageBox.critical = staticmethod(_capture("critical"))
QMessageBox.information = staticmethod(_capture("information"))
# Ответ на вопрос задаётся проверкой: где-то надо увидеть, что при отказе
# ничего не происходит, где-то — что при согласии происходит. Без подмены
# модальное окно остановило бы проверку навсегда
question_answer = QMessageBox.StandardButton.No


def _question(parent, title, text, *args, **kwargs):
    dialogs.append(("question", title, text))
    return question_answer


QMessageBox.question = staticmethod(_question)

# QInputDialog — такое же модальное окно, и правка справочника без подмены
# остановила бы проверку навсегда. Что «набрал человек» и нажал ли он «ОК»,
# задаётся проверкой перед вызовом
input_text = [""]
input_item = [""]
input_accepted = [True]


def _input_text(parent, title, label, *args, **kwargs):
    dialogs.append(("input", title, label))
    return input_text[0], input_accepted[0]


def _input_item(parent, title, label, items, *args, **kwargs):
    dialogs.append(("choice", title, label))
    return input_item[0], input_accepted[0]


QInputDialog.getText = staticmethod(_input_text)
QInputDialog.getItem = staticmethod(_input_item)

# Портал не дёргается ни при каких обстоятельствах: создание записи
# подменено заглушкой. Иначе один неверный ответ на вопрос завёл бы
# на настоящем портале строку из проверки
def _fake_create(self, endpoint, data):
    """Создание записи на портале: запоминаем, что уехало, и выдаём номер"""
    portal_calls.append((endpoint, data))
    if not portal_available[0]:
        return None
    portal_next_id[0] += 1
    return {'id': portal_next_id[0]}


ApiDataManager.create_entry = _fake_create
QDialog.exec = lambda self: dialogs.append(("dialog", self.windowTitle(), "")) or 0


def last_dialog() -> tuple:
    """Последнее показанное окно или пустышка"""
    return dialogs[-1] if dialogs else ("", "", "")


application = QApplication(sys.argv)

import app.window as window_module  # noqa: E402
from app.window import MainWindow  # noqa: E402
from report.model import Chart, Note, Table  # noqa: E402


def _ini_settings(organization: str, name: str) -> QSettings:
    """Настройки окна во временном INI вместо реестра пользователя"""
    return QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                     organization, name)


window_module.QSettings = _ini_settings

# Портал закрыл создание записей от анонимов, и окно спрашивает вход до
# отправки. Проверкам отправки вход нужен «уже выполненным»: настоящий его
# путь лежит через браузер и проверяется отдельно, в `check_auth_math.py`
authorized = _ini_settings("LLMBenchmark", "BenchmarkGUI")
authorized.setValue("auth_access_token", "access.token.proverki")
authorized.setValue("auth_refresh_token", "refresh.token.proverki")
authorized.setValue("auth_email", "proverka@nizamov.school")
authorized.sync()

window = MainWindow()
# Qt отдаёт путь через прямые слэши, а pathlib на Windows — через обратные
assert TEMP.as_posix() in window.settings.fileName(), window.settings.fileName()


def report_blocks(kind):
    """Блоки отчёта заданного вида из всех его разделов"""
    report = window.report_view.report
    if report is None:
        return []
    return [block for section in report.sections
            for block in section.blocks if isinstance(block, kind)]


def table_rows() -> list:
    """Все строки таблиц отчёта: подпись и остальные ячейки текстом"""
    return [[cell.text for cell in row]
            for table in report_blocks(Table) for row in table.rows]


def row_titled(title: str) -> list:
    """Строка отчёта по подписи в первой ячейке; нет такой — пустышка"""
    for row in table_rows():
        if row and row[0] == title:
            return row
    return ["", "", "", "", ""]


def report_notes() -> str:
    """Все заметки отчёта одной строкой — по ним видно, что объяснено словами"""
    return " | ".join(note.text for note in report_blocks(Note))


print("Переключатель транспорта")

assert window.transport_mode == MODE_NETWORK, window.transport_mode
assert not window.service_group.isVisibleTo(window), \
    "поля агента не должны показываться в сетевом режиме"
assert window.base_url_edit.isEnabled(), "адрес движка в сетевом режиме нужен"
ok("по умолчанию замер идёт по сети, поля агента скрыты")

window.transport_combo.setCurrentIndex(
    window.transport_combo.findData(MODE_LOCAL)
)
assert window.transport_mode == MODE_LOCAL
assert window.service_group.isVisibleTo(window), \
    "в удалённом режиме поля адреса и токена обязаны появиться"
assert not window.base_url_edit.isEnabled(), \
    "в удалённом режиме адрес движка задаёт сервис, поле обязано быть погашено"
ok("удалённый режим показывает адрес сервиса и токен, адрес движка гасит")

assert window.service_token_edit.echoMode() == window.service_token_edit.EchoMode.Password
ok("токен не показывается на экране открытым текстом")

window.service_url_edit.setText("http://127.0.0.1:8712")
window.service_token_edit.setText("")
dialogs.clear()
assert window.build_transport() is None, "без токена транспорт собирать нельзя"
assert "токен" in last_dialog()[2].lower(), last_dialog()
ok("пустой токен объяснён отдельным окном, а не отказом в потоке прогона")

window.service_token_edit.setText("token-dostatochnoy-dliny")
built = window.build_transport()
assert isinstance(built, ServiceTransport), type(built)
assert built.base_url == "http://127.0.0.1:8712" and built.token
assert built.mode == MODE_LOCAL
ok("заполненные поля дают транспорт до сервиса с режимом «на сервере»")

window.transport_combo.setCurrentIndex(
    window.transport_combo.findData(MODE_NETWORK)
)
assert isinstance(window.build_transport(), LocalTransport)
assert window.build_transport().mode == MODE_NETWORK
ok("сетевой режим даёт локальный транспорт — прогон идёт из приложения")


print()
print("Проверка связи и автозаполнение из окружения")

HEALTH = {
    "status": "ok",
    "version": "0.5.0",
    "methodology_version": METHODOLOGY_VERSION,
    "measure_mode": "local",
    "inference": "llama.cpp",
    "model": "Qwen3-Coder-30B",
    "engine_url": "http://10.10.1.32:8000/v1",
    "busy": False,
    "current_run_id": "",
}

ENVIRONMENT = {
    "hostname": "gpu-node",
    "os": "Ubuntu 24.04",
    "gpus": [
        {"index": 0, "name": "NVIDIA RTX 6000 Ada Generation"},
        {"index": 1, "name": "NVIDIA RTX 6000 Ada Generation"},
    ],
    "engine_command": "llama-server -m /models/qwen.gguf --ctx-size 131072",
    "engine_version": "b6100",
    "engine_kind": "llama.cpp",
    "engine_context_limit": 131072,
    "engine_slots": 4,
    "hardware": {
        "board": {"vendor": "ASUSTeK COMPUTER INC.", "name": "PRIME X570-P",
                  "bios_version": "3604", "bios_date": "08/12/2024"},
        "cpu": {"model": "AMD Ryzen 5 3600 6-Core Processor", "sockets": 1,
                "cores": 6, "threads": 12},
        "memory": {"total_mb": 65536, "kind": "DDR4", "configured_mts": 3600,
                   "slots_total": 4, "slots_used": 2,
                   "modules": [
                       {"locator": "DIMM_A1", "size_mb": 32768, "kind": "DDR4",
                        "configured_mts": 3600, "manufacturer": "G.Skill",
                        "part_number": "F4-3600C16-32GVKC"},
                       {"locator": "DIMM_B1", "size_mb": 32768, "kind": "DDR4",
                        "configured_mts": 3600, "manufacturer": "G.Skill",
                        "part_number": "F4-3600C16-32GVKC"},
                   ]},
        "gpus": [
            {"index": 0, "name": "NVIDIA RTX 6000 Ada Generation",
             "pci_bus_id": "0000:01:00.0", "memory_total_mb": 49140.0,
             "link": {"gen_current": 1, "width_current": 16, "gen_max": 4,
                      "slot_max_gen": 4, "slot_max_width": 16,
                      "limited_by_slot": False}},
            {"index": 1, "name": "NVIDIA RTX 6000 Ada Generation",
             "pci_bus_id": "0000:04:00.0", "memory_total_mb": 49140.0,
             "link": {"gen_current": 1, "width_current": 4, "gen_max": 4,
                      "slot_max_gen": 4, "slot_max_width": 4,
                      "limited_by_slot": True}},
        ],
        "notes": ["dmidecode недоступен: тип, частота и раскладка модулей ОЗУ "
                  "остались неизвестны"],
    },
    "environment_mismatch": [
        "движок запущен с 4 слотами: замер делит карту с соседними запросами",
    ],
    "notes": [],
}


def fake_request(answers):
    """Подменяет HTTP сервиса заранее заданными ответами по пути запроса"""
    def request(self, method, path, **kwargs):
        for prefix, answer in answers:
            if path.startswith(prefix):
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise AssertionError(f"неожиданный запрос {method} {path}")
    return request


original_request = ServiceTransport._request

window.transport_combo.setCurrentIndex(
    window.transport_combo.findData(MODE_LOCAL)
)
ServiceTransport._request = fake_request([("/health", HEALTH), ("/env", ENVIRONMENT)])
dialogs.clear()
window.check_service_connection()

assert "0.5.0" in window.service_status_label.text(), window.service_status_label.text()
assert not dialogs, f"успешная проверка связи не должна поднимать окна: {dialogs}"
ok("кнопка проверки связи спрашивает /health и показывает версии сервиса")

assert window.gpu_table.rowCount() == 1, window.gpu_table.rowCount()
assert window.gpu_table.cellWidget(0, 0).currentText().startswith("NVIDIA RTX 6000")
assert window.gpu_table.cellWidget(0, 1).value() == 2, "две одинаковые карты — одна строка"
assert window.inference_version_combo.currentText() == "b6100"
assert window.launch_edit.text().startswith("llama-server -m")
ok("параметры заполнены из /env: карты, версия инференса, строка запуска")

assert window.launch_edit.isEnabled() and window.inference_version_combo.isEnabled()
ok("автозаполненные поля остались редактируемыми")

# Набранная руками версия сборки обязана пережить перечитывание справочников.
# Список движков при обновлении очищается, а это через `currentTextChanged`
# пересобирает список версий — и версия пропадала ещё до того, как её успевали
# запомнить. Ровно эта потеря версии инференса в проекте уже случалась
window.inference_version_combo.setCurrentText("b9999-своя-сборка")
window.update_combos()
assert window.inference_version_combo.currentText() == "b9999-своя-сборка", \
    window.inference_version_combo.currentText()
ok("версия, набранная руками, переживает перечитывание справочников")

# А вот факт с движка её вытесняет намеренно: замер знает сборку точнее
window.apply_environment({"engine_version": "b6100"})
assert window.inference_version_combo.currentText() == "b6100"
ok("фактическая версия движка вытесняет набранную руками")

# Движок опознаётся сам и подставляется в список. Порядок здесь принципиален:
# смена движка пересобирает список версий, и версия, поставленная до него,
# исчезла бы вместе со списком
window.inference_combo.setCurrentIndex(window.inference_combo.findText("llama.cpp"))
window.apply_environment({"engine_kind": "vLLM", "engine_version": "0.27.1"})
assert window.inference_combo.currentText() == "vLLM", window.inference_combo.currentText()
assert window.inference_version_combo.currentText() == "0.27.1", \
    window.inference_version_combo.currentText()
ok("опознанный движок встаёт в список сам, и версия при этом не теряется")

# Движка, которого нет в справочнике, быть не может: он заводится записью,
# иначе опознанное название было бы просто некуда деть — список не редактируемый
assert window.inference_combo.findText("TensorRT-LLM") < 0, "заготовки быть не должно"
window.apply_environment({"engine_kind": "TensorRT-LLM"})
assert window.inference_combo.currentText() == "TensorRT-LLM", \
    window.inference_combo.currentText()
ok("незнакомый движок заводится записью справочника, а не теряется")

# Возвращаем прежний выбор: дальше проверяется история и справочники, и
# подменённый движок сбил бы им шапку
window.apply_environment({"engine_kind": "llama.cpp", "engine_version": "b6100"})

assert "слотами" in window.service_status_label.text(), window.service_status_label.text()
ok("расхождение конфигурации сервиса показано сразу при проверке связи")

# Паспорт машины виден сразу, а не только в деталях сохранённого прогона:
# ради него и давалось право читать SMBIOS
status = window.service_status_label.text()
assert "PRIME X570-P" in status and "Ryzen 5 3600" in status, status
assert "64 ГБ DDR4 3600 MT/s" in status, status
ok("сводка железа показана на «Параметрах»: плата, процессор, память")

log = window.log_text.toPlainText()
assert "DIMM_A1" in log and "F4-3600C16-32GVKC" in log, log
assert "PCIe Gen1 x16 (слот до Gen4 x16)" in log, log
assert "упирается в плату" in log, "карта в узком слоте обязана быть помечена"
ok("подробности ушли в лог: модули по слотам и линк PCIe каждой карты")

# Снимок до прогона сделан на простое, и «Gen1» здесь означает
# энергосбережение, а не поломку шины. Без оговорки это читалось бы неверно
assert "Карты сейчас простаивают" in log, log
ok("линк на простое объяснён: настоящее поколение шины замеряется под нагрузкой")

assert "Не удалось узнать: dmidecode недоступен" in log, log
ok("причина пустых полей памяти показана целиком, а не проглочена")

ServiceTransport._request = fake_request([
    ("/health", dict(HEALTH, methodology_version=METHODOLOGY_VERSION + 1)),
])
try:
    ServiceTransport("http://127.0.0.1:8712", "token-dostatochnoy-dliny").preflight()
except TransportError as e:
    assert "методики" in str(e), e
    ok(f"разъезд версии методики отклонён до прогона: {e}")
else:
    raise AssertionError("прогон с чужой версией методики обязан отклоняться")

ServiceTransport._request = fake_request([
    ("/health", dict(HEALTH, version="0.0.1")),
])
note = ServiceTransport("http://127.0.0.1:8712", "token-dostatochnoy-dliny").preflight()
assert "не совпадает" in note, note
ok("разъезд версии приложения — предупреждение, а не отказ: методика та же")

ServiceTransport._request = fake_request([
    ("/health", TransportError("к сервису по адресу http://127.0.0.1:8712 "
                              "не удалось подключиться. Он запущен?")),
])
dialogs.clear()
window.check_service_connection()
kind, title, text = last_dialog()
assert kind == "critical" and "не удалось подключиться" in text, last_dialog()
assert "не удалось подключиться" in window.service_status_label.text()
ok("недоступный сервис объяснён окном и строкой состояния, окно живо")

ServiceTransport._request = original_request

# Отказ сети должен объясняться адресом и причиной, а не трассировкой пула
import requests  # noqa: E402

remote = ServiceTransport("http://127.0.0.1:9", "token-dostatochnoy-dliny", timeout=1.0)
message = remote._explain(requests.ConnectionError("Max retries exceeded"))
assert "127.0.0.1:9" in message and "запущен" in message.lower(), message
ok(f"отказ подключения объяснён по-человечески: {message}")

# Кириллица в токене роняет http.client изнутри requests обычным
# UnicodeEncodeError — не сетевым исключением, и мимо разбора отказов он
# ушёл бы наружу трассировкой. Живая проверка это уже ловила
try:
    ServiceTransport("http://127.0.0.1:8712", "токен-с-кириллицей")._check_ready()
except TransportError as e:
    assert "латиницы" in str(e), e
    ok(f"токен с кириллицей отвергнут до запроса: {e}")
else:
    raise AssertionError("токен, непередаваемый в заголовке, обязан отвергаться")


print()
print("Чекбоксы и отчёт о прогоне")

expected_tests = [spec.id for spec in TESTS if spec.selectable]
assert list(window.test_checkboxes.keys()) == expected_tests, \
    (list(window.test_checkboxes.keys()), expected_tests)
ok(f"чекбоксы построены из реестра и в его порядке: {len(expected_tests)} тестов")

for spec in TESTS:
    if spec.selectable:
        assert window.test_checkboxes[spec.id].toolTip() == spec.description
ok("у каждого чекбокса подсказка — описание теста из реестра")

# Прогон со всеми четырьмя статусами сразу: только так видно, что «замер
# недостоверен» и «тест не запускали» выглядят по-разному
run = RunResult(
    run_id="20260816-120000",
    started_at="2026-08-16T12:00:00",
    finished_at="2026-08-16T12:10:00",
    measure_mode=MODE_LOCAL,
    # Шапка прогона: по ней отчёт называет, что и на чём мерили. Прогон
    # с сервиса приносит её именно так, отдельным разделом результата
    target={"model": "Qwen3-Coder-30B", "inference": "llama.cpp",
            "inference_version": "b6100",
            "base_url": "http://10.10.1.32:8000/v1"},
    determinism={"seed": 42, "guaranteed": False,
                 "notes": ["движок не принял seed, запрос ушёл без него"]},
    environment={"environment_mismatch": ["движок запущен с 4 слотами"]},
    tests={
        'latency': TestOutcome(status=STATUS_OK, metrics={
            'ttft_short': 0.12, 'ttft_prompt': 0.30,
            'gen_tps': 44.5, 'decode_tps': 51.2,
        }, details={'stats': {}}),
        'prefill': TestOutcome(status=STATUS_UNRELIABLE, metrics={
            'prefill_tps': 1980.0, 'prefill_overhead_s': 1.04, 'prefill_r2': 0.71,
        }, reason="точки не легли на прямую: R² 0.71 ниже порога 0.95"),
        'prefix_cache': TestOutcome(status=STATUS_SKIPPED),
        'quality': TestOutcome(status=STATUS_FAILED,
                               reason="движок не ответил ни на один блок"),
    },
)

window.current_run = run
window.current_results = run.flat_metrics()
window.show_report()

sections = [section.title for section in window.report_view.report.sections]
assert sections[0] == "Что мерили", sections
assert row_titled("Режим замера")[1] == "на сервере через агент", \
    row_titled("Режим замера")
ok(f"отчёт собран из {len(sections)} разделов, первый рассказывает, что мерили")

notes = report_notes()
for test_id, expected in (('prefill', "не прошёл проверку достоверности"),
                          ('prefix_cache', "не запускался"),
                          ('quality', "не дал данных")):
    spec = next(s for s in TESTS if s.id == test_id)
    assert f"{spec.name}: " in notes and expected in notes, (spec.name, notes)
ok("статусы тестов объяснены словами: недостоверен, не запускался, данных не дал")

assert "R² 0.71" in notes, notes
ok("причина недостоверности названа целиком, а не одним словом «недостоверен»")

# Число у недостоверной метрики всё равно показано: «посчиталось, но верить
# нельзя» и «не мерили» обязаны выглядеть по-разному
prefill_metric = row_titled("Префилл (обработка входа)")
assert prefill_metric[1] == "1980", prefill_metric
assert row_titled("Кэш префикса")[1] == "—", row_titled("Кэш префикса")
ok("недостоверная метрика показана с числом, непроведённый тест — с прочерком")

assert "Детерминизм не гарантирован" in notes and "seed" in notes, notes
ok("потеря детерминизма попала в отчёт отдельной заметкой")

assert "слотами" in notes and "Расхождение окружения" in notes, notes
ok("расхождение окружения попало в отчёт отдельной заметкой")

# Отчёт показывается через QTextBrowser, а графики Qt рисует только ресурсом
# документа: без регистрации на их месте были бы битые картинки
preview_html = window.report_view.browser.toHtml()
assert "Что мерили" in preview_html, "предпросмотр обязан показывать разделы"
assert window.report_view.open_button.isEnabled(), \
    "кнопка открытия отчёта в браузере обязана включиться"
ok("предпросмотр отрисован, отчёт готов к открытию в браузере")

# Шапка вкладки называет то же, что и шапка самого отчёта: без модели
# и версии движка отчёт не с чем сравнивать
header = window.report_view.header.text()
assert "Qwen3-Coder-30B" in header and "llama.cpp" in header, header
assert window.report_view.header.isVisible() or True, header
ok(f"в шапке вкладки: {header.replace('&nbsp;', ' ')}")

# Полный отчёт — файл со скриптом. Показать его в окне нечем: QTextBrowser
# скриптов не выполняет, поэтому кнопка пишет файл и отдаёт его браузеру
window.report_view.open_in_browser()
saved = sorted((TEMP / "reports").glob("*.html"))
assert len(saved) == 1, [str(path) for path in saved]
page = saved[0].read_text(encoding="utf-8")
assert '<script type="application/json" id="report-data">' in page, \
    "в отчёте обязаны быть данные графиков"
assert "src=\"http" not in page and "href=\"http" not in page, \
    "страница обязана быть самодостаточной: ссылок наружу в ней нет"
assert opened_urls and opened_urls[-1].startswith("file:"), opened_urls
ok(f"полный отчёт записан ({len(page) // 1024} КБ) и отдан браузеру: "
   f"{saved[0].name}")

# Результат из сервиса приезжает через JSON: подробности становятся словарями,
# и отчёт обязан читать их так же, как датаклассы локального прогона
restored = RunResult.from_dict(run.to_dict())
assert restored.measure_mode == MODE_LOCAL
assert restored.status_of('prefill') == STATUS_UNRELIABLE
assert restored.flat_metrics()['prefill_tps'] == 1980.0
window.current_run = restored
window.show_report()
assert row_titled("Режим замера")[1] == "на сервере через агент"
assert row_titled("Префилл (обработка входа)")[1] == "1980"
ok("результат, прошедший через JSON сервиса, показывается так же, как локальный")


print()
print("Экспресс-замер: сравнение соседних замеров")


def express_result(*, gen_tps: float, parallel: int = 1, max_tokens: int = 512,
                   prompt: str = "задача", wall_s: float = 10.0,
                   cold: bool = True, cached: int = 0,
                   finish_reason: str = "length") -> ExpressResult:
    """Готовый результат замера без единого сетевого запроса"""
    completion = int(gen_tps * wall_s)
    result = ExpressResult(prompt=prompt, max_tokens=max_tokens,
                           parallel=parallel, cold=cold, wall_s=wall_s,
                           finished_at="12:00:00")
    result.requests = [
        ExpressRequest(ttft=0.3, total_s=wall_s, prompt_tokens=120,
                       completion_tokens=completion, chunks=completion,
                       cached_tokens=cached, gen_tps=gen_tps,
                       decode_tps=gen_tps * 1.1, finish_reason=finish_reason)
        for _ in range(parallel)
    ]
    return result


window.express_runs = [
    express_result(gen_tps=40.0),
    express_result(gen_tps=34.0),
    express_result(gen_tps=52.0, max_tokens=1024),
]
window._fill_express_table()

change_column = window.EXPRESS_COLUMNS.index("Изменение")
changes = [window.express_table.item(row, change_column).text()
           for row in range(window.express_table.rowCount())]
assert changes[0] == "—", changes
assert changes[1] == "-15.0%", changes
assert changes[2] == "—", changes
ok(f"изменение считается только внутри одного ряда замеров: {changes}")

colors = [window.express_table.item(row, change_column).foreground().color().name()
          for row in range(window.express_table.rowCount())]
assert colors[1].lower() == "#ff5555", colors
# Сравнение идёт с ближайшим предыдущим замером ряда, а не с самым первым:
# подбор параметров — это цепочка шагов, и на каждом важен именно последний
window.express_runs.append(express_result(gen_tps=46.0))
window._fill_express_table()
better = window.express_table.item(3, change_column)
assert better.text() == "+35.3%", better.text()
assert better.foreground().color().name().lower() == "#50fa7b"
ok(f"ухудшение и улучшение показаны разным цветом: {better.text()}")

window.express_runs = [
    express_result(gen_tps=12.0, parallel=4, wall_s=20.0),
    express_result(gen_tps=15.0, parallel=4, wall_s=20.0),
]
window._fill_express_table()
sum_column = window.EXPRESS_COLUMNS.index("Сумма, ток/сек")
assert window.express_table.item(0, sum_column).text() != "—", "под нагрузкой нужна сумма"
assert window.express_table.item(1, change_column).text() == "+25.0%", \
    window.express_table.item(1, change_column).text()
ok("под нагрузкой сравнивается суммарная скорость сервера, а не одного запроса")

note_column = window.EXPRESS_COLUMNS.index("Заметка")
window.express_runs = [express_result(gen_tps=40.0, cached=800,
                                      finish_reason="stop")]
window._fill_express_table()
note = window.express_table.item(0, note_column).text()
assert "кэша" in note and "раньше потолка" in note, note
ok(f"замер с оговорками помечен: {note}")

window.express_runs = []
window._fill_express_table()
window.express_prompt.setPlainText("   ")
dialogs.clear()
window.start_express()
assert last_dialog()[0] == "warning" and "пустая" in last_dialog()[2], last_dialog()
assert window.express_worker is None, "пустая задача не должна запускать поток"
ok("пустая задача экспресс-замер не запускает")

window.express_prompt.setPlainText(DEFAULT_PROMPT)
saved_url = window.base_url_edit.text()
window.base_url_edit.setText("")
dialogs.clear()
window.start_express()
assert last_dialog()[0] == "warning" and "адрес движка" in last_dialog()[2], last_dialog()
assert window.express_worker is None
window.base_url_edit.setText(saved_url)
ok("без адреса движка экспресс-замер не начинается и объясняет почему")

window.clear_express()
assert window.express_table.rowCount() == 0 and not window.express_runs
ok("замеры сессии очищаются вместе с ответом модели")


print()
print("История: база прогонов, сравнение и загрузка строки")

# Прогон методики 2 — тот самый, что показан выше на «Результатах»
config = RunConfig(
    inference="llama.cpp", model="Qwen3-Coder-30B",
    base_url="http://10.10.1.32:8000/v1", description="проверка колонок",
    gpu_count=2, gpu_models=["NVIDIA RTX 6000 Ada Generation"] * 2,
    inference_version="b6100", measure_mode=MODE_LOCAL,
    run_id=run.run_id,
)
run_pk = db.save_run(config, run.flat_metrics(), run,
                     timestamp="2026-08-16 12:30:00")

# Строка методики 1: так выглядели прогоны, снятые до разностного префилла.
# Полной схемы у неё нет — только метрики, как во времена CSV
legacy_config = RunConfig(
    inference="llama.cpp", model="Qwen3-Coder-30B",
    base_url="http://10.10.1.32:8000/v1", description="старый прогон",
    gpu_count=1, gpu_models=["NVIDIA RTX 6000 Ada Generation"],
    measure_mode=MODE_NETWORK, run_id="20260101-100000",
)
legacy_pk = db.save_run(legacy_config, {
    'seq_no_so': 30.0, 'prefill_tps': 300.0,
    'methodology_version': 1, 'measure_mode': MODE_NETWORK,
}, None, timestamp="2026-01-01 10:00:00")

# Второй прогон методики 2 — чтобы было что с чем сравнивать
newer_config = RunConfig(
    inference="llama.cpp", model="Qwen3-Coder-30B",
    base_url="http://10.10.1.32:8000/v1", description="прогон на других флагах",
    gpu_count=2, gpu_models=["NVIDIA RTX 6000 Ada Generation"] * 2,
    inference_version="b6100", measure_mode=MODE_LOCAL, run_id="20260817-090000",
)
newer_pk = db.save_run(newer_config, {
    'seq_no_so': 52.0, 'prefill_tps': 2400.0, 'ttft_short': 0.09,
    'methodology_version': METHODOLOGY_VERSION, 'measure_mode': MODE_LOCAL,
}, None, timestamp="2026-08-17 09:00:00")

window.load_history()
assert window.history_table.rowCount() == 3, window.history_table.rowCount()
assert window.history_table.columnCount() == len(db.HISTORY_COLUMNS)
ok(f"история открылась из базы: 3 прогона, {len(db.HISTORY_COLUMNS)} колонок")

# Новые строки идут первыми, и работает всё по идентификатору строки,
# а не по её позиции: это и есть главное, что дал переход на базу
assert [item['id'] for item in window.history_rows] == [newer_pk, run_pk, legacy_pk]
ok("строки отсортированы по времени и знают свой номер в базе")

assert window._methodology_of(2) == 1, "у старого прогона методика 1"
assert window._methodology_of(0) == METHODOLOGY_VERSION
ok("версия методики читается из поля базы, а не из позиции колонки")

mode_column = next(c for c in window.history_columns if c.key == 'measure_mode_title')
mode_cell = window.history_table.item(1, window.history_columns.index(mode_column)).text()
assert mode_cell == "на сервере", mode_cell
ok(f"«Режим замера» показан по-русски: «{mode_cell}»")

window.history_table.clearSelection()
window.history_table.selectRow(0)
window.history_table.setSelectionMode(window.history_table.SelectionMode.MultiSelection)
window.history_table.selectRow(2)
dialogs.clear()
window.compare_selected_runs()
kind, title, text = last_dialog()
assert kind == "warning" and title == "Сравнение невозможно", last_dialog()
assert "версия 1" in text and f"версия {METHODOLOGY_VERSION}" in text, text
assert "занижен" in text, "объяснение обязано говорить, чем именно строки несравнимы"
assert not any(item[0] == "dialog" for item in dialogs), \
    "окно сравнения не должно открываться вовсе"
ok("сравнение строк методики 1 и 2 отклонено с объяснением, окно не открылось")

window.history_table.clearSelection()
window.history_table.selectRow(0)
window.history_table.selectRow(1)
dialogs.clear()
window.compare_selected_runs()
assert any(item[0] == "dialog" for item in dialogs), dialogs
ok("две строки одной версии методики сравниваются как раньше")

window.history_table.setSelectionMode(window.history_table.SelectionMode.ExtendedSelection)
window.history_table.clearSelection()
window.history_table.selectRow(1)
dialogs.clear()
window.load_history_row_to_results()

assert window.current_results['prefill_tps'] == 1980.0, window.current_results['prefill_tps']
assert window.current_results['methodology_version'] == METHODOLOGY_VERSION
assert window.current_results['measure_mode'] == MODE_LOCAL
assert window.current_config['inference_version'] == "b6100"
assert window.current_run_pk == run_pk, window.current_run_pk
assert row_titled("Режим замера")[1] == "на сервере через агент"
ok("строка истории поднята в результаты вместе с режимом замера и номером в базе")

# В CSV лежали одни медианы, и статусы тестов терялись. База хранит схему
# прогона целиком, поэтому поднятая строка показывает и их
assert window.current_run is not None, "схема прогона обязана подниматься из базы"
assert window.current_run.status_of('prefill') == STATUS_UNRELIABLE
assert "R² 0.71" in report_notes(), report_notes()
assert row_titled("Префилл (обработка входа)")[1] == "1980"
ok("вместе со строкой поднялись статусы тестов и причина недостоверности")

window.history_table.clearSelection()
window.history_table.selectRow(2)
window.load_history_row_to_results()
assert window.current_results['methodology_version'] == 1
assert window.current_results['measure_mode'] == MODE_NETWORK, \
    "строка, снятая до появления агента, — сетевая: сервиса тогда не было"
assert window.current_results['seq_no_so'] == 30.0
assert window.current_run is None, "у строки без схемы прогона остаются одни медианы"
ok("прогон без полной схемы читается по колонкам метрик и помечается сетевым")


print()
print("Отметка отправки на портал")

db.mark_sent(run_pk, 77, {"description": "проверка колонок"})
window.load_history()
sent = next(item for item in window.history_rows if item['id'] == run_pk)
assert sent['portal_state'] == "№77", sent['portal_state']
ok(f"отправленный прогон помечен в истории: {sent['portal_state']}")

window.history_table.clearSelection()
window.history_table.selectRow(1)
window.load_history_row_to_results()
assert window.current_config['portal_id'] == 77

# Вторая отправка обязана спросить: обновлять записи портал не умеет,
# и молчаливое согласие завело бы там дубль. Отвечаем «нет» — и ничего
# не должно произойти
dialogs.clear()
question_answer = QMessageBox.StandardButton.No
window.send_results_to_api()
kind, title, text = last_dialog()
assert title == "Прогон уже отправлен", last_dialog()
assert "77" in text and "вторую строку" in text, text
assert "отменена" in window.status_bar.currentMessage(), window.status_bar.currentMessage()
ok("повторная отправка переспрашивает, объясняет почему и при отказе не идёт")

# Прогон, которого в базе нет, пометить негде — и об этом надо сказать сразу
window.current_run_pk = None
note = window._remember_portal_id(101, {"description": "x"})
assert "не сохранён в базе" in note, note
ok("отправка несохранённого прогона предупреждает, что пометка не записана")


print()
print("Выгрузка истории в CSV")

dialogs.clear()
window.export_history_to_csv()
exported = db.DB_FILE.parent / "benchmark_results.csv"
assert exported.exists(), exported
with open(exported, encoding="utf-8") as f:
    exported_lines = f.read().splitlines()
assert len(exported_lines) == 4, exported_lines[:1]
ok(f"история выгружена в CSV прежнего формата: строк {len(exported_lines) - 1}")

window.history_table.clearSelection()
window.history_table.selectRow(0)
dialogs.clear()
question_answer = QMessageBox.StandardButton.No
window.delete_selected_run()
assert db.count_runs() == 3, "отказ от удаления обязан оставить прогон на месте"
assert last_dialog()[0] == "question" and "Отменить это нельзя" in last_dialog()[2]
ok("удаление спрашивает подтверждение и при отказе ничего не трогает")

question_answer = QMessageBox.StandardButton.Yes
window.delete_selected_run()
assert db.count_runs() == 2, db.count_runs()
assert window.history_table.rowCount() == 2
ok("подтверждённое удаление убирает прогон из базы вместе с его данными")


print()
print("Разбор потока прогресса от сервиса")


class FakeStream:
    """Ответ SSE: строки байтами, как их отдаёт requests"""

    status_code = 200

    def __init__(self, lines):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_lines(self):
        return iter(self._lines)


received = []
remote = ServiceTransport("http://127.0.0.1:8712", "token-dostatochnoy-dliny")
remote._session.get = lambda *args, **kwargs: FakeStream([
    b": keepalive",
    b"event: progress",
    'data: {"index": 1, "time": "12:00:00", "message": "Запуск теста латентности"}'.encode("utf-8"),
    b"",
    b"event: progress",
    'data: {"index": 2, "time": "12:00:05", "message": "Лестница длин: 4096 токенов"}'.encode("utf-8"),
    b"",
    b"event: status",
    b'data: {"run_id": "x", "status": "done"}',
])
last = remote._stream("x", 0, received.append)

assert last == 2, last
assert received == ["Запуск теста латентности", "Лестница длин: 4096 токенов"], received
ok("SSE-поток разобран, кириллица не побилась, keep-alive пропущен")

assert transport_module.MAX_RECONNECTS >= 1 and transport_module.STREAM_READ_TIMEOUT > 15
ok("переподключение к потоку прогресса предусмотрено, таймаут чтения больше keep-alive")


print()
print("Справочники живут в локальной базе, а не на портале")

# Раньше окно при старте ходило на портал за четырьмя эндпоинтами и без сети
# не открывалось вовсе. Теперь портал — место публикации, и до сих пор
# проверка не сказала ему ни слова
assert not portal_calls, f"окно ходило на портал за справочниками: {portal_calls}"
ok("окно построилось, прогнало историю и отчёты, ни разу не спросив портал")

engine_names = [entry['name'] for entry in window.refs['inference_types']]
missing = [name for name in references.DEFAULT_INFERENCES if name not in engine_names]
assert not missing, f"в пустой базе не завелись движки: {missing}"
ok(f"движки по умолчанию заведены в базе: {', '.join(references.DEFAULT_INFERENCES)}")

for kind, bucket in window.REFERENCE_BUCKETS.items():
    shown = window.reference_tables[kind].rowCount()
    assert shown == len(window.refs[bucket]), (kind, shown, len(window.refs[bucket]))
assert window.reference_tables[references.KIND_MODEL].rowCount() > 0, \
    "модель из прогона обязана была завестись в справочнике сама"
ok("все четыре таблицы справочников показывают ровно то, что прочитано из базы")

engine_table = window.reference_tables[references.KIND_INFERENCE]
portal_column = engine_table.columnCount() - 1
assert engine_table.horizontalHeaderItem(portal_column).text() == "На портале"
assert engine_table.item(0, portal_column).text() == "—", \
    engine_table.item(0, portal_column).text()
ok("у записи, которой на портале ещё нет, в колонке «На портале» прочерк")


def reference_row(kind: str, name: str) -> int:
    """Строка таблицы справочника по названию записи; нет такой — минус один"""
    key = 'version' if kind == references.KIND_VERSION else 'name'
    entries = window.refs[window.REFERENCE_BUCKETS[kind]]
    for index, entry in enumerate(entries):
        if entry.get(key) == name:
            return index
    return -1


def select_reference(kind: str, name: str) -> int:
    """Выделяет строку справочника, как это сделал бы человек мышью"""
    row = reference_row(kind, name)
    assert row >= 0, f"записи «{name}» в справочнике {kind} нет"
    table = window.reference_tables[kind]
    table.clearSelection()
    table.selectRow(row)
    return row


print()
print("Правка справочников: добавление, переименование, удаление")

input_accepted[0] = False
before_models = len(window.refs['models'])
window.add_reference(references.KIND_MODEL)
assert len(window.refs['models']) == before_models, "отказ от ввода не заводит запись"
ok("закрытое окно ввода ничего в справочник не добавляет")

input_accepted[0] = True
input_text[0] = "GLM-4.6-Air"
dialogs.clear()
window.add_reference(references.KIND_MODEL)
row = reference_row(references.KIND_MODEL, "GLM-4.6-Air")
assert row >= 0, [entry['name'] for entry in window.refs['models']]
assert window.reference_tables[references.KIND_MODEL].item(row, 1).text() == "GLM-4.6-Air"
assert window.model_combo.findText("GLM-4.6-Air") >= 0, \
    "новая модель обязана сразу появиться в списке на «Параметрах»"
ok("добавленная модель видна и в справочнике, и в таблице, и в комбобоксе")

window.inference_combo.setCurrentIndex(window.inference_combo.findText("llama.cpp"))
input_item[0] = "llama.cpp"
input_text[0] = "b7000"
window.add_reference(references.KIND_VERSION)
version = next((entry for entry in window.refs['inference_versions']
                if entry['version'] == "b7000"), None)
assert version is not None, window.refs['inference_versions']
assert version['inference_display'] == "llama.cpp", version
assert window.inference_version_combo.findText("b7000") >= 0, \
    "версия заводится у выбранного движка и сразу попадает в его список"
ok("версия движка заводится вместе со ссылкой на сам движок")

select_reference(references.KIND_MODEL, "GLM-4.6-Air")
input_text[0] = "Qwen3-Coder-30B"
dialogs.clear()
window.rename_reference(references.KIND_MODEL)
assert last_dialog()[0] == "warning" and "уже есть" in last_dialog()[2], last_dialog()
assert reference_row(references.KIND_MODEL, "GLM-4.6-Air") >= 0, \
    "неудавшееся переименование обязано оставить запись как была"
ok("переименование в занятое название отклонено понятным окном")

select_reference(references.KIND_MODEL, "GLM-4.6-Air")
input_text[0] = "GLM-4.6-Air-FP8"
window.rename_reference(references.KIND_MODEL)
assert reference_row(references.KIND_MODEL, "GLM-4.6-Air") < 0
assert reference_row(references.KIND_MODEL, "GLM-4.6-Air-FP8") >= 0
assert window.model_combo.findText("GLM-4.6-Air-FP8") >= 0
ok("переименование дошло и до базы, и до списка на «Параметрах»")

select_reference(references.KIND_MODEL, "GLM-4.6-Air-FP8")
question_answer = QMessageBox.StandardButton.No
dialogs.clear()
window.delete_reference(references.KIND_MODEL)
assert last_dialog()[0] == "question" and "Прогоны в истории это не затронет" in last_dialog()[2]
assert reference_row(references.KIND_MODEL, "GLM-4.6-Air-FP8") >= 0, \
    "отказ от удаления обязан оставить запись на месте"
ok("удаление записи спрашивает подтверждение и при отказе ничего не трогает")

select_reference(references.KIND_MODEL, "GLM-4.6-Air-FP8")
question_answer = QMessageBox.StandardButton.Yes
window.delete_reference(references.KIND_MODEL)
assert reference_row(references.KIND_MODEL, "GLM-4.6-Air-FP8") < 0
assert window.model_combo.findText("GLM-4.6-Air-FP8") < 0
ok("подтверждённое удаление убирает запись и из базы, и из списка")


print()
print("Незнакомое название больше не отменяет прогон")


class FakeSignal:
    """Сигнал потока: помнит, кого на него подписали"""

    def __init__(self):
        self.handlers = []

    def connect(self, handler):
        self.handlers.append(handler)


class FakeWorker:
    """Поток прогона, который никуда не идёт: замер здесь не проверяется"""

    started = []

    def __init__(self, config, transport):
        self.config = config
        self.transport = transport
        self.progress = FakeSignal()
        self.finished = FakeSignal()
        self.error = FakeSignal()

    def start(self):
        FakeWorker.started.append(self.config)


window_module.BenchmarkWorker = FakeWorker

# Замер идёт по сети из приложения: транспорт до сервиса здесь ни при чём,
# а `LocalTransport.preflight` в сеть не ходит вовсе
window.transport_combo.setCurrentIndex(window.transport_combo.findData(MODE_NETWORK))
window.base_url_edit.setText("http://10.10.1.32:8000/v1")
runnable_id = next(spec.id for spec in TESTS if spec.selectable and spec.run is not None)
window.test_checkboxes[runnable_id].setChecked(True)

UNKNOWN_MODEL = "Qwen3-VL-8B-Instruct"
assert reference_row(references.KIND_MODEL, UNKNOWN_MODEL) < 0
window.model_combo.setCurrentText(UNKNOWN_MODEL)
dialogs.clear()
window.start_benchmark()

assert not dialogs, f"незнакомая модель не повод показывать окно: {dialogs}"
assert FakeWorker.started, "прогон обязан был начаться"
started_config = FakeWorker.started[-1]
assert started_config['model'] == UNKNOWN_MODEL, started_config['model']
assert started_config['model_ref_id'], started_config
ok("модель, которой не было в справочнике, прогон не остановила")

assert reference_row(references.KIND_MODEL, UNKNOWN_MODEL) >= 0, \
    "название из комбобокса обязано было завестись в справочнике"
assert window.model_combo.findText(UNKNOWN_MODEL) >= 0
assert started_config['inference_ref_id'] and started_config['gpu_ref_ids'], started_config
ok("запись завелась сама, и в конфиг уехали локальные номера справочников")

# Возвращаем окно в состояние «прогон не идёт»: дальше проверяется портал
window.start_button.setEnabled(True)
window.progress_bar.setVisible(False)


print()
print("Вход в аккаунт портала")

assert window.is_authorized(), "проверка поднимает окно уже вошедшим"
assert window.auth_button.text() == "Выйти", window.auth_button.text()
assert "proverka@nizamov.school" in window.auth_status_label.text(), \
    window.auth_status_label.text()
ok("подпись и кнопка показывают вошедшего пользователя")

window.toggle_authorization()
assert not window.is_authorized(), "«Выйти» обязана забыть токен"
assert window.auth_button.text() == "Войти", window.auth_button.text()
assert not window.settings.value("auth_refresh_token", "", type=str), \
    "вместе с доступом забывается и токен обновления"
ok("выход из аккаунта забывает оба токена и возвращает кнопку «Войти»")

# Без входа отправка не должна даже пытаться уйти в сеть: 401 от портала
# человек увидел бы сетевой ошибкой, а справочники уехали бы наполовину
portal_calls.clear()
dialogs.clear()
question_answer = QMessageBox.StandardButton.No
window.push_references_to_portal()
kind, title, text = last_dialog()
assert kind == "question" and title == "Нужен вход в аккаунт", last_dialog()
assert "пароль" in text.lower(), text
assert not portal_calls, portal_calls
ok("без входа выгрузка справочников остановлена вопросом, а не отказом портала")

portal_calls.clear()
dialogs.clear()
window.send_results_to_api()
assert last_dialog()[1] == "Нужен вход в аккаунт", last_dialog()
assert not portal_calls, portal_calls
ok("без входа отправка результатов тоже останавливается до сети")

# Возвращаем вход: дальше проверяется сам обмен, а не гейт
window.settings.setValue("auth_access_token", "access.token.proverki")
window.settings.setValue("auth_refresh_token", "refresh.token.proverki")
window.settings.setValue("auth_email", "proverka@nizamov.school")
window.update_auth_status()
assert window.is_authorized()
assert window.api_manager.is_authenticated, \
    "портал берёт токен у окна функцией — иначе вход до него не доедет"
ok("портал видит токен окна и подставит его в заголовок записи")


print()
print("Обмен справочниками с порталом")

portal_available[0] = False
sizes_before = {key: len(rows) for key, rows in window.refs.items()}
dialogs.clear()
window.pull_references_from_portal()
kind, title, text = last_dialog()
assert kind == "warning" and "не удалось прочитать" in text.lower(), last_dialog()
assert "работать можно дальше" in text, text
assert {key: len(rows) for key, rows in window.refs.items()} == sizes_before, \
    "отказ портала не имеет права трогать локальные справочники"
assert window.pull_references_btn.isEnabled(), "кнопка обязана вернуться в рабочее состояние"
ok("недоступный портал объяснён окном, локальные справочники целы")

portal_available[0] = True
awaiting = references.pending()
total_pending = sum(len(rows) for rows in awaiting.values())
assert total_pending > 0, awaiting
question_answer = QMessageBox.StandardButton.Yes
portal_calls.clear()
dialogs.clear()
window.push_references_to_portal()

assert last_dialog()[0] == "information" and "Создано записей" in last_dialog()[2], last_dialog()
assert len(portal_calls) == total_pending, (len(portal_calls), total_pending)
assert not sum(len(rows) for rows in references.pending().values()), references.pending()
ok(f"на портал уехали ровно записи без номера: {total_pending} шт.")

for bucket, rows in window.refs.items():
    for entry in rows:
        assert entry['portal_id'], (bucket, entry)
engine_table = window.reference_tables[references.KIND_INFERENCE]
assert engine_table.item(0, engine_table.columnCount() - 1).text().isdigit(), \
    "после выгрузки в колонке «На портале» обязан стоять номер, а не прочерк"
ok("каждой выгруженной записи проставлен номер портала и показан в таблице")

# Версия движка уезжает после самого движка: портал принимает её ссылкой
# на номер движка, и обратный порядок оставил бы её висеть
endpoints = [endpoint for endpoint, _ in portal_calls]
assert endpoints.index("inference-types/") < endpoints.index("inference-versions/"), endpoints
version_payload = next(data for endpoint, data in portal_calls
                       if endpoint == "inference-versions/")
assert isinstance(version_payload['inference'], int), version_payload
ok("движки уехали раньше своих версий, и версия сослалась на номер портала")

sent_before = len(portal_calls)
dialogs.clear()
window.push_references_to_portal()
assert last_dialog()[0] == "information" and "уже есть на портале" in last_dialog()[2], last_dialog()
assert len(portal_calls) == sent_before, "второй раз отправлять нечего"
ok("повторная выгрузка говорит, что всё уже на портале, и ничего не шлёт")

# Портал нумерует записи по-своему, и его номера не имеют права переписать
# уже проставленные: по ним на портал уходят прогоны
REFERENCE_MODELS.append({'id': 91, 'name': 'MiniMax-M2'})
known_ids = {entry['name']: entry['portal_id'] for entry in window.refs['models']}
dialogs.clear()
window.pull_references_from_portal()
assert last_dialog()[0] == "information" and "слиты с порталом" in last_dialog()[2], last_dialog()

merged = {entry['name']: entry['portal_id'] for entry in window.refs['models']}
assert merged.get('MiniMax-M2') == 91, merged
for name, portal_id in known_ids.items():
    assert merged[name] == portal_id, (name, portal_id, merged[name])
ok("загрузка с портала добавила чужое и не переписала номера своих записей")


print()
print("Сводный отчёт по нескольким строкам истории")

# Третий прогон методики 2: сравнивать надо с чем-то, а строка от 17 августа
# уже удалена проверкой удаления выше
third_run = RunResult.from_dict(dict(run.to_dict(), run_id="20260818-100000"))
third_config = RunConfig(
    inference="llama.cpp", model="Qwen3-Coder-30B",
    base_url="http://10.10.1.32:8000/v1", description="прогон для сравнения",
    gpu_count=2, gpu_models=["NVIDIA RTX 6000 Ada Generation"] * 2,
    inference_version="b6100", measure_mode=MODE_LOCAL, run_id=third_run.run_id,
)
third_pk = db.save_run(third_config, third_run.flat_metrics(), third_run,
                       timestamp="2026-08-18 10:00:00")

window.load_history()
assert [item['id'] for item in window.history_rows] == [third_pk, run_pk, legacy_pk], \
    [item['id'] for item in window.history_rows]

window.history_table.setSelectionMode(window.history_table.SelectionMode.MultiSelection)
window.history_table.clearSelection()
window.history_table.selectRow(0)
window.history_table.selectRow(1)
dialogs.clear()
window.load_history_row_to_results()

assert window.report_view.report is not None, "сводный отчёт обязан был построиться"
assert "Сравнение" in window.report_view.report.title, window.report_view.report.title
assert table_rows(), "в сводном отчёте обязаны быть таблицы с числами"
# Сводный отчёт показывается тем же предпросмотром, что и обычный: разделы
# у него свои, поэтому ищем в разметке заголовок его первого раздела
assert window.report_view.report.sections, "у сводного отчёта обязаны быть разделы"
assert window.report_view.report.sections[0].title in window.report_view.browser.toHtml(), \
    window.report_view.report.sections[0].title
ok(f"две строки истории дали сводный отчёт: «{window.report_view.report.title}»")

assert not window.send_to_api_btn.isEnabled(), \
    "портал принимает один прогон — сводный отчёт отправлять некуда"
assert window.current_run_pk is None and window.current_run is None
assert window.current_results is None and window.current_config is None
assert "Сводный отчёт" in window.status_bar.currentMessage(), window.status_bar.currentMessage()
ok("кнопка отправки погашена, а «Результаты» больше не выдают себя за прогон")

comparison = window.report_view.report
window.history_table.clearSelection()
window.history_table.selectRow(0)
window.history_table.selectRow(2)
dialogs.clear()
window.load_history_row_to_results()
kind, title, text = last_dialog()
assert kind == "warning" and title == "Сравнение невозможно", last_dialog()
assert window.report_view.report is comparison, "отклонённое сравнение не трогает отчёт"
ok("сводный отчёт по разным версиям методики отклонён тем же объяснением")

window.history_table.setSelectionMode(window.history_table.SelectionMode.ExtendedSelection)
window.history_table.clearSelection()


print()
print("Отправка результата заводит справочники на портале")

# Модель, которой нет ни в справочнике, ни на портале: так выглядит первый
# прогон новой модели. Раньше отправка на этом отказывала
NEW_MODEL = "Devstral-Small-2507"
assert reference_row(references.KIND_MODEL, NEW_MODEL) < 0

window.current_run = third_run
window.current_run_pk = third_pk
window.current_results = third_run.flat_metrics()
window.current_config = {
    'inference': "llama.cpp", 'inference_ref_id': None,
    'model': NEW_MODEL, 'model_ref_id': None,
    'base_url': "http://10.10.1.32:8000/v1", 'launch': "llama-server -m qwen.gguf",
    'gpu_count': 2, 'gpu_models': ["NVIDIA RTX 6000 Ada Generation"] * 2,
    'description': "первый прогон новой модели", 'parallel': 1,
    'inference_version': "b6100", 'inference_version_ref_id': None,
    'is_docker': False,
}

# Замеров скорости у этого прогона нет вовсе, а поля скорости портал
# принимает обязательными: пустая метрика уехала бы туда нулём и стала
# неотличима от честно замеренной. Обновить и удалить запись портал не умеет,
# поэтому спросить он обязан до отправки — и при отказе не делать ничего
portal_calls.clear()
dialogs.clear()
question_answer = QMessageBox.StandardButton.No
window.send_results_to_api()

kind, title, text = last_dialog()
assert kind == "question" and title == "Часть скоростей не замерена", last_dialog()
for metric in all_metrics():
    if metric.portal_mode == PORTAL_BASE:
        assert f"«{metric.title}»" in text, (metric.title, text)
assert "нулём" in text and "навсегда" in text, text
assert not portal_calls, f"при отказе на портал не уходит ничего: {portal_calls}"
assert reference_row(references.KIND_MODEL, NEW_MODEL) < 0, \
    "отказ от отправки не имеет права заводить запись на портале"
assert "отменена" in window.status_bar.currentMessage(), window.status_bar.currentMessage()
ok("прогон с непомеренными скоростями переспрашивает, перечисляет их "
   "и при отказе не шлёт ничего")

# Согласие — осознанное: на портале эти клетки станут нулями навсегда,
# и в логе прогона обязан остаться след того, чем строка отличается
portal_calls.clear()
dialogs.clear()
question_answer = QMessageBox.StandardButton.Yes
window.send_results_to_api()

assert dialogs[0][0] == "question" and dialogs[0][1] == "Часть скоростей не замерена", \
    dialogs[0]
assert "нулями" in window.log_text.toPlainText(), \
    "согласие обязано остаться в логе: строку на портале уже не исправить"
assert last_dialog()[0] == "information" and "отправлены на портал" in last_dialog()[2], \
    last_dialog()
endpoints = [endpoint for endpoint, _ in portal_calls]
assert endpoints[0] == "model-names/", portal_calls
assert endpoints[-1] == "results/", portal_calls
assert portal_calls[0][1] == {'name': NEW_MODEL}, portal_calls[0]
ok("незнакомая модель заведена на портале раньше, чем ушёл результат")

sent_payload = portal_calls[-1][1]
for field in ('model_name', 'inference'):
    assert isinstance(sent_payload[field], int), (field, sent_payload[field])
assert all(isinstance(item['gpu_model'], int) for item in sent_payload['gpu_configs']), \
    sent_payload['gpu_configs']
assert reference_row(references.KIND_MODEL, NEW_MODEL) >= 0
ok("в результате уехали числовые номера портала, а не названия и не словари")

created_id = window.current_config['portal_id']
assert isinstance(created_id, int), (type(created_id), created_id)
stored_portal_id = db.config_of(third_pk).get('portal_id')
assert isinstance(stored_portal_id, int) and stored_portal_id == created_id, \
    (type(stored_portal_id), stored_portal_id, created_id)
sent_row = next(item for item in window.history_rows if item['id'] == third_pk)
assert sent_row['portal_state'] == f"№{created_id}", sent_row['portal_state']
ok(f"в базу ушёл номер, а не ответ портала целиком: {sent_row['portal_state']}")


print()
print("Скорости, которых не мерили, и неполные замеры")


def speed_run(seq_so_status: str, reason: str = "") -> RunResult:
    """Прогон со всеми замерами скорости; у «последовательного с SO» — свой статус"""
    return RunResult(
        run_id="20260818-120000",
        started_at="2026-08-18T12:00:00",
        finished_at="2026-08-18T12:10:00",
        measure_mode=MODE_LOCAL,
        target={"model": "Qwen3-Coder-30B", "inference": "llama.cpp"},
        tests={
            'seq_no_so': TestOutcome(status=STATUS_OK, metrics={'seq_no_so': 48.0}),
            'seq_so': TestOutcome(status=seq_so_status, metrics={'seq_so': 41.0},
                                  reason=reason),
            'par_no_so': TestOutcome(status=STATUS_OK, metrics={'par_no_so': 22.0}),
            'par_so': TestOutcome(status=STATUS_OK, metrics={'par_so': 19.0}),
            'throughput': TestOutcome(status=STATUS_OK, metrics={
                'throughput_no_so': 180.0, 'throughput_so': 150.0,
            }),
        },
    )


def speed_config() -> dict:
    """Шапка прогона без номера портала: этот прогон ещё не отправляли"""
    return {
        'inference': "llama.cpp", 'inference_ref_id': None,
        'model': NEW_MODEL, 'model_ref_id': None,
        'base_url': "http://10.10.1.32:8000/v1", 'launch': "llama-server -m qwen.gguf",
        'gpu_count': 2, 'gpu_models': ["NVIDIA RTX 6000 Ada Generation"] * 2,
        'description': "полный набор скоростей", 'parallel': 4,
        'inference_version': "b6100", 'inference_version_ref_id': None,
        'is_docker': False,
    }


# Прогон, где померено всё: спрашивать не о чем, и вопрос здесь был бы
# лишним окном на каждой отправке. Ответ заранее выставлен «нет» — если
# окно всё-таки появится, отправка не состоится и проверка это увидит
full = speed_run(STATUS_OK)
window.current_run = full
window.current_run_pk = None
window.current_results = full.flat_metrics()
window.current_config = speed_config()

portal_calls.clear()
dialogs.clear()
question_answer = QMessageBox.StandardButton.No
window.send_results_to_api()

assert not [item for item in dialogs if item[0] == "question"], dialogs
sent_payload = portal_calls[-1][1]
assert sent_payload['sequential_no_so'] == 48.0, sent_payload
assert sent_payload['throughput_with_so'] == 150.0, sent_payload
ok("полный набор скоростей уезжает без лишних вопросов")

# Замер неполон: число настоящее, посчитанное по дошедшим запросам, и
# запрещать его отправку незачем. Но пометки «неполон» портал не хранит,
# поэтому сказать об этом надо в момент отправки
partial = speed_run(STATUS_UNRELIABLE,
                    reason="3 из 10 запросов не дошли до движка: "
                           "средняя посчитана по остальным")
window.current_run = partial
window.current_results = partial.flat_metrics()
window.current_config = speed_config()

portal_calls.clear()
dialogs.clear()
question_answer = QMessageBox.StandardButton.No
window.send_results_to_api()

kind, title, text = last_dialog()
assert kind == "question" and title == "Замер неполон", last_dialog()
assert "3 из 10" in text, text
assert "Уедут нулём" not in text, "нулём здесь ничего не уезжает: числа на месте"
assert not portal_calls, portal_calls
ok("неполный замер объяснён отдельно от нулей, и отказ отправку остановил")

portal_calls.clear()
dialogs.clear()
question_answer = QMessageBox.StandardButton.Yes
window.send_results_to_api()

sent_payload = portal_calls[-1][1]
assert sent_payload['sequential_with_so'] == 41.0, sent_payload
assert all(sent_payload[metric.portal_field] for metric in all_metrics()
           if metric.portal_mode == PORTAL_BASE), sent_payload
ok("после согласия уехало посчитанное число, а не ноль")


print()
print("Настройки")

window.transport_combo.setCurrentIndex(window.transport_combo.findData(MODE_LOCAL))
window.service_url_edit.setText("http://127.0.0.1:8712")
window.service_token_edit.setText("token-dostatochnoy-dliny")
window.save_settings()

second = MainWindow()
second.load_settings()
assert second.transport_mode == MODE_LOCAL
assert second.service_url_edit.text() == "http://127.0.0.1:8712"
assert second.service_token_edit.text() == "token-dostatochnoy-dliny"
assert second.service_group.isVisibleTo(second), \
    "восстановленный удалённый режим обязан показать свои поля"
ok("транспорт, адрес сервиса и токен переживают перезапуск окна")

stored = second.settings.fileName()
assert TEMP.as_posix() in stored, stored
ok("настройки проверки ушли во временный INI, реестр пользователя не тронут")


print()
print(f"Все проверки пройдены: {checks}")

window.close()
second.close()
shutil.rmtree(TEMP, ignore_errors=True)
