"""
Самопроверка перебора конфигураций: белый список, лог движка, откат

Ни сети, ни GPU, ни движка. Проверяется то, что дороже всего чинить
постфактум и что нельзя проверить живым перебором: какие конфигурации сервис
соглашается запускать, что он делает с идентификатором не из файла, как
разбирает строки лога и когда объявляет конфигурацию невалидной.

Отдельная ценность у разбора лога. Именно по строкам лога в ручном
исследовании отличали рабочий запуск от сломанного, а воспроизводить каждую
поломку живым движком — часы работы и выключенный GPU-сервер. Разбор строк
проверяется на образцах, а не на сломанной сборке.

Лестница остановки проверяется на настоящем процессе, но своём: короткий
Python, который игнорирует мягкий сигнал. Ради этого не нужен ни движок,
ни сеть, а поведение проверяется ровно то самое — зависший процесс обязан
быть добит, иначе он не отдаст VRAM.

    .venv/Scripts/python.exe scripts/check_sweep_math.py
"""

import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Часть проверок роняет перебор нарочно, а часть добивает зависший процесс —
# и то и другое сервис честно пишет в лог трассировкой. В выводе самопроверки
# это выглядело бы сбоем, поэтому лог заглушён: здесь сигнал — сами проверки
logging.disable(logging.ERROR)

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from pydantic import ValidationError  # noqa: E402

from service.engine_log import (  # noqa: E402
    LogRing,
    blocking_warnings,
    parse_prompt_eval,
    parse_warning,
    prompt_evals,
)
from service.engine_process import EngineProcess, ReadyReport  # noqa: E402
from service.sweep import (  # noqa: E402
    EngineConfig,
    SweepJob,
    SweepRequest,
    SweepRow,
    SweepRunner,
    Whitelist,
    WhitelistError,
    load_whitelist,
    parse_whitelist,
    readiness_mismatch,
    summary_table,
    unknown_configs,
)


checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


def refused(data, path: str = "") -> str:
    """Пробует разобрать белый список и возвращает текст отказа"""
    try:
        parse_whitelist(data, path)
    except WhitelistError as e:
        return str(e)
    raise AssertionError(f"белый список обязан был быть отвергнут: {data}")


def rejected(payload: dict) -> str:
    """Пробует собрать запрос перебора; принят — исключение"""
    try:
        SweepRequest(**payload)
    except ValidationError as e:
        return str(e)
    raise AssertionError(f"запрос обязан был быть отвергнут: {payload}")


BINARY = str(Path(sys.executable).resolve())

GOOD = {
    "engine": "llama.cpp",
    "binary": BINARY,
    "common_args": ["-m", "/models/qwen.gguf", "--port", "8000",
                    "--ctx-size", 262144],
    "expect": {"n_slots": 1, "n_ctx": 262144},
    "baseline": "layer-ub512",
    "configs": [
        {"id": "layer-ub512", "title": "по слоям",
         "args": ["--split-mode", "layer", "--ubatch-size", "512"]},
        {"id": "tensor-ub1024", "args": ["--split-mode", "tensor"],
         "expect": {"n_slots": 1, "n_ctx": 131072}},
    ],
}


print("Белый список конфигураций")

whitelist = parse_whitelist(GOOD, path="/etc/benchmark/engine_configs.yaml")
assert whitelist.ids == ["layer-ub512", "tensor-ub1024"], whitelist.ids
assert whitelist.baseline == "layer-ub512"
ok(f"файл разобран: {len(whitelist.configs)} конфигурации, исходная "
   f"«{whitelist.baseline}»")

command = whitelist.command(whitelist.get("tensor-ub1024"))
assert command[0] == BINARY, command[0]
assert command[1:5] == ["-m", "/models/qwen.gguf", "--port", "8000"], command
assert command[-2:] == ["--split-mode", "tensor"], command
assert all(isinstance(part, str) for part in command), command
ok("командная строка собирается списком: двоичный файл, общие аргументы, свои. "
   "Ни строки, ни оболочки, ни конкатенации")

assert whitelist.get("tensor-ub1024").expect_ctx == 131072, "своё expect важнее общего"
assert whitelist.get("layer-ub512").expect_ctx == 262144, "общее expect наследуется"
ok("ожидаемые слоты и контекст наследуются от общего блока и перекрываются своим")

message = refused({**GOOD, "binary": "llama-server"})
assert "относительным путём" in message, message
ok("относительный путь к движку отвергнут: он разрешался бы от чужого каталога")

message = refused({key: value for key, value in GOOD.items() if key != "binary"})
assert "binary" in message, message
message = refused({**GOOD, "командная_строка": "llama-server --split-mode tensor"})
assert "командная_строка" in message, message
ok("файл без движка и файл с незнакомым ключом отвергнуты, а не разобраны наполовину")

message = refused({**GOOD, "configs": [{"id": "плохой id", "args": []}],
                   "baseline": "плохой id"})
assert "идентификатор" in message, message
message = refused({**GOOD, "configs": [
    {"id": "same", "args": []}, {"id": "same", "args": []}], "baseline": "same"})
assert "уже был" in message, message
ok("негодный и повторяющийся идентификаторы конфигурации отвергнуты")

message = refused({**GOOD, "configs": [
    {"id": "cfg", "args": "--split-mode tensor"}], "baseline": "cfg"})
assert "список аргументов" in message, message
message = refused({**GOOD, "configs": [
    {"id": "cfg", "args": ["--split-mode", {"злое": "поле"}]}], "baseline": "cfg"})
assert "не строка" in message, message
ok("аргументы строкой и аргумент-объект отвергнуты: в процесс уезжает только "
   "список строк")

message = refused({key: value for key, value in GOOD.items() if key != "baseline"})
assert "baseline" in message and "откат" in message, message
message = refused({**GOOD, "baseline": "которой-нет"})
assert "не найден" in message, message
ok("файл без исходной конфигурации и с несуществующей исходной отвергнут: "
   "откатывать было бы некуда")

message = refused({**GOOD, "configs": []})
assert "пуст" in message, message
message = refused({**GOOD, "configs": [
    {"id": "cfg", "args": [], "запуск": "нет"}], "baseline": "cfg"})
assert "запуск" in message, message
ok("пустой список конфигураций и незнакомый ключ внутри конфигурации отвергнуты")

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "engine_configs.yaml")
    with open(path, "w", encoding="utf-8") as f:
        f.write(
            "engine: llama.cpp\n"
            f"binary: {BINARY}\n"
            "baseline: only\n"
            "expect: {n_slots: 1, n_ctx: 4096}\n"
            "configs:\n"
            "  - id: only\n"
            "    title: «единственная»\n"
            "    args: [\"--split-mode\", \"layer\"]\n"
        )
    if os.name == "posix":
        os.chmod(path, 0o600)
    from_file = load_whitelist(path)
    assert from_file.ids == ["only"], from_file.ids
    assert from_file.get("only").expect_ctx == 4096
    assert from_file.path == path
    ok(f"файл с диска прочитан и права проверены ({'600' if os.name == 'posix' else 'ОС без битов доступа'})")

    if os.name == "posix":
        os.chmod(path, 0o644)
        try:
            load_whitelist(path)
        except WhitelistError as e:
            assert "chmod 600" in str(e), str(e)
            ok("файл, открытый на чтение посторонним, отвергнут")
        else:
            raise AssertionError("права 644 обязаны ронять чтение белого списка")

    broken = os.path.join(folder, "broken.yaml")
    with open(broken, "w", encoding="utf-8") as f:
        f.write("configs: [ это не YAML: [\n")
    if os.name == "posix":
        os.chmod(broken, 0o600)
    try:
        load_whitelist(broken)
    except WhitelistError as e:
        assert "YAML" in str(e), str(e)
        ok("нечитаемый YAML отвергнут с объяснением, а не трассировкой")
    else:
        raise AssertionError("кривой YAML обязан ронять чтение")


print("По сети приходит только идентификатор")

request = SweepRequest(configs=["layer-ub512", "tensor-ub1024", "layer-ub512"],
                       tests=["latency", "seq_no_so"], confirm_restart=True)
assert request.configs == ["layer-ub512", "tensor-ub1024"], request.configs
assert request.tests == ["seq_no_so", "latency"], "тесты идут в порядке реестра"
ok(f"запрос принят: конфигурации {request.configs}, повтор схлопнут")

# Главное условие всего плана: снаружи нельзя передать ни аргумент, ни путь,
# ни фрагмент команды — ни в каком виде и ни под каким именем
for evil in ({"args": ["--split-mode", "tensor"]},
             {"binary": "/bin/sh"},
             {"command": "llama-server --split-mode tensor"},
             {"path": "/home/ilya/llama.cpp/build/bin/llama-server"},
             {"extra_args": "--tensor-split 3,1"},
             {"env": {"CUDA_VISIBLE_DEVICES": "0"}}):
    message = rejected({"configs": ["layer-ub512"], "tests": ["latency"],
                        "confirm_restart": True, **evil})
    assert list(evil)[0] in message, message
ok("аргументы, путь, команда, окружение и любое незнакомое поле в теле "
   "запроса отвергнуты схемой")

for evil in ("../../etc/passwd", "layer; rm -rf /", "layer ub512",
             "$(whoami)", "a" * 65, "конфигурация"):
    rejected({"configs": [evil], "tests": ["latency"], "confirm_restart": True})
ok("идентификатор конфигурации принимается только узким алфавитом")

message = rejected({"configs": ["layer-ub512"], "tests": ["latency"]})
assert "confirm_restart" in message, message
ok("без подтверждения перезапуска запрос не собирается: перебор выключает "
   "сервер на часы")

message = rejected({"configs": ["layer-ub512"], "tests": ["мой_тест"],
                    "confirm_restart": True})
assert "мой_тест" in message, message
message = rejected({"configs": [], "tests": ["latency"], "confirm_restart": True})
assert "configs" in message, message
ok("неизвестный тест и пустой список конфигураций отвергнуты")

missing = unknown_configs(["layer-ub512", "чужая-конфигурация", "tensor-ub1024"],
                          whitelist)
assert missing == ["чужая-конфигурация"], missing
assert unknown_configs(whitelist.ids, whitelist) == []
ok(f"идентификатор не из белого списка отвергается сервисом: {missing[0]!r} "
   "не запустится никогда")


print("Разбор лога движка")

# Ровно те строки, по которым в исследовании отличали рабочий запуск
# от сломанного. Формат взят у llama-server, вместе с выравниванием
SAMPLES = [
    ("srv    init: initializing slots, n_slots = 4", "slots", True, 4),
    ("slot         init: id  0 | task -1 | new slot n_ctx_slot = 65536",
     "ctx_slot", False, 65536),
    ("llama_context: compute buffer allocation failed, retrying without "
     "pipeline parallelism", "pipeline_parallelism", True, None),
    ("llama_context: backend sampling not supported with SPLIT_MODE_TENSOR; "
     "using CPU", "cpu_sampling", True, None),
    ("llama_model_load: failed to fit params to free device memory",
     "device_fit", True, None),
    ("ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory",
     "cuda_oom", True, None),
    ("llama_model_load: error loading model: unable to allocate backend buffer",
     "model_load_error", True, None),
]

for line, kind, blocking, value in SAMPLES:
    warning = parse_warning(line, index=1, moment=1.0)
    assert warning is not None, f"строка не разобрана: {line}"
    assert warning.kind == kind, (warning.kind, kind)
    assert warning.blocking is blocking, (line, warning.blocking)
    assert warning.value == value, (line, warning.value)
ok(f"все {len(SAMPLES)} строк из таблицы плана разобраны в структурированный "
   "список с пометкой блокирующих")

healthy = parse_warning("srv    init: initializing slots, n_slots = 1")
assert healthy is not None and healthy.kind == "slots"
assert healthy.blocking is False, "один слот — норма, а не поломка"
assert parse_warning("slot update_slots: kv cache rm [0, end)") is None
ok("здоровый запуск с одним слотом поломкой не считается, обычная строка "
   "лога не превращается в предупреждение")

blocking = blocking_warnings([parse_warning(line, 1, 1.0) for line, *_ in SAMPLES])
# Не блокирует только `n_ctx_slot`: сама по себе эта строка ничего не ломает,
# она нужна как число для сверки с заявленным контекстом
assert [item.kind for item in blocking] == [
    "slots", "pipeline_parallelism", "cpu_sampling", "device_fit",
    "cuda_oom", "model_load_error"], [item.kind for item in blocking]
ok(f"из {len(SAMPLES)} разобранных строк блокирующими признаны {len(blocking)}")

timing = parse_prompt_eval(
    "slot print_timing: id  0 | task 12 | prompt eval time =    1234.56 ms /   "
    "4096 tokens (    0.30 ms per token,  3317.42 tokens per second)")
assert timing is not None
assert timing.tokens == 4096 and timing.prompt_ms == 1234.56, timing
assert abs(timing.tps - 3317.42) < 0.01, timing.tps
ok(f"«prompt eval time» разобран: {timing.tokens} ток. за {timing.prompt_ms} мс, "
   f"{timing.tps:.0f} ток/сек — независимая проверка расчётного префилла")

short = parse_prompt_eval("prompt eval time = 500.00 ms / 1000 tokens")
assert short is not None and abs(short.tps - 2000.0) < 0.01, short
assert parse_prompt_eval("eval time = 100.00 ms / 50 runs") is None
assert parse_prompt_eval("prompt eval time = 0.00 ms / 0 tokens") is None
ok("строка без готовой скорости пересчитывается, чужие тайминги и нули "
   "не разбираются")


print("Кольцевой буфер лога")

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "engine.log")
    ring = LogRing(capacity=5, path=path, file_limit_bytes=200)
    for number in range(20):
        ring.append(f"строка {number}")
    assert ring.total == 20, ring.total
    tail = ring.tail(10)
    assert len(tail) == 5, "буфер обязан держать не больше своей вместимости"
    assert tail[0].text == "строка 15" and tail[-1].text == "строка 19", tail
    ok(f"кольцевой буфер держит последние {len(tail)} строк из {ring.total}: "
       "движок под нагрузкой пишет строку на каждый запрос")

    ring.close()
    with open(path, encoding="utf-8") as f:
        written = f.read()
    assert "строка 0" in written, "файл обязан хранить начало: там строки запуска"
    assert "достиг потолка" in written, written[-120:]
    assert "строка 19" not in written, "после потолка запись обязана прекратиться"
    ok("файл лога хранит начало и честно сообщает, что упёрся в потолок: "
       "строки запуска ценнее строк середины прогона")

marks = LogRing(capacity=50)
before = marks.total
marks.append("srv    init: initializing slots, n_slots = 4")
first = marks.total
time.sleep(0.01)
start = time.time()
marks.append("slot print_timing: id  0 | task 1 | prompt eval time = "
             "200.00 ms / 2000 tokens (0.10 ms per token, 10000.00 tokens per second)")
marks.append("slot print_timing: id  0 | task 2 | prompt eval time = "
             "100.00 ms / 2000 tokens (0.05 ms per token, 20000.00 tokens per second)")
end = time.time()

cut = marks.between(start, end)
assert len(cut) == 2, [line.text for line in cut]
assert all("print_timing" in line.text for line in cut)
ok("вырезка лога за время прогона отдаёт только его строки, а не весь буфер")

found = prompt_evals(cut)
assert [item.tps for item in found] == [10000.0, 20000.0], found
ok(f"из вырезки достаны тайминги префилла самого движка: "
   f"{[int(item.tps) for item in found]} ток/сек")

assert len(marks.warnings(before)) == 1, marks.warnings(before)
assert marks.warnings(first) == [], "предупреждения чужого запуска не наследуются"
ok("предупреждения отсекаются по номеру строки: запуск не видит лога предыдущего")


print("Невалидность конфигурации")

config = EngineConfig(id="layer-ub512", args=["--split-mode", "layer"],
                      expect_slots=1, expect_ctx=262144)

good = ReadyReport(ready=True, elapsed_s=12.0, n_slots=1, n_ctx=262144)
assert readiness_mismatch(good, config) == []
ok("движок с ожидаемыми слотами и контекстом расхождением не считается")

# Тот самый случай из исследования: четыре слота вместо одного, контекст
# поделён между ними, замер «2087.70 t/s» пришлось выбросить
broken = ReadyReport(ready=True, elapsed_s=9.0, n_slots=4, n_ctx=65536)
reasons = readiness_mismatch(broken, config)
assert len(reasons) == 2, reasons
assert "4 слотами" in reasons[0], reasons[0]
assert "65536" in reasons[1] and "262144" in reasons[1], reasons[1]
ok(f"четыре слота вместо одного дают два расхождения: {reasons[0][:52]}…")

dead = ReadyReport(ready=False, elapsed_s=300.0,
                   reason="процесс движка завершился с кодом 1")
assert readiness_mismatch(dead, config) == ["процесс движка завершился с кодом 1"]
ok("не поднявшийся движок невалиден по одной причине, а не по трём сразу")

unknown = ReadyReport(ready=True, elapsed_s=5.0, n_slots=None, n_ctx=None)
reasons = readiness_mismatch(unknown, config)
assert len(reasons) == 2 and "сверить нечем" in reasons[0], reasons
ok("непрочитанные слоты и контекст — тоже расхождение: проверить обещание нечем")


print("Числа невалидной конфигурации в таблицу не идут")

row = SweepRow(config_id="tensor-ub1024", metrics={"prefill_tps": 2087.7,
                                                   "gen_tps": 45.0})
row.invalidate("движок поднялся с 4 слотами вместо 1")
assert row.valid is False and row.metrics == {}, row.metrics
assert row.dropped_metrics["prefill_tps"] == 2087.7, row.dropped_metrics
ok("пометка невалидности уносит числа из строки: они остаются только "
   "для разбора, под именем «отброшенные»")

rows = [
    SweepRow(config_id="layer-ub512", metrics={"prefill_tps": 3300.0,
                                               "gen_tps": 40.0,
                                               "ttft_short": 0.30}),
    SweepRow(config_id="tensor-ub1024", metrics={"prefill_tps": 2000.0,
                                                 "gen_tps": 56.0,
                                                 "ttft_short": 0.42}),
    row,
]
table = summary_table(rows, ["prefill_tps", "gen_tps", "ttft_short"])
assert [entry["config_id"] for entry in table["rows"]] == ["layer-ub512",
                                                           "tensor-ub1024"]
assert table["invalid"][0]["config_id"] == "tensor-ub1024"
assert table["best"]["prefill_tps"] == "layer-ub512", table["best"]
assert table["best"]["gen_tps"] == "tensor-ub1024", table["best"]
# У времени ожидания лучше меньшее: без учёта направления «лучшей» оказалась
# бы самая медленная конфигурация
assert table["best"]["ttft_short"] == "layer-ub512", table["best"]
ok("сводная таблица собрана из валидных строк, невалидная вынесена с причиной, "
   "лучшая выбрана с учётом направления метрики")


print("Откат на исходную конфигурацию")


class FakeController:
    """Контроллер движка без движка: записывает, что его просили сделать"""

    def __init__(self, whitelist):
        self.whitelist = whitelist
        self.calls = []
        self.process = None
        self.log = LogRing(capacity=10)

    def stop(self):
        self.calls.append("stop")
        return None

    def start(self, config, engine_url, api_key, model):
        self.calls.append(f"start:{config.id}")
        return ReadyReport(ready=True, elapsed_s=1.0, n_slots=1, n_ctx=262144)


from service.config import ServiceSettings  # noqa: E402
from service.jobs import STATUS_CANCELLED, STATUS_FAILED  # noqa: E402

settings = ServiceSettings(engine_url="http://127.0.0.1:8000/v1", model="модель",
                           token="x" * 16, allow_engine_control=True)
controller = FakeController(whitelist)
runner = SweepRunner(controller, settings)

job = SweepJob("sweep-проверка", SweepRequest(
    configs=["layer-ub512", "tensor-ub1024"], tests=["latency"],
    confirm_restart=True), [whitelist.get("layer-ub512"),
                            whitelist.get("tensor-ub1024")])


def explode(job_, config):
    """Вместо прогона конфигурации — обрыв на первой же"""
    raise RuntimeError("движок исчез посреди перебора")


runner.one_config = explode
runner.execute(job)
assert job.status == STATUS_FAILED, job.status
assert job.restored == "layer-ub512", job.restored
assert controller.calls[-1] == "start:layer-ub512", controller.calls
ok(f"оборванный перебор всё равно вернул движок на «{job.restored}»: "
   f"последовательность вызовов {controller.calls}")

controller.calls.clear()
job = SweepJob("sweep-остановка", SweepRequest(
    configs=["tensor-ub1024"], tests=["latency"], confirm_restart=True),
    [whitelist.get("tensor-ub1024")])
job.cancel()
runner.one_config = lambda job_, config: SweepRow(config_id=config.id)
runner.execute(job)
assert job.status == STATUS_CANCELLED, job.status
assert job.restored == "layer-ub512", job.restored
assert controller.calls == ["stop", "start:layer-ub512"], controller.calls
ok("остановленный перебор не начинает следующую конфигурацию и тоже "
   "откатывается на исходную")


print("Лестница остановки зависшего процесса")

# Настоящий процесс, но свой: короткий Python, который ловит мягкий сигнал
# и продолжает жить. Зависший движок не отдаст VRAM, и следующая конфигурация
# упадёт с нехваткой памяти — причина будет выглядеть свойством конфигурации
# Строки процесса нарочно латиницей: он пишет в трубу в кодировке локали,
# а сервис читает её как UTF-8 — на кириллице метка приехала бы мусором
STUBBORN = (
    "import signal, sys, time, os\n"
    "def ignore(s, f):\n"
    "    print('signal ignored', s, flush=True)\n"
    "signal.signal(signal.SIGINT, ignore)\n"
    "signal.signal(signal.SIGBREAK if os.name == 'nt' else signal.SIGTERM, ignore)\n"
    "print('ready', flush=True)\n"
    "time.sleep(120)\n"
)

ring = LogRing(capacity=100)
process = EngineProcess(sys.executable, ["-c", STUBBORN], ring, config_id="упрямый")
process.start()
# Ждём строку целиком, а не вхождение: в буфере уже лежит запись о запуске,
# а в ней исходник процесса вместе со словом «ready». Убить процесс до того,
# как он поставил обработчик сигнала, — значит проверить не то
deadline = time.time() + 10
while time.time() < deadline and not any(line.text.strip() == "ready"
                                         for line in ring.tail(50)):
    time.sleep(0.05)
report = process.stop(grace_s=1.5)
assert report.stopped is True, report
assert len(report.steps) >= 2, report.steps
assert "не завершился" in report.steps[0], report.steps
ok(f"зависший процесс добит эскалацией: {report.steps[0]} → остановлен "
   f"на ступени «{report.stopped_by}»")

ring = LogRing(capacity=100)
polite = EngineProcess(sys.executable, ["-c", "import time; time.sleep(120)"],
                       ring, config_id="послушный")
polite.start()
report = polite.stop(grace_s=5.0)
assert report.stopped and len(report.steps) == 1, report.steps
ok(f"обычный процесс уходит с первой ступени: {report.steps[0]}")

report = polite.stop(grace_s=1.0)
assert report.stopped and report.stopped_by == "сам", report
ok("остановка уже мёртвого процесса не поднимает лестницу заново")


print()
print(f"Все проверки пройдены: {checks}")
