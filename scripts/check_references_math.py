"""
Самопроверка справочников — без сети, во временной базе

Проверяется то, ради чего справочники и переехали с портала в локальную базу:
приложение обязано работать со своими списками, ничего не спрашивая
у `nizamov.school`, а портал — оставаться местом публикации, куда уезжает
только то, чего там ещё нет.

Отдельно проверяется разделение двух номеров у одной записи: локального `id`,
по которому запись живёт здесь, и `portal_id`, под которым она лежит там.
Спутать их — значит отправить прогон с чужим идентификатором модели.

Настоящая база пользователя не трогается: всё идёт во временный каталог.

    .venv/Scripts/python.exe scripts/check_references_math.py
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

from storage import db, references as ref  # noqa: E402

checks = 0
failures = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


def fail(message: str):
    """Отмечает провал, не останавливая остальные проверки"""
    global failures
    failures += 1
    print(f"  ОШИБКА  {message}")


TEMP = Path(tempfile.mkdtemp(prefix="benchmark-ref-check-"))
DB = TEMP / "benchmark.db"


print("Схема справочников")

with db.session(DB) as conn:
    tables = {row["name"] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'")}
    version_columns = db.table_columns(conn, "ref_inference_versions")
    named_columns = db.table_columns(conn, "ref_gpu_models")
    model_columns = db.table_columns(conn, "ref_models")

expected = {"ref_inferences", "ref_base_models", "ref_models",
            "ref_inference_versions", "ref_gpu_models"}
assert expected <= tables, tables
ok(f"пять таблиц справочников созданы рядом с прогонами: "
   f"{', '.join(sorted(expected))}")

assert named_columns == ["id", "name", "portal_id", "created_at"], named_columns
assert "inference_id" in version_columns and "portal_id" in version_columns
ok("у каждой записи два номера порознь: локальный id и portal_id")

# Сборка ссылается на базовую модель, а не повторяет её имя строкой:
# опечатка в свободном тексте молча завела бы вторые веса
assert model_columns == ["id", "name", "portal_id", "created_at",
                         "base_model_id"], model_columns
ok("у модели есть ссылка на базовую: base_model_id")

assert ref.KINDS == (ref.KIND_INFERENCE, ref.KIND_BASE_MODEL, ref.KIND_MODEL,
                     ref.KIND_VERSION, ref.KIND_GPU)
ok(f"виды справочников объявлены: {', '.join(ref.KINDS)}")


print()
print("Наполнение пустой базы")

ref.seed_defaults(path=DB)
names = [item["name"] for item in ref.inferences(DB)]
assert set(ref.DEFAULT_INFERENCES) <= set(names), names
ok(f"движки по умолчанию заведены: {', '.join(sorted(names))}")

# Ни одна из них на портале ещё не лежит: локальная база про портал
# ничего не знает, пока туда не сходили
assert all(item["portal_id"] is None for item in ref.inferences(DB))
ok("у заведённых движков номера портала нет — они там ещё не публиковались")

# Удалённый человеком движок не должен возвращаться при каждом запуске
removed = next(item for item in ref.inferences(DB) if item["name"] == "Ollama")
assert ref.delete(ref.KIND_INFERENCE, removed["id"], DB) is True
ref.seed_defaults(path=DB)
assert "Ollama" not in [item["name"] for item in ref.inferences(DB)]
ok("на непустой базе наполнение по умолчанию ничего не делает")


print()
print("Заведение записей и повторные вызовы")

first = ref.ensure_model("Qwen3-Coder-30B", path=DB)
same = ref.ensure_model("  Qwen3-Coder-30B  ", path=DB)
assert first["id"] == same["id"], (first, same)
assert len(ref.models(DB)) == 1, ref.models(DB)
ok("повторный ensure_model с теми же пробелами по краям дубля не завёл")

card = ref.ensure_gpu_model("NVIDIA RTX 6000 Ada Generation", path=DB)
assert ref.ensure_gpu_model("NVIDIA RTX 6000 Ada Generation",
                            path=DB)["id"] == card["id"]
ok("ensure_gpu_model идемпотентен")

version = ref.ensure_inference_version("llama.cpp", "b6100", path=DB)
assert version["inference_display"] == "llama.cpp"
engine = next(item for item in ref.inferences(DB) if item["name"] == "llama.cpp")
assert version["inference"] == engine["id"], version
ok("версия ссылается на ЛОКАЛЬНЫЙ номер движка, а показывает его название")

# Тот же движок можно задать номером — так его передаёт список в окне
by_id = ref.ensure_inference_version(engine["id"], "b6100", path=DB)
assert by_id["id"] == version["id"]
ok("версия находится и по названию движка, и по его локальному номеру")

# Движка «TensorRT-LLM» в базе нет: он обязан завестись сам, версия без
# движка не существует
made = ref.ensure_inference_version("TensorRT-LLM", "0.12.0", path=DB)
assert made["inference_display"] == "TensorRT-LLM"
assert "TensorRT-LLM" in [item["name"] for item in ref.inferences(DB)]
ok("незнакомый движок заводится вместе со своей версией")

# Одинаковые версии у разных движков — не дубль: «b6100» у llama.cpp
# и «b6100» у чего-то другого это разные вещи
other = ref.ensure_inference_version("vLLM", "b6100", path=DB)
assert other["id"] != version["id"]
ok("одинаковая строка версии у двух движков живёт двумя записями")

for empty in ("", "   ", None):
    try:
        ref.ensure_model(empty, path=DB)
    except ValueError:
        pass
    else:
        fail(f"пустое название обязано отказывать: {empty!r}")
ok("пустое название в справочник не пускается")


print()
print("Словарь справочников для окна")

everything = ref.all_references(DB)
assert set(everything) == {"models", "base_models", "inference_types",
                           "inference_versions", "gpu_models"}, everything.keys()
ok("ключи словаря те же, что у портального ApiDataManager")

assert [item["name"] for item in everything["inference_types"]] \
    == sorted([item["name"] for item in everything["inference_types"]],
              key=str.lower)
ok("списки отсортированы по названию — окну сортировать нечего")


print()
print("Переименование")

renamed = ref.rename(ref.KIND_MODEL, first["id"], " Qwen3-Coder-30B-A3B ", DB)
assert renamed["name"] == "Qwen3-Coder-30B-A3B", renamed
assert renamed["id"] == first["id"], "переименование не заводит новую запись"
ok(f"модель переименована: «{renamed['name']}»")

version_renamed = ref.rename(ref.KIND_VERSION, version["id"], "b6120", DB)
assert version_renamed["version"] == "b6120", version_renamed
assert version_renamed["inference_display"] == "llama.cpp"
ok("у версии правится строка версии, а не название движка")

# Занятое название обязано уходить понятным отказом, а не следом sqlite
ref.ensure_model("Qwen3-VL-8B", path=DB)
taken = next(item for item in ref.models(DB) if item["name"] == "Qwen3-VL-8B")
try:
    ref.rename(ref.KIND_MODEL, taken["id"], "Qwen3-Coder-30B-A3B", DB)
except ValueError:
    ok("переименование в уже занятое название отказывает по-человечески")
else:
    fail("два одинаковых названия в одном справочнике недопустимы")

try:
    ref.rename(ref.KIND_MODEL, 99999, "Никого", DB)
except KeyError:
    ok("переименование несуществующей записи отказывает")
else:
    fail("несуществующую запись переименовывать нечем")


print()
print("Удаление и каскад")

ref.ensure_inference_version("TensorRT-LLM", "0.13.0", path=DB)
doomed = next(item for item in ref.inferences(DB)
              if item["name"] == "TensorRT-LLM")
before = [item for item in ref.inference_versions(DB)
          if item["inference"] == doomed["id"]]
assert len(before) == 2, before

assert ref.delete(ref.KIND_INFERENCE, doomed["id"], DB) is True
after = [item for item in ref.inference_versions(DB)
         if item["inference"] == doomed["id"]]
assert after == [], after
ok("удаление движка каскадом унесло обе его версии — висячих ссылок нет")

assert ref.delete(ref.KIND_INFERENCE, doomed["id"], DB) is False
ok("удаление того, чего нет, возвращает False, а не падает")


print()
print("Что ещё не уехало на портал")

waiting = ref.pending(DB)
assert set(waiting) == set(ref.all_references(DB)), waiting.keys()
assert all(item["portal_id"] is None
           for items in waiting.values() for item in items)
ok(f"к отправке готовы все записи: моделей {len(waiting['models'])}, "
   f"движков {len(waiting['inference_types'])}, "
   f"версий {len(waiting['inference_versions'])}, "
   f"карт {len(waiting['gpu_models'])}")

sent = next(item for item in ref.models(DB) if item["name"] == "Qwen3-VL-8B")
ref.mark_synced(ref.KIND_MODEL, sent["id"], 77, DB)
assert next(item for item in ref.models(DB)
            if item["id"] == sent["id"])["portal_id"] == 77
assert sent["id"] != 77, "локальный номер и портальный — разные величины"
ok("отправленная модель помнит свой номер на портале: №77")

waiting = ref.pending(DB)
assert sent["id"] not in [item["id"] for item in waiting["models"]]
ok("отправленная запись из списка на отправку ушла")

# Отметить отправку нечему — это предупреждение в журнал, а не падение:
# список у окна мог устареть
ref.mark_synced(ref.KIND_MODEL, 99999, 1, DB)
ok("отметка отправки несуществующей записи не роняет приложение")


print()
print("Слияние с тем, что отдал портал")

# Три случая в одном ответе портала: знакомая запись, незнакомая
# и уже связанная
local_only = ref.ensure_gpu_model("NVIDIA RTX 5090", path=DB)
assert local_only["portal_id"] is None

PORTAL = {
    "models": [
        # знакомая: локально есть, номера портала нет — обязан проставиться
        {"id": 11, "name": "Qwen3-Coder-30B-A3B"},
        # незнакомая: локально нет — обязана завестись уже с номером
        {"id": 12, "name": "gpt-oss-120b"},
        # уже связанная: локально лежит под №77, чужая нумерация её не трогает
        {"id": 99, "name": "Qwen3-VL-8B"},
    ],
    "inference_types": [{"id": 1, "name": "llama.cpp"}],
    "inference_versions": [
        {"id": 501, "inference": 1, "version": "b6120",
         "inference_display": "llama.cpp"},
    ],
    "gpu_models": [{"id": 21, "name": "NVIDIA RTX 5090"}],
}

counters = ref.merge_portal(PORTAL, DB)
assert counters["added"] == 1, counters
assert counters["linked"] == 4, counters
ok(f"слияние посчитано: добавлено {counters['added']}, "
   f"связано {counters['linked']}")

by_name = {item["name"]: item for item in ref.models(DB)}
assert by_name["Qwen3-Coder-30B-A3B"]["portal_id"] == 11
ok("знакомой записи проставлен номер портала, дубля не завелось")

assert "gpt-oss-120b" in by_name
assert by_name["gpt-oss-120b"]["portal_id"] == 12
assert by_name["gpt-oss-120b"]["id"] != 12
ok("незнакомая запись завелась локально со своим id и номером портала")

assert by_name["Qwen3-VL-8B"]["portal_id"] == 77, by_name["Qwen3-VL-8B"]
ok("запись, уже связанную с порталом, чужая нумерация не переписала")

merged_version = next(item for item in ref.inference_versions(DB)
                      if item["version"] == "b6120")
assert merged_version["portal_id"] == 501
assert merged_version["inference_display"] == "llama.cpp"
ok("версия сведена через портальный номер своего движка")

# Повторное слияние того же ответа обязано быть пустым: всё уже связано
assert ref.merge_portal(PORTAL, DB) == {"added": 0, "linked": 0}
ok("повторное слияние ничего не меняет — портал не плодит дублей локально")

# Версия без движка — единственное, что портал прислать не может, но
# защита нужна: пропустить такую запись безопаснее, чем завести сироту
assert ref.merge_portal({"inference_versions": [
    {"id": 777, "version": "неизвестно"}]}, DB) == {"added": 0, "linked": 0}
ok("версия без движка с портала пропускается, а не заводится сиротой")


print()
print("Базовая модель у сборок")

BASE_DB = TEMP / "base-models.db"

# Три записи справочника — одни веса. Ради этого случая всё и заводилось:
# витрина показывала бы три строки одной модели
built = [ref.ensure_model(name, base_model="Qwen3.6-27B", path=BASE_DB)
         for name in ("unsloth/Qwen3.6-27B-NVFP4", "nvidia/Qwen3.6-27B-NVFP4",
                      "g0chu/Qwen3.6-27B-NVFP4-gguf")]
bases = ref.base_models(BASE_DB)
assert len(bases) == 1, bases
assert {item["base_model"] for item in built} == {"Qwen3.6-27B"}, built
assert len({item["base_model_id"] for item in built}) == 1
ok("три сборки заведены на одну базовую модель, заведённую по названию")

# Сборка без базовой — обычное состояние: движок сообщает имя сборки, а решает
# человек. Из списка она выпасть не имеет права, соединение внешнее
alone = ref.ensure_model("Qwen3.8-Flash-Next", path=BASE_DB)
assert alone["base_model_id"] is None and alone["base_model"] is None, alone
assert len(ref.models(BASE_DB)) == 4, ref.models(BASE_DB)
ok("сборка без базовой модели остаётся в списке, а не пропадает из него")

# Базовая проставляется только пустому полю — как и номер портала
again = ref.ensure_model("unsloth/Qwen3.6-27B-NVFP4",
                         base_model="Qwen3.5-9B", path=BASE_DB)
assert again["base_model"] == "Qwen3.6-27B", again
ok("ensure_model не переписывает уже заполненную базовую модель")

# А человек переписывает: явной сменой, из вкладки «Справочники»
other = ref.ensure_base_model("Qwen3.5-9B", path=BASE_DB)
moved = ref.set_base_model(built[0]["id"], other["id"], BASE_DB)
assert moved["base_model"] == "Qwen3.5-9B", moved
back = ref.set_base_model(built[0]["id"], built[0]["base_model_id"], BASE_DB)
assert back["base_model"] == "Qwen3.6-27B", back
ok("set_base_model меняет базовую и снимает связь — это решение человека")

dropped = ref.set_base_model(alone["id"], None, BASE_DB)
assert dropped["base_model_id"] is None, dropped
ok("связь снимается тем же вызовом, с None вместо номера")

try:
    ref.set_base_model(99999, other["id"], BASE_DB)
except KeyError:
    ok("смена базовой у несуществующей сборки отказывает")
else:
    fail("сборки с таким номером нет — менять нечего")

# Удаление базовой модели уносит связь, но не сами сборки: на них ссылаются
# прогоны, и исчезнуть вместе с базовой они не имеют права
assert ref.delete(ref.KIND_BASE_MODEL, other["id"], BASE_DB) is True
survivors = ref.models(BASE_DB)
assert len(survivors) == 4, survivors
assert all(item["base_model"] != "Qwen3.5-9B" for item in survivors), survivors
ok("удаление базовой обнуляет ссылку, а сборки остаются на месте")

# На портал модель уезжает вместе с номером своей базовой — локальный туда
# попасть не должен, это чужая нумерация
ref.mark_synced(ref.KIND_BASE_MODEL, built[0]["base_model_id"], 501, BASE_DB)
waiting = ref.pending(BASE_DB)
assert "base_models" in waiting, waiting.keys()
model_row = next(item for item in waiting["models"]
                 if item["name"] == "nvidia/Qwen3.6-27B-NVFP4")
assert model_row["base_model_portal_id"] == 501, model_row
assert model_row["base_model_id"] != 501, model_row
ok("к отправке модель идёт с портальным номером базовой, а не с локальным")

# Слияние: базовая приезжает с портала первой, сборка связывается по её
# портальному номеру — имя базовой там мог поправить владелец
FRESH = TEMP / "merge-base.db"
ref.ensure_model("unsloth/Qwen3.8-27B-NVFP4", path=FRESH)
merged = ref.merge_portal({
    "base_models": [{"id": 900, "name": "Qwen3.8-27B"}],
    "models": [{"id": 901, "name": "unsloth/Qwen3.8-27B-NVFP4", "base_model": 900}],
}, FRESH)
linked = ref.models(FRESH)[0]
assert linked["base_model"] == "Qwen3.8-27B", linked
assert linked["base_model_portal_id"] == 900, linked
assert merged["added"] == 1, merged
ok("сборка с портала связана с базовой по её портальному номеру")

# Базовая, которой локально нет вовсе, связать сборку не может — но и ронять
# слияние не должна: остальные записи важнее
quiet = ref.merge_portal({
    "models": [{"id": 902, "name": "Кто-то ещё", "base_model": 999}],
}, FRESH)
orphan = next(item for item in ref.models(FRESH) if item["name"] == "Кто-то ещё")
assert orphan["base_model_id"] is None, orphan
ok("неизвестная базовая с портала пропускается, сборка остаётся без неё")


print()
if failures:
    print(f"Проверок пройдено: {checks}, провалено: {failures}")
    shutil.rmtree(TEMP, ignore_errors=True)
    sys.exit(1)

print(f"Все проверки пройдены: {checks}")
shutil.rmtree(TEMP, ignore_errors=True)
