"""
Самопроверка теста деградации по длине контекста без движка инференса

Проверяется всё, что можно проверить арифметикой: сборка стога заданной
длины, попадание иголки в целевую глубину, нормализация и разбор ответа,
обрезка лестницы по прочитанному потолку и остановка лестницы на первой
упавшей точке. Живой движок для этого не нужен — запросы подменяются
заглушкой, отвечающей по заранее заданному сценарию.

Pytest в окружении нет и ставить его ради двух десятков проверок незачем —
скрипт запускается напрямую:

    .venv/Scripts/python.exe scripts/check_context_math.py
"""

import sys
import time
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.context_scaling import (  # noqa: E402
    CONTEXT_SHARE,
    ContextPoint,
    ContextScalingTester,
    clip_ladder,
    estimate_point_seconds,
    extend_ladder,
    segment_prefill_tps,
)
from core.engine_info import _positive_int, root_url  # noqa: E402
from core.haystack import (  # noqa: E402
    NEEDLE,
    NEEDLE_CODE,
    NEEDLE_DEPTHS,
    build_haystack,
    build_paragraph,
    needle_found,
    normalize,
)
from core.prefill import anti_cache_marker  # noqa: E402
from core.streaming import StreamResult  # noqa: E402


checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


print("Сборка стога")

stack = build_haystack(4096, 0.5, marker=anti_cache_marker("проверка", 1, 1))
assert stack.prompt.startswith(anti_cache_marker("проверка", 1, 1)), \
    "анти-кэш-маркер обязан стоять в самом начале промпта"
assert stack.prompt.count(NEEDLE_CODE) == 1, "иголка обязана быть ровно одна"
assert stack.paragraphs > 10, f"абзацев всего {stack.paragraphs}"
ok(f"стог на 4096 ток.: {stack.paragraphs} абзацев, оценка "
   f"{stack.estimated_tokens} ток., иголка одна, маркер первый")

# Оценка длины по символам приблизительна по построению, но систематически
# промахиваться в разы она не должна: на этом держится обрезка по потолку
for target in (1024, 4096, 16384, 65536, 131072):
    built = build_haystack(target, 0.5)
    error = abs(built.estimated_tokens - target) / target
    assert error < 0.05, f"на {target} ток. оценка дала {built.estimated_tokens}"
ok("длина стога держится в пределах 5% от заказанной на всей лестнице")

again = build_haystack(4096, 0.5, marker=anti_cache_marker("проверка", 1, 1))
assert again.prompt == stack.prompt, "тот же прогон обязан дать тот же промпт"
other = build_haystack(4096, 0.5, marker=anti_cache_marker("проверка", 1, 2))
assert other.prompt != stack.prompt, "разные повторы обязаны дать разные промпты"
ok("промпт воспроизводим по run_id и различается между повторами")

assert build_paragraph(7) == build_paragraph(7), "абзац обязан быть воспроизводим"
assert build_paragraph(7) != build_paragraph(8), "абзацы обязаны различаться номером"
ok("абзацы стога пронумерованы и воспроизводимы")


print("Глубина иголки по токенам")

worst = 0.0
for target in (1024, 4096, 16384, 65536, 131072):
    for depth in NEEDLE_DEPTHS:
        built = build_haystack(target, depth, marker="[маркер] ")
        worst = max(worst, built.depth_error)
        assert built.depth_error < 0.03, (
            f"на {target} ток. глубина {depth} дала {built.actual_depth:.3f}")
        head = built.prompt.index(NEEDLE)
        # Доля по символам не обязана совпасть с долей по токенам, но грубо
        # разъехаться они не могут: текст стога однородный
        assert abs(head / len(built.prompt) - built.actual_depth) < 0.05, \
            "позиция иголки в тексте разошлась с посчитанной долей токенов"
ok(f"иголка попадает в целевую глубину, худший промах {worst:.3f} доли")

shallow = build_haystack(16384, 0.1)
deep = build_haystack(16384, 0.9)
assert shallow.needle_after < deep.needle_after, \
    "на большей глубине иголка обязана стоять позже"
assert shallow.actual_depth < deep.actual_depth
ok("глубина 10% ставит иголку раньше, чем 90%")


print("Нормализация и проверка ответа")

assert needle_found("4821-KX"), "точный ответ обязан засчитываться"
assert needle_found("  код: 4821-kx  "), "регистр и пробелы значения не имеют"
assert needle_found("Код доступа — «4821 – KX»."), \
    "типографские кавычки и тире вокруг кода не должны мешать"
assert needle_found("Ответ: 4821-KX, склад №7"), "код внутри фразы засчитывается"
assert not needle_found("Не могу найти такой код в тексте."), \
    "отказ модели не должен засчитываться"
assert not needle_found("4821-KY"), "другой код засчитываться не должен"
assert not needle_found(""), "пустой ответ засчитываться не должен"
assert not needle_found(None), "отсутствие ответа не должно ронять проверку"
ok("вердикт по иголке машинный: код назван или нет")

assert normalize(" «Ответ» — 4821 - KX ") == '"ОТВЕТ"-4821-KX', normalize(" «Ответ» — 4821 - KX ")
ok(f"нормализация приводит кавычки, тире и пробелы: {normalize('«a» — b')!r}")


print("Лестница длин")

assert extend_ladder((1024, 4096), context_limit=0) == (1024, 4096), \
    "без известного потолка лестница идёт как есть"
assert clip_ladder((1024, 4096, 16384, 65536, 131072)) == \
    (1024, 4096, 16384, 65536, 131072), "без потолка ничего не обрезается"

# Потолок проверенного llama.cpp: 0.9 × 262144 = 235929, удвоение до 262144
# не помещается, и лестница остаётся базовой
assert clip_ladder((1024, 4096, 16384, 65536, 131072), context_limit=262144) == \
    (1024, 4096, 16384, 65536, 131072), "на 262144 ток. помещается вся базовая лестница"
ok("на потолке 262144 ток. лестница остаётся базовой")

assert clip_ladder((1024, 4096, 16384, 65536, 131072), context_limit=32768) == \
    (1024, 4096, 16384), "0.9 × 32768 = 29491, точка 65536 не помещается"
assert 65536 > 32768 * CONTEXT_SHARE and 16384 < 32768 * CONTEXT_SHARE, \
    "граница проходит именно по доле потолка, а не по самому потолку"
ok("точки выше 0.9 потолка отбрасываются: под ответ нужно место")

assert clip_ladder((1024, 4096), context_limit=1024) == (921,), \
    "в крошечный контекст не влезает даже нижняя точка"
ok("контекст меньше нижней точки даёт одну точку по самому потолку")

assert clip_ladder((1024, 4096, 16384, 65536, 131072), context_limit=1048576)[-1] == 524288, \
    "лестница обязана достраиваться удвоением, пока хватает контекста"
ok("на контексте в миллион токенов лестница достраивается удвоением до 524288")


print("Скорость префилла на отрезке между точками")


def _pt(tokens, ttft):
    """Точка лестницы, от которой нужны только длина и время"""
    return ContextPoint(target_tokens=tokens, prompt_tokens=tokens, probes=[], ttft=ttft)


# (N₂ − N₁) / (t₂ − t₁): 16384 − 4096 токенов за 8.9 − 2.9 секунды
assert abs(segment_prefill_tps(_pt(4096, 2.9), _pt(16384, 8.9)) - 2048.0) < 1.0, \
    segment_prefill_tps(_pt(4096, 2.9), _pt(16384, 8.9))
ok("разность соседних точек даёт 2048 ток/сек на отрезке 4096 → 16384 ток.")

# Главное свойство формулы: постоянная составляющая сокращается, поэтому
# сдвиг обеих точек на одну и ту же величину результат не меняет
shifted = segment_prefill_tps(_pt(4096, 2.9 + 0.7), _pt(16384, 8.9 + 0.7))
assert abs(shifted - 2048.0) < 1.0, shifted
ok("сдвиг обеих точек на постоянные накладные результат не меняет")

# Данные живого llama.cpp: поточечная формула давала горб 1309 → 2007 → 1297,
# отрезки показывают монотонную деградацию
live = [_pt(988, 1.2), _pt(3861, 2.6), _pt(15360, 8.1),
        _pt(61523, 36.5), _pt(123838, 95.9)]
rates = [segment_prefill_tps(a, b) for a, b in zip(live, live[1:])]
assert [round(r) for r in rates] == [2052, 2091, 1625, 1049], rates
assert rates[0] / rates[-1] > 1.9, "падение на длинном контексте обязано быть видно"
ok(f"на замере живого движка отрезки дают {[round(r) for r in rates]} ток/сек")

assert segment_prefill_tps(_pt(4096, 2.9), _pt(4096, 8.9)) is None, \
    "точки одной длины отрезка не задают"
assert segment_prefill_tps(_pt(4096, 8.9), _pt(16384, 2.9)) is None, \
    "время не выросло с длиной — отрезок ничего не мерит"
assert segment_prefill_tps(_pt(4096, None), _pt(16384, 8.9)) is None, \
    "без времени на одной из точек считать нечего"
ok("на противоречивых парах точек метрика пустая, а не выдуманная")

assert estimate_point_seconds(4096, [], overhead_s=0.9, prefill_tps=2000.0) is not None
assert estimate_point_seconds(4096, [], overhead_s=None, prefill_tps=None) is None, \
    "оценивать время не по чему — точка идёт без проверки бюджета"
ok("оценка времени точки строится по префиллу, пока нет пройденных точек")


print("Прогон лестницы на заглушке движка")


class FakeClient:
    """Движок-заглушка: отвечает по сценарию, заданному длиной промпта"""

    base_url = "http://фиктивный-движок/v1"

    def __init__(self, fail_from=None, network_from=None, tps=2000.0,
                 seconds_per_token=0.0):
        self.fail_from = fail_from
        self.network_from = network_from
        self.tps = tps
        # Заглушка отвечает мгновенно, и бюджет времени на ней не проверить:
        # оценка остатка строится по реально потраченному времени. Для той
        # одной проверки запрос притормаживается пропорционально длине
        self.seconds_per_token = seconds_per_token
        self.calls = []

    def chat(self, messages, options, label=""):
        prompt = messages[0]["content"]
        # Длина в токенах оценивается так же, как её оценивает сборщик стога:
        # заглушке важно лишь, чтобы числа росли с длиной промпта
        tokens = max(1, round(len(prompt) / 2.9))
        self.calls.append((tokens, options.max_tokens, prompt[:40]))
        if self.seconds_per_token:
            time.sleep(tokens * self.seconds_per_token)

        if self.network_from and tokens >= self.network_from:
            return StreamResult(total=1.0, error="ConnectionError: обрыв",
                                network_error=True)
        if self.fail_from and tokens >= self.fail_from:
            return StreamResult(total=1.0, error="HTTPError: 400 context overflow")

        # Скорость падает с длиной контекста — ровно то, что тест обязан
        # увидеть: без деградации отношение первой точки к последней даст
        # единицу и проверять будет нечего
        prefill = self.tps / (1 + tokens / 20000)
        decode = 50.0 / (1 + tokens / 40000)
        ttft = 0.9 + tokens / prefill
        return StreamResult(
            total=ttft + options.max_tokens / decode,
            ttft=ttft,
            prompt_tokens=tokens,
            completion_tokens=options.max_tokens,
            chunks=options.max_tokens,
            text=NEEDLE_CODE,
        )

    def close(self):
        pass


ladder = (1024, 4096, 16384)

client = FakeClient()
tester = ContextScalingTester("", "", client=client)
result = tester.run("прогон", ladder=ladder, context_limit=262144,
                    context_source="/props", overhead_s=0.9, prefill_tps=2000.0)
assert len(result.points) == 3, f"пройдено точек {len(result.points)}"
assert result.available and not result.stopped_reason, result.stopped_reason
assert all(p.all_found for p in result.points), "заглушка отвечает кодом на всё"
assert result.context_verified == result.points[-1].prompt_tokens, \
    "подтверждённый контекст — наибольшая длина с иголкой на всех глубинах"
# Четыре запроса на точку: три глубины иголки плюс отдельное декодирование
assert len(client.calls) == 12, f"запросов {len(client.calls)}"
assert {call[1] for call in client.calls} == {64, 100}, \
    "потолки ответа: 64 токена на иголку, 100 на декодирование"
ok(f"полная лестница: 3 точки по 4 запроса, подтверждено "
   f"{result.context_verified} ток.")

markers = [call[2] for call in client.calls]
assert len(set(markers)) == len(markers), \
    "анти-кэш-маркер обязан быть уникальным в каждом запросе точки, включая декодирование"
ok("все двенадцать запросов ушли с разными анти-кэш-маркерами")

assert result.prefill_falloff is not None and result.prefill_falloff > 1.0, \
    f"префилл обязан падать с длиной: {result.prefill_falloff}"
ok(f"падение префилла посчитано: {result.prefill_falloff:.2f}x, "
   f"генерации — {result.decode_falloff:.2f}x")

repeat = ContextScalingTester("", "", client=FakeClient()).run(
    "прогон", ladder=ladder, context_limit=262144, overhead_s=0.9)
assert [p.prompt_tokens for p in repeat.points] == \
    [p.prompt_tokens for p in result.points], "тот же run_id — те же длины точек"
assert [p.all_found for p in repeat.points] == [p.all_found for p in result.points], \
    "тот же run_id — те же вердикты по иголке"
ok("повторный прогон с тем же run_id дал те же длины и вердикты")


print("Остановка на первой упавшей точке")

failing = FakeClient(fail_from=3000)
stopped = ContextScalingTester("", "", client=failing).run(
    "прогон", ladder=ladder, context_limit=262144, overhead_s=0.9)
assert len(stopped.points) == 1, f"пройдено точек {len(stopped.points)}"
assert "ошибкой" in stopped.stopped_reason, stopped.stopped_reason
assert stopped.available, "движок ответил отказом, а не умер — остальные тесты поедут"
# Четыре запроса первой точки плюс один упавший на второй: дальше не пробовали
assert len(failing.calls) == 5, f"запросов {len(failing.calls)}"
ok(f"отказ движка обрывает лестницу после первой точки: {stopped.stopped_reason}")

dropped = FakeClient(network_from=3000)
lost = ContextScalingTester("", "", client=dropped).run(
    "прогон", ladder=ladder, context_limit=262144, overhead_s=0.9)
assert len(lost.points) == 1 and not lost.available, \
    "обрыв связи обязан пометить результат недоступным"
assert lost.error, "причина обрыва обязана дойти до результата"
ok(f"обрыв связи помечает результат недоступным: {lost.stopped_reason}")


print("Бюджет времени")

tight = FakeClient()
cut = ContextScalingTester("", "", client=tight).run(
    "прогон", ladder=ladder, context_limit=262144,
    overhead_s=0.9, prefill_tps=2000.0, budget_s=1.0)
assert not cut.points and "бюджет" in cut.stopped_reason, cut.stopped_reason
assert not tight.calls, "точка, не влезающая в бюджет, не должна уходить в движок"
ok(f"заниженный бюджет обрывает лестницу до первого запроса: {cut.stopped_reason}")

# Префилл заглушке не сообщаем: без него первая точка идёт без проверки
# бюджета, а дальше оценка строится уже по реально потраченному времени
partial = FakeClient(seconds_per_token=1 / 50000)
half = ContextScalingTester("", "", client=partial).run(
    "прогон", ladder=ladder, context_limit=262144,
    overhead_s=0.9, budget_s=0.25)
assert 0 < len(half.points) < 3, f"пройдено точек {len(half.points)}"
assert "бюджет" in half.stopped_reason, half.stopped_reason
assert half.available, "остановка по бюджету — не отказ движка"
ok(f"результат по пройденным точкам отдаётся: {len(half.points)} из 3, "
   f"подтверждено {half.context_verified} ток.")


print("Чтение потолка контекста")

assert root_url("http://сервер:8000/v1") == "http://сервер:8000"
assert root_url("http://сервер:8000/v1/") == "http://сервер:8000"
assert root_url("http://сервер:11434") == "http://сервер:11434"
ok("суффикс /v1 срезается: /props живёт рядом с ним, а не внутри")

assert _positive_int(262144) == 262144
assert _positive_int("262144") == 262144
assert _positive_int(0) is None and _positive_int(-1) is None
assert _positive_int(True) is None, "bool не должен превращаться в контекст на токен"
assert _positive_int(None) is None and _positive_int("много") is None
ok("разбор числа отсекает ноль, отрицательные, bool и мусор")


print()
print(f"Все проверки пройдены: {checks}")
