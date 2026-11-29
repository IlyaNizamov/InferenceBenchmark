"""
Самопроверка отчёта без движка инференса и без Qt

Отчёт строится из JSON прогона, поэтому проверить его можно целиком:
подсовываем заранее написанный результат — с лестницей контекста, точками
префилла, блоками исправности и ходами агента — и смотрим, что из него
получилось. Проверяется арифметика графиков (шкалы, приведение к первой
точке), устойчивость к дырам в данных и то, что в разметку не утекает
неэкранированный текст.

Pytest в окружении нет; скрипт запускается напрямую:

    .venv/Scripts/python.exe scripts/check_report_math.py
"""

import json
import sys
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sample_run import SAMPLE, SAMPLE_B  # noqa: E402

from core.registry import (  # noqa: E402
    METHODOLOGY_VERSION,
    METRICS_BY_KEY,
    TESTS,
    TESTS_BY_ID,
)
from report.charts import (  # noqa: E402
    BETTER_DOWN,
    BETTER_TITLES,
    BETTER_UP,
    Bar,
    Series,
    _nice_ticks,
    _Scale,
    bar_chart,
    format_number,
    format_tokens,
    line_chart,
)
from report.html import render_document, render_preview  # noqa: E402
from report.model import (  # noqa: E402
    NOTE_BAD,
    Chart,
    Note,
    Table,
    _relative_series,
    build_comparison_report,
    build_report,
    flat_metrics,
)


checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


def blocks_of(report, kind):
    """Все блоки заданного вида из всех разделов отчёта"""
    return [block for section in report.sections
            for block in section.blocks if isinstance(block, kind)]


print("Арифметика шкал")

scale = _Scale(0.0, 100.0, 0.0, 200.0)
assert abs(scale(50.0) - 100.0) < 1e-9, "линейная шкала обязана делить пополам"
ok("линейная шкала: середина диапазона попадает в середину холста")

log_scale = _Scale(1024, 131072, 0.0, 700.0, log=True)
positions = [log_scale(x) for x in (1024, 4096, 16384, 65536)]
gaps = [round(b - a, 6) for a, b in zip(positions, positions[1:])]
assert len(set(gaps)) == 1, f"учетверение длины обязано давать равные шаги: {gaps}"
ok(f"логарифмическая шкала: 1k→4k→16k→64k идут ровно по {gaps[0]:.1f} px")

flat = _Scale(5.0, 5.0, 0.0, 100.0)
assert 0.0 <= flat(5.0) <= 100.0, "единственная точка обязана попасть на холст"
ok("шкала из одной точки не делит на ноль")

ticks = _nice_ticks(0.0, 2190.0)
assert ticks[0] == 0 and ticks[-1] >= 2190.0, f"отметки не покрыли диапазон: {ticks}"
assert all(abs(t / 500 - round(t / 500)) < 1e-9 for t in ticks), \
    f"отметки обязаны быть круглыми: {ticks}"
ok(f"круглые отметки оси: {', '.join(str(int(t)) for t in ticks)}")

assert format_tokens(1024) == "1k" and format_tokens(131072) == "128k"
assert format_tokens(476) == "476"
ok("длины подписываются компактно: 1k, 128k, 476")

assert format_number(2190.0) == "2190" and format_number(0.284) == "0.284"
assert format_number(None) == "—"
ok("точность числа выбирается по величине, пустое значение даёт прочерк")


print("\nПриведение к первой точке")

curves = SAMPLE["tests"]["context_scaling"]["details"]["curves"]
relative = _relative_series(curves)
by_title = {series.title: series.points for series in relative}

decode = by_title["Генерация"]
assert abs(decode[0][1] - 1.0) < 1e-9, "первая точка обязана быть единицей"
assert abs(decode[-1][1] - 31.1 / 42.0) < 1e-9, \
    f"падение генерации посчитано неверно: {decode[-1][1]}"
ok(f"генерация: 42.0 → 31.1 ток/сек даёт долю {decode[-1][1]:.3f} от первой точки")

waiting = by_title["Ожидание первого токена"]
assert abs(waiting[-1][1] - 0.72 / 37.9) < 1e-9, \
    "у времени лучшее — меньшее, поэтому доля обязана считаться наоборот"
ok(f"ожидание первого токена перевёрнуто: 0.72 с → 37.9 с даёт "
   f"{waiting[-1][1]:.3f} былой производительности")

assert "Префилл" in by_title, "префилл обязан попасть в приведённые кривые"
assert len(by_title["Префилл"]) == 3, \
    "у первой точки лестницы отрезка нет, и её префилл в кривую не идёт"
ok("точка без префилла (первая на лестнице) в кривую не попадает")


print("\nГрафики")

svg = line_chart([Series("проба", [(1024, 0.72), (65536, 37.9)])],
                 x_log=True, x_format="tokens", x_label="длина", y_label="с")
assert svg.startswith("<svg") and svg.endswith("</svg>")
assert "viewBox" in svg and "polyline" in svg
ok("линейный график: корректный SVG с линией и viewBox")

assert line_chart([Series("пусто", [])]) == "", \
    "серия без точек обязана давать пустую строку, а не пустой график"
ok("тест без данных графика не рисует")

bars = bar_chart([Bar("медиана", 0.612, low=0.588, high=0.702)],
                 y_label="секунды", y_digits=3)
assert bars.count("<line") >= 3, "у столбика с разбросом обязаны быть усы"
ok("столбик с разбросом: медиана рисуется вместе с минимумом и максимумом")

evil = line_chart([Series('кавычки "и" <теги> & амперсанд',
                          [(1, 1.0), (2, 2.0)])])
assert "<теги>" not in evil and "&lt;теги&gt;" in evil
ok("подписи графика экранируются: разметку из данных сломать нельзя")


print("\nОтчёт целиком")

report = build_report(SAMPLE, params={"description": "проба пера"})
titles = [section.title for section in report.sections]
assert "Что мерили" == titles[0], f"первым обязан идти раздел о цели замера: {titles}"
for expected in ("Скорость генерации", "Латентность и префилл", "Кэш префикса",
                 "Длина контекста: деградация и поиск иголки",
                 "Исправность сборки", "Агентская траектория",
                 "Машина и окружение"):
    assert expected in titles, f"раздел «{expected}» потерялся: {titles}"
ok(f"разделов {len(titles)}, порядок повторяет реестр тестов")

print("\nПояснения к тестам")

# Пояснение объявлено в реестре один раз, и отчёт обязан брать именно его:
# вторая копия этих слов разошлась бы с первой на первой же правке
leads = {section.anchor: section.lead for section in report.sections}
for anchor in ("speed", "latency", "prefix-cache", "context", "quality", "agent"):
    assert leads.get(anchor), f"у раздела «{anchor}» нет пояснения"
ok(f"пояснение стоит у всех шести разделов тестов: "
   f"{min(len(leads[a]) for a in ('speed', 'latency', 'prefix-cache'))}–"
   f"{max(len(l) for l in leads.values())} знаков")

for test_id, anchor in (("prefix_cache", "prefix-cache"),
                        ("context_scaling", "context"),
                        ("quality", "quality"),
                        ("agent_trajectory", "agent")):
    spec = TESTS_BY_ID[test_id]
    expected = (getattr(spec, "explainer", "") or spec.description).strip()
    assert expected and expected in leads[anchor], \
        f"пояснение теста «{test_id}» в отчёт не доехало"
ok("текст пояснения взят из реестра дословно, второй копии в отчёте нет")

# Раздел скорости покрывает пять тестов сразу: пересказывать все пять нельзя,
# но и одним из них раздел не описать
speed_lead = leads["speed"]
covered = [spec.id for spec in TESTS
           if (getattr(spec, "explainer", "") or spec.description).strip()
           and (getattr(spec, "explainer", "") or spec.description).strip()
           in speed_lead]
assert len(covered) >= 2, f"раздел скорости пояснён одним тестом: {covered}"
assert len(speed_lead) <= 2400, f"пояснение раздела разрослось: {len(speed_lead)}"
assert len(set(covered)) == len(covered), "пояснение повторяется дважды"
ok(f"раздел скорости пояснён тестами {', '.join(covered)} — без дублей "
   f"и в {len(speed_lead)} знаков")

charts = blocks_of(report, Chart)
assert len(charts) >= 9, f"графиков всего {len(charts)}"
assert all(chart.svg.startswith("<svg") for chart in charts)
ok(f"графиков построено {len(charts)}, все с готовым SVG")

# Пометка «куда лучше» обязана быть у каждого графика: без неё соседние
# картинки читаются одинаково, хотя растущая кривая на них означает
# противоположное
without = [chart.title for chart in charts if chart.better not in (BETTER_UP,
                                                                  BETTER_DOWN)]
assert not without, f"график без пометки направления: {without}"
assert all(BETTER_TITLES[chart.better] in chart.svg for chart in charts), \
    "пометка направления обязана попасть и в картинку — её видит окно приложения"
up = sum(1 for chart in charts if chart.better == BETTER_UP)
ok(f"у всех {len(charts)} графиков указано, куда лучше: {up} «больше — лучше», "
   f"{len(charts) - up} «меньше — лучше»")

waiting = [chart for chart in charts
           if chart.title == "Время до первого токена"]
assert waiting and waiting[0].better == BETTER_DOWN, \
    "у времени ожидания «лучше» обязано быть меньшим"
speed = [chart for chart in charts if chart.title == "Скорость одного запроса"]
assert speed and speed[0].better == BETTER_UP, \
    "у скорости генерации «лучше» обязано быть большим"
ok("направление выбрано по смыслу метрики, а не по виду графика")

context_charts = [chart.title for section in report.sections
                  if section.anchor == "context"
                  for chart in section.blocks if isinstance(chart, Chart)]
assert "Деградация относительно короткого контекста" in context_charts, \
    f"сводного графика деградации нет: {context_charts}"
ok("деградация по контексту: " + ", ".join(context_charts))

# Лестница длин промпта показывает не только прямую регрессии, но и то, как
# скорость чтения входа держится от ступени к ступени: сводное число её
# усредняет, а проседание на длинном промпте видно только поступенчато
latency_blocks = [block for section in report.sections
                  if section.anchor == "latency" for block in section.blocks]
segment_chart = [block for block in latency_blocks
                 if isinstance(block, Chart)
                 and block.title == "Скорость чтения входа по ступеням"]
assert segment_chart, ("графика скорости по ступеням нет: "
                       f"{[b.title for b in latency_blocks if isinstance(b, Chart)]}")
assert segment_chart[0].better == BETTER_UP, "чтение входа: больше — лучше"
segment_points = segment_chart[0].series[0].points
assert len(segment_points) == 3,     f"ступеней со скоростью {len(segment_points)}, у нижней отрезка нет"
assert min(x for x, _ in segment_points) > 476,     "нижняя ступень лестницы на график скорости попасть не может"
ok(f"скорость по ступеням: {len(segment_points)} отрезка из четырёх точек, "
   f"{min(y for _, y in segment_points):.0f}…{max(y for _, y in segment_points):.0f} ток/сек")

steps = [block for block in latency_blocks
         if isinstance(block, Table) and block.title == "Ступени лестницы"]
assert steps, "таблицы ступеней в разделе латентности нет"
assert len(steps[0].rows) == 4, f"строк в таблице ступеней {len(steps[0].rows)}"
assert steps[0].rows[0][3].text == "—",     "у нижней ступени скорость отрезка обязана быть прочерком"
assert [cell.text for cell in steps[0].rows[0]][:2] == ["476", "0.462"],     "первая строка таблицы обязана повторять нижнюю ступень лестницы"
ok(f"таблица ступеней: {', '.join(steps[0].columns)}")

# Ступень, куда движок всё же переиспользовал KV, обязана быть видна: её TTFT
# занижен, а скорость на её отрезке — завышена
report_b = build_report(SAMPLE_B)
polluted = [block for section in report_b.sections
            if section.anchor == "latency" for block in section.blocks
            if isinstance(block, Table) and block.title == "Ступени лестницы"][0]
marked = [row for row in polluted.rows if row[4].text != "—"]
assert len(marked) == 1 and marked[0][4].color,     "попадание в кэш обязано быть помечено цветом в колонке кэша"
ok(f"ступень с кэшем помечена: {marked[0][0].text} ток., из кэша {marked[0][4].text}")

values = flat_metrics(SAMPLE)
assert values["prefill_tps"] == 2190.0 and values["context_verified"] == 65536
ok("плоские метрики собираются из тестов без участия runner")

card_titles = [card.title for card in report.cards]
assert "Генерация" in card_titles and "Префилл" in card_titles
ok("крупные цифры шапки: " + ", ".join(card_titles))

tables = blocks_of(report, Table)
ladder = [table for table in tables if table.title == "Точки лестницы"]
assert ladder and len(ladder[0].rows) == 4, "в таблице точек обязаны быть все четыре"
assert ladder[0].rows[3][4].text == "2 из 3", \
    f"вердикт по иголке потерялся: {ladder[0].rows[3][4].text}"
ok("таблица точек лестницы: 4 строки, на 64k иголка найдена 2 из 3")

hardware_rows = [row for table in tables for row in table.rows]
by_name = {row[0].text: row[1].text for row in hardware_rows if len(row) == 2}
# Профиль стоит рядом с числами: те же планки с включённым и выключенным
# разгоном — это разные по скорости машины, и по одним таймингам не понять,
# какая из них мерилась
assert by_name.get("Тайминги ОЗУ") == \
    "3200 CL16-18-18-36 (контроллер памяти, профиль XMP 1)", by_name
# Командной скорости и tRFC в SPD нет вовсе: их знает только контроллер,
# а на латентности памяти они видны не меньше первых четырёх чисел
details = by_name.get("Тайминги ОЗУ, подробности") or ""
assert "1T" in details and "tRFC 350.0 нс" in details, details
assert "42.7" in (by_name.get("Пропускная способность ОЗУ") or ""), by_name
ok("паспорт памяти в отчёте: тайминги с профилем SPD и замеренная "
   "пропускная способность")

cards = [table for table in tables if table.title == "Видеокарты"]
assert cards and "ASUSTeK" in cards[0].rows[0][1].text, cards[0].rows[0][1].text
ok("карта названа полностью, вместе с производителем платы")

modules = [table for table in tables if table.title == "Модули памяти"]
module_row = " ".join(cell.text for cell in modules[0].rows[0]) if modules else ""
assert "CL16" in module_row, module_row
assert "XMP 1" in module_row, module_row
ok("у модуля памяти показаны его собственные тайминги и включённый профиль")

notes = blocks_of(report, Note)
assert any("не запускался" in note.text for note in notes), \
    "пропущенный тест обязан объяснить, почему у него нет чисел"
ok("пропущенный тест объяснён заметкой, а не пустой строкой")


print("\nРазметка")

document = render_document(report, footer="проверка")
assert document.startswith("<!DOCTYPE html>") and document.rstrip().endswith("</html>")
assert "<svg" in document and "http" not in document.split("<body")[0].replace(
    "http-equiv", ""), "в шапке не должно быть ссылок на внешние ресурсы"
# Скрипт и оформление лежат внутри файла. Ссылка наружу — на библиотеку
# графиков или шрифт — превратила бы отчёт в пустую страницу на машине
# без интернета, а именно там его чаще всего и открывают
for external in ("src=\"http", "href=\"http", "@import", "//cdn"):
    assert external not in document, f"страница тянет наружу: {external}"
ok(f"файл отчёта: {len(document) // 1024} КБ, самодостаточный, без единой "
   "ссылки наружу")

payload = document.split('id="report-data">')[1].split("</script>")[0]
charts_data = json.loads(payload.replace("<\\/", "</"))["charts"]
assert len(charts_data) >= 9, f"данных графиков всего {len(charts_data)}"
kinds = {chart["kind"] for chart in charts_data}
assert kinds == {"line", "bar"}, f"виды графиков: {kinds}"
ladder_data = [chart for chart in charts_data
               if chart["kind"] == "line" and chart.get("xLog")]
assert ladder_data, "у лестниц длин обязана остаться логарифмическая ось"
assert any(any(item.get("labels") for item in chart["series"])
           for chart in charts_data if chart["kind"] == "line"), \
    "вердикты по иголке обязаны доехать до подписей точек"
ok(f"данные графиков в странице: {len(charts_data)} штук, "
   f"из них {len(ladder_data)} с логарифмической осью")

badges = document.count('class="better ')
assert badges == len(charts_data), \
    f"пометок направления на странице {badges}, а графиков {len(charts_data)}"
assert BETTER_TITLES[BETTER_UP] in document and BETTER_TITLES[BETTER_DOWN] in document
ok(f"у каждого графика на странице стоит пометка направления: {badges} штук")

svg_count = document.count("<svg")
assert svg_count >= len(charts_data), \
    "под каждым живым графиком обязана лежать картинка на случай, когда " \
    "скрипты выключены"
ok(f"картинок под графиками: {svg_count} — страница без скриптов остаётся "
   "читаемой")

assert "&lt;b&gt;" in document and "<b>" not in document.split("<style>")[0], \
    "ответ модели с разметкой обязан быть экранирован"
assert "</script>" not in payload, \
    "закрывающий тег внутри данных оборвал бы блок JSON посреди страницы"
ok("текст из ответов модели экранируется и разметку отчёта не ломает")

head = document.split("</header>")[0]
for fact in ("Модель", "Движок инференса", "Версия движка", "qwen3-30b",
             "llama.cpp", "b4321"):
    assert fact in head, f"в шапке отчёта нет поля «{fact}»"
ok("в шапке отчёта названы модель, движок и его версия")

# Пояснение обязано быть видно в обеих отрисовках: класс на странице
# и атрибут `style` в предпросмотре — QTextBrowser классов не понимает
assert 'class="lead"' in document and leads["quality"][:60] in document, \
    "пояснение к тесту не выведено на странице отчёта"
ok("пояснения выведены на странице отдельным абзацем")

preview = render_preview(report)
assert preview.images, "предпросмотр обязан отдать графики отдельными ресурсами"
assert all(f'src="{name}"' in preview.html for name in preview.images), \
    "каждый график обязан быть упомянут в разметке предпросмотра"
assert "<style>" not in preview.html, \
    "QTextBrowser не понимает <style>: оформление обязано идти атрибутами"
ok(f"предпросмотр: {len(preview.images)} графиков ресурсами, оформление "
   "инлайновое")

assert leads["quality"][:60] in preview.html, \
    "пояснение к тесту не доехало до предпросмотра в окне"
ok("пояснения видны и в предпросмотре QTextBrowser")


print("\nШапка прогона: квантование и происхождение полей")


def header_table(built):
    """Таблица раздела «Что мерили» — по ней и видно шапку прогона"""
    return [table for section in built.sections if section.anchor == "target"
            for table in section.blocks if isinstance(table, Table)][0]


def header_rows(built):
    """Строки этой таблицы по названию параметра"""
    return {row[0].text: row for row in header_table(built).rows}


plain_head = header_table(report)
assert plain_head.columns == ["Параметр", "Значение"], plain_head.columns
assert "Квантование" not in header_rows(report), \
    "неизвестное квантование обязано молчать, а не показывать прочерк"
ok("прогон без пометок об источнике: шапка двухколоночная, "
   "строки «Квантование» нет")

sourced = build_report(SAMPLE_B, params={"description": "вторая машина"})
sourced_head = header_table(sourced)
assert sourced_head.columns == ["Параметр", "Значение", "Откуда"], \
    sourced_head.columns
rows = header_rows(sourced)
assert rows["Квантование"][1].text == "AWQ", rows["Квантование"][1].text
assert rows["Квантование"][2].text == "замер", rows["Квантование"][2].text
assert rows["Модель"][2].text == "замер", rows["Модель"][2].text
assert rows["Версия движка"][2].text == "замер", rows["Версия движка"][2].text
assert rows["Параметры запуска"][2].text == "введено", \
    rows["Параметры запуска"][2].text
assert rows["Видеокарты"][2].text == "введено", rows["Видеокарты"][2].text
# У полей, которых движок о себе не сообщает, пометки быть не должно вовсе:
# «введено» напротив описания прогона было бы шумом
assert rows["Описание"][2].text == "", rows["Описание"][2].text
assert rows["Адрес движка"][2].text == "", rows["Адрес движка"][2].text
ok("прогон с пометками: шапка трёхколоночная, напротив снятого движком — "
   "«замер», напротив набранного руками — «введено»")

# Строка истории приносит происхождение отдельно от JSON — из колонки
# `meta_sources`; путь через `params` обязан работать так же
from_history = build_report(
    SAMPLE, params={"quantization": "Q4_K_M",
                    "meta_sources": {"model": "user", "quantization": "engine"}})
rows = header_rows(from_history)
assert header_table(from_history).columns[2] == "Откуда"
assert rows["Квантование"][1].text == "Q4_K_M"
assert rows["Квантование"][2].text == "замер" and rows["Модель"][2].text == "введено"
ok("происхождение полей из строки истории (`meta_sources`) читается наравне "
   "с `target[\"sources\"]`")

document_b = render_document(sourced, footer="проверка")
assert "Откуда" in document_b and "AWQ" in document_b
ok("колонка «Откуда» и квантование доезжают до страницы отчёта")


print("\nВерсия методики у строки истории")

# Строка истории без полного JSON знает версию методики только по колонке
# базы — она приезжает в плоских метриках. Прогон по методике 1 объявлялся
# сделанным по текущей, и предупреждение о несравнимости не появлялось
old = build_report({}, params={"model": "qwen3", "inference": "llama.cpp"},
                   metrics={"methodology_version": 1, "measure_mode": "local",
                            "seq_no_so": 55.5})
rows = header_rows(old)
assert rows["Версия методики"][1].text == "1", rows["Версия методики"][1].text
ok("версия методики читается и из плоских метрик, а не только из JSON и шапки")

assert rows["Режим замера"][1].text == "на сервере через агент", \
    rows["Режим замера"][1].text
ok("режим замера из плоских метрик тоже доехал: «на сервере через агент»")

warnings = [note.text for note in blocks_of(old, Note)]
assert any("методике версии 1" in text for text in warnings), warnings
ok("устаревшая методика объяснена заметкой: строки разных версий нельзя "
   "класть на один график")

current = build_report({}, params={"model": "qwen3"},
                       metrics={"methodology_version": METHODOLOGY_VERSION})
assert not [note for note in blocks_of(current, Note)
            if "методике версии" in note.text], \
    "у текущей методики предупреждения быть не должно"
ok("текущая версия методики предупреждения не даёт")


print("\nУстойчивость к дырам в данных")

empty = build_report({})
assert empty.sections, "даже пустой прогон обязан дать хотя бы раздел о цели"
render_document(empty)
render_preview(empty)
ok("пустой прогон не роняет отчёт")

broken = json.loads(json.dumps(SAMPLE))
broken["tests"]["context_scaling"]["details"]["curves"] = [
    {"target_tokens": 1024, "prompt_tokens": 1043, "ttft_s": None,
     "prefill_tps": None, "decode_tps": None, "elapsed_s": None, "needle": []},
]
broken["tests"]["latency"]["details"]["stats"]["prefill"]["points"] = []
partial = build_report(broken)
render_document(partial)
ok("точка без единого замера и лестница без точек не роняют отчёт")

failed = json.loads(json.dumps(SAMPLE))
failed["tests"]["latency"]["status"] = "failed"
failed["tests"]["latency"]["error"] = "движок не ответил"
failed["determinism"] = {"guaranteed": False, "notes": ["движок не принял seed"]}
failed["environment"]["environment_mismatch"] = ["слотов 4 вместо 1"]
warned = build_report(failed)
texts = " ".join(note.text for note in blocks_of(warned, Note))
assert "Детерминизм не гарантирован" in texts
assert "слотов 4 вместо 1" in texts
assert "движок не ответил" in texts
ok("отказ движка, потеря детерминизма и расхождение окружения попадают "
   "в отчёт словами")

no_json = build_report({}, params={"model": "qwen3", "inference": "vllm"},
                       metrics={"seq_no_so": 55.5})
assert "qwen3" in no_json.title and "vllm" in no_json.title
speed = [table for section in no_json.sections for table in section.blocks
         if isinstance(table, Table)]
assert any("55.50" in cell.text for table in speed for row in table.rows
           for cell in row), "метрики старой строки истории обязаны показаться"
ok("строка истории без полного JSON: отчёт строится по плоским метрикам")


print("\nСводный отчёт")

LABEL_A = "Qwen3-30B llama.cpp · 17.08"
LABEL_B = "Llama3-70B vLLM · 17.08"


def pair(first=SAMPLE, second=SAMPLE_B, **extra):
    """Два прогона сравнения в том виде, в каком их отдаёт вкладка «История»"""
    return [
        {"label": LABEL_A, "data": first, "params": {"description": "база"},
         "metrics": {}, "hardware": None},
        {"label": LABEL_B, "data": second,
         "params": {"description": "вторая машина"}, "metrics": {},
         "hardware": None, **extra},
    ]


summary = build_comparison_report(pair())
titles = [section.title for section in summary.sections]
assert summary.title == "Сравнение 2 прогонов", summary.title
for expected in ("Что сравниваем", "Ключевые метрики", "Все метрики",
                 "Лестницы длин", "Машины"):
    assert expected in titles, f"раздела «{expected}» нет: {titles}"
ok(f"сводный отчёт из двух прогонов: {', '.join(titles)}")

head = [table for section in summary.sections if section.anchor == "compare"
        for table in section.blocks if isinstance(table, Table)][0]
assert head.columns == ["Параметр", LABEL_A, LABEL_B], head.columns
marked = {row[0].text for row in head.rows if row[1].bold}
plain = {row[0].text for row in head.rows if not row[1].bold}
for name in ("Модель", "Движок инференса", "Версия движка", "Режим замера"):
    assert name in marked, f"различие в поле «{name}» не помечено: {marked}"
assert "Версия методики" in plain, \
    f"одинаковая версия методики помечена как различие: {plain}"
ok(f"в шапке помечено различающееся: {len(marked)} строк из "
   f"{len(marked) + len(plain)}, совпадающее оставлено обычным текстом")

# Прогоны, разошедшиеся одним квантованием, — самый частый повод открыть
# сравнение: без этой строки они выглядели бы совершенно одинаковыми
quant = [row for row in head.rows if row[0].text == "Квантование"]
assert quant, f"строки «Квантование» в шапке сравнения нет: " \
              f"{[row[0].text for row in head.rows]}"
assert quant[0][2].text == "AWQ", quant[0][2].text
assert quant[0][1].bold and quant[0][2].bold, \
    "различие в квантовании обязано быть помечено, как и различие в модели"
ok("разное квантование в сводном отчёте помечено различием: «—» против «AWQ»")

same_quant = build_comparison_report([
    {"label": "первый", "data": None, "params": {"quantization": "Q4_K_M"},
     "metrics": {"seq_no_so": 55.5}, "hardware": None},
    {"label": "второй", "data": None, "params": {"quantization": "Q4_K_M"},
     "metrics": {"seq_no_so": 61.2}, "hardware": None},
])
same_head = [table for section in same_quant.sections
             if section.anchor == "compare"
             for table in section.blocks if isinstance(table, Table)][0]
same_row = [row for row in same_head.rows if row[0].text == "Квантование"][0]
assert not any(cell.bold for cell in same_row[1:]), \
    "одинаковое квантование помечать различием нельзя"
ok("совпадающее квантование остаётся обычным текстом")

table = [table for section in summary.sections if section.anchor == "all-metrics"
         for table in section.blocks if isinstance(table, Table)][0]
assert table.columns[-1] == "Что это значит", table.columns
by_metric = {row[0].text: row for row in table.rows}


def metric_row(metric_key):
    """Строка таблицы по ключу метрики: подпись строки складывается из реестра"""
    spec = METRICS_BY_KEY[metric_key]
    # У двух метрик подпись начинается одинаково («TTFT, короткий промпт»
    # и «TTFT, деловой промпт»), поэтому строка ищется по подписи целиком
    return by_metric[f"{spec.title}, {spec.unit}" if spec.unit else spec.title]


def winner(metric_key):
    """Колонка, помеченная как лучшая в строке этой метрики"""
    row = metric_row(metric_key)
    marks = [index for index, cell in enumerate(row[1:-1], start=1) if cell.bold]
    return marks[0] if len(marks) == 1 else marks


# Больше — лучше: генерация быстрее у первого прогона
assert winner("gen_tps") == 1, f"лучшая генерация выбрана неверно: {winner('gen_tps')}"
# Меньше — лучше: первый токен приходит быстрее у второго
assert winner("ttft_prompt") == 2, \
    f"у времени ожидания лучшим обязано быть меньшее: {winner('ttft_prompt')}"
assert winner("throughput_no_so") == 2 and winner("prefill_tps") == 2
ok("лучшее в строке выбрано с учётом lower_is_better: генерация 39.80 у "
   "первого, TTFT 0.441 и префилл 3480 у второго")

context_row = metric_row("context_verified")
assert context_row[2].text == "—", \
    f"метрики, которой у прогона нет, обязан быть прочерк: {context_row[2].text}"
assert not context_row[1].bold, \
    "единственное значение подсвечивать не за что: сравнивать его не с чем"
ok("метрика, которой нет у второго прогона, даёт прочерк и не объявляется "
   "победителем")

status_row = metric_row("prefix_cache_status")
assert not any(cell.bold for cell in status_row[1:-1]), \
    "текстовую метрику числом не сравнивают"
ok("текстовая метрика показана без выбора победителя")

cards = {card.title: card for card in summary.cards}
assert "Генерация" in cards and LABEL_A in cards["Генерация"].note
assert LABEL_B in cards["Первый токен"].note
assert "%" in cards["Генерация"].note or "раза" in cards["Генерация"].note, \
    cards["Генерация"].note
ok("карточки называют победителя и его отрыв: " + cards["Первый токен"].note)

bars = [chart for section in summary.sections if section.anchor == "key-metrics"
        for chart in section.blocks if isinstance(chart, Chart)]
labels = {bar.title for chart in bars for bar in chart.bars}
assert labels == {LABEL_A, LABEL_B}, labels
ttft_chart = [chart for chart in bars if chart.title == "Первый токен"][0]
assert ttft_chart.better == BETTER_DOWN, "у времени ожидания «лучше» — меньше"
assert all(chart.bars for chart in bars), \
    "метрика без единого значения графика получать не должна"
ok(f"столбиков по ключевым метрикам: {len(bars)} графиков, подписи столбиков — "
   "прогоны")

lines = [chart for section in summary.sections if section.anchor == "ladders"
         for chart in section.blocks if isinstance(chart, Chart)]
prefill_chart = [chart for chart in lines
                 if chart.title == "Лестница длин промпта"][0]
assert len(prefill_chart.series) == 2, "лестница префилла есть у обоих прогонов"
assert {item.title for item in prefill_chart.series} == {LABEL_A, LABEL_B}
colors = [item.color for item in prefill_chart.series]
assert all(colors) and len(set(colors)) == 2, f"цвета серий совпали: {colors}"
ok(f"лестницы наложены в одних осях: {len(lines)} графиков, серия на прогон, "
   "цвет закреплён за прогоном")


versions = json.loads(json.dumps(SAMPLE_B))
versions["methodology_version"] = 1
mixed = build_comparison_report(pair(second=versions))
notes = [note for note in blocks_of(mixed, Note) if note.kind == NOTE_BAD]
assert any("разным версиям методики" in note.text for note in notes), \
    [note.text for note in blocks_of(mixed, Note)]
ok("разные версии методики: сравнение помечено заметкой о том, что числа "
   "посчитаны по разным формулам")


print("\nСводный отчёт на разреженных данных")

flat = build_comparison_report([
    {"label": "строка истории", "data": None,
     "params": {"model": "qwen3", "inference": "vllm"},
     "metrics": {"seq_no_so": 55.5, "ttft_prompt": 0.9}, "hardware": None},
    {"label": "вторая строка", "data": None,
     "params": {"model": "qwen3", "inference": "llama.cpp"},
     "metrics": {"seq_no_so": 61.2, "ttft_prompt": 0.4}, "hardware": None},
])
flat_table = [table for section in flat.sections
              if section.anchor == "all-metrics"
              for table in section.blocks if isinstance(table, Table)][0]
assert len(flat_table.rows) == 2, \
    f"строк должно быть ровно две — по числу известных метрик: {len(flat_table.rows)}"
assert not any(section.anchor == "ladders" for section in flat.sections), \
    "подробностей нет ни у кого — раздела лестниц быть не должно"
render_document(flat)
render_preview(flat)
ok("прогоны без полного JSON: сводный отчёт строится по плоским метрикам, "
   "раздел лестниц не появляется")

hollow = build_comparison_report([
    {"label": "", "data": None, "params": {}, "metrics": {}, "hardware": None},
    {"label": "второй", "data": SAMPLE, "params": {}, "metrics": {},
     "hardware": None},
    {},
])
assert hollow.title == "Сравнение 3 прогонов", hollow.title
assert hollow.subtitle.startswith("Прогон 1"), hollow.subtitle
render_document(hollow)
render_preview(hollow)
ok("пустой прогон и прогон без подписи сводный отчёт не роняют")


print("\nРазметка сводного отчёта")

page = render_document(summary, footer="сравнение")
assert page.startswith("<!DOCTYPE html>") and page.rstrip().endswith("</html>")
for external in ('src="http', 'href="http', "@import", "//cdn"):
    assert external not in page, f"страница тянет наружу: {external}"
ok(f"страница сравнения: {len(page) // 1024} КБ, без единой ссылки наружу")

assert "Квантование" in page and "AWQ" in page, \
    "строка квантования до страницы сравнения не доехала"
ok("квантование прогонов видно и на самой странице сравнения")

payload = page.split('id="report-data">')[1].split("</script>")[0]
specs = json.loads(payload.replace("<\\/", "</"))["charts"]
assert specs and {spec["kind"] for spec in specs} == {"line", "bar"}, \
    {spec["kind"] for spec in specs}
runs_on_charts = {item["title"] for spec in specs if spec["kind"] == "line"
                  for item in spec["series"]}
assert runs_on_charts == {LABEL_A, LABEL_B}, runs_on_charts
ok(f"данные графиков разбираются обратно в JSON: {len(specs)} штук, кривые "
   "подписаны прогонами")

assert page.count('class="better ') == len(specs), \
    "у каждого графика сравнения обязана быть пометка направления"
assert LABEL_A in page and LABEL_B in page
ok("подписи прогонов и пометки «куда лучше» доехали до страницы")


print(f"\nВсе проверки пройдены: {checks}")
