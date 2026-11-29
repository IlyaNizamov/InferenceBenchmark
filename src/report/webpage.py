"""
Страница отчёта: один HTML-файл, который рисует графики скриптом

Отличие от картинки в окне приложения — интерактивность. Точку лестницы
на статичном SVG приходится угадывать глазом по сетке; здесь она называет
себя сама при наведении, серию можно погасить щелчком по легенде, а ось
длин — переключить с логарифмической на линейную и обратно. На лестнице
контекста это не украшение: разница между 32k и 64k читается только так.

Файл при этом остаётся самодостаточным. Ни одной ссылки наружу: скрипт,
оформление и данные лежат внутри страницы, графики рисуются в SVG браузером,
шрифты берутся системные. Отчёт открывается на машине без интернета,
переживает пересылку почтой и не превращается в пустой лист, если скрипты
запрещены — под каждым контейнером графика лежит тот же самый SVG, который
показывает окно приложения, и скрипт лишь заменяет его на живой.

Данные графиков едут в страницу отдельным блоком JSON. Это не дубль разметки:
из тех же чисел строятся и подписи в тултипах, и таблицы рядом — расходиться
им негде.
"""

import json
from typing import Dict, List, Optional

from report.charts import (
    BETTER_TITLES,
    BETTER_UP,
    STYLE_DASHED,
    THEME_DARK,
    THEME_LIGHT,
    Theme,
    escape,
)
from report.model import (
    NOTE_BAD,
    NOTE_GOOD,
    NOTE_INFO,
    NOTE_WARN,
    Card,
    Chart,
    Note,
    Report,
    Section,
    Table,
)


# Цвет полосы у заметки по её виду
NOTE_COLORS = {
    NOTE_INFO: "info",
    NOTE_GOOD: "good",
    NOTE_WARN: "warn",
    NOTE_BAD: "bad",
}


# --- Данные для скрипта ------------------------------------------------------


def _chart_spec(chart: Chart) -> Optional[Dict]:
    """Один график машинным видом: то, из чего скрипт нарисует его заново"""
    if chart.kind == "line":
        series = []
        for item in chart.series:
            series.append({
                "title": item.title,
                "points": [[float(x), float(y)] for x, y in item.points],
                "color": item.color,
                "dashed": item.style == STYLE_DASHED,
                "labels": list(item.labels) if item.labels else None,
            })
        if not series:
            return None
        return {
            "kind": "line",
            "xLabel": chart.x_label,
            "yLabel": chart.y_label,
            "xLog": bool(chart.x_log),
            "xFormat": chart.x_format or "number",
            "yDigits": chart.y_digits,
            "better": chart.better,
            "series": series,
        }

    if chart.kind == "bar":
        bars = []
        for bar in chart.bars:
            if bar.value is None:
                continue
            bars.append({
                "title": bar.title,
                "value": float(bar.value),
                "low": None if bar.low is None else float(bar.low),
                "high": None if bar.high is None else float(bar.high),
                "color": bar.color,
                "note": bar.note,
            })
        if not bars:
            return None
        return {
            "kind": "bar",
            "yLabel": chart.y_label,
            "yDigits": chart.y_digits,
            "better": chart.better,
            "bars": bars,
        }

    return None


def _payload(specs: List[Dict]) -> str:
    """
    Блок данных внутри страницы

    Закрывающий тег внутри строки данных оборвал бы `<script>` посреди JSON —
    это и есть тот самый способ сломать страницу текстом из ответа модели.
    """
    text = json.dumps({"charts": specs}, ensure_ascii=False)
    return text.replace("</", "<\\/")


# --- Разметка ----------------------------------------------------------------


def _table_html(table: Table) -> str:
    parts = []
    if table.title:
        parts.append(f"<h3>{escape(table.title)}</h3>")
    parts.append('<div class="scroll"><table class="sortable">')
    if table.widths and len(table.widths) == len(table.columns):
        parts.append("<colgroup>" + "".join(
            f'<col style="width:{width}%">' for width in table.widths)
            + "</colgroup>")
    parts.append("<thead><tr>" + "".join(
        f'<th tabindex="0" title="Щелчок сортирует по этой колонке">'
        f'{escape(column)}</th>' for column in table.columns) + "</tr></thead>")
    parts.append("<tbody>")
    for row in table.rows:
        cells = []
        for cell in row:
            styles = []
            classes = []
            if cell.color:
                styles.append(f"color:{cell.color}")
            if cell.bold:
                styles.append("font-weight:600")
            if cell.numeric:
                classes.append("num")
            style = f' style="{";".join(styles)}"' if styles else ""
            klass = f' class="{" ".join(classes)}"' if classes else ""
            cells.append(f"<td{klass}{style}>{escape(cell.text)}</td>")
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts.append("</tbody></table></div>")
    if table.note:
        parts.append(f'<p class="note">{escape(table.note)}</p>')
    return "".join(parts)


def _chart_html(chart: Chart, index: Optional[int]) -> str:
    """
    Контейнер графика: сначала SVG, потом — если скрипт жив — живой график

    SVG внутри контейнера не запасной вариант «на всякий случай», а то, что
    увидит человек с выключенными скриптами и принтер: печать рисует ровно
    его. Скрипт заменяет содержимое контейнера, а не дополняет его.
    """
    slot = f' data-chart="{index}"' if index is not None else ""
    parts = [f'<figure class="chart"{slot}>']
    # Пометка направления стоит у заголовка, а не только внутри картинки:
    # живой график рисуется скриптом заново, и подпись из SVG до него
    # не доезжает
    mark = BETTER_TITLES.get(chart.better, "")
    badge = ""
    if mark:
        kind = "up" if chart.better == BETTER_UP else "down"
        badge = f'<span class="better {kind}">{escape(mark)}</span>'
    if chart.title:
        parts.append(f'<div class="chart-head"><h3>{escape(chart.title)}</h3>'
                     f"{badge}</div>")
    elif badge:
        parts.append(f'<div class="chart-head">{badge}</div>')
    parts.append(f'<div class="chart-body">{chart.svg}</div>')
    if chart.note:
        parts.append(f"<figcaption>{escape(chart.note)}</figcaption>")
    parts.append("</figure>")
    return "".join(parts)


def _note_html(note: Note) -> str:
    kind = NOTE_COLORS.get(note.kind, NOTE_COLORS[NOTE_INFO])
    return f'<p class="callout {kind}">{escape(note.text)}</p>'


def _section_html(section: Section, specs: List[Dict]) -> str:
    anchor = escape(section.anchor or section.title)
    parts = [f'<section id="{anchor}"><h2>{escape(section.title)}</h2>']
    if section.lead:
        parts.append(f'<p class="lead">{escape(section.lead)}</p>')
    for block in section.blocks:
        if isinstance(block, Table):
            parts.append(_table_html(block))
        elif isinstance(block, Chart):
            spec = _chart_spec(block)
            index = None
            if spec is not None:
                index = len(specs)
                specs.append(spec)
            parts.append(_chart_html(block, index))
        elif isinstance(block, Note):
            parts.append(_note_html(block))
    parts.append("</section>")
    return "".join(parts)


def _cards_html(cards: List[Card]) -> str:
    if not cards:
        return ""
    items = []
    for card in cards:
        items.append(
            '<div class="card">'
            f'<div class="card-title">{escape(card.title)}</div>'
            f'<div class="card-value">{escape(card.value)}'
            f'<span class="card-unit">{escape(card.unit)}</span></div>'
            f'<div class="card-note">{escape(card.note)}</div>'
            "</div>"
        )
    return '<div class="cards">' + "".join(items) + "</div>"


def _facts_html(report: Report) -> str:
    """
    Шапка: модель, движок и его версия

    Три поля, по которым отчёт опознаётся и сравнивается с другим. Версия
    движка стоит рядом с названием не для полноты: между двумя выпусками
    одного движка скорость меняется в разы, и отчёт без неё сравнивать
    не с чем.
    """
    facts = [
        ("Модель", report.model),
        ("Движок инференса", report.engine),
        ("Версия движка", report.engine_version),
    ]
    items = [
        '<div class="fact">'
        f'<span class="fact-title">{escape(title)}</span>'
        f'<span class="fact-value">{escape(value)}</span></div>'
        for title, value in facts if str(value).strip()
    ]
    return '<div class="facts">' + "".join(items) + "</div>" if items else ""


def _theme_vars(theme: Theme, panel_alt: str) -> str:
    """Цвета темы переменными CSS: палитра у страницы и у SVG одна"""
    series = "".join(
        f"--c{index + 1}: {color};" for index, color in enumerate(theme.palette))
    return (f"--bg: {theme.background}; --panel: {theme.panel}; "
            f"--panel-alt: {panel_alt}; --grid: {theme.grid}; "
            f"--axis: {theme.axis}; --text: {theme.text}; "
            f"--muted: {theme.muted}; {series}")


def render_page(report: Report, *, footer: str = "") -> str:
    """
    Отчёт целиком: HTML-файл с живыми графиками

    Args:
        footer: строка внизу страницы — обычно версия приложения

    Returns:
        разметку страницы; ни одного обращения наружу она не делает
    """
    specs: List[Dict] = []
    body = "".join(_section_html(section, specs) for section in report.sections)

    toc = "".join(
        f'<a href="#{escape(section.anchor or section.title)}">'
        f"{escape(section.title)}</a>"
        for section in report.sections
    )

    tail = []
    if report.run_id:
        tail.append(f"Идентификатор прогона: {escape(report.run_id)} — по нему "
                    "замер воспроизводится байт в байт")
    if footer:
        tail.append(escape(footer))

    default_theme = "light" if report.theme is THEME_LIGHT else "dark"

    return (
        "<!DOCTYPE html>\n"
        f'<html lang="ru" data-theme="{default_theme}"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(report.title)}</title>"
        f"<style>{_STYLES}</style></head><body>"
        '<header class="page-head"><div class="head-row">'
        f"<div><h1>{escape(report.title)}</h1>"
        f'<p class="subtitle">{escape(report.subtitle)}</p></div>'
        '<div class="tools">'
        '<button type="button" id="theme-toggle" class="tool" '
        'title="Тёмная или светлая тема">Светлая тема</button>'
        '<button type="button" id="print-report" class="tool" '
        'title="Печать или сохранение в PDF">Печать</button>'
        "</div></div>"
        f"{_facts_html(report)}"
        "</header>"
        '<div class="layout">'
        f'<nav class="toc" aria-label="Разделы отчёта">{toc}</nav>'
        f'<main>{_cards_html(report.cards)}{body}'
        f'<footer>{" · ".join(tail)}</footer></main>'
        "</div>"
        f'<script type="application/json" id="report-data">{_payload(specs)}</script>'
        f"<script>{_SCRIPT}</script>"
        "</body></html>"
    )


# --- Оформление --------------------------------------------------------------

_STYLES = """
* { box-sizing: border-box; }
:root {
""" + _theme_vars(THEME_DARK, "#2b2d3a") + """
    --shadow: 0 1px 2px rgba(0,0,0,.35);
}
:root[data-theme="light"] {
""" + _theme_vars(THEME_LIGHT, "#eceef4") + """
    --shadow: 0 1px 2px rgba(15,23,42,.12);
}
html { scroll-behavior: smooth; }
body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: "Segoe UI", "Noto Sans", system-ui, sans-serif;
    font-size: 15px; line-height: 1.55;
}
a { color: var(--c2); }
.page-head {
    padding: 26px 28px 18px; border-bottom: 1px solid var(--grid);
    background: var(--panel);
}
.head-row { display: flex; gap: 20px; align-items: flex-start;
            justify-content: space-between; flex-wrap: wrap; }
h1 { font-size: 26px; margin: 0 0 4px; letter-spacing: -.01em; }
.subtitle { color: var(--muted); margin: 0; }
.tools { display: flex; gap: 8px; }
.tool {
    background: var(--panel-alt); color: var(--text); border: 1px solid var(--grid);
    border-radius: 8px; padding: 7px 13px; font: inherit; font-size: 13px;
    cursor: pointer;
}
.tool:hover { border-color: var(--axis); }
.facts { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }
.fact {
    background: var(--panel-alt); border: 1px solid var(--grid);
    border-radius: 9px; padding: 8px 14px; min-width: 150px;
}
.fact-title { display: block; color: var(--muted); font-size: 11px;
              text-transform: uppercase; letter-spacing: .05em; }
.fact-value { font-size: 16px; font-weight: 600; word-break: break-word; }
.layout { display: flex; align-items: flex-start; gap: 28px;
          max-width: 1440px; margin: 0 auto; padding: 24px 28px 72px; }
.toc {
    position: sticky; top: 18px; flex: 0 0 226px; display: flex;
    flex-direction: column; gap: 2px; padding: 12px; border-radius: 12px;
    background: var(--panel); border: 1px solid var(--grid);
}
.toc a { color: var(--muted); text-decoration: none; font-size: 13px;
         padding: 6px 10px; border-radius: 7px; }
.toc a:hover { background: var(--panel-alt); color: var(--text); }
.toc a.active { background: var(--panel-alt); color: var(--text);
                box-shadow: inset 2px 0 0 var(--c1); }
main { flex: 1 1 auto; min-width: 0; max-width: 1080px; }
h2 { font-size: 21px; margin: 40px 0 6px; padding-bottom: 6px;
     border-bottom: 1px solid var(--grid); scroll-margin-top: 16px; }
section:first-of-type h2 { margin-top: 8px; }
h3 { font-size: 14px; margin: 22px 0 8px; color: var(--muted);
     font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }
.lead { color: var(--muted); margin: 4px 0 16px; }
.cards { display: flex; flex-wrap: wrap; gap: 12px; margin: 0 0 8px; }
.card { flex: 1 1 168px; background: var(--panel); border: 1px solid var(--grid);
        border-radius: 11px; padding: 14px 16px; box-shadow: var(--shadow); }
.card-title { color: var(--muted); font-size: 11px; text-transform: uppercase;
              letter-spacing: .05em; }
.card-value { font-size: 27px; font-weight: 600; margin-top: 2px;
              font-variant-numeric: tabular-nums; }
.card-unit { font-size: 13px; color: var(--muted); margin-left: 6px;
             font-weight: 400; }
.card-note { color: var(--muted); font-size: 12px; }
.scroll { overflow-x: auto; border-radius: 10px; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 4px;
        font-size: 14px; background: var(--panel); }
th, td { text-align: left; padding: 8px 11px;
         border-bottom: 1px solid var(--grid); vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 11px; cursor: pointer;
     text-transform: uppercase; letter-spacing: .04em; position: sticky;
     top: 0; background: var(--panel-alt); user-select: none; white-space: nowrap; }
th:hover { color: var(--text); }
th.sorted-asc::after { content: " ↑"; }
th.sorted-desc::after { content: " ↓"; }
td.num { text-align: right; font-variant-numeric: tabular-nums;
         white-space: nowrap; }
tbody tr:hover { background: var(--panel-alt); }
.chart { margin: 18px 0 8px; background: var(--panel); border-radius: 12px;
         border: 1px solid var(--grid); padding: 14px 16px 10px; }
.chart h3 { margin: 0; }
.chart-head { display: flex; align-items: baseline; gap: 12px;
              flex-wrap: wrap; margin-bottom: 8px; }
/* Куда на графике «хорошо». Соседние картинки в отчёте выглядят одинаково,
   а растущая кривая на них означает противоположное */
.better { font-size: 11.5px; letter-spacing: .02em; padding: 2px 8px;
          border-radius: 999px; white-space: nowrap;
          border: 1px solid var(--grid); color: var(--muted); }
.better.up { color: var(--c1); }
.better.down { color: var(--c2); }
.chart svg { max-width: 100%; height: auto; display: block; }
.chart-body { position: relative; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 14px; margin: 2px 0 8px; }
.legend button { display: inline-flex; align-items: center; gap: 7px;
                 background: none; border: 0; padding: 2px 0; cursor: pointer;
                 color: var(--muted); font: inherit; font-size: 12.5px; }
.legend button:hover { color: var(--text); }
.legend button[aria-pressed="false"] { opacity: .42; text-decoration: line-through; }
.legend .swatch { width: 16px; height: 3px; border-radius: 2px; }
.chart-tools { display: flex; gap: 8px; justify-content: flex-end;
               margin-top: 4px; }
.chart-tools button { background: none; border: 1px solid var(--grid);
                      color: var(--muted); border-radius: 6px; padding: 3px 9px;
                      font: inherit; font-size: 11.5px; cursor: pointer; }
.chart-tools button:hover { color: var(--text); border-color: var(--axis); }
figcaption, .note { color: var(--muted); font-size: 13px; margin: 8px 0 0;
                    max-width: 820px; }
.callout { background: var(--panel); border-left: 4px solid var(--axis);
           border-radius: 0 9px 9px 0; padding: 10px 14px; margin: 14px 0;
           max-width: 900px; }
.callout.info { border-left-color: var(--c2); }
.callout.good { border-left-color: var(--c1); }
.callout.warn { border-left-color: var(--c3); }
.callout.bad { border-left-color: var(--c7); }
footer { margin-top: 48px; padding-top: 12px; border-top: 1px solid var(--grid);
         color: var(--axis); font-size: 12px; }
.tip {
    position: fixed; z-index: 10; pointer-events: none; opacity: 0;
    transition: opacity .08s linear; background: var(--panel-alt);
    border: 1px solid var(--grid); border-radius: 9px; padding: 8px 11px;
    font-size: 12.5px; box-shadow: 0 6px 20px rgba(0,0,0,.35); max-width: 320px;
}
.tip b { font-weight: 600; }
.tip .row { display: flex; align-items: center; gap: 7px; white-space: nowrap; }
.tip .dot { width: 9px; height: 9px; border-radius: 50%; flex: 0 0 auto; }
@media (max-width: 900px) {
    .layout { flex-direction: column; padding: 18px 16px 56px; }
    .toc { position: static; flex: 1 1 auto; width: 100%;
           flex-direction: row; flex-wrap: wrap; }
    .page-head { padding: 20px 16px 14px; }
}
@media print {
    .toc, .tools, .chart-tools, .tip { display: none !important; }
    .layout { display: block; padding: 0; }
    body { font-size: 12px; }
    .chart, table, .card { break-inside: avoid; }
    h2 { break-after: avoid; }
}
"""


# --- Скрипт ------------------------------------------------------------------
#
# Ниже — весь клиентский код страницы. Он написан руками по той же причине,
# по которой руками нарисован SVG: библиотека графиков либо тянется с чужого
# сервера, либо весит больше самого отчёта. Здесь ни одной зависимости,
# и файл остаётся вещью в себе.

_SCRIPT = r"""
(function () {
  "use strict";

  var node = document.getElementById("report-data");
  var DATA = node ? JSON.parse(node.textContent) : { charts: [] };
  var PAD = { left: 66, right: 22, top: 14, bottom: 46 };
  var root = document.documentElement;

  // --- Цвета ---------------------------------------------------------------
  // Палитра живёт в переменных CSS: при смене темы графики перерисовываются
  // теми же цветами, что и страница вокруг них

  function cssVar(name) {
    return getComputedStyle(root).getPropertyValue(name).trim();
  }

  function palette() {
    var colors = [];
    for (var i = 1; i <= 7; i++) {
      var value = cssVar("--c" + i);
      if (value) colors.push(value);
    }
    return colors.length ? colors : ["#50fa7b"];
  }

  // --- Числа ---------------------------------------------------------------

  function fmtNumber(value, digits) {
    if (value === null || value === undefined || isNaN(value)) return "—";
    if (digits !== null && digits !== undefined) return value.toFixed(digits);
    var size = Math.abs(value);
    if (size >= 100) return value.toFixed(0);
    if (size >= 10) return value.toFixed(1);
    if (size >= 1) return value.toFixed(2);
    return value.toFixed(3);
  }

  function fmtTokens(value) {
    var number = Math.round(value);
    if (number >= 1024 && number % 1024 === 0) return (number / 1024) + "k";
    if (number >= 10000) return (number / 1000).toFixed(0) + "k";
    if (number >= 1000) return (number / 1000).toFixed(1) + "k";
    return String(number);
  }

  function fmtX(value, format) {
    if (format === "tokens") return fmtTokens(value);
    if (format === "index") return String(Math.round(value));
    return fmtNumber(value, null);
  }

  // Круглые отметки оси: шаг из 1, 2, 2.5 и 5 на степень десятки. Диапазон
  // округляется наружу — отметки обязаны накрывать данные, иначе верхняя
  // точка уедет за край холста
  function niceTicks(low, high, count) {
    if (high <= low) return [low];
    var rough = (high - low) / Math.max(1, count || 5);
    var power = Math.pow(10, Math.floor(Math.log(rough) / Math.LN10));
    var factors = [1, 2, 2.5, 5, 10];
    var step = power * 10;
    for (var i = 0; i < factors.length; i++) {
      if (rough <= factors[i] * power) { step = factors[i] * power; break; }
    }
    var start = Math.floor(low / step) * step;
    var end = Math.ceil(high / step) * step;
    var ticks = [];
    for (var t = 0; t <= Math.round((end - start) / step); t++) {
      ticks.push(Number((start + t * step).toPrecision(12)));
    }
    return ticks;
  }

  // --- SVG -----------------------------------------------------------------

  function el(name, attrs, text) {
    var node = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (var key in attrs) {
      if (attrs[key] === null || attrs[key] === undefined) continue;
      node.setAttribute(key, attrs[key]);
    }
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function scale(low, high, from, to, log) {
    var useLog = log && low > 0 && high > 0;
    var a = useLog ? Math.log(low) / Math.LN10 : low;
    var b = useLog ? Math.log(high) / Math.LN10 : high;
    if (b <= a) { a -= 0.5; b += 0.5; }
    return function (value) {
      var position = useLog && value > 0 ? Math.log(value) / Math.LN10 : value;
      return from + ((position - a) / (b - a)) * (to - from);
    };
  }

  // --- Подсказка -----------------------------------------------------------

  var tip = document.createElement("div");
  tip.className = "tip";
  document.body.appendChild(tip);

  function showTip(html, x, y) {
    tip.innerHTML = html;
    tip.style.opacity = "1";
    var box = tip.getBoundingClientRect();
    var left = x + 16;
    var top = y - box.height - 12;
    if (left + box.width > window.innerWidth - 8) left = x - box.width - 16;
    if (top < 8) top = y + 18;
    tip.style.left = Math.max(8, left) + "px";
    tip.style.top = top + "px";
  }

  function hideTip() { tip.style.opacity = "0"; }

  // --- Линейный график -----------------------------------------------------

  function drawLine(spec, host, state) {
    var colors = palette();
    var visible = [];
    spec.series.forEach(function (item, index) {
      if (!state.hidden[index] && item.points.length) {
        visible.push({ item: item, color: item.color || colors[index % colors.length] });
      }
    });

    var width = Math.max(320, host.clientWidth || 720);
    var height = Math.max(240, Math.min(380, Math.round(width * 0.46)));
    var svg = el("svg", {
      viewBox: "0 0 " + width + " " + height, width: "100%", height: height,
      role: "img"
    });

    if (!visible.length) {
      svg.appendChild(el("text", {
        x: width / 2, y: height / 2, "text-anchor": "middle",
        fill: cssVar("--muted"), "font-size": 13
      }, "все кривые скрыты"));
      host.appendChild(svg);
      return;
    }

    var xs = [], ys = [];
    visible.forEach(function (entry) {
      entry.item.points.forEach(function (point) {
        xs.push(point[0]); ys.push(point[1]);
      });
    });
    var yLow = Math.min.apply(null, ys) >= 0 ? 0 : Math.min.apply(null, ys);
    var yHigh = Math.max.apply(null, ys);
    if (yHigh <= yLow) yHigh = yLow + 1;

    var ticks = niceTicks(yLow, yHigh, 5);
    var plotRight = width - PAD.right;
    var plotBottom = height - PAD.bottom;
    var sx = scale(Math.min.apply(null, xs), Math.max.apply(null, xs),
                   PAD.left, plotRight, state.log);
    var sy = scale(Math.min.apply(null, ticks), Math.max.apply(null, ticks),
                   plotBottom, PAD.top, false);

    ticks.forEach(function (tick) {
      var y = sy(tick);
      svg.appendChild(el("line", {
        x1: PAD.left, y1: y, x2: plotRight, y2: y,
        stroke: cssVar("--grid"), "stroke-width": 1
      }));
      svg.appendChild(el("text", {
        x: PAD.left - 9, y: y + 4, fill: cssVar("--muted"),
        "font-size": 11.5, "text-anchor": "end"
      }, fmtNumber(tick, spec.yDigits)));
    });

    // Отметки оси X стоят в самих точках замера: мерили именно эти длины,
    // и подпись обязана называть их, а не круглые доли шкалы
    var unique = [];
    xs.forEach(function (x) { if (unique.indexOf(x) < 0) unique.push(x); });
    unique.sort(function (a, b) { return a - b; });
    var stride = Math.ceil(unique.length / 10);
    unique.forEach(function (x, index) {
      if (index % stride !== 0 && index !== unique.length - 1) return;
      var position = sx(x);
      svg.appendChild(el("line", {
        x1: position, y1: plotBottom, x2: position, y2: plotBottom + 5,
        stroke: cssVar("--axis"), "stroke-width": 1
      }));
      svg.appendChild(el("text", {
        x: position, y: plotBottom + 19, fill: cssVar("--muted"),
        "font-size": 11.5, "text-anchor": "middle"
      }, fmtX(x, spec.xFormat)));
    });

    svg.appendChild(el("line", {
      x1: PAD.left, y1: plotBottom, x2: plotRight, y2: plotBottom,
      stroke: cssVar("--axis"), "stroke-width": 1
    }));

    if (spec.xLabel) {
      svg.appendChild(el("text", {
        x: (PAD.left + plotRight) / 2, y: height - 10, fill: cssVar("--muted"),
        "font-size": 12, "text-anchor": "middle"
      }, spec.xLabel));
    }
    if (spec.yLabel) {
      svg.appendChild(el("text", {
        x: 14, y: (PAD.top + plotBottom) / 2, fill: cssVar("--muted"),
        "font-size": 12, "text-anchor": "middle",
        transform: "rotate(-90 14 " + ((PAD.top + plotBottom) / 2) + ")"
      }, spec.yLabel));
    }

    var hover = el("line", {
      x1: 0, y1: PAD.top, x2: 0, y2: plotBottom, stroke: cssVar("--axis"),
      "stroke-width": 1, "stroke-dasharray": "4 4", opacity: 0
    });
    svg.appendChild(hover);

    visible.forEach(function (entry) {
      var points = entry.item.points.slice().sort(function (a, b) {
        return a[0] - b[0];
      });
      var path = points.map(function (point) {
        return sx(point[0]).toFixed(1) + "," + sy(point[1]).toFixed(1);
      }).join(" ");
      svg.appendChild(el("polyline", {
        points: path, fill: "none", stroke: entry.color, "stroke-width": 2.4,
        "stroke-linejoin": "round", "stroke-linecap": "round",
        "stroke-dasharray": entry.item.dashed ? "7 5" : null
      }));
      if (!entry.item.dashed) {
        points.forEach(function (point) {
          svg.appendChild(el("circle", {
            cx: sx(point[0]), cy: sy(point[1]), r: 3.4, fill: entry.color
          }));
        });
      }
      // Подписи у точек — это вердикт по иголке и отметка вызванного
      // инструмента: без них график молчит о том, что важнее скорости
      if (entry.item.labels && entry.item.points.length <= 9) {
        entry.item.points.forEach(function (point, index) {
          var label = entry.item.labels[index];
          if (!label) return;
          // У крайних точек подпись прижимается к своему краю: по центру
          // она наполовину уезжает за холст и обрезается
          var x = sx(point[0]);
          var anchor = x > plotRight - 40 ? "end"
                     : (x < PAD.left + 40 ? "start" : "middle");
          svg.appendChild(el("text", {
            x: x, y: sy(point[1]) - 11, fill: cssVar("--muted"),
            "font-size": 10.5, "text-anchor": anchor
          }, label));
        });
      }
    });

    var markers = el("g", {});
    svg.appendChild(markers);

    svg.addEventListener("mousemove", function (event) {
      var box = svg.getBoundingClientRect();
      var ratio = width / box.width;
      var mouse = (event.clientX - box.left) * ratio;
      var best = null, bestDistance = Infinity;
      unique.forEach(function (x) {
        var distance = Math.abs(sx(x) - mouse);
        if (distance < bestDistance) { bestDistance = distance; best = x; }
      });
      // Порога «курсор близко к точке» здесь нет намеренно: точки лестницы
      // стоят редко, и между двумя соседними подсказка пропадала бы совсем.
      // Показывается ближайшая по X, пока курсор внутри области рисования
      if (best === null || mouse < PAD.left - 24 || mouse > plotRight + 24) {
        hideTip();
        hover.setAttribute("opacity", 0);
        return;
      }

      while (markers.firstChild) markers.removeChild(markers.firstChild);
      var rows = ['<b>' + fmtX(best, spec.xFormat) +
                  (spec.xFormat === "tokens" ? " ток." : "") + '</b>'];
      visible.forEach(function (entry) {
        entry.item.points.forEach(function (point, index) {
          if (point[0] !== best) return;
          markers.appendChild(el("circle", {
            cx: sx(point[0]), cy: sy(point[1]), r: 5.5, fill: entry.color,
            stroke: cssVar("--bg"), "stroke-width": 2
          }));
          var label = entry.item.labels && entry.item.labels[index];
          rows.push('<div class="row"><span class="dot" style="background:' +
                    entry.color + '"></span>' + escapeHtml(entry.item.title) +
                    (label ? " · " + escapeHtml(label) : "") + ": <b>" +
                    fmtNumber(point[1], spec.yDigits) + "</b></div>");
        });
      });
      hover.setAttribute("x1", sx(best));
      hover.setAttribute("x2", sx(best));
      hover.setAttribute("opacity", 1);
      showTip(rows.join(""), event.clientX, event.clientY);
    });

    svg.addEventListener("mouseleave", function () {
      hideTip();
      hover.setAttribute("opacity", 0);
      while (markers.firstChild) markers.removeChild(markers.firstChild);
    });

    host.appendChild(svg);
  }

  // --- Столбики ------------------------------------------------------------
  //
  // Полосы лежат горизонтально, а подпись стоит над полосой: названия замеров
  // здесь длинные («Последовательный без SO»), и под вертикальным столбиком
  // они либо наезжают друг на друга, либо обрезаются

  function drawBars(spec, host, state) {
    var colors = palette();
    var width = Math.max(320, host.clientWidth || 720);
    var rowHeight = 48;
    var top = 12;
    // Под осью две строки: отметки и единица измерения. Одной строкой они
    // наезжают друг на друга — единица садится поверх последней отметки
    var bottom = 46;
    var height = top + spec.bars.length * rowHeight + bottom;
    // Справа остаётся место под значение, подписанное за концом полосы
    var right = width - 58;
    var left = 12;

    var maximum = 0;
    spec.bars.forEach(function (bar) {
      maximum = Math.max(maximum, bar.value, bar.high === null ? 0 : bar.high);
    });
    if (maximum <= 0) maximum = 1;
    var ticks = niceTicks(0, maximum, 4);
    var sx = scale(0, Math.max.apply(null, ticks), left, right, false);

    var svg = el("svg", {
      viewBox: "0 0 " + width + " " + height, width: "100%", height: height,
      role: "img"
    });

    ticks.forEach(function (tick, index) {
      var x = sx(tick);
      svg.appendChild(el("line", {
        x1: x, y1: top, x2: x, y2: height - bottom + 6,
        stroke: cssVar("--grid"), "stroke-width": 1
      }));
      // Крайние отметки прижимаются к своему краю: подпись по центру
      // вылезает за холст и обрезается
      var anchor = index === 0 ? "start"
                 : (index === ticks.length - 1 ? "end" : "middle");
      svg.appendChild(el("text", {
        x: x, y: height - bottom + 22, fill: cssVar("--muted"),
        "font-size": 11.5, "text-anchor": anchor
      }, fmtNumber(tick, spec.yDigits)));
    });
    if (spec.yLabel) {
      svg.appendChild(el("text", {
        x: left, y: height - 8, fill: cssVar("--muted"), "font-size": 12,
        "text-anchor": "start"
      }, spec.yLabel));
    }

    spec.bars.forEach(function (bar, index) {
      var color = bar.color || colors[index % colors.length];
      var y = top + index * rowHeight;
      var barY = y + 20;
      var barWidth = Math.max(1, sx(bar.value) - left);

      svg.appendChild(el("text", {
        x: left, y: y + 13, fill: cssVar("--text"), "font-size": 12.5
      }, bar.title));

      var rect = el("rect", {
        x: left, y: barY, width: barWidth, height: 15, rx: 4, fill: color,
        opacity: state.active === index ? 1 : 0.88
      });
      svg.appendChild(rect);

      // Усы — минимум и максимум серии. Столбик без них выглядит точным
      // числом, хотя за ним стоит разброс в разы
      if (bar.low !== null && bar.high !== null && bar.high > bar.low) {
        var middle = barY + 7.5;
        svg.appendChild(el("line", {
          x1: sx(bar.low), y1: middle, x2: sx(bar.high), y2: middle,
          stroke: cssVar("--text"), "stroke-width": 1.4, opacity: 0.75
        }));
        [bar.low, bar.high].forEach(function (edge) {
          svg.appendChild(el("line", {
            x1: sx(edge), y1: middle - 5, x2: sx(edge), y2: middle + 5,
            stroke: cssVar("--text"), "stroke-width": 1.4, opacity: 0.75
          }));
        });
      }

      // Значение стоит за концом полосы, а если у столбика есть усы — за
      // концом усов: иначе цифра ложится прямо на них и не читается
      var tail = Math.max(sx(bar.value),
                          bar.high === null ? 0 : sx(bar.high));
      svg.appendChild(el("text", {
        x: tail + 8, y: barY + 12.5,
        fill: cssVar("--text"), "font-size": 12.5, "font-weight": 600,
        "text-anchor": "start"
      }, fmtNumber(bar.value, spec.yDigits)));

      var zone = el("rect", {
        x: 0, y: y, width: width, height: rowHeight, fill: "transparent"
      });
      zone.addEventListener("mousemove", function (event) {
        var rows = ["<b>" + escapeHtml(bar.title) + "</b>",
                    '<div class="row"><span class="dot" style="background:' +
                    color + '"></span>' + fmtNumber(bar.value, spec.yDigits) +
                    " " + escapeHtml(spec.yLabel || "") + "</div>"];
        if (bar.low !== null && bar.high !== null) {
          rows.push('<div class="row">разброс: ' +
                    fmtNumber(bar.low, spec.yDigits) + " … " +
                    fmtNumber(bar.high, spec.yDigits) + "</div>");
        }
        if (bar.note) rows.push('<div class="row">' + escapeHtml(bar.note) + "</div>");
        showTip(rows.join(""), event.clientX, event.clientY);
      });
      zone.addEventListener("mouseleave", hideTip);
      svg.appendChild(zone);
    });

    host.appendChild(svg);
  }

  function escapeHtml(text) {
    return String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;")
                       .replace(/>/g, "&gt;");
  }

  // --- Сборка графика ------------------------------------------------------

  function mount(figure, spec) {
    var body = figure.querySelector(".chart-body");
    if (!body) return null;
    var state = { hidden: {}, log: !!spec.xLog, active: -1 };
    var canvas = document.createElement("div");
    var legend = document.createElement("div");
    legend.className = "legend";

    if (spec.kind === "line" && spec.series.length > 1) {
      var colors = palette();
      spec.series.forEach(function (item, index) {
        var button = document.createElement("button");
        button.type = "button";
        button.setAttribute("aria-pressed", "true");
        var swatch = document.createElement("span");
        swatch.className = "swatch";
        swatch.style.background = item.color || colors[index % colors.length];
        button.appendChild(swatch);
        button.appendChild(document.createTextNode(item.title));
        button.addEventListener("click", function () {
          state.hidden[index] = !state.hidden[index];
          button.setAttribute("aria-pressed", state.hidden[index] ? "false" : "true");
          redraw();
        });
        legend.appendChild(button);
      });
    }

    var tools = document.createElement("div");
    tools.className = "chart-tools";
    if (spec.kind === "line" && spec.xLog) {
      var toggle = document.createElement("button");
      toggle.type = "button";
      toggle.textContent = "ось X: логарифм";
      toggle.title = "Лестницы растут удвоением, поэтому по умолчанию логарифм";
      toggle.addEventListener("click", function () {
        state.log = !state.log;
        toggle.textContent = state.log ? "ось X: логарифм" : "ось X: линейная";
        redraw();
      });
      tools.appendChild(toggle);
    }

    function redraw() {
      canvas.innerHTML = "";
      if (spec.kind === "bar") drawBars(spec, canvas, state);
      else drawLine(spec, canvas, state);
    }

    body.innerHTML = "";
    if (legend.childNodes.length) body.appendChild(legend);
    body.appendChild(canvas);
    if (tools.childNodes.length) body.appendChild(tools);
    redraw();
    return redraw;
  }

  var redraws = [];
  var figures = document.querySelectorAll("figure[data-chart]");
  Array.prototype.forEach.call(figures, function (figure) {
    var spec = DATA.charts[Number(figure.getAttribute("data-chart"))];
    if (!spec) return;
    var redraw = mount(figure, spec);
    if (redraw) redraws.push(redraw);
  });

  function redrawAll() { redraws.forEach(function (redraw) { redraw(); }); }

  var pending = null;
  window.addEventListener("resize", function () {
    if (pending) cancelAnimationFrame(pending);
    pending = requestAnimationFrame(redrawAll);
  });

  // --- Тема ----------------------------------------------------------------

  var themeButton = document.getElementById("theme-toggle");
  function applyTheme(name) {
    root.setAttribute("data-theme", name);
    if (themeButton) {
      themeButton.textContent = name === "dark" ? "Светлая тема" : "Тёмная тема";
    }
    redrawAll();
  }
  try {
    var saved = localStorage.getItem("benchmark-report-theme");
    if (saved) applyTheme(saved);
    else if (themeButton) applyTheme(root.getAttribute("data-theme") || "dark");
  } catch (error) {
    if (themeButton) applyTheme(root.getAttribute("data-theme") || "dark");
  }
  if (themeButton) {
    themeButton.addEventListener("click", function () {
      var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      try { localStorage.setItem("benchmark-report-theme", next); } catch (error) {}
    });
  }

  // Печать по тёмной теме съедает картридж и делает график нечитаемым,
  // поэтому на время печати страница переключается в светлую и возвращается
  // обратно сама
  var printedFrom = null;
  window.addEventListener("beforeprint", function () {
    printedFrom = root.getAttribute("data-theme");
    if (printedFrom !== "light") { root.setAttribute("data-theme", "light"); redrawAll(); }
  });
  window.addEventListener("afterprint", function () {
    if (printedFrom && printedFrom !== root.getAttribute("data-theme")) {
      root.setAttribute("data-theme", printedFrom);
      redrawAll();
    }
  });
  var printButton = document.getElementById("print-report");
  if (printButton) {
    printButton.addEventListener("click", function () { window.print(); });
  }

  // --- Оглавление ----------------------------------------------------------

  var links = {};
  Array.prototype.forEach.call(document.querySelectorAll(".toc a"), function (link) {
    links[link.getAttribute("href").slice(1)] = link;
  });
  if (window.IntersectionObserver) {
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        var link = links[entry.target.id];
        if (!link) return;
        if (entry.isIntersecting) {
          Array.prototype.forEach.call(document.querySelectorAll(".toc a"),
            function (other) { other.classList.remove("active"); });
          link.classList.add("active");
        }
      });
    }, { rootMargin: "-10% 0px -75% 0px" });
    Array.prototype.forEach.call(document.querySelectorAll("main section"),
      function (section) { observer.observe(section); });
  }

  // --- Сортировка таблиц ---------------------------------------------------

  function sortValue(cell) {
    var text = cell.textContent.replace(/\s/g, "").replace(",", ".");
    var number = parseFloat(text);
    return cell.classList.contains("num") && !isNaN(number) ? number : null;
  }

  Array.prototype.forEach.call(document.querySelectorAll("table.sortable"),
    function (table) {
      var headers = table.querySelectorAll("thead th");
      Array.prototype.forEach.call(headers, function (header, column) {
        header.addEventListener("click", function () {
          var body = table.tBodies[0];
          if (!body) return;
          var rows = Array.prototype.slice.call(body.rows);
          var descending = header.classList.contains("sorted-asc");
          rows.sort(function (a, b) {
            var left = a.cells[column], right = b.cells[column];
            if (!left || !right) return 0;
            var leftNumber = sortValue(left), rightNumber = sortValue(right);
            var result;
            if (leftNumber !== null && rightNumber !== null) {
              result = leftNumber - rightNumber;
            } else {
              result = left.textContent.localeCompare(right.textContent, "ru");
            }
            return descending ? -result : result;
          });
          rows.forEach(function (row) { body.appendChild(row); });
          Array.prototype.forEach.call(headers, function (other) {
            other.classList.remove("sorted-asc", "sorted-desc");
          });
          header.classList.add(descending ? "sorted-desc" : "sorted-asc");
        });
      });
    });
})();
"""
