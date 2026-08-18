"""
Отчёт о прогоне: из одного JSON — и страница в окне, и файл для браузера

Пакет ничего не меряет и ни на что не ходит по сети. На вход ему подаётся
результат прогона в том виде, в каком его отдаёт `RunResult.to_dict()` и в
каком он лежит в базе (колонка `raw_json`), на выходе — HTML со встроенными
SVG-графиками. Отсюда следует главное свойство: отчёт по свежему прогону и
отчёт по строке пятилетней давности строятся одним и тем же кодом.

Про Qt пакет не знает — как и `core` с `runner`. Показ отчёта в окне живёт
в `app/`, а сюда приходит только словарь.
"""

from report.charts import THEME_DARK, THEME_LIGHT, Series, bar_chart, line_chart
from report.model import Chart, Note, Report, Section, Table, build_report
from report.html import render_document, render_preview
from report.webpage import render_page

__all__ = [
    "THEME_DARK", "THEME_LIGHT", "Series", "bar_chart", "line_chart",
    "Chart", "Note", "Report", "Section", "Table", "build_report",
    "render_document", "render_preview", "render_page",
]
