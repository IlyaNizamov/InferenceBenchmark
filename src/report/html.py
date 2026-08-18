"""
Отрисовка отчёта: страница для браузера и упрощённый вид для окна

Разметки две, потому что окно приложения показывает отчёт через QTextBrowser,
а он не умеет ни сеток, ни таблиц стилей, ни — главное — скриптов. Полная
страница с живыми графиками живёт в `report.webpage`, здесь остаётся её
упрощённый двойник для предпросмотра: те же разделы, те же числа, но графики
картинками и оформление атрибутами.

Содержание у обеих отрисовок общее: они обходят одну и ту же модель из
`report.model`. Отчёт, отправленный коллеге файлом, не может отличаться
от того, что видел отправитель, — расходиться нечему.
"""

from dataclasses import dataclass, field
from typing import Dict

from report.charts import Theme, escape
from report.model import (
    NOTE_BAD,
    NOTE_GOOD,
    NOTE_INFO,
    NOTE_WARN,
    Chart,
    Note,
    Report,
    Table,
)
from report.webpage import render_page


# Цвет полосы у заметки по её виду
NOTE_COLORS = {
    NOTE_INFO: "#8be9fd",
    NOTE_GOOD: "#50fa7b",
    NOTE_WARN: "#ffb86c",
    NOTE_BAD: "#ff5555",
}


@dataclass
class Preview:
    """
    Страница для показа в окне

    SVG в Qt приходится подсовывать не текстом внутри разметки, а отдельным
    ресурсом документа — отсюда словарь картинок рядом с HTML.
    """

    html: str
    images: Dict[str, str] = field(default_factory=dict)


def render_document(report: Report, *, footer: str = "") -> str:
    """
    Отчёт целиком: один HTML-файл, который можно переслать и открыть где угодно

    Работу делает `report.webpage`: страница там рисует графики скриптом.
    Обёртка оставлена ради вызывающих — окно приложения и самопроверки просят
    отчёт у `report.html`, и знать, что разметка переехала, им незачем.

    Args:
        footer: строка внизу страницы — обычно версия приложения
    """
    return render_page(report, footer=footer)


# --- Предпросмотр в окне -----------------------------------------------------
#
# Ниже вторая разметка — под QTextBrowser. Классов и `<style>` он не понимает,
# поэтому оформление идёт атрибутом `style` у каждого элемента, а таблицы
# рисуются старыми атрибутами `cellpadding` и `width`.


def _preview_table(table: Table, theme: Theme) -> str:
    parts = []
    if table.title:
        parts.append(f'<p style="color:{theme.muted};font-weight:600;'
                     f'margin:14px 0 4px">{escape(table.title)}</p>')
    parts.append(f'<table width="100%" cellspacing="0" cellpadding="6" '
                 f'style="margin:4px 0 6px">')
    header = "".join(
        f'<th align="left" style="color:{theme.muted};font-size:12px;'
        f'border-bottom:1px solid {theme.grid}">{escape(column)}</th>'
        for column in table.columns)
    parts.append(f"<tr>{header}</tr>")
    for row in table.rows:
        cells = []
        for cell in row:
            styles = [f"border-bottom:1px solid {theme.grid}"]
            if cell.color:
                styles.append(f"color:{cell.color}")
            if cell.bold:
                styles.append("font-weight:600")
            align = ' align="right"' if cell.numeric else ""
            cells.append(f'<td{align} style="{";".join(styles)}">'
                         f"{escape(cell.text)}</td>")
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts.append("</table>")
    if table.note:
        parts.append(f'<p style="color:{theme.muted};font-size:12px;'
                     f'margin:2px 0 10px">{escape(table.note)}</p>')
    return "".join(parts)


def _preview_note(note: Note, theme: Theme) -> str:
    color = NOTE_COLORS.get(note.kind, NOTE_COLORS[NOTE_INFO])
    # Полосы слева в Qt нет, поэтому роль акцента играет цветной кружок:
    # заметку надо отличать от обычного текста с одного взгляда
    return (f'<p style="background:{theme.panel};padding:8px 10px;'
            f'margin:10px 0"><span style="color:{color}">●</span> '
            f'{escape(note.text)}</p>')


def render_preview(report: Report) -> Preview:
    """
    Та же модель отчёта, но разметкой, которую понимает QTextBrowser

    Графики отдаются отдельно: Qt рисует SVG только как ресурс документа,
    подставить его текстом внутрь страницы нельзя.
    """
    theme = report.theme
    images: Dict[str, str] = {}
    parts = [
        f'<body style="background:{theme.background};color:{theme.text}">',
        f'<h2 style="margin:0">{escape(report.title)}</h2>',
        f'<p style="color:{theme.muted};margin:2px 0 12px">'
        f"{escape(report.subtitle)}</p>",
    ]

    if report.cards:
        cells = "".join(
            f'<td style="background:{theme.panel};padding:8px 12px">'
            f'<span style="color:{theme.muted};font-size:11px">'
            f"{escape(card.title)}</span><br>"
            f'<span style="font-size:20px;font-weight:600">{escape(card.value)}</span>'
            f'<span style="color:{theme.muted};font-size:12px"> {escape(card.unit)}'
            f"</span><br>"
            f'<span style="color:{theme.muted};font-size:11px">{escape(card.note)}'
            "</span></td>"
            for card in report.cards
        )
        parts.append(f'<table cellspacing="6" cellpadding="0"><tr>{cells}</tr></table>')

    for index, section in enumerate(report.sections):
        parts.append(f'<h3 style="margin:20px 0 2px">{escape(section.title)}</h3>')
        if section.lead:
            parts.append(f'<p style="color:{theme.muted};margin:0 0 8px">'
                         f"{escape(section.lead)}</p>")
        for block_index, block in enumerate(section.blocks):
            if isinstance(block, Table):
                parts.append(_preview_table(block, theme))
            elif isinstance(block, Note):
                parts.append(_preview_note(block, theme))
            elif isinstance(block, Chart):
                name = f"chart-{index}-{block_index}"
                images[name] = block.svg
                if block.title:
                    parts.append(f'<p style="color:{theme.muted};font-weight:600;'
                                 f'margin:14px 0 4px">{escape(block.title)}</p>')
                parts.append(f'<p><img src="{name}"></p>')
                if block.note:
                    parts.append(f'<p style="color:{theme.muted};font-size:12px;'
                                 f'margin:2px 0 10px">{escape(block.note)}</p>')

    parts.append("</body>")
    return Preview(html="".join(parts), images=images)
