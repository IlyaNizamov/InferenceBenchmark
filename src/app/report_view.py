"""
Показ отчёта в окне: краткий вид, файл на диске и открытие в браузере

Полный отчёт — это страница со скриптом: графики на ней живые, точка называет
себя при наведении, серию можно погасить, ось длин переключается между
логарифмом и линейкой. Показать такую страницу внутри окна нечем: QTextBrowser
скриптов не выполняет, а QtWebEngine — это браузерный движок целиком, сотня
с лишним мегабайт в сборке ради одной вкладки. Поэтому здесь два разных вида
одного отчёта: краткий прямо в окне и полный — файлом, который открывается
системным браузером.

Файл кладётся рядом с базой, а не во временный каталог: отчёт по вчерашнему
прогону — вещь, за которой возвращаются, и он обязан пережить перезагрузку
машины.
"""

import logging
import subprocess
import sys
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QByteArray, QUrl
from PyQt6.QtGui import QTextDocument
from PyQt6.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QTextBrowser,
    QVBoxLayout, QWidget
)

from report.html import render_document, render_preview
from report.model import Report
from storage.csv_store import get_app_path

logger = logging.getLogger(__name__)


# Куда кладутся отчёты. Каталог рядом с базой и с понятным именем: человек,
# которому нужен отчёт двухнедельной давности, найдёт его без экспорта
REPORTS_DIR = get_app_path() / "reports"


class ReportView(QWidget):
    """Вкладка «Результаты»: отчёт о прогоне вместо таблицы метрик"""

    def __init__(self, footer: str = "", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.footer = footer
        self.report: Optional[Report] = None
        self._html: str = ""
        self._saved_path: Optional[Path] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Шапка: что за модель, на чём и какой версии. Те же три поля стоят
        # в шапке самого отчёта — по ним прогон опознаётся и сравнивается
        self.header = QLabel()
        self.header.setObjectName("report_header")
        self.header.setWordWrap(True)
        self.header.setVisible(False)
        layout.addWidget(self.header)

        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(False)
        # Ссылки в отчёте ведут на его же разделы, и обрабатывает их сам
        # QTextBrowser: без этого щелчок по оглавлению очищал бы страницу
        self.browser.setOpenLinks(False)
        layout.addWidget(self.browser)

        buttons = QHBoxLayout()
        self.open_button = QPushButton("Открыть полный отчёт в браузере")
        self.open_button.setToolTip(
            "Отчёт с живыми графиками: точка называет себя при наведении, "
            "лишнюю кривую можно погасить, ось длин переключается. Файл "
            "самодостаточный — его можно переслать и открыть где угодно"
        )
        self.open_button.clicked.connect(self.open_in_browser)
        self.open_button.setEnabled(False)
        buttons.addWidget(self.open_button)

        self.save_button = QPushButton("Сохранить отчёт…")
        self.save_button.setToolTip("Сохранить HTML-файл отчёта в выбранное место")
        self.save_button.clicked.connect(self.save_as)
        self.save_button.setEnabled(False)
        buttons.addWidget(self.save_button)

        self.folder_button = QPushButton("Папка с отчётами")
        self.folder_button.setToolTip(f"Открыть {REPORTS_DIR}")
        self.folder_button.clicked.connect(self.open_folder)
        buttons.addWidget(self.folder_button)

        buttons.addStretch()
        layout.addLayout(buttons)

        self.hint = QLabel("Отчёт появится после прогона или загрузки строки "
                           "из истории.")
        self.hint.setObjectName("test_hint")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)

    # --- Показ ---------------------------------------------------------------

    def show_report(self, report: Report):
        """Строит краткий вид и держит наготове полную страницу"""
        self.report = report
        self._saved_path = None
        preview = render_preview(report)

        document = self.browser.document()
        document.clear()
        # Ресурсы регистрируются до setHtml: документ ищет картинку в момент
        # разбора разметки, и добавленная позже уже не подхватится
        for name, svg in preview.images.items():
            document.addResource(QTextDocument.ResourceType.ImageResource,
                                 QUrl(name), QByteArray(svg.encode("utf-8")))
        self.browser.setHtml(preview.html)
        self.browser.verticalScrollBar().setValue(0)

        self.header.setText(self._header_text(report))
        self.header.setVisible(True)

        self._html = render_document(report, footer=self.footer)
        self.open_button.setEnabled(True)
        self.save_button.setEnabled(True)
        self.hint.setText(
            "В окне отчёт показан кратко: графики здесь картинки. Полная "
            "версия — страница с живыми графиками, она открывается в браузере "
            "по кнопке слева."
        )

    @staticmethod
    def _header_text(report: Report) -> str:
        """Строка шапки: модель, движок и версия движка"""
        parts = []
        if report.model:
            parts.append(f"Модель: <b>{report.model}</b>")
        if report.engine:
            engine = report.engine
            if report.engine_version:
                engine += f" {report.engine_version}"
            parts.append(f"Инференс: <b>{engine}</b>")
        elif report.engine_version:
            parts.append(f"Версия инференса: <b>{report.engine_version}</b>")
        return " &nbsp;·&nbsp; ".join(parts)

    def clear(self):
        """Убирает отчёт со вкладки"""
        self.report = None
        self._html = ""
        self._saved_path = None
        self.browser.clear()
        self.header.clear()
        self.header.setVisible(False)
        self.open_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.hint.setText("Отчёт появится после прогона или загрузки строки "
                          "из истории.")

    # --- Файл ----------------------------------------------------------------

    def _file_name(self) -> str:
        """
        Имя файла отчёта

        По идентификатору прогона, если он известен: тогда повторный показ
        того же прогона переписывает свой файл, а не плодит копии. Прогон
        без идентификатора получает отметку времени — иначе два разных отчёта
        подряд затирали бы друг друга.
        """
        run_id = (self.report.run_id if self.report else "") or ""
        if run_id:
            return f"отчёт-{run_id}.html"
        return f"отчёт-{datetime.now().strftime('%Y%m%d-%H%M%S')}.html"

    def open_in_browser(self):
        """Пишет отчёт в каталог отчётов и открывает системным браузером"""
        if not self._html:
            return
        try:
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            path = REPORTS_DIR / self._file_name()
            path.write_text(self._html, encoding="utf-8")
        except OSError as e:
            logger.error("Не удалось записать отчёт: %s", e)
            QMessageBox.warning(self, "Отчёт",
                                f"Не удалось записать файл отчёта:\n{e}")
            return

        self._saved_path = path
        logger.info("Отчёт записан: %s", path)
        self.hint.setText(f"Отчёт открыт в браузере. Файл лежит здесь: {path}")
        webbrowser.open(path.as_uri())

    def save_as(self):
        """Сохраняет отчёт туда, куда укажет человек"""
        if not self._html:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить отчёт", self._file_name(), "HTML (*.html)")
        if not path:
            return
        try:
            Path(path).write_text(self._html, encoding="utf-8")
        except OSError as e:
            logger.error("Не удалось сохранить отчёт: %s", e)
            QMessageBox.warning(self, "Отчёт",
                                f"Не удалось сохранить файл:\n{e}")
            return
        QMessageBox.information(self, "Отчёт", f"Отчёт сохранён:\n{path}")

    def open_folder(self):
        """Показывает каталог с отчётами в проводнике"""
        try:
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            logger.error("Не удалось создать каталог отчётов: %s", e)
            QMessageBox.warning(self, "Отчёт",
                                f"Не удалось создать каталог отчётов:\n{e}")
            return
        if sys.platform.startswith("win"):
            # Проводник открывается своим средством, а не webbrowser: тот
            # на каталог отвечает открытием браузера со списком файлов
            subprocess.Popen(["explorer", str(REPORTS_DIR)])
        else:
            webbrowser.open(REPORTS_DIR.as_uri())
