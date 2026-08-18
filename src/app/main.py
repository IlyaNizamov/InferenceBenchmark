"""Точка входа настольного приложения"""

import logging
import os
import sys

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication

from app.theme import DRACULA_STYLESHEET, apply_dark_title_bar
from app.window import MainWindow
from logger_config import configure_root_logger
from storage.csv_store import get_app_path


def main():
    # Лог пишется рядом с базой, а не только в консоль: движок, упавший
    # посреди прогона, разбирается уже после того, как окно закрыли, и
    # консоль к этому времени не сохранилась
    configure_root_logger(level=logging.INFO,
                          log_file=get_app_path() / "benchmark.log")

    # Настройки High DPI для корректного масштабирования на мониторах с 125%, 150% и т.д.
    os.environ["QT_AUTO_SCREEN_SCALE_FACTOR"] = "1"
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)

    # Устанавливаем шрифт
    font = QFont()
    font.setPointSize(10)
    app.setFont(font)

    # Применяем тему Dracula
    app.setStyleSheet(DRACULA_STYLESHEET)

    window = MainWindow()
    apply_dark_title_bar(window)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
