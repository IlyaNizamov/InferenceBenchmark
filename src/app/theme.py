"""
Оформление окна: тёмная тема Dracula и тёмный заголовок на Windows

Вынесено отдельно, потому что таблица стилей длиннее любого модуля логики
и в файле с интерфейсом заслоняла бы собой код.
"""

import ctypes
import sys


def apply_dark_title_bar(window):
    """Принудительно включает тёмный заголовок окна на Windows 10 (1809+) и Windows 11"""
    if sys.platform == "win32":
        try:
            hwnd = int(window.winId())
            DWMWA_USE_IMMERSIVE_DARK_MODE = 20
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE,
                ctypes.byref(ctypes.c_int(1)), ctypes.sizeof(ctypes.c_int)
            )
        except Exception:
            pass


DRACULA_STYLESHEET = """
    /* Основные цвета */
    QWidget {
        background-color: #282a36;
        color: #f8f8f2;
        font-size: 10pt;
    }

    /* Главное окно */
    QMainWindow {
        background-color: #282a36;
    }

    /* Вкладки */
    QTabWidget::pane {
        border: 1px solid #44475a;
        background-color: #282a36;
        border-radius: 4px;
    }

    QTabBar::tab {
        background-color: #44475a;
        color: #f8f8f2;
        padding: 8px 20px;
        margin-right: 2px;
        border-top-left-radius: 4px;
        border-top-right-radius: 4px;
    }

    QTabBar::tab:selected {
        background-color: #bd93f9;
        color: #282a36;
        font-weight: bold;
    }

    QTabBar::tab:hover {
        background-color: #6272a4;
    }

    /* Группы */
    QGroupBox {
        border: 2px solid #44475a;
        border-radius: 6px;
        margin-top: 10px;
        padding-top: 15px;
        font-weight: bold;
        color: #bd93f9;
    }

    QGroupBox::title {
        subcontrol-origin: margin;
        subcontrol-position: top left;
        padding: 0 10px;
        color: #bd93f9;
    }

    /* Метки */
    QLabel {
        color: #f8f8f2;
        background-color: transparent;
    }

    /* Поля ввода */
    QLineEdit {
        background-color: #44475a;
        color: #f8f8f2;
        border: 1px solid #6272a4;
        border-radius: 4px;
        padding: 6px;
        selection-background-color: #bd93f9;
    }

    QLineEdit:focus {
        border: 2px solid #bd93f9;
    }

    /* Текстовые области */
    QTextEdit {
        background-color: #44475a;
        color: #f8f8f2;
        border: 1px solid #6272a4;
        border-radius: 4px;
        padding: 6px;
        selection-background-color: #bd93f9;
    }

    QTextEdit:focus {
        border: 2px solid #bd93f9;
    }

    /* Комбобоксы */
    QComboBox {
        background-color: #44475a;
        color: #f8f8f2;
        border: 1px solid #6272a4;
        border-radius: 4px;
        padding: 6px;
        min-width: 100px;
    }

    QComboBox:hover {
        border: 1px solid #bd93f9;
    }

    QComboBox:focus {
        border: 2px solid #bd93f9;
    }

    QComboBox::drop-down {
        border: none;
        width: 25px;
        subcontrol-origin: padding;
        subcontrol-position: center right;
    }

    QComboBox::down-arrow {
        image: none;
        border-left: 6px solid transparent;
        border-right: 6px solid transparent;
        border-top: 7px solid #f8f8f2;
        width: 0px;
        height: 0px;
    }

    QComboBox QAbstractItemView {
        background-color: #44475a;
        color: #f8f8f2;
        selection-background-color: #bd93f9;
        selection-color: #282a36;
        border: 1px solid #6272a4;
        border-radius: 4px;
    }

    /* Спинбоксы */
    QSpinBox {
        background-color: #44475a;
        color: #f8f8f2;
        border: 1px solid #6272a4;
        border-radius: 4px;
        padding: 6px;
    }

    QSpinBox:focus {
        border: 2px solid #bd93f9;
    }

    QSpinBox::up-button, QSpinBox::down-button {
        background-color: #6272a4;
        border: none;
        width: 16px;
    }

    QSpinBox::up-button:hover, QSpinBox::down-button:hover {
        background-color: #bd93f9;
    }

    QSpinBox::up-arrow {
        border-left: 4px solid transparent;
        border-right: 4px solid transparent;
        border-bottom: 4px solid #f8f8f2;
    }

    QSpinBox::down-arrow {
        border-left: 4px solid transparent;
        border-right: 4px solid transparent;
        border-top: 4px solid #f8f8f2;
    }

    /* Чекбоксы */
    QCheckBox {
        color: #f8f8f2;
        spacing: 8px;
    }

    QCheckBox::indicator {
        width: 18px;
        height: 18px;
        border: 2px solid #6272a4;
        border-radius: 3px;
        background-color: #44475a;
    }

    QCheckBox::indicator:hover {
        border: 2px solid #bd93f9;
    }

    QCheckBox::indicator:checked {
        background-color: #bd93f9;
        border: 2px solid #bd93f9;
    }

    QCheckBox::indicator:checked:hover {
        background-color: #ff79c6;
        border: 2px solid #ff79c6;
    }

    /* Шапка отчёта: модель, движок и версия — то, по чему прогон опознают */
    QLabel#report_header {
        background-color: #21222c;
        border: 1px solid #44475a;
        border-radius: 6px;
        padding: 8px 12px;
        font-size: 10pt;
    }

    /* Подсказка под чекбоксом теста: приглушённая и с отступом под индикатор */
    QLabel#test_hint {
        color: #8b93b8;
        font-size: 9pt;
        padding-left: 30px;
    }

    /* Кнопки */
    QPushButton {
        background-color: #6272a4;
        color: #f8f8f2;
        border: none;
        border-radius: 4px;
        padding: 8px 16px;
        font-weight: bold;
    }

    QPushButton:hover {
        background-color: #bd93f9;
        color: #282a36;
    }

    QPushButton:pressed {
        background-color: #ff79c6;
    }

    QPushButton:disabled {
        background-color: #44475a;
        color: #6272a4;
    }

    /* Главная кнопка запуска */
    QPushButton#start_button {
        background-color: #50fa7b;
        color: #282a36;
        padding: 12px;
        font-size: 11pt;
    }

    QPushButton#start_button:hover {
        background-color: #8be9fd;
    }

    QPushButton#start_button:pressed {
        background-color: #ffb86c;
    }

    /* Таблицы */
    QTableWidget {
        background-color: #282a36;
        alternate-background-color: #44475a;
        color: #f8f8f2;
        gridline-color: #44475a;
        border: 1px solid #6272a4;
        border-radius: 4px;
        selection-background-color: #bd93f9;
        selection-color: #282a36;
    }

    QTableWidget::item {
        padding: 5px;
    }

    QTableWidget::item:selected {
        background-color: #bd93f9;
        color: #282a36;
    }

    QHeaderView::section {
        background-color: #44475a;
        color: #bd93f9;
        padding: 8px;
        border: none;
        border-right: 1px solid #6272a4;
        border-bottom: 1px solid #6272a4;
        font-weight: bold;
    }

    QHeaderView::section:first {
        border-top-left-radius: 4px;
    }

    QHeaderView::section:last {
        border-top-right-radius: 4px;
        border-right: none;
    }

    /* Списки */
    QListWidget {
        background-color: #282a36;
        color: #f8f8f2;
        border: 1px solid #6272a4;
        border-radius: 4px;
        selection-background-color: #bd93f9;
        selection-color: #282a36;
    }

    QListWidget::item {
        padding: 8px;
    }

    QListWidget::item:hover {
        background-color: #44475a;
    }

    QListWidget::item:selected {
        background-color: #bd93f9;
        color: #282a36;
    }

    /* Прогресс бар */
    QProgressBar {
        background-color: #44475a;
        color: #f8f8f2;
        border: 1px solid #6272a4;
        border-radius: 4px;
        text-align: center;
        height: 25px;
    }

    QProgressBar::chunk {
        background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
            stop:0 #bd93f9, stop:0.5 #ff79c6, stop:1 #8be9fd);
        border-radius: 3px;
    }

    /* Скроллбары */
    QScrollBar:vertical {
        background-color: #282a36;
        width: 12px;
        border-radius: 6px;
    }

    QScrollBar::handle:vertical {
        background-color: #6272a4;
        border-radius: 6px;
        min-height: 20px;
    }

    QScrollBar::handle:vertical:hover {
        background-color: #bd93f9;
    }

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
        height: 0px;
    }

    QScrollBar:horizontal {
        background-color: #282a36;
        height: 12px;
        border-radius: 6px;
    }

    QScrollBar::handle:horizontal {
        background-color: #6272a4;
        border-radius: 6px;
        min-width: 20px;
    }

    QScrollBar::handle:horizontal:hover {
        background-color: #bd93f9;
    }

    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
        width: 0px;
    }

    /* Область прокрутки */
    QScrollArea {
        background-color: #282a36;
        border: none;
    }

    QScrollArea > QWidget > QWidget {
        background-color: #282a36;
    }

    /* Статус бар */
    QStatusBar {
        background-color: #44475a;
        color: #f8f8f2;
    }

    /* Диалоги */
    QMessageBox {
        background-color: #282a36;
    }

    QMessageBox QLabel {
        color: #f8f8f2;
    }

    QMessageBox QPushButton {
        min-width: 80px;
    }
    """
