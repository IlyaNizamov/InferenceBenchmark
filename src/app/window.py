"""
Главное окно: вкладки «Параметры», «Результаты», «История», «Справочники»

Список тестов и список метрик окно не хранит — оно строит их из реестра
(`core.registry`). Иначе новый тест пришлось бы протаскивать через чекбокс,
строку результата, колонку истории и payload портала, и одно из четырёх мест
рано или поздно забылось бы.
"""

import logging
import time
from typing import Dict, Optional

import requests
from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
    QTableWidget, QTableWidgetItem, QTabWidget, QTextEdit, QVBoxLayout, QWidget
)

from app.oauth import (
    DEFAULT_API_BASE_URL,
    DEFAULT_SITE_BASE_URL,
    HTTP_TIMEOUT,
)
from app.report_view import ReportView
from app.capacity_tab import CapacityTab
from app.router_tab import RouterTab
from app.run_picker import pick_run
from app.theme import apply_dark_title_bar
from app.transport import (
    DEFAULT_SERVICE_URL,
    LocalTransport,
    ServiceTransport,
    Transport,
    TransportError,
)
from app.worker import AuthWorker, BenchmarkWorker, ExpressWorker
from core.context import MODE_LOCAL, MODE_NETWORK, RunConfig
from core.environment import SOURCE_ENGINE
from core.express import DEFAULT_MAX_TOKENS, DEFAULT_PROMPT
from core.registry import TESTS, TESTS_BY_ID
from report.model import build_comparison_report, build_report
from runner.result import RunResult
from storage import db, references
from storage.base_models import guess_base_model, is_confident
from storage.portal import (
    EXTENDED_METRIC_FIELDS,
    CAPACITY_PORTAL_FIELDS,
    METRIC_MISSING,
    METRIC_UNRELIABLE,
    ApiDataManager,
    PortalError,
    base_metrics_payload,
    base_metrics_review,
    context_curve_payload,
    capacity_curve_payload,
    environment_mismatch_payload,
    environment_payload,
    extended_metrics_payload,
    prefill_curve_payload,
    portal_id_for,
    pull_references,
    push_references,
)
from version import __version__

logger = logging.getLogger(__name__)


# Палитра Dracula: ею подсвечиваются изменения в таблице экспресс-замеров
# и лучшие значения при сравнении прогонов
COLOR_GOOD = "#50fa7b"
COLOR_BAD = "#ff5555"
COLOR_MUTED = "#6272a4"


class MainWindow(QMainWindow):
    """Основное окно приложения"""

    # Колонки таблицы экспресс-замеров. Изменение к предыдущему замеру стоит
    # сразу за скоростью: ради него вся вкладка и заведена
    EXPRESS_COLUMNS = [
        "№", "Время", "Паралл.", "Потолок", "Вход, ток.", "Выход, ток.",
        "TTFT, с", "Генерация, ток/сек", "Изменение", "Декод, ток/сек",
        "Сумма, ток/сек", "Заметка",
    ]

    # Куда класть результат при сохранении: новой строкой, поверх той, откуда
    # он поднят, или поверх выбранной руками
    SAVE_NEW = "new"
    SAVE_SAME = "same"
    SAVE_OVERWRITE = "overwrite"

    # Что делать с прогоном, который уже уехал на портал: обновить его карточку
    # или завести на портале вторую
    PORTAL_UPDATE = "update"
    PORTAL_CREATE = "create"

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"LLM Benchmark GUI {__version__}")
        self.setGeometry(100, 100, 1200, 800)
        self.setMinimumSize(900, 600)

        # Адреса сайта и API — полями, а не константами: на локальном стенде
        # они другие, а трогать `BASE_API_URL` ради этого нельзя
        self.site_base_url = DEFAULT_SITE_BASE_URL
        self.api_base_url = DEFAULT_API_BASE_URL
        # Поток входа в аккаунт: живёт только пока человек в браузере
        self.auth_worker: Optional[AuthWorker] = None

        # Портал нужен только для обмена: справочники живут в локальной базе,
        # а на портал уезжают по кнопке. Без сети приложение работает целиком.
        # Токен отдаётся функциями, а не значением: он меняется после входа
        # и после обновления, а `storage` про настройки Qt не знает
        self.api_manager = ApiDataManager(
            token_provider=self.stored_access_token,
            refresh_callback=self.refresh_access_token,
        )
        # Справочники, прочитанные из базы. Ключи те же, что были у портала:
        # 'models', 'inference_types', 'inference_versions', 'gpu_models'.
        # Заполняются в `load_references` — виджетов на момент конструктора ещё нет
        self.refs: Dict[str, list] = {
            'models': [], 'inference_types': [],
            'inference_versions': [], 'gpu_models': [],
        }
        self.current_results = None
        self.current_config = None
        # Полная схема прогона: статусы тестов, подробности, детерминизм.
        # У строки, поднятой из истории, её нет — там только медианы
        self.current_run: Optional[RunResult] = None
        # Строка базы, к которой относится то, что лежит на «Результатах».
        # Пусто — прогон ещё не сохранён; по этому же номеру помечается
        # отправка на портал
        self.current_run_pk: Optional[int] = None
        # История прогонов словарями: таблица показывает их, а работает всё
        # по идентификатору строки, а не по её позиции
        self.history_rows: list = []
        # Экспресс-замеры живут только в этой сессии: в базу они не пишутся
        # намеренно — это черновик подбора параметров, а не результат
        self.express_runs: list = []
        self.express_worker: Optional[ExpressWorker] = None
        # Квантование, прочитанное у движка при проверке связи. Поля в окне
        # у него нет намеренно: набирать руками то, что движок сообщает сам,
        # значит снова заводить источник ошибок
        self.engine_quantization: str = ""
        self.settings = QSettings("LLMBenchmark", "BenchmarkGUI")

        self.init_ui()
        self.load_references()
        self.load_settings()
        self.update_auth_status()
        self.load_history()

    def init_ui(self):
        """Инициализирует пользовательский интерфейс"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        layout = QVBoxLayout(central_widget)

        # Создаем вкладки
        self.tab_widget = QTabWidget()
        layout.addWidget(self.tab_widget)

        # Вкладка параметров
        self.setup_params_tab()

        # Вкладка результатов
        self.setup_results_tab()

        # Вкладка экспресс-замера: он в общие показатели не входит, поэтому
        # стоит отдельно от результатов прогона, а не под ними
        self.setup_express_tab()
        self.router_tab = RouterTab(self.settings)
        self.tab_widget.addTab(self.router_tab, "Decision")

        # Калькулятор подбора оборудования: арифметика над лестницей
        # параллельности из прогона, своих замеров не делает. Список прогонов
        # перечитывается при каждом показе вкладки — сохранение в базу идёт
        # с другой вкладки и о калькуляторе не знает
        self.capacity_tab = CapacityTab(self)
        self.tab_widget.addTab(self.capacity_tab, "Подбор")
        self.tab_widget.currentChanged.connect(self._on_tab_changed)

        # Вкладка истории
        self.setup_history_tab()

        # Вкладка справочников
        self.setup_references_tab()

        # Панель состояния
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("Готово")

    def setup_params_tab(self):
        """Настройка вкладки параметров"""
        # Создаём область прокрутки
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        # Внутренний виджет для прокрутки
        params_widget = QWidget()
        params_layout = QVBoxLayout(params_widget)

        # Группа основных параметров
        params_group = QGroupBox("Параметры бенчмарка")
        params_form = QFormLayout(params_group)
        params_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        # Выбор движка инференса
        self.inference_combo = QComboBox()
        self.inference_combo.setMinimumWidth(200)
        self.inference_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.inference_combo.currentTextChanged.connect(self.on_inference_changed)
        params_form.addRow("Движок инференса:", self.inference_combo)

        # Выбор версии инференса
        self.inference_version_combo = QComboBox()
        self.inference_version_combo.setEditable(True)
        self.inference_version_combo.setMinimumWidth(200)
        self.inference_version_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        params_form.addRow("Версия инференса:", self.inference_version_combo)

        # Выбор модели
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setMinimumWidth(200)
        self.model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        params_form.addRow("Модель:", self.model_combo)

        # URL API сервера
        self.base_url_edit = QLineEdit("http://localhost:8000/v1")
        self.base_url_edit.setMinimumWidth(200)
        params_form.addRow("URL API сервера:", self.base_url_edit)

        # Транспорт стоит рядом с адресом движка не случайно: он отвечает
        # на тот же вопрос — куда пойдут измерительные запросы
        self.transport_combo = QComboBox()
        self.transport_combo.addItem("Замер по сети из приложения", MODE_NETWORK)
        self.transport_combo.addItem("Через агент на сервере", MODE_LOCAL)
        self.transport_combo.setMinimumWidth(200)
        self.transport_combo.currentIndexChanged.connect(self.on_transport_changed)
        params_form.addRow("Как мерить:", self.transport_combo)

        # Параметры запуска
        self.launch_edit = QLineEdit()
        self.launch_edit.setMinimumWidth(200)
        self.launch_edit.setPlaceholderText("Например: vllm serve model --tp 2 --gpu-memory-utilization 0.9")
        params_form.addRow("Параметры запуска:", self.launch_edit)

        # Таблица GPU
        self.gpu_table = QTableWidget()
        self.gpu_table.setColumnCount(3)
        self.gpu_table.setHorizontalHeaderLabels(["Модель GPU", "Количество", "Удалить"])
        self.gpu_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.gpu_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.gpu_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.gpu_table.setColumnWidth(1, 100)
        self.gpu_table.setColumnWidth(2, 80)
        self.gpu_table.verticalHeader().setVisible(False)
        self.gpu_table.setRowCount(0)
        self.gpu_table.setMinimumHeight(120)
        self.gpu_table.setMinimumWidth(400)

        params_form.addRow("GPU конфигурация:", self.gpu_table)

        # Кнопка добавления GPU
        self.add_gpu_btn = QPushButton("Добавить GPU")
        self.add_gpu_btn.clicked.connect(self.add_gpu_row)
        params_form.addRow("", self.add_gpu_btn)

        # Поля агента: показываются только в удалённом режиме, иначе занимают
        # место и сбивают с толку тех, кто сервисом не пользуется
        self.service_group = QGroupBox("Агент на сервере")
        service_form = QFormLayout(self.service_group)
        service_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.service_url_edit = QLineEdit(DEFAULT_SERVICE_URL)
        self.service_url_edit.setMinimumWidth(200)
        self.service_url_edit.setToolTip(
            "Адрес сервиса замеров рядом с движком, например "
            "http://10.10.1.32:8712. По умолчанию сервис слушает только "
            "127.0.0.1 — чтобы принимать запросы из сети, его запускают "
            "с ключом --host 0.0.0.0"
        )
        service_form.addRow("Адрес сервиса:", self.service_url_edit)

        self.service_token_edit = QLineEdit()
        self.service_token_edit.setMinimumWidth(200)
        # Токен скрыт от чужих глаз за спиной, но не от реестра Windows:
        # QSettings хранит его открытым текстом, и об этом сказано в readme
        self.service_token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.service_token_edit.setToolTip(
            "Тот же токен, с которым запущен сервис (BENCHMARK_TOKEN). "
            "Хранится в настройках приложения открытым текстом"
        )
        service_form.addRow("Токен:", self.service_token_edit)

        self.check_service_btn = QPushButton("Проверить связь")
        self.check_service_btn.setToolTip(
            "Спрашивает у сервиса версию и окружение и заполняет параметры "
            "тем, что на сервере на самом деле"
        )
        self.check_service_btn.clicked.connect(self.check_service_connection)
        service_form.addRow("", self.check_service_btn)

        self.service_status_label = QLabel(
            "Связь не проверялась. Адрес движка в этом режиме задаёт сервис, "
            "а не поле «URL API сервера»."
        )
        self.service_status_label.setObjectName("test_hint")
        self.service_status_label.setWordWrap(True)
        service_form.addRow("", self.service_status_label)

        # Вход в аккаунт портала: рядом с полями агента, потому что отвечает
        # на такой же вопрос — чем приложение доказывает, что ему можно
        self.auth_group = QGroupBox("Аккаунт nizamov.school")
        auth_form = QFormLayout(self.auth_group)
        auth_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.auth_button = QPushButton("Войти")
        self.auth_button.setToolTip(
            "Открывает браузер на странице подтверждения. Пароль от сайта "
            "приложение не спрашивает и не хранит"
        )
        self.auth_button.clicked.connect(self.toggle_authorization)
        auth_form.addRow("", self.auth_button)

        self.auth_status_label = QLabel("Не авторизован")
        self.auth_status_label.setObjectName("test_hint")
        self.auth_status_label.setWordWrap(True)
        auth_form.addRow("", self.auth_status_label)

        # Опциональные параметры
        optional_group = QGroupBox("Дополнительные параметры")
        optional_form = QFormLayout(optional_group)
        optional_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        # API ключ
        self.api_key_edit = QLineEdit("local")
        self.api_key_edit.setMinimumWidth(200)
        optional_form.addRow("API ключ:", self.api_key_edit)

        # Описание
        self.description_edit = QLineEdit()
        self.description_edit.setMinimumWidth(200)
        optional_form.addRow("Описание:", self.description_edit)

        # Количество параллельных запросов
        self.parallel_spin = QSpinBox()
        self.parallel_spin.setRange(1, 1000)
        self.parallel_spin.setValue(10)
        self.parallel_spin.setMinimumWidth(100)
        optional_form.addRow("Параллельных запросов:", self.parallel_spin)

        # Количество замеров
        self.runs_spin = QSpinBox()
        self.runs_spin.setRange(1, 100)
        self.runs_spin.setValue(3)
        self.runs_spin.setMinimumWidth(100)
        optional_form.addRow("Количество замеров:", self.runs_spin)

        # Потолок токенов в длинном прогоне: фиксированная длина ответа делает
        # скорость генерации сопоставимой между конфигурациями
        self.long_tokens_spin = QSpinBox()
        self.long_tokens_spin.setRange(50, 4096)
        self.long_tokens_spin.setValue(300)
        self.long_tokens_spin.setMinimumWidth(100)
        optional_form.addRow("Токенов в длинном прогоне:", self.long_tokens_spin)

        # Запуск в Docker
        self.docker_checkbox = QCheckBox()
        optional_form.addRow("Запуск в Docker:", self.docker_checkbox)

        # Группа выбора тестов строится из реестра: порядок чекбоксов совпадает
        # с порядком, в котором тесты пойдут в прогоне
        tests_group = QGroupBox("Выбор тестов")
        tests_layout = QVBoxLayout(tests_group)
        tests_layout.setSpacing(2)

        self.test_checkboxes: Dict[str, QCheckBox] = {}
        for spec in TESTS:
            if not spec.selectable:
                continue

            checkbox = QCheckBox(spec.title)
            checkbox.setChecked(spec.default_enabled)
            # Подсказка стоит и всплывающей, и постоянной строкой под чекбоксом:
            # по одному названию не понять, чем тесты отличаются, а тултип
            # виден только при наведении
            checkbox.setToolTip(spec.description)
            tests_layout.addWidget(checkbox)

            hint_label = QLabel(spec.description)
            hint_label.setObjectName("test_hint")
            hint_label.setWordWrap(True)
            tests_layout.addWidget(hint_label)
            tests_layout.addSpacing(8)

            self.test_checkboxes[spec.id] = checkbox

        # Кнопка запуска
        self.start_button = QPushButton("Запустить бенчмарк")
        self.start_button.setObjectName("start_button")
        self.start_button.clicked.connect(self.start_benchmark)

        # Прогресс бар
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)

        # Лог
        self.log_text = QTextEdit()
        self.log_text.setMinimumHeight(150)
        self.log_text.setReadOnly(True)

        params_layout.addWidget(params_group)
        params_layout.addWidget(self.service_group)
        params_layout.addWidget(self.auth_group)
        params_layout.addWidget(optional_group)
        params_layout.addWidget(tests_group)
        params_layout.addWidget(self.start_button)
        params_layout.addWidget(self.progress_bar)
        params_layout.addWidget(QLabel("Лог:"))
        params_layout.addWidget(self.log_text)
        params_layout.addStretch()

        # Помещаем виджет в область прокрутки
        scroll_area.setWidget(params_widget)

        self.tab_widget.addTab(scroll_area, "Параметры")
        self.params_tab = scroll_area

        # Поля агента прячем до того, как окно показалось: по умолчанию
        # приложение мерит по сети, как и до появления сервиса
        self.on_transport_changed()

    def add_gpu_row(self, model_name="", count=1):
        """Добавляет новую строку в таблицу GPU"""
        row = self.gpu_table.rowCount()
        self.gpu_table.insertRow(row)

        # Добавляем комбобокс в первую ячейку
        combo = QComboBox()
        combo.setEditable(True)
        combo.setMinimumWidth(150)
        for gpu in self.refs['gpu_models']:
            combo.addItem(gpu['name'], gpu['id'])

        # Устанавливаем значение, если передано
        if model_name:
            index = combo.findText(model_name)
            if index >= 0:
                combo.setCurrentIndex(index)
            else:
                combo.setCurrentText(model_name)

        self.gpu_table.setCellWidget(row, 0, combo)

        # Добавляем спинбокс во вторую ячейку
        spin = QSpinBox()
        spin.setRange(1, 10)
        spin.setValue(count)
        spin.setMinimumWidth(60)
        self.gpu_table.setCellWidget(row, 1, spin)

        # Добавляем кнопку удаления в третью ячейку
        delete_btn = QPushButton("✕")
        delete_btn.setFixedWidth(60)
        delete_btn.clicked.connect(lambda: self.remove_gpu_row(row))
        self.gpu_table.setCellWidget(row, 2, delete_btn)

        # Устанавливаем высоту строки
        self.gpu_table.setRowHeight(row, 40)

    def remove_gpu_row(self, row):
        """Удаляет строку из таблицы GPU"""
        self.gpu_table.removeRow(row)

        # Переподключаем все кнопки удаления, чтобы обновить индексы строк
        for i in range(self.gpu_table.rowCount()):
            delete_btn = self.gpu_table.cellWidget(i, 2)
            if delete_btn:
                delete_btn.clicked.disconnect()
                delete_btn.clicked.connect(lambda checked, row_idx=i: self.remove_gpu_row(row_idx))

    def setup_results_tab(self):
        """Настройка вкладки результатов"""
        results_widget = QWidget()
        results_layout = QVBoxLayout(results_widget)

        # Вместо таблицы метрик — сводный отчёт: те же числа, но с графиками
        # деградации и объяснением, что с чем сравнивать. Строится он из JSON
        # прогона, то есть одинаково для свежего замера и для строки истории
        self.report_view = ReportView(footer=f"LLM Benchmark GUI {__version__}")
        results_layout.addWidget(self.report_view)

        # Кнопки для работы с результатами
        buttons_layout = QHBoxLayout()

        self.save_results_btn = QPushButton("Сохранить результаты в базу")
        self.save_results_btn.setToolTip(
            "Кладёт прогон в локальную базу вместе с метриками, статусами "
            "тестов и паспортом железа. Выгрузка в CSV — на вкладке «История»"
        )
        self.save_results_btn.clicked.connect(self.save_results_to_db)
        buttons_layout.addWidget(self.save_results_btn)

        self.send_to_api_btn = QPushButton("Отправить результаты в API")
        self.send_to_api_btn.clicked.connect(self.send_results_to_api)
        self.send_to_api_btn.setEnabled(False)  # Активируется после завершения бенчмарка
        buttons_layout.addWidget(self.send_to_api_btn)

        self.clear_results_btn = QPushButton("Очистить")
        self.clear_results_btn.clicked.connect(self.clear_results)
        buttons_layout.addWidget(self.clear_results_btn)

        results_layout.addLayout(buttons_layout)

        self.tab_widget.addTab(results_widget, "Результаты")

    def setup_express_tab(self):
        """
        Настройка вкладки экспресс-замера

        Отдельная вкладка, а не кнопка на «Параметрах», ровно потому, что
        главное здесь — не одно число, а сравнение соседних замеров: поменял
        флаг запуска движка, нажал кнопку, увидел в таблице, на сколько
        процентов стало лучше или хуже.
        """
        express_widget = QWidget()
        express_layout = QVBoxLayout(express_widget)

        settings_group = QGroupBox("Быстрая проверка скорости генерации")
        settings_form = QFormLayout(settings_group)
        settings_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.express_prompt = QTextEdit()
        self.express_prompt.setPlainText(DEFAULT_PROMPT)
        self.express_prompt.setMaximumHeight(90)
        self.express_prompt.setToolTip(
            "Задача, на которой меряется скорость. По умолчанию просится код: "
            "он длинный и однородный, модель на нём почти всегда упирается "
            "в потолок токенов, и знаменатель скорости выходит честным"
        )
        settings_form.addRow("Задача:", self.express_prompt)

        self.express_tokens = QSpinBox()
        self.express_tokens.setRange(64, 8192)
        self.express_tokens.setValue(DEFAULT_MAX_TOKENS)
        self.express_tokens.setMinimumWidth(100)
        self.express_tokens.setToolTip(
            "Потолок длины ответа. Замеры сравнимы между собой только при "
            "одинаковом потолке — меняя его, вы начинаете новый ряд"
        )
        settings_form.addRow("Токенов в ответе:", self.express_tokens)

        self.express_parallel = QSpinBox()
        self.express_parallel.setRange(1, 64)
        self.express_parallel.setValue(1)
        self.express_parallel.setMinimumWidth(100)
        self.express_parallel.setToolTip(
            "Один запрос отвечает на вопрос «быстро ли одному пользователю», "
            "несколько — «что будет под нагрузкой». Для подбора размера батча "
            "нужен второй режим"
        )
        settings_form.addRow("Параллельных запросов:", self.express_parallel)

        self.express_cold = QCheckBox("Холодный старт (анти-кэш-маркер)")
        self.express_cold.setChecked(True)
        self.express_cold.setToolTip(
            "Ставит в начало промпта уникальную метку. Без неё второй замер "
            "той же задачи попадёт в KV-кэш от первого и покажет ускорение "
            "там, где ничего не менялось"
        )
        settings_form.addRow("", self.express_cold)

        buttons = QHBoxLayout()
        self.express_button = QPushButton("Замерить")
        self.express_button.setObjectName("start_button")
        self.express_button.clicked.connect(self.start_express)
        buttons.addWidget(self.express_button)

        self.express_clear_button = QPushButton("Очистить замеры")
        self.express_clear_button.clicked.connect(self.clear_express)
        buttons.addWidget(self.express_clear_button)
        buttons.addStretch()

        self.express_status = QLabel(
            "Замер идёт к тому же движку, что указан на «Параметрах». "
            "В базу, CSV и на портал он не попадает: числа сняты на одной "
            "задаче без прогрева и лестниц, и рядом с полным прогоном стоять "
            "не могут."
        )
        self.express_status.setObjectName("test_hint")
        self.express_status.setWordWrap(True)

        self.express_table = QTableWidget()
        self.express_table.setColumnCount(len(self.EXPRESS_COLUMNS))
        self.express_table.setHorizontalHeaderLabels(self.EXPRESS_COLUMNS)
        header = self.express_table.horizontalHeader()
        for index in range(len(self.EXPRESS_COLUMNS) - 1):
            header.setSectionResizeMode(index, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(len(self.EXPRESS_COLUMNS) - 1,
                                    QHeaderView.ResizeMode.Stretch)
        self.express_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.express_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows)
        self.express_table.verticalHeader().setVisible(False)
        self.express_table.setMinimumHeight(180)

        self.express_answer = QTextEdit()
        self.express_answer.setReadOnly(True)
        self.express_answer.setMinimumHeight(120)
        self.express_answer.setPlaceholderText(
            "Здесь появится ответ модели — по нему видно, что замерялась "
            "работа, а не поток пустых токенов"
        )

        express_layout.addWidget(settings_group)
        express_layout.addLayout(buttons)
        express_layout.addWidget(self.express_status)
        express_layout.addWidget(QLabel("Замеры этой сессии:"))
        express_layout.addWidget(self.express_table)
        express_layout.addWidget(QLabel("Ответ модели в последнем замере:"))
        express_layout.addWidget(self.express_answer)

        self.tab_widget.addTab(express_widget, "Экспресс")

    def _on_tab_changed(self, index: int):
        """Калькулятор перечитывает прогоны, когда его открывают"""
        if self.tab_widget.widget(index) is self.capacity_tab:
            self.capacity_tab.refresh_sources()

    def setup_history_tab(self):
        """Настройка вкладки истории"""
        history_widget = QWidget()
        history_layout = QVBoxLayout(history_widget)

        # Колонки берём из `storage.db`: там же, где схема базы, решено, что
        # является параметром прогона, что метрикой и у чего лучше меньшее
        # значение. Порядок колонок здесь — только вид таблицы: читается всё
        # по именам полей, и позиция ничего не значит
        self.history_columns = db.HISTORY_COLUMNS
        titles = [column.title for column in self.history_columns]

        self.history_table = QTableWidget()
        self.history_table.setColumnCount(len(titles))
        self.history_table.setHorizontalHeaderLabels(titles)

        # Настройка режимов изменения размера колонок
        header = self.history_table.horizontalHeader()
        stretched = {'description', 'launch'}
        for index, column in enumerate(self.history_columns):
            mode = (QHeaderView.ResizeMode.Stretch if column.key in stretched
                    else QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(index, mode)

        self.history_table.setAlternatingRowColors(True)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # Только чтение
        self.history_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.doubleClicked.connect(self.on_history_double_click)

        history_layout.addWidget(QLabel("История запусков из базы:"))
        history_layout.addWidget(self.history_table)

        # Кнопки
        history_buttons_layout = QHBoxLayout()

        self.load_to_results_btn = QPushButton("Загрузить в результаты")
        self.load_to_results_btn.setToolTip(
            "Переносит выбранную строку на вкладку «Результаты», откуда её можно "
            "отправить на портал. Выделите несколько строк — получится сводный "
            "отчёт со сравнением прогонов"
        )
        self.load_to_results_btn.clicked.connect(self.load_history_row_to_results)
        history_buttons_layout.addWidget(self.load_to_results_btn)

        self.compare_btn = QPushButton("Сравнить выбранные")
        self.compare_btn.clicked.connect(self.compare_selected_runs)
        history_buttons_layout.addWidget(self.compare_btn)

        self.refresh_history_btn = QPushButton("Обновить историю")
        self.refresh_history_btn.clicked.connect(self.load_history)
        history_buttons_layout.addWidget(self.refresh_history_btn)

        self.export_csv_btn = QPushButton("Выгрузить в CSV")
        self.export_csv_btn.setToolTip(
            "Сохраняет всю историю в CSV прежнего формата — для внешних "
            "таблиц и скриптов"
        )
        self.export_csv_btn.clicked.connect(self.export_history_to_csv)
        history_buttons_layout.addWidget(self.export_csv_btn)

        self.delete_run_btn = QPushButton("Удалить прогон")
        self.delete_run_btn.setToolTip(
            "Удаляет выбранную строку из базы вместе с метриками и паспортом "
            "железа. Запись на портале это не затронет"
        )
        self.delete_run_btn.clicked.connect(self.delete_selected_run)
        history_buttons_layout.addWidget(self.delete_run_btn)

        history_buttons_layout.addStretch()
        history_layout.addLayout(history_buttons_layout)

        self.tab_widget.addTab(history_widget, "История")

    def setup_references_tab(self):
        """
        Вкладка справочников: свои списки моделей, движков, версий и карт

        Записи живут в локальной базе, поэтому редактируются сразу и без
        сети — черновиков «NEW», ждущих отправки, больше нет. Колонка
        «На портале» показывает, известна ли запись порталу: пока в ней
        прочерк, результат с этой моделью уедет туда вместе с ней.
        """
        references_widget = QWidget()
        references_layout = QVBoxLayout(references_widget)

        hint = QLabel(
            "Справочники хранятся в локальной базе рядом с историей прогонов. "
            "Приложение работает с ними без интернета, а на портал они уезжают "
            "по кнопке — либо сами, вместе с первым отправленным результатом."
        )
        hint.setWordWrap(True)
        hint.setObjectName("test_hint")
        references_layout.addWidget(hint)

        # Таблицы всех пяти видов устроены одинаково, поэтому строятся одним
        # методом: раньше здесь лежало три почти дословно повторённых куска
        self.reference_tables: Dict[str, QTableWidget] = {}
        self._reference_group(references_layout, references.KIND_INFERENCE,
                              "Движки инференса", ["ID", "Название", "На портале"])
        self._reference_group(references_layout, references.KIND_BASE_MODEL,
                              "Базовые модели",
                              ["ID", "Название базовой модели", "На портале"])
        self._reference_group(references_layout, references.KIND_MODEL,
                              "Модели (сборки базовых)",
                              ["ID", "Название модели", "Базовая модель",
                               "На портале"])
        self._reference_group(references_layout, references.KIND_VERSION,
                              "Версии инференса",
                              ["ID", "Движок", "Версия", "На портале"])
        self._reference_group(references_layout, references.KIND_GPU,
                              "Модели GPU", ["ID", "Название GPU", "На портале"])

        # Обмен с порталом: в обе стороны и только по команде человека
        portal_buttons = QHBoxLayout()

        self.pull_references_btn = QPushButton("Загрузить с портала")
        self.pull_references_btn.setToolTip(
            "Забирает справочники с портала и сливает с локальными: знакомым "
            "записям проставляется номер портала, незнакомые добавляются. "
            "Ничего локального при этом не пропадает"
        )
        self.pull_references_btn.clicked.connect(self.pull_references_from_portal)
        portal_buttons.addWidget(self.pull_references_btn)

        self.push_references_btn = QPushButton("Выгрузить на портал")
        self.push_references_btn.setToolTip(
            "Отправляет на портал записи, которых там ещё нет — те, у которых "
            "в колонке «На портале» стоит прочерк"
        )
        self.push_references_btn.clicked.connect(self.push_references_to_portal)
        portal_buttons.addWidget(self.push_references_btn)

        portal_buttons.addStretch()
        references_layout.addLayout(portal_buttons)

        self.tab_widget.addTab(references_widget, "Справочники")

    # Ключ набора справочников для каждого вида: по нему таблица находит свои
    # строки в `self.refs`
    REFERENCE_BUCKETS = {
        references.KIND_INFERENCE: 'inference_types',
        references.KIND_BASE_MODEL: 'base_models',
        references.KIND_MODEL: 'models',
        references.KIND_VERSION: 'inference_versions',
        references.KIND_GPU: 'gpu_models',
    }

    # Родительный падеж для сообщений: «Удалить модель», «Удалить движок»
    REFERENCE_TITLES = {
        references.KIND_INFERENCE: "движок",
        references.KIND_BASE_MODEL: "базовую модель",
        references.KIND_MODEL: "модель",
        references.KIND_VERSION: "версию",
        references.KIND_GPU: "карту",
    }

    def _reference_group(self, parent_layout, kind: str, title: str, headers: list,
                         stretch: Optional[int] = None):
        """
        Одна группа справочника: таблица и кнопки правки под ней

        Args:
            stretch: какую колонку растягивать. По умолчанию предпоследнюю —
                это название или версия; у моделей колонок больше, и тянуть
                надо имя сборки, а не базовую модель за ним
        """
        group = QGroupBox(title)
        layout = QVBoxLayout(group)

        table = QTableWidget()
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        header = table.horizontalHeader()
        wide = len(headers) - 2 if stretch is None else stretch
        for index in range(len(headers)):
            mode = (QHeaderView.ResizeMode.Stretch if index == wide
                    else QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(index, mode)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        layout.addWidget(table)

        actions = [
            ("Добавить", self.add_reference),
            ("Переименовать", self.rename_reference),
            ("Удалить", self.delete_reference),
        ]
        # Базовая модель правится только у сборок, и только здесь: заведение
        # её не спрашивает второй раз, а угадывание пустое поле не исправляет
        if kind == references.KIND_MODEL:
            actions.append(("Базовая модель…", self.change_base_model))

        buttons = QHBoxLayout()
        for caption, handler in actions:
            button = QPushButton(caption)
            button.clicked.connect(lambda _checked, k=kind, h=handler: h(k))
            buttons.addWidget(button)
        buttons.addStretch()
        layout.addLayout(buttons)

        parent_layout.addWidget(group)
        self.reference_tables[kind] = table
        return table

    def load_references(self):
        """
        Читает справочники из локальной базы и раскладывает по интерфейсу

        Сети здесь нет намеренно: раньше окно при старте ходило на портал
        за четырьмя эндпоинтами, и без интернета выпадающие списки оставались
        пустыми, а прогон не запускался вовсе. Теперь портал — место
        публикации, а не источник данных.
        """
        try:
            references.seed_defaults()
            self.refs = references.all_references()
        except Exception as e:  # noqa: BLE001 — без справочников окно бесполезно
            logger.error("Не удалось прочитать справочники: %s", e)
            self.status_bar.showMessage(f"Ошибка чтения справочников: {e}")
            QMessageBox.critical(
                self, "Справочники",
                f"Не удалось прочитать справочники из базы:\n{e}"
            )
            return

        self.update_combos()
        self.load_references_data()
        self.status_bar.showMessage(
            f"Справочники прочитаны: моделей {len(self.refs['models'])}, "
            f"движков {len(self.refs['inference_types'])}, "
            f"карт {len(self.refs['gpu_models'])}"
        )

    def update_combos(self):
        """Обновляет содержимое комбобоксов"""
        # Всё набранное запоминаем ДО первой очистки. `clear` у списка движков
        # шлёт `currentTextChanged`, а тот пересобирает список версий — и версия,
        # только что подставленная замером, пропадала бы ещё до того, как мы
        # собрались её сохранить. Ровно эта потеря версии инференса уже случалась
        current_inference = self.inference_combo.currentText()
        current_model = self.model_combo.currentText()
        current_version = self.inference_version_combo.currentText()

        self.inference_combo.clear()
        for inf_type in self.refs['inference_types']:
            self.inference_combo.addItem(inf_type['name'], inf_type['id'])
        # Восстанавливаем предыдущее значение
        if current_inference:
            index = self.inference_combo.findText(current_inference)
            if index >= 0:
                self.inference_combo.setCurrentIndex(index)

        # Модели: комбобокс редактируемый, и перечитывание справочника не
        # должно стирать введённое название
        self.model_combo.clear()
        for model in self.refs['models']:
            self.model_combo.addItem(model['name'], model['id'])
        if current_model:
            self.model_combo.setCurrentText(current_model)

        logger.debug("Справочник моделей: %d записей", self.model_combo.count())

        # Версии перечитываем для выбранного движка и возвращаем набранное:
        # список пересобирается целиком, и без этого версия сборки, которую
        # человек напечатал руками, подменялась бы первой из справочника
        self.on_inference_changed(self.inference_combo.currentText())
        if current_version:
            self.inference_version_combo.setCurrentText(current_version)

        # Обновляем комбобоксы в таблице GPU
        for row in range(self.gpu_table.rowCount()):
            combo_widget = self.gpu_table.cellWidget(row, 0)
            if combo_widget and isinstance(combo_widget, QComboBox):
                # Сохраняем текущее значение
                current_value = combo_widget.currentText()

                # Очищаем и заполняем заново
                combo_widget.clear()
                for gpu in self.refs['gpu_models']:
                    combo_widget.addItem(gpu['name'], gpu['id'])

                # Восстанавливаем предыдущее значение, если оно существует
                if current_value:
                    index = combo_widget.findText(current_value)
                    if index >= 0:
                        combo_widget.setCurrentIndex(index)
                # Если нет текущего значения, но есть доступные GPU, выбираем первый
                elif combo_widget.count() > 0:
                    combo_widget.setCurrentIndex(0)

    def on_inference_changed(self, inference_type):
        """Обработчик изменения типа инференса"""
        # Очищаем список версий (сбрасываем связанные данные)
        self.inference_version_combo.clear()

        # Получаем ID напрямую из itemData комбобокса
        inference_id = self.inference_combo.currentData()

        # Фильтруем версии по ID типа инференса
        if inference_id is not None:
            filtered_versions = [
                v for v in self.refs['inference_versions']
                if v.get('inference') == inference_id
            ]

            # Заполняем список версий
            for version in filtered_versions:
                self.inference_version_combo.addItem(version['version'], version.get('id'))

            logger.debug("Загружено %d версий для инференса '%s' (ID: %s)", len(filtered_versions), inference_type, inference_id)
        elif (inference_type or "").strip():
            # Имя есть, а записи под него нет — это уже аномалия справочника
            logger.warning("Не найден ID для типа инференса '%s'", inference_type)
        else:
            # Пустое имя — это очистка списка внутри `update_combos`, а не
            # поломка: `clear` шлёт `currentTextChanged('')` перед наполнением.
            # Раньше на каждое обновление справочников в консоль улетало
            # предупреждение, и настоящие расхождения тонули в этом шуме
            logger.debug("Список движков очищен, версии сброшены")

    # --- Транспорт замера ----------------------------------------------------

    @property
    def transport_mode(self) -> str:
        """Выбранный режим: замер по сети или через агент на сервере"""
        return self.transport_combo.currentData() or MODE_NETWORK

    def on_transport_changed(self, *_):
        """Показывает поля агента только тогда, когда они что-то значат"""
        remote = self.transport_mode == MODE_LOCAL
        self.service_group.setVisible(remote)
        # Адрес движка в удалённом режиме задаёт сервис, и поле бесполезно.
        # Не прячем его: вернувшись к замеру по сети, пользователь должен
        # увидеть прежний адрес, а не пустое место
        self.base_url_edit.setEnabled(not remote)

    def build_transport(self) -> Optional[Transport]:
        """
        Собирает транспорт по выбранному режиму

        Возвращает None, если удалённый режим выбран, но не заполнен: ругаться
        на пустой адрес до прогона дешевле, чем ловить это в потоке.
        """
        if self.transport_mode != MODE_LOCAL:
            return LocalTransport()

        url = self.service_url_edit.text().strip()
        token = self.service_token_edit.text().strip()

        if not url or not token:
            QMessageBox.warning(
                self, "Агент на сервере",
                "Для замера через агент нужны адрес сервиса и токен.\n\n"
                "Токен — тот же, с которым сервис запущен "
                "(переменная BENCHMARK_TOKEN)."
            )
            return None

        return ServiceTransport(url, token)

    def check_service_connection(self):
        """
        Кнопка «Проверить связь»: `GET /health`, а следом `GET /env`

        Проверка идёт до прогона и по своей воле пользователя: разъезд версий
        клиента и сервиса иначе обнаружился бы на готовых числах, которые
        уже никуда не годятся.
        """
        transport = self.build_transport()
        if not isinstance(transport, ServiceTransport):
            return

        self.check_service_btn.setEnabled(False)
        try:
            note = transport.preflight()
            environment = transport.environment()
            # Факты движка транспорт разбирает сам: окну незачем знать,
            # где у llama.cpp лежит квантование, а где оно у vLLM
            facts = transport.facts()
        except TransportError as e:
            self.service_status_label.setText(f"Связи нет: {e}")
            self.status_bar.showMessage("Сервис замеров недоступен")
            QMessageBox.critical(self, "Агент на сервере",
                                 f"Не удалось связаться с сервисом:\n\n{e}")
            return
        finally:
            self.check_service_btn.setEnabled(True)

        filled = self.apply_environment(environment, facts)
        lines = [note]
        if filled:
            lines.append("Из окружения сервера заполнено: " + ", ".join(filled)
                         + ". Поля остались редактируемыми.")
        mismatch = environment.get("environment_mismatch") or []
        if mismatch:
            lines.append("Расхождение конфигурации: " + "; ".join(str(m) for m in mismatch))

        # Паспорт машины: коротко на «Параметрах», подробно в логе. Он и есть
        # ответ на вопрос, почему числа этого сервера такие: плата, память
        # и то, в каком слоте стоит каждая карта
        short, detailed = self._hardware_summary(environment)
        if short:
            lines.append(short)

        self.service_status_label.setText("\n".join(lines))
        self.update_log("\n".join(lines + detailed))
        self.status_bar.showMessage("Сервис замеров на связи")

    @staticmethod
    def _hardware_summary(environment: Dict) -> tuple:
        """
        Паспорт машины из ответа `/env`: строка для сводки и подробности

        Пустой паспорт — не ошибка: замер по сети снимать железо неоткуда,
        а на сервере без правила sudo для `dmidecode` останутся неизвестны
        тип и частота памяти. Причина в обоих случаях лежит в `notes`
        и показывается как есть.

        Returns:
            (короткая строка или пусто, список подробных строк)
        """
        hardware = environment.get("hardware") or {}
        board = hardware.get("board") or {}
        cpu = hardware.get("cpu") or {}
        memory = hardware.get("memory") or {}
        cards = hardware.get("gpus") or []

        board_name = " ".join(str(x) for x in (board.get("vendor"), board.get("name")) if x)
        ram = ""
        if memory.get("total_mb"):
            ram = f"{round(memory['total_mb'] / 1024)} ГБ"
            if memory.get("kind"):
                ram += f" {memory['kind']}"
            if memory.get("configured_mts"):
                ram += f" {memory['configured_mts']} MT/s"

        short_parts = [part for part in (board_name, cpu.get("model"), ram) if part]
        short = ("Железо сервера: " + ", ".join(str(p) for p in short_parts)) \
            if short_parts else ""

        detailed = []
        if board_name:
            bios = " ".join(str(x) for x in (board.get("bios_version"),
                                             board.get("bios_date")) if x)
            detailed.append(f"Плата: {board_name}" + (f", BIOS {bios}" if bios else ""))
        if cpu.get("model"):
            counts = ", ".join(part for part in (
                f"{cpu['sockets']} сокета" if (cpu.get("sockets") or 0) > 1 else "",
                f"{cpu['cores']} ядер" if cpu.get("cores") else "",
                f"{cpu['threads']} потоков" if cpu.get("threads") else "",
            ) if part)
            detailed.append(f"Процессор: {cpu['model']}" + (f" ({counts})" if counts else ""))
        if ram:
            slots = ""
            if memory.get("slots_used") and memory.get("slots_total"):
                slots = f", слотов занято {memory['slots_used']} из {memory['slots_total']}"
            detailed.append(f"Память: {ram}{slots}")
        for module in memory.get("modules") or []:
            size = module.get("size_mb")
            detailed.append(
                f"    {module.get('locator') or '?'}: "
                f"{round(size / 1024) if size else '?'} ГБ "
                f"{module.get('kind') or ''} "
                f"{module.get('configured_mts') or module.get('speed_mts') or '?'} MT/s "
                f"{module.get('manufacturer') or ''} "
                f"{module.get('part_number') or ''}".rstrip()
            )

        for card in cards:
            link = card.get("link") or {}
            memory_mb = card.get("memory_total_mb")
            line = (f"GPU {card.get('index')}: {card.get('name') or '?'}, "
                    f"{round(memory_mb / 1024) if memory_mb else '?'} ГБ, "
                    f"{card.get('pci_bus_id') or '?'}")
            gen = link.get("observed_gen") or link.get("gen_current")
            width = link.get("observed_width") or link.get("width_current")
            if gen or width:
                line += f", PCIe Gen{gen or '?'} x{width or '?'}"
                if link.get("slot_max_gen") or link.get("slot_max_width"):
                    line += (f" (слот до Gen{link.get('slot_max_gen') or '?'} "
                             f"x{link.get('slot_max_width') or '?'})")
            if link.get("limited_by_slot"):
                line += " — карта упирается в плату"
            detailed.append(line)

        # Линк до прогона снят на простое: карта в покое уходит в Gen1, и без
        # этой оговорки «Gen1 x16» на сервере с Gen4 выглядел бы поломкой
        if cards and all((card.get("link") or {}).get("gen_current") == 1
                         for card in cards):
            detailed.append("Карты сейчас простаивают, поэтому линк показан "
                            "как Gen1: настоящее поколение шины замеряется "
                            "во время прогона и попадёт в историю.")

        for note in hardware.get("notes") or []:
            detailed.append(f"Не удалось узнать: {note}")

        return short, detailed

    def apply_environment(self, environment: Dict,
                          facts: Optional[Dict] = None) -> list:
        """
        Заполняет параметры тем, что движок сообщил о себе сам

        Это устраняет главный источник вранья в накопленной истории: карты,
        версия движка, модель и командная строка вбивались руками и потому
        расходились с тем, что на сервере действительно запущено. Поля
        остаются редактируемыми — прочитать удаётся не всё.

        `facts` — готовый разбор от транспорта (`engine_facts`): в нём есть
        только то, что удалось снять, поэтому «неизвестно» сюда не попадает.
        Разбирать сырое окружение второй раз здесь незачем, но старый сервис
        блока фактов не отдаёт — на этот случай остаётся откат к нему.
        """
        filled = []
        facts = facts or {}

        gpus = environment.get("gpus") or []
        names = [str(name) for name in (facts.get("gpu_models") or []) if name]
        if not names:
            names = [str(card.get("name") or "") for card in gpus if card.get("name")]
        if names:
            self.gpu_table.setRowCount(0)
            # Одинаковые карты сводим в одну строку с количеством — так же,
            # как их заводят руками
            for name in dict.fromkeys(names):
                self.add_gpu_row(name, names.count(name))
            filled.append(f"карты ({len(names)} шт.)")

        # Движок подставляем раньше версии: смена движка пересобирает список
        # версий, и версия, поставленная до него, исчезла бы вместе со списком
        engine = facts.get("engine") or environment.get("engine_kind")
        if engine:
            self._select_inference(str(engine))
            filled.append(f"движок ({engine})")

        version = facts.get("engine_version") or environment.get("engine_version")
        if version:
            self.inference_version_combo.setCurrentText(str(version))
            filled.append(f"версия движка ({version})")

        command = facts.get("launch") or environment.get("engine_command")
        if command:
            self.launch_edit.setText(str(command))
            filled.append("строка запуска движка")

        # Квантование поля в окне не имеет вовсе: раньше оно тонуло внутри
        # набранного руками названия модели, и в истории его не было
        model = facts.get("model") or environment.get("engine_model")
        if model:
            self.model_combo.setCurrentText(str(model))
            self._ensure_reference(references.KIND_MODEL, str(model))
            filled.append(f"модель ({model})")

        quantization = (facts.get("quantization")
                        or environment.get("engine_quantization"))
        if quantization:
            self.engine_quantization = str(quantization)
            filled.append(f"квантование ({quantization})")

        # Списки и таблицы справочников обновляем одним разом в конце: внутри
        # цикла подстановки они перестраивались бы под руками у пользователя
        self.update_combos()
        self.load_references_data()
        return filled

    def _select_inference(self, name: str) -> None:
        """
        Выбирает движок в списке, заводя запись справочника при первом появлении

        Список движков не редактируемый — опознанное название иначе некуда
        деть. Заводить запись приходится потому, что справочник свой: человек
        мог удалить оттуда SGLang, а движок на сервере оказаться именно им.
        """
        name = (name or "").strip()
        if not name:
            return

        index = self.inference_combo.findText(name)
        if index < 0:
            self._ensure_reference(references.KIND_INFERENCE, name)
            self.update_combos()
            index = self.inference_combo.findText(name)
        if index >= 0:
            self.inference_combo.setCurrentIndex(index)

    def _ask_base_model(self, model_name: str) -> Optional[object]:
        """
        Спрашивает, из каких весов собрана эта модель

        «unsloth/Qwen3.6-27B-NVFP4», «nvidia/Qwen3.6-27B-NVFP4» и
        «g0chu/Qwen3.6-27B-NVFP4-gguf» — одни веса и три записи справочника.
        Без базовой модели витрина покажет три строки вместо одной, а сравнить
        кванты между собой будет негде.

        Вопрос задаётся один раз на сборку и прогон не блокирует: замер важнее
        порядка в справочнике, а неотвеченный вопрос вернётся при выгрузке
        справочников на портал.

        Returns:
            Название базовой модели (строкой) или None, если человек отложил
        """
        guess = guess_base_model(model_name)
        confident = is_confident(guess)
        known = [item['name'] for item in (self.refs.get('base_models') or [])]

        box = QMessageBox(self)
        box.setWindowTitle("Базовая модель")
        box.setText(f"Из каких весов собрана «{model_name}»?")
        box.setInformativeText(
            "Базовая модель — это сами веса, а запись справочника — их сборка: "
            "издатель и квантование у одних и тех же весов бывают разными.\n\n"
            + ("Похоже на «%s»." % guess if confident else
               "Угадать не вышло: в имени нет размера модели, и «%s» может "
               "быть как сборкой, так и самими весами." % guess)
        )
        accept_btn = box.addButton(
            (f"Это «{guess}»" if confident else f"Завести «{guess}»"),
            QMessageBox.ButtonRole.AcceptRole)
        choose_btn = box.addButton("Выбрать другую…",
                                   QMessageBox.ButtonRole.ActionRole)
        box.addButton("Потом", QMessageBox.ButtonRole.RejectRole)
        # Неуверенное угадывание по умолчанию не принимается: решать человеку
        box.setDefaultButton(accept_btn if confident else choose_btn)

        box.exec()
        clicked = box.clickedButton()
        if clicked is accept_btn:
            return guess
        if clicked is not choose_btn:
            return None

        # Список редактируемый: базовой модели может ещё не быть в справочнике
        items = known or [guess]
        current = items.index(guess) if guess in items else 0
        name, ok = QInputDialog.getItem(
            self, "Базовая модель", f"Базовая модель для «{model_name}»:",
            items, current, True)
        if not ok or not str(name).strip():
            return None
        return str(name).strip()

    def _ensure_base_model(self, model_entry: Dict) -> bool:
        """
        Спрашивает базовую модель у сборки, у которой её нет, и проставляет

        Returns:
            True, если базовая теперь известна
        """
        if model_entry.get('base_model_id'):
            return True

        chosen = self._ask_base_model(model_entry.get('name') or "")
        if not chosen:
            return False

        try:
            base = references.ensure_base_model(chosen)
            references.set_base_model(model_entry['id'], base['id'])
        except Exception as e:  # noqa: BLE001 — замер важнее записи в справочник
            logger.error("Не удалось связать «%s» с базовой моделью «%s»: %s",
                         model_entry.get('name'), chosen, e)
            return False

        self.refs = references.all_references()
        logger.info("Сборка «%s» отнесена к базовой модели «%s»",
                    model_entry.get('name'), base['name'])
        return True

    def change_base_model(self, kind: str = references.KIND_MODEL):
        """Меняет базовую модель у выбранной сборки — по команде человека"""
        entry = self._selected_reference(references.KIND_MODEL)
        if entry is None:
            return

        known = [item['name'] for item in (self.refs.get('base_models') or [])]
        current = entry.get('base_model') or guess_base_model(entry.get('name') or "")
        items = known or ([current] if current else [])
        if not items:
            QMessageBox.information(
                self, "Справочники",
                "Заведите базовую модель — сборке нужно на что ссылаться")
            return

        name, ok = QInputDialog.getItem(
            self, "Базовая модель", f"Базовая модель для «{entry.get('name')}»:",
            items, items.index(current) if current in items else 0, True)
        if not ok:
            return

        try:
            if str(name).strip():
                base = references.ensure_base_model(str(name))
                references.set_base_model(entry['id'], base['id'])
            else:
                # Пустая строка снимает связь: сборку могли отнести не к тем
                # весам, и вернуть её в «не определено» должно быть чем
                references.set_base_model(entry['id'], None)
        except (ValueError, KeyError) as e:
            QMessageBox.warning(self, "Справочники", str(e))
            return

        self.refs = references.all_references()
        self.load_references_data()
        self.status_bar.showMessage(
            f"Базовая модель для «{entry.get('name')}»: {name or 'не определена'}")

    def _ensure_reference(self, kind: str, name: str,
                          inference_id: Optional[int] = None,
                          ask_base: bool = False) -> Optional[int]:
        """
        Номер записи справочника в локальной базе, заводя её при первом появлении

        Названия приходят из редактируемых списков и из данных сервиса,
        поэтому «нет такой записи» — обычное дело, а не ошибка человека.
        Виджеты здесь не трогаются: списки перечитываются одним разом тем,
        кто вызвал, — иначе комбобокс перестраивался бы посреди набора текста.

        Args:
            ask_base: спросить ли базовую модель у новой сборки. Спрашивают
                только там, где человек и так у окна: при заведении записи
                руками и перед запуском прогона. Факты, снятые с движка,
                вопросов не задают — прерывать ими замер нельзя
        """
        name = (name or "").strip()
        if not name:
            return None

        try:
            if kind == references.KIND_MODEL:
                entry = references.ensure_model(name)
                if ask_base:
                    self._ensure_base_model(entry)
            elif kind == references.KIND_BASE_MODEL:
                entry = references.ensure_base_model(name)
            elif kind == references.KIND_INFERENCE:
                entry = references.ensure_inference(name)
            elif kind == references.KIND_GPU:
                entry = references.ensure_gpu_model(name)
            elif kind == references.KIND_VERSION:
                if not inference_id:
                    return None
                entry = references.ensure_inference_version(inference_id, name)
            else:
                return None
        except Exception as e:  # noqa: BLE001 — замер важнее записи в справочник
            logger.error("Не удалось завести запись справочника «%s»: %s", name, e)
            return None

        self.refs = references.all_references()
        return entry['id']

    def start_benchmark(self):
        """Запускает бенчмарк"""
        # Описание стенда портал требует обязательно, а пустое обнаруживалось
        # только при отправке — после замера, когда стенд уже не перед глазами.
        # Проверяем до заведения справочников, чтобы отказ ничего не оставил
        if not self.description_edit.text().strip():
            self.tab_widget.setCurrentWidget(self.params_tab)
            self.description_edit.setFocus()
            QMessageBox.warning(
                self, "Описание стенда",
                "Заполните поле «Описание»: процессор, память, PCIe, драйвер, ОС.\n"
                "Без него портал не примет результат замера.")
            return

        # Собираем информацию о GPU. Номера справочника здесь не читаем:
        # комбобокс редактируемый, и его `currentData` после ручной правки
        # текста указывает на прежнюю запись. Имена разрешаются ниже
        gpu_models_names = []
        total_gpu_count = 0

        for row in range(self.gpu_table.rowCount()):
            combo_widget = self.gpu_table.cellWidget(row, 0)
            spin_widget = self.gpu_table.cellWidget(row, 1)

            if combo_widget and spin_widget:
                model_name = combo_widget.currentText().strip()
                count = spin_widget.value()

                for _ in range(count):
                    gpu_models_names.append(model_name)

                total_gpu_count += count

        # Если нет GPU, добавляем одну заглушку
        if not gpu_models_names:
            gpu_models_names = ["Unknown GPU"]
            total_gpu_count = 1

        # Собираем конфигурацию. Незнакомое название больше не повод отказать
        # в замере: справочник свой, и запись заводится сама. Раньше здесь
        # стоял отказ «не найдено в справочниках», и прогон не начинался, пока
        # человек не сходит на портал и не заведёт строку руками
        inference_name = self.inference_combo.currentText().strip()
        if not inference_name:
            QMessageBox.warning(self, "Ошибка", "Выберите движок инференса")
            return

        inference_ref_id = self._ensure_reference(references.KIND_INFERENCE, inference_name)
        logger.debug("Движок инференса: «%s» (запись %s)", inference_name, inference_ref_id)

        model_name = self.model_combo.currentText().strip()
        model_ref_id = self._ensure_reference(references.KIND_MODEL, model_name,
                                              ask_base=True)
        logger.debug("Модель: «%s» (запись %s)", model_name, model_ref_id)

        # Версия инференса — тоже справочник, и напечатанная руками версия
        # заводится ровно так же, как выбранная из списка
        inference_version_name = self.inference_version_combo.currentText().strip() or None
        inference_version_ref_id = None
        if inference_version_name:
            inference_version_ref_id = self._ensure_reference(
                references.KIND_VERSION, inference_version_name,
                inference_id=inference_ref_id,
            )

        # Карты заводим по именам: комбобокс редактируемый, и вписанная руками
        # карта раньше уносила прогон в отказ
        gpu_ref_ids = [
            self._ensure_reference(references.KIND_GPU, name)
            for name in gpu_models_names
        ]
        gpu_ref_ids = [gpu_id for gpu_id in gpu_ref_ids if gpu_id]

        # Новые записи должны сразу появиться в списках и в таблицах справочников
        self.update_combos()
        self.load_references_data()

        logger.debug("Карты: %s", list(zip(gpu_models_names, gpu_ref_ids)))

        config = {
            # Названия — то, чем прогон живёт: они уходят в замер, в базу
            # и в отчёт. Номера `*_ref_id` — записи локального справочника;
            # номера портала появляются только при отправке и хранятся
            # отдельно, чтобы одно нельзя было принять за другое
            'inference': inference_name,
            'inference_ref_id': inference_ref_id,
            'model': model_name,
            'model_ref_id': model_ref_id,
            # Квантование в окне не набирают: сюда попадает прочитанное
            # при проверке связи, а после прогона его уточнит сам замер
            'quantization': self.engine_quantization,
            'base_url': self.base_url_edit.text(),
            'launch': self.launch_edit.text(),
            'gpu_count': total_gpu_count,
            'gpu_models': gpu_models_names,
            'gpu_ref_ids': gpu_ref_ids,
            'api_key': self.api_key_edit.text(),
            'description': self.description_edit.text(),
            'parallel': self.parallel_spin.value(),
            'runs': self.runs_spin.value(),
            'long_tokens': self.long_tokens_spin.value(),
            'inference_version': inference_version_name,
            'inference_version_ref_id': inference_version_ref_id,
            'is_docker': self.docker_checkbox.isChecked(),
        }
        # Флаги тестов уходят ключами вида `run_<идентификатор>`: их же читает
        # `RunConfig.from_dict` и под теми же именами хранит QSettings
        config.update({
            f"run_{test_id}": checkbox.isChecked()
            for test_id, checkbox in self.test_checkboxes.items()
        })

        # Проверяем обязательные поля
        if not config['model'] or not config['base_url']:
            QMessageBox.warning(self, "Ошибка", "Заполните обязательные поля: модель и URL API сервера")
            return

        # Тест без собственного запуска (пропускная способность) сам по себе
        # ничего не измерит — считать его выбранным тестом нельзя
        runnable = [
            test_id for test_id, checkbox in self.test_checkboxes.items()
            if checkbox.isChecked() and TESTS_BY_ID[test_id].run is not None
        ]
        if not runnable:
            QMessageBox.warning(self, "Ошибка", "Выберите хотя бы один тест для запуска")
            return

        transport = self.build_transport()
        if transport is None:
            return

        # `GET /health` до первого замера, а не после: разъехавшиеся версии
        # клиента и сервиса иначе обнаружились бы на готовых числах
        try:
            note = transport.preflight()
        except TransportError as e:
            self.status_bar.showMessage("Прогон не запущен: транспорт недоступен")
            QMessageBox.critical(
                self, "Прогон не запущен",
                f"Замер через агент на сервере не начат:\n\n{e}"
            )
            return

        # Строку помечает тот, кто её посчитает: сервис отдаст «local»
        # независимо от того, что здесь выбрано, но в CSV должно попасть
        # верное значение и в случае, если результат придёт без пометки
        config['measure_mode'] = transport.mode

        # Сохраняем конфигурацию для дальнейшего использования
        self.current_config = config

        # Создаем поток для выполнения бенчмарка
        self.worker = BenchmarkWorker(config, transport)
        self.worker.progress.connect(self.update_log)
        self.worker.finished.connect(self.on_benchmark_finished)
        self.worker.error.connect(self.on_benchmark_error)

        # Настраиваем интерфейс на время выполнения
        self.start_button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Индикатор выполнения
        self.log_text.clear()
        self.update_log(f"Режим замера: {transport.title}.")
        if note:
            self.update_log(note)

        # Запускаем поток
        self.worker.start()

    def update_log(self, message):
        """Обновляет лог выполнения"""
        self.log_text.append(message)
        self.log_text.verticalScrollBar().setValue(self.log_text.verticalScrollBar().maximum())

    def _adopt_run_facts(self, run: RunResult) -> list:
        """
        Переносит в шапку прогона то, что движок сообщил о себе сам

        Человек в окне ошибается: пишет не ту модель, забывает обновить версию
        движка после пересборки, а квантования обычно не знает вовсе. Замер
        знает это точнее, поэтому фактическое значение вытесняет введённое,
        а введённое остаётся только там, где факта нет. Что откуда взялось,
        помечено в `sources` и видно в отчёте отдельной колонкой.

        Возвращает список замен для лога: молча подменять то, что человек
        набрал руками, нельзя — он должен увидеть, что ошибся.
        """
        if not self.current_config:
            return []

        target = run.target if isinstance(run.target, dict) else {}
        sources = target.get('sources') if isinstance(target.get('sources'), dict) else {}
        if not sources:
            return []

        # Происхождение целиком уезжает в базу: строка истории должна помнить,
        # чему в ней верить, даже когда полного JSON прогона рядом нет
        self.current_config['meta_sources'] = dict(sources)

        replaced = []

        def measured(field: str) -> bool:
            return sources.get(field) == SOURCE_ENGINE and bool(target.get(field))

        def note(title: str, before: object, after: object):
            if str(before or "") and str(before) != str(after):
                replaced.append(f"{title}: «{before}» → «{after}»")

        if measured('model'):
            actual = str(target['model'])
            note("модель", self.current_config.get('model'), actual)
            self.current_config['model'] = actual
            self.current_config['model_ref_id'] = self._ensure_reference(
                references.KIND_MODEL, actual)
            self.model_combo.setCurrentText(actual)

        if measured('quantization'):
            actual = str(target['quantization'])
            note("квантование", self.current_config.get('quantization'), actual)
            self.current_config['quantization'] = actual

        # Движок — раньше версии: его смена пересобирает список версий, и
        # версия, подставленная до него, была бы стёрта этим же списком
        if measured('inference'):
            actual = str(target['inference'])
            note("движок", self.current_config.get('inference'), actual)
            self.current_config['inference'] = actual
            self.current_config['inference_ref_id'] = self._ensure_reference(
                references.KIND_INFERENCE, actual)
            self._select_inference(actual)

        if measured('inference_version'):
            actual = str(target['inference_version'])
            note("версия движка", self.current_config.get('inference_version'), actual)
            self.current_config['inference_version'] = actual
            self.current_config['inference_version_ref_id'] = self._ensure_reference(
                references.KIND_VERSION, actual,
                inference_id=self.current_config.get('inference_ref_id'))
            self.inference_version_combo.setCurrentText(actual)

        if measured('launch_args'):
            actual = str(target['launch_args'])
            if actual != (self.current_config.get('launch') or ""):
                replaced.append("строка запуска движка снята с самого процесса")
            self.current_config['launch'] = actual
            self.launch_edit.setText(actual)

        if measured('gpu_models'):
            names = [str(name) for name in (target.get('gpu_models') or []) if name]
            if names and names != list(self.current_config.get('gpu_models') or []):
                replaced.append("видеокарты: " + ", ".join(dict.fromkeys(names)))
            if names:
                self.current_config['gpu_models'] = names
                self.current_config['gpu_count'] = target.get('gpu_count') or len(names)
                self.current_config['gpu_ref_ids'] = [
                    gpu_id for gpu_id in
                    (self._ensure_reference(references.KIND_GPU, name) for name in names)
                    if gpu_id
                ]
                self.gpu_table.setRowCount(0)
                for name in dict.fromkeys(names):
                    self.add_gpu_row(name, names.count(name))

        self.update_combos()
        self.load_references_data()
        return replaced

    def on_benchmark_finished(self, run: RunResult):
        """Обработка завершения бенчмарка"""
        self.current_run = run
        # Плоский словарь метрик — то, что понимают база, портал и таблица.
        # Схема прогона остаётся рядом: в ней статусы тестов и подробности
        self.current_results = run.flat_metrics()

        # Фактическое всегда главнее набранного руками: замер знает движок
        # точнее, чем человек, заполнявший форму
        replaced = self._adopt_run_facts(run)
        if replaced:
            self.update_log(
                "Шапка прогона поправлена по данным движка — " + "; ".join(replaced)
            )
        # Свежий прогон в базе ещё не лежит: сохранение остаётся решением
        # человека, а номер строки появится после него
        self.current_run_pk = None
        self.capacity_tab.set_current_run(run)

        # Обновляем таблицу результатов
        self.show_report()

        # Обновляем интерфейс
        self.start_button.setEnabled(True)
        self.send_to_api_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.status_bar.showMessage("Бенчмарк завершен успешно")

        # Переключаемся на вкладку результатов
        self.tab_widget.setCurrentIndex(1)

        # Останавливаем поток
        self.worker.quit()
        self.worker.wait()

    def on_benchmark_error(self, error_msg):
        """Обработка ошибки бенчмарка"""
        logger.error("GUI: Получена ошибка из worker: %s", error_msg)

        self.start_button.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.status_bar.showMessage(f"Ошибка: {error_msg}")
        QMessageBox.critical(self, "Ошибка", f"Произошла ошибка при выполнении бенчмарка:\n{error_msg}")

        # Останавливаем поток
        self.worker.quit()
        self.worker.wait()

    # --- Экспресс-замер ------------------------------------------------------

    def start_express(self):
        """Запускает быстрый замер генерации на одной задаче"""
        if self.express_worker is not None and self.express_worker.isRunning():
            return

        prompt = self.express_prompt.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "Экспресс-замер",
                                "Задача пустая — мерить нечего.")
            return

        model = self.model_combo.currentText().strip()
        base_url = self.base_url_edit.text().strip()
        if not model or not base_url:
            QMessageBox.warning(
                self, "Экспресс-замер",
                "Заполните модель и адрес движка на вкладке «Параметры»: "
                "экспресс идёт прямо к движку, а не через агент."
            )
            return

        options = {
            'base_url': base_url,
            'model': model,
            'api_key': self.api_key_edit.text() or "local",
            'prompt': prompt,
            'max_tokens': self.express_tokens.value(),
            'parallel': self.express_parallel.value(),
            'cold': self.express_cold.isChecked(),
        }

        self.express_worker = ExpressWorker(options)
        self.express_worker.progress.connect(self.express_status.setText)
        self.express_worker.finished.connect(self.on_express_finished)
        self.express_worker.error.connect(self.on_express_error)

        self.express_button.setEnabled(False)
        self.express_status.setText("Замер идёт...")
        self.status_bar.showMessage("Экспресс-замер...")
        self.express_worker.start()

    def on_express_finished(self, result):
        """Кладёт замер в таблицу сессии и показывает ответ модели"""
        self.express_button.setEnabled(True)
        self._stop_express_worker()

        if result.error and not result.ok:
            self.express_status.setText(f"Замер не удался: {result.error}")
            self.status_bar.showMessage("Экспресс-замер не удался")
            QMessageBox.warning(self, "Экспресс-замер",
                                f"Движок не ответил:\n\n{result.error}")
            return

        self.express_runs.append(result)
        self._fill_express_table()
        self.express_answer.setPlainText(result.text)
        self.status_bar.showMessage("Экспресс-замер готов")

    def on_express_error(self, message: str):
        """Ошибка вне обработчика замера"""
        self.express_button.setEnabled(True)
        self._stop_express_worker()
        self.express_status.setText(f"Замер не удался: {message}")
        self.status_bar.showMessage("Экспресс-замер не удался")
        QMessageBox.critical(self, "Экспресс-замер",
                             f"Замер не выполнен:\n\n{message}")

    def _stop_express_worker(self):
        """Останавливает поток замера"""
        if self.express_worker is not None:
            self.express_worker.quit()
            self.express_worker.wait()
            self.express_worker = None

    def clear_express(self):
        """Убирает замеры сессии"""
        self.express_runs = []
        self.express_table.setRowCount(0)
        self.express_answer.clear()
        self.status_bar.showMessage("Экспресс-замеры очищены")

    @staticmethod
    def _express_key(result) -> tuple:
        """
        Условия замера, при которых его вообще можно с чем-то сравнивать

        Другая задача, другой потолок токенов или другое число параллельных
        запросов означают другой ряд: изменение к предыдущему замеру считается
        только внутри ряда, иначе оно врёт.
        """
        return (result.prompt, result.max_tokens, result.parallel, result.cold)

    @staticmethod
    def _express_main(result) -> Optional[float]:
        """Главное число замера: под нагрузкой это суммарная скорость"""
        return result.throughput_tps if result.parallel > 1 else result.gen_tps

    def _express_note(self, result) -> str:
        """Чем этот замер отличается от идеального"""
        notes = []
        if not result.cold:
            notes.append("без анти-кэш-маркера")
        if result.cache_hit:
            notes.append("движок читал из кэша — TTFT занижен")
        if not result.truncated:
            notes.append("ответ кончился раньше потолка")
        failed = [item for item in result.requests if item.error]
        if failed:
            notes.append(f"не состоялось запросов: {len(failed)}")
        if not result.determinism_guaranteed:
            notes.append("движок не принял seed")
        return "; ".join(notes)

    def _fill_express_table(self):
        """Перерисовывает таблицу замеров вместе с изменением к предыдущему"""

        def text(value, digits=1) -> str:
            return f"{value:.{digits}f}" if value is not None else "—"

        self.express_table.setRowCount(len(self.express_runs))
        for row, result in enumerate(self.express_runs):
            # Предыдущий замер того же ряда: сравнивать с замером на другой
            # задаче или другом потолке токенов нельзя
            previous = None
            for earlier in reversed(self.express_runs[:row]):
                if self._express_key(earlier) == self._express_key(result):
                    previous = earlier
                    break

            current = self._express_main(result)
            before = self._express_main(previous) if previous else None
            if current and before:
                change = (current - before) / before * 100.0
                delta = f"{change:+.1f}%"
                color = COLOR_GOOD if change >= 0 else COLOR_BAD
            else:
                delta, color = "—", COLOR_MUTED

            values = [
                str(row + 1),
                result.finished_at if hasattr(result, "finished_at") else "",
                str(result.parallel),
                str(result.max_tokens),
                str(result.prompt_tokens or "—"),
                str(result.completion_tokens or "—"),
                text(result.ttft, 3),
                text(result.gen_tps),
                delta,
                text(result.decode_tps),
                text(result.throughput_tps) if result.parallel > 1 else "—",
                self._express_note(result),
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == self.EXPRESS_COLUMNS.index("Изменение"):
                    item.setForeground(QColor(color))
                self.express_table.setItem(row, column, item)

        self.express_table.scrollToBottom()

    def _report_params(self) -> Dict:
        """
        Шапка отчёта: то, что знает о прогоне окно, а не сам замер

        Свежий прогон приносит часть этого в `target`, строка истории —
        в своих колонках. Отчёт берёт и то, и другое: он обязан одинаково
        строиться в обоих случаях.
        """
        config = self.current_config or {}
        return {
            'model': config.get('model'),
            'quantization': config.get('quantization'),
            'inference': config.get('inference'),
            'inference_version': config.get('inference_version'),
            # Происхождение полей: по нему отчёт помечает, что снято замером,
            # а что набрано руками
            'meta_sources': config.get('meta_sources'),
            'base_url': config.get('base_url'),
            'launch': config.get('launch'),
            'description': config.get('description'),
            'gpu_count': config.get('gpu_count'),
            'gpu_models': config.get('gpu_models'),
            'parallel': config.get('parallel'),
            'runs': config.get('runs'),
            'long_tokens': config.get('long_tokens'),
            'is_docker': config.get('is_docker'),
            'measure_mode': (self.current_results or {}).get('measure_mode'),
            'run_id': config.get('run_id'),
        }

    def show_report(self, hardware: Optional[Dict] = None):
        """
        Строит отчёт по тому, что лежит на «Результатах»

        Единственный источник — JSON прогона: он же уходит в базу, он же
        приезжает от сервиса по сети, он же поднимается из истории. Строка,
        сохранённая до появления полного JSON, отчёта без графиков всё равно
        не лишается: у неё есть медианы, и раздел с числами строится по ним.
        """
        data = self.current_run.to_dict() if self.current_run else {}
        report = build_report(data, params=self._report_params(),
                              hardware=hardware, metrics=self.current_results)
        self.report_view.show_report(report)

    def clear_results(self):
        """Очищает вкладку результатов"""
        if self.current_results:
            reply = QMessageBox.question(
                self,
                "Очистить результаты",
                "Убрать текущий отчёт со вкладки?\n\n"
                "Уже сохранённое в базу и отправленное на портал это не затронет — "
                "строку всегда можно поднять обратно на вкладке «История»."
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self.current_results = None
        self.current_config = None
        self.current_run = None
        self.current_run_pk = None
        self.report_view.clear()
        self.send_to_api_btn.setEnabled(False)
        self.status_bar.showMessage("Результаты очищены")

    def _ask_save_target(self) -> Optional[str]:
        """
        Спрашивает, куда класть результат: новой строкой или поверх прежней

        Замер часто повторяют, чтобы уточнить уже сохранённый: поменяли флаг
        запуска, пересняли на трезвой машине, добрали пропущенный тест. Тогда
        нужна не вторая строка рядом, а та же самая с новыми числами — иначе
        история копится из почти одинаковых прогонов, и среди них уже не найти
        тот, что уехал на портал.

        Returns:
            `SAVE_SAME`, `SAVE_NEW`, `SAVE_OVERWRITE` — или None, если человек
            закрыл вопрос отказом
        """
        box = QMessageBox(self)
        box.setWindowTitle("Сохранение прогона")
        box.setText("Как сохранить этот замер?")

        lines = [
            "«Новой строкой» — в истории появится ещё один прогон.",
            "«Поверх прежнего» — числа выбранной строки заменятся новыми. "
            "Её номер в базе сохранится, а вместе с ним и связь с порталом: "
            "отправка после этого обновит там ту же карточку.",
        ]

        same_btn = None
        if self.current_run_pk is not None:
            lines.insert(0, f"Этот прогон уже лежит в базе под номером "
                            f"{self.current_run_pk}.")
            same_btn = box.addButton(f"Обновить строку №{self.current_run_pk}",
                                     QMessageBox.ButtonRole.AcceptRole)

        box.setInformativeText("\n\n".join(lines))
        new_btn = box.addButton("Новой строкой", QMessageBox.ButtonRole.AcceptRole)
        overwrite_btn = box.addButton("Поверх прежнего…",
                                      QMessageBox.ButtonRole.ActionRole)
        box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(same_btn or new_btn)

        box.exec()
        clicked = box.clickedButton()
        if same_btn is not None and clicked is same_btn:
            return self.SAVE_SAME
        if clicked is new_btn:
            return self.SAVE_NEW
        if clicked is overwrite_btn:
            return self.SAVE_OVERWRITE
        return None

    def _pick_run_to_overwrite(self, history: list) -> Optional[Dict]:
        """Строка истории, поверх которой ляжет замер, — или None при отказе"""
        return pick_run(self, history)

    def _confirm_overwrite(self, item: Dict) -> bool:
        """
        Переспрашивает перед заменой чужих чисел своими

        Перезапись необратима: прежние метрики строки, её статусы тестов
        и снятый тогда паспорт железа исчезают. Показываем, что именно
        заменяется, — по одному номеру строки этого не понять.
        """
        portal_id = item.get('portal_id')
        lines = [
            f"Прогон №{item.get('id')} от {item.get('saved_at')}:",
            f"    {item.get('description') or 'без описания'}",
            f"    {item.get('model') or '?'} · {item.get('inference') or '?'}",
            "",
            "Его числа, статусы тестов и паспорт железа заменятся текущим "
            "замером. Отменить это нельзя.",
        ]
        if portal_id:
            lines += [
                "",
                f"Строка уже на портале под номером {portal_id}. Номер "
                "сохранится: следующая отправка обновит там ту же карточку, "
                "а не заведёт вторую.",
            ]
        lines += ["", "Перезаписать?"]

        reply = QMessageBox.question(self, "Перезапись прогона", "\n".join(lines))
        return reply == QMessageBox.StandardButton.Yes

    def _after_save(self, run_pk: int):
        """
        Подтягивает в текущий конфиг то, что о строке знает база

        Ради `portal_id` прежде всего: перезаписанная строка могла уже уехать
        на портал, и отправка обязана увидеть её номер — иначе вместо
        обновления карточки на портале появится вторая.
        """
        self.current_run_pk = run_pk
        stored = db.config_of(run_pk)
        if self.current_config is not None:
            self.current_config['portal_id'] = stored.get('portal_id')
            self.current_config['portal_sent_at'] = stored.get('portal_sent_at')
        self.load_history()

    def save_results_to_db(self):
        """Сохраняет прогон в локальную базу — новой строкой или поверх прежней"""
        if not self.current_results or not self.current_config:
            QMessageBox.information(self, "Информация", "Нет результатов для сохранения")
            return

        history = db.list_runs()
        # Вопрос задаётся, только когда есть из чего выбирать: в пустой базе
        # перезаписывать нечего, и спрашивать не о чем
        target = self._ask_save_target() if history else self.SAVE_NEW
        if target is None:
            self.status_bar.showMessage("Сохранение отменено")
            return

        run_pk = self.current_run_pk if target == self.SAVE_SAME else None
        if target == self.SAVE_OVERWRITE:
            item = self._pick_run_to_overwrite(history)
            if not item or not item.get('id'):
                self.status_bar.showMessage("Сохранение отменено")
                return
            if not self._confirm_overwrite(item):
                self.status_bar.showMessage("Перезапись отменена")
                return
            run_pk = int(item['id'])

        try:
            # Незапущенный тест остаётся пустым, а не нулём: ноль читался бы
            # как «померили и получилось ноль»
            config = RunConfig.from_dict(self.current_config)

            # Один замер — одна строка: идентификатор прогона в базе уникален.
            # Спросить об этом надо до записи, иначе человек получил бы вместо
            # объяснения ошибку уникальности из SQLite
            twin = db.run_pk_by_run_id(config.run_id or "")
            if twin and twin != run_pk:
                where = (f"Этот замер уже лежит в базе строкой №{twin}."
                         if run_pk is None else
                         f"Этот замер уже лежит в базе строкой №{twin}, "
                         f"а положить его просят поверх №{run_pk}.")
                QMessageBox.information(
                    self, "Сохранение",
                    f"{where} Второй строкой он лечь не может: у прогона один "
                    "идентификатор.\n\nЧтобы обновить числа той строки, "
                    f"сохраните ещё раз и выберите «Обновить строку №{twin}» "
                    "или «Поверх прежнего»."
                )
                self.status_bar.showMessage(f"Замер уже сохранён строкой №{twin}")
                return

            if run_pk is None:
                run_pk = db.save_run(config, self.current_results, self.current_run)
                message = f"Прогон сохранён в базу под номером {run_pk}"
            else:
                db.update_run(run_pk, config, self.current_results, self.current_run)
                message = f"Прогон №{run_pk} перезаписан новым замером"

            self._after_save(run_pk)

            portal_id = (self.current_config or {}).get('portal_id')
            note = ""
            if portal_id:
                note = (f"\n\nНа портале эта строка лежит под номером {portal_id}. "
                        "Отправка обновит её, а не заведёт вторую.")

            self.status_bar.showMessage(message)
            QMessageBox.information(self, "Сохранение",
                                    f"{message}:\n{db.DB_FILE}{note}")

        except Exception as e:
            logger.error("Ошибка сохранения прогона в базу: %s", e)
            self.status_bar.showMessage(f"Ошибка сохранения: {str(e)}")
            QMessageBox.critical(self, "Ошибка",
                                 f"Не удалось сохранить прогон в базу:\n{str(e)}")

    def _portal_reference(self, kind: str, local_id: Optional[int], name: Optional[str],
                          inference_ref_id: Optional[int] = None) -> Optional[int]:
        """
        Номер записи справочника на портале, заводя её там при отсутствии

        Прогон живёт названиями, а портал принимает только числа. Локальная
        запись могла появиться от сервиса, из строки истории или из напечатанного
        руками названия — поэтому сперва находим её у себя по названию, и лишь
        потом спрашиваем номер портала.
        """
        name = (name or "").strip()
        if not local_id and not name:
            return None

        if not local_id:
            local_id = self._ensure_reference(kind, name, inference_id=inference_ref_id)
        if not local_id:
            return None

        try:
            portal_id = portal_id_for(kind, local_id, self.api_manager)
        except Exception as e:  # noqa: BLE001 — сеть отказывает по-разному
            logger.error("Не удалось получить номер портала для «%s»: %s", name, e)
            return None

        if portal_id:
            # Пометка «на портале» в таблице справочников должна появиться сразу
            self.refs = references.all_references()
            self.load_references_data()
        return portal_id

    def _confirm_base_metrics(self) -> bool:
        """
        Спрашивает про скорости, которых прогон не мерил

        Поля скоростей портал принимает обязательными и `null` не хранит,
        поэтому пропущенный или провалившийся замер уезжает туда нулём —
        и становится неотличим от честно замеренного нуля. Исправить это
        потом нечем: ни обновлять, ни удалять записи портал не умеет,
        опубликованное остаётся навсегда. Значит выбор делается здесь,
        руками и с перечислением того, что именно уедет нулём.

        Недостоверный замер (`unreliable`) отправку не запрещает: число там
        настоящее, посчитанное по дошедшим запросам, а не выдуманное нами.
        Но сказать о нём надо в том же окне — пометки «замер неполон» портал
        не хранит тоже, и на его таблице такая строка будет выглядеть
        полноценной.

        Returns:
            True — отправлять можно; False — человек отказался
        """
        notes = base_metrics_review(self.current_results or {}, self.current_run)
        if not notes:
            return True

        zeros = [note for note in notes if note.kind == METRIC_MISSING]
        partial = [note for note in notes if note.kind == METRIC_UNRELIABLE]

        lines = []
        if zeros:
            lines.append(
                "Портал не хранит пустых клеток: метрика без числа уедет туда "
                "нулём, и отличить его от замеренного будет нельзя."
            )
            lines.append("")
            lines.append("Уедут нулём:")
            lines += [f"    • «{note.title}» — {note.reason}" for note in zeros]

        if partial:
            if lines:
                lines.append("")
            lines.append("Число есть, но замер неполон, а пометки об этом "
                         "портал не хранит:")
            lines += [f"    • «{note.title}» — {note.reason}" for note in partial]

        lines.append("")
        lines.append("Обновить или удалить запись портал не умеет: "
                     "отправленное останется на нём навсегда.")
        lines.append("")
        lines.append("Отправить всё равно?")

        title = "Часть скоростей не замерена" if zeros else "Замер неполон"
        reply = QMessageBox.question(self, title, "\n".join(lines))
        if reply != QMessageBox.StandardButton.Yes:
            self.status_bar.showMessage(
                "Отправка отменена: " + ("часть скоростей не замерена"
                                         if zeros else "замер неполон")
            )
            return False

        # Согласие тоже должно остаться в логе прогона: по нему потом видно,
        # чем строка на портале отличается от того, что было замерено
        if zeros:
            self.update_log(
                "Внимание: на портал уходят нулями метрики, которых прогон "
                "не мерил — " + ", ".join(f"«{note.title}»" for note in zeros)
                + ". Исправить запись на портале нельзя."
            )
        if partial:
            self.update_log(
                "Внимание: на портал уходят числа неполных замеров — "
                + ", ".join(f"«{note.title}»" for note in partial)
                + ". Пометки о недостоверности портал не хранит."
            )
        return True

    def send_results_to_api(self):
        """Отправляет результаты в API"""
        if not self.current_results or not self.current_config:
            QMessageBox.warning(self, "Ошибка", "Нет результатов для отправки")
            return

        # Описание стенда портал требует обязательно и на пустое отвечает
        # 400 — а в окне это читалось как «API не вернул ID». Спрашиваем
        # до входа и до заведения справочников, чтобы не ходить в сеть зря
        if not self._ensure_description():
            return

        # Портал закрыл создание записей от анонимов: без входа запрос всё
        # равно вернётся отказом, только объяснением это не будет
        if not self.require_authorization("Отправка результатов на портал"):
            return

        # Прогон, уже уехавший на портал, второй раз отправляется только
        # осознанно: по умолчанию его карточка там обновляется, а не заводится
        # вторая с теми же числами
        sent_id = (self.current_config or {}).get('portal_id')
        mode = self.PORTAL_CREATE
        if sent_id:
            mode = self._ask_portal_target(sent_id)
            if mode is None:
                self.status_bar.showMessage("Отправка отменена: прогон уже на портале")
                return

        # Скорости, которых прогон не мерил, портал получит нулями: пустых
        # значений он не принимает. Спрашиваем до отправки — потом исправлять
        # будет нечем
        if not self._confirm_base_metrics():
            return

        try:
            self.status_bar.showMessage("Отправка результатов в API...")
            self.send_to_api_btn.setEnabled(False)

            # Портал принимает справочники только своими номерами, а записи
            # у нас локальные — недостающие заводятся на портале здесь же.
            # Раньше вместо этого отправка отказывала и отсылала человека
            # заводить строку руками
            model_id = self._portal_reference(
                references.KIND_MODEL, self.current_config.get('model_ref_id'),
                self.current_config.get('model')
            )
            if not model_id:
                raise Exception("Модель не удалось завести на портале")

            inference_id = self._portal_reference(
                references.KIND_INFERENCE, self.current_config.get('inference_ref_id'),
                self.current_config.get('inference')
            )
            if not inference_id:
                raise Exception("Движок инференса не удалось завести на портале")

            inference_version_id = self._portal_reference(
                references.KIND_VERSION,
                self.current_config.get('inference_version_ref_id'),
                self.current_config.get('inference_version'),
                inference_ref_id=self.current_config.get('inference_ref_id'),
            )
            # Карты разрешаем по локальным номерам, если они уже собраны:
            # иначе на каждую карту уходило бы повторное чтение справочника
            # целиком, а имена ещё и разрешались бы заново
            gpu_names = list(self.current_config.get('gpu_models') or [])
            gpu_ref_ids = list(self.current_config.get('gpu_ref_ids') or [])
            gpu_model_ids = []
            for index, name in enumerate(gpu_names):
                local_id = gpu_ref_ids[index] if index < len(gpu_ref_ids) else None
                portal_gpu = self._portal_reference(references.KIND_GPU, local_id, name)
                if portal_gpu:
                    gpu_model_ids.append(portal_gpu)

            if not gpu_model_ids:
                raise Exception("Карты не удалось завести на портале")

            # Группируем GPU по ID и считаем количество
            from collections import Counter
            gpu_counts = Counter(gpu_model_ids)

            # Формируем массив gpu_configs
            gpu_configs = [
                {"gpu_model": gpu_id, "count": count}
                for gpu_id, count in gpu_counts.items()
            ]

            logger.debug("GPU configs: %s", gpu_configs)

            # Формируем payload для отправки
            payload = {
                "description": self.current_config['description'][:255],
                "model_name": model_id,
                "inference": inference_id,
                "inference_version": inference_version_id,
                "launch_params": self.current_config['launch'],
                "parallel_count": self.current_config['parallel'],
                "gpu_configs": gpu_configs,
                "is_docker": self.current_config.get('is_docker', False),
            }
            # Базовые метрики собираются из реестра, а не перечисляются здесь
            # руками: перечисление жило вторым списком тех же полей, и ноль
            # вместо непомеренного замера правился бы в двух местах
            payload.update(base_metrics_payload(self.current_results))
            payload.update(extended_metrics_payload(self.current_results))

            # Обе лестницы лежат в деталях своих тестов, а не в плоских
            # метриках: портал рисует по ним графики «контекст — скорость»
            # и «длина промпта — TTFT»
            for field, curve in (
                ("context_curve", context_curve_payload(self.current_run)),
                ("prefill_curve", prefill_curve_payload(self.current_run)),
                ("capacity_curve", capacity_curve_payload(self.current_run)),
            ):
                if curve:
                    payload[field] = curve

            # Снимок стенда: плата, процессор, память, карты с шириной линка
            # PCIe и телеметрией до и после нагрузки. Портал показывает его
            # разобранным; без него карточка прогона знает о железе только
            # строку описания, набранную здесь же руками
            for field, value in (
                ("environment", environment_payload(self.current_run)),
                ("environment_mismatch", environment_mismatch_payload(self.current_run)),
            ):
                if value:
                    payload[field] = value

            logger.debug("Отправка результатов: %s", payload)

            # Нужен именно номер: портал отвечает всей записью, и раньше
            # словарь уезжал дальше как номер — в окно вместо цифры и в базу,
            # где ронял пометку об отправке
            if mode == self.PORTAL_UPDATE:
                result_id, payload = self._portal_update(int(sent_id), payload)
                done = f"Карточка №{result_id} на портале обновлена"
            else:
                result_id, payload = self._portal_create(payload)
                done = f"Результаты отправлены на портал под номером {result_id}"

            logger.info("%s", done)
            self.current_config['portal_id'] = result_id
            note = self._remember_portal_id(result_id, payload)
            self.status_bar.showMessage(done)
            QMessageBox.information(self, "Успех", done + "." + note)

        except PortalError as e:
            # Портал объяснил, почему не даёт править запись. Пересказывать это
            # как «не удалось отправить» нельзя: отправка-то как раз возможна,
            # невозможно именно обновление
            logger.error("Портал отказал в обновлении записи: %s", e)
            self.status_bar.showMessage(f"Обновление не прошло: {e}")
            QMessageBox.critical(self, "Портал", str(e))
        except Exception as e:
            logger.error("Ошибка отправки результатов: %s", e)
            import traceback
            logger.error(traceback.format_exc())

            self.status_bar.showMessage(f"Ошибка отправки: {str(e)}")
            QMessageBox.critical(self, "Ошибка", f"Не удалось отправить результаты в API:\n{str(e)}")
        finally:
            self.send_to_api_btn.setEnabled(True)

    def _ensure_description(self) -> bool:
        """
        Добивается непустого описания стенда перед отправкой на портал

        Поле на портале обязательное, а набирают его до замера и легко
        оставляют пустым. Подсказкой идёт текст с «Параметров» — обычно стенд
        тот же. Введённое сохраняется в строку истории, чтобы повторная
        отправка не спрашивала снова.

        Returns:
            True — описание есть; False — человек отказался его вводить
        """
        if (self.current_config.get('description') or "").strip():
            return True

        text, ok = QInputDialog.getText(
            self, "Описание стенда",
            "Портал не принимает результат без описания стенда.\n"
            "Опишите машину: процессор, память, PCIe, драйвер, ОС.",
            QLineEdit.EchoMode.Normal, self.description_edit.text().strip(),
        )
        text = (text or "").strip()
        if not ok or not text:
            self.status_bar.showMessage("Отправка отменена: нет описания стенда")
            return False

        self.current_config['description'] = text
        if self.current_run_pk is not None:
            try:
                db.set_description(self.current_run_pk, text)
            except Exception as e:  # noqa: BLE001 — база не повод не отправить
                logger.error("Не удалось сохранить описание прогона %s: %s",
                             self.current_run_pk, e)
        return True

    def _ask_portal_target(self, portal_id: int) -> Optional[str]:
        """
        Спрашивает, обновлять ли карточку на портале или заводить вторую

        Обновление — обычный случай: прогон перезамерили и хотят, чтобы
        на сайте лежали новые числа под тем же адресом. Вторая строка нужна
        редко (например, тот же стенд, но другие флаги запуска, и обе строки
        должны стоять рядом), поэтому она не по умолчанию, и в тексте сказано,
        чем она обернётся.

        Returns:
            `PORTAL_UPDATE`, `PORTAL_CREATE` — или None при отказе
        """
        sent_at = (self.current_config or {}).get('portal_sent_at') or ""
        lines = [
            f"Этот прогон уже на портале под номером {portal_id}"
            + (f" — отправлен {sent_at}" if sent_at else "") + ".",
            "",
            "«Обновить» — карточка №%s получит текущие числа, адрес её "
            "не изменится." % portal_id,
            "«Отправить второй» — на портале появится ещё одна строка "
            "с теми же справочниками. Удалять записи портал не умеет: "
            "лишняя останется там навсегда.",
        ]

        # Перезапись после отправки — самая частая причина обновления, и она
        # видна по датам: строку сохранили позже, чем отправляли
        if self._changed_since_send():
            lines.insert(1, "Строка перезаписана после отправки — на портале "
                            "лежат прежние числа.")

        box = QMessageBox(self)
        box.setWindowTitle("Прогон уже на портале")
        box.setText("Что сделать с записью на портале?")
        box.setInformativeText("\n".join(lines))
        update_btn = box.addButton(f"Обновить №{portal_id}",
                                   QMessageBox.ButtonRole.AcceptRole)
        create_btn = box.addButton("Отправить второй",
                                   QMessageBox.ButtonRole.ActionRole)
        box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(update_btn)

        box.exec()
        clicked = box.clickedButton()
        if clicked is update_btn:
            return self.PORTAL_UPDATE
        if clicked is create_btn:
            return self.PORTAL_CREATE
        return None

    def _changed_since_send(self) -> bool:
        """
        Перезаписывали ли строку после того, как она уехала на портал

        Считается по датам, а не по хэшу отправленного: хэш известен только
        от собранного payload, а payload собирается уже после этого вопроса —
        для него нужны номера справочников, то есть поход в сеть. Обе даты
        пишутся в одном формате, поэтому сравниваются как строки.
        """
        if self.current_run_pk is None:
            return False
        try:
            run = db.run_details(self.current_run_pk).get('run') or {}
        except Exception as e:  # noqa: BLE001 — база не повод не задать вопрос
            logger.error("Не удалось прочитать даты прогона %s: %s",
                         self.current_run_pk, e)
            return False

        saved_at = str(run.get('saved_at') or "")
        sent_at = str(run.get('portal_sent_at') or "")
        return bool(saved_at and sent_at and saved_at > sent_at)

    def _send_with_fallback(self, send, payload: Dict) -> tuple:
        """
        Шлёт payload, а на отказ по телу повторяет его без новых полей

        Портал старой версии не знает метрик латентности и отвечает на них
        отказом. Вместе с ними отваливаются пометки методики и режима замера,
        и строка на портале становится неотличима от посчитанной по старой
        формуле, — это надо видеть сразу, а не узнавать потом по графику.

        Returns:
            номер записи (или None) и тот payload, который портал в итоге принял
        """
        result_id = send(payload)
        if result_id or not any(f in payload for f in EXTENDED_METRIC_FIELDS):
            return result_id, payload

        logger.warning(
            "Портал не принял расширенный payload. Повтор без новых метрик: "
            "на портале строка окажется без пометок «версия методики %s» "
            "и «режим замера %s» и будет несопоставима с новыми",
            payload.get('methodology_version'), payload.get('measure_mode'),
        )
        self.status_bar.showMessage(
            "Портал не принял новые метрики, отправляю базовые — "
            "строка уйдёт без пометки методики"
        )
        self.update_log(
            "Внимание: портал не принял расширенные поля. Строка уйдёт "
            "без версии методики и режима замера — на портале её нельзя "
            "будет отличить от посчитанной по старой формуле."
        )
        payload = {k: v for k, v in payload.items() if k not in EXTENDED_METRIC_FIELDS}
        return send(payload), payload

    def _portal_create(self, payload: Dict) -> tuple:
        """Заводит на портале новую запись; возвращает её номер и payload"""
        result_id, payload = self._send_with_fallback(
            lambda body: self.api_manager.create_id("results/", body), payload)
        if not result_id:
            raise Exception("API не вернул ID созданной записи")
        return result_id, payload

    def _portal_update(self, portal_id: int, payload: Dict) -> tuple:
        """
        Обновляет уже созданную запись портала

        Номер записи не меняется — в этом весь смысл: ссылки на карточку
        прогона, разошедшиеся по чатам и статьям, продолжают работать.
        """
        # PATCH сохраняет поля, которых нет в теле. При замене прогона без
        # лестницы старая кривая и её сводка иначе продолжат участвовать в подборе.
        payload = {**dict.fromkeys(CAPACITY_PORTAL_FIELDS), **payload}
        result_id, payload = self._send_with_fallback(
            lambda body: self.api_manager.update_id("results/", portal_id, body),
            payload)
        if not result_id:
            raise Exception("Портал не принял обновление записи")
        return result_id, payload

    def _remember_portal_id(self, portal_id: int, payload: Dict) -> str:
        """
        Записывает в базу, что прогон уехал на портал и под каким номером

        Возвращает примечание для окна: прогон, не сохранённый в базе,
        пометить негде, и человек должен об этом узнать сразу — иначе
        в следующий раз отправит его второй раз, не зная, что первый был.
        """
        if self.current_run_pk is None:
            return ("\n\nПрогон не сохранён в базе, поэтому пометка об отправке "
                    "не записана. Сохраните его — тогда в истории будет видно, "
                    "что он уже на портале.")

        try:
            db.mark_sent(self.current_run_pk, portal_id, payload)
        except Exception as e:  # noqa: BLE001 — отправка состоялась, падать поздно
            logger.error("Не удалось записать номер портала в базу: %s", e)
            return (f"\n\nВ базу пометка не записалась ({e}). "
                    "Номер записи на портале — выше, запишите его.")

        self.load_history()
        return ""

    # --- Вход в аккаунт портала ----------------------------------------------
    #
    # Пароль от сайта в приложение не вводится никогда: вход идёт в браузере,
    # а сюда возвращается только токен. Хранится он там же, где токен сервиса —
    # в настройках приложения открытым текстом, и об этом сказано в readme

    def stored_access_token(self) -> Optional[str]:
        """Токен доступа из настроек или None. Отдаётся порталу функцией"""
        token = self.settings.value("auth_access_token", "", type=str)
        return token or None

    def stored_refresh_token(self) -> Optional[str]:
        """Токен обновления из настроек или None"""
        token = self.settings.value("auth_refresh_token", "", type=str)
        return token or None

    def is_authorized(self) -> bool:
        """Есть ли токен: спрашивается до отправки, а не после отказа портала"""
        return bool(self.stored_access_token())

    def store_authorization(self, result, email: str = ""):
        """Кладёт выданные токены в настройки"""
        self.settings.setValue("auth_access_token", result.access)
        self.settings.setValue("auth_refresh_token", result.refresh)
        self.settings.setValue("auth_expires_at", float(result.expires_at))
        if email:
            self.settings.setValue("auth_email", email)

    def forget_authorization(self):
        """Забывает токены: выход из аккаунта и протухший вход — это одно"""
        for key in ("auth_access_token", "auth_refresh_token",
                    "auth_expires_at", "auth_email"):
            self.settings.remove(key)
        self.update_auth_status()

    def update_auth_status(self):
        """Приводит подпись и кнопку в соответствие с тем, есть ли токен"""
        # Виджеты появляются позже конструктора: подпись зовётся и до того,
        # как вкладка собрана
        if not hasattr(self, "auth_status_label"):
            return

        if not self.is_authorized():
            self.auth_status_label.setText(
                "Не авторизован. Портал принимает результаты и справочники "
                "только от вошедшего пользователя."
            )
            self.auth_button.setText("Войти")
            return

        email = self.settings.value("auth_email", "", type=str)
        self.auth_status_label.setText(
            f"Авторизован: {email}" if email else "Авторизован"
        )
        self.auth_button.setText("Выйти")

    def toggle_authorization(self):
        """Кнопка «Войти»/«Выйти»"""
        if self.is_authorized():
            self.forget_authorization()
            self.status_bar.showMessage("Выход из аккаунта портала выполнен")
            return
        self.start_authorization()

    def start_authorization(self):
        """Запускает вход через браузер в отдельном потоке"""
        if self.auth_worker and self.auth_worker.isRunning():
            self.status_bar.showMessage("Вход уже запущен: подтвердите его в браузере")
            return

        self.auth_button.setEnabled(False)
        self.auth_status_label.setText("Открываю браузер: подтвердите вход на сайте")
        self.status_bar.showMessage("Вход в аккаунт портала...")

        self.auth_worker = AuthWorker(site_base_url=self.site_base_url,
                                      api_base_url=self.api_base_url)
        self.auth_worker.progress.connect(self.on_auth_progress)
        self.auth_worker.finished.connect(self.on_auth_finished)
        self.auth_worker.error.connect(self.on_auth_error)
        self.auth_worker.start()

    def on_auth_progress(self, message: str):
        """Ход входа — в строке состояния и в логе"""
        self.status_bar.showMessage(message)
        self.log_text.append(message)

    def on_auth_finished(self, result):
        """Вход состоялся: токены в настройки, почта — на экран"""
        # Почта спрашивается тем же токеном не ради надписи: это единственное
        # доказательство, что выданный токен на портале действительно работает,
        # а не просто вернулся из обмена
        email = self.fetch_account_email(result.access)
        self.store_authorization(result, email)
        self.auth_button.setEnabled(True)
        self.update_auth_status()
        self.status_bar.showMessage(
            f"Вход выполнен: {email}" if email else "Вход выполнен"
        )
        self.log_text.append("Вход в аккаунт nizamov.school выполнен")

    def on_auth_error(self, message: str):
        """Вход не состоялся: объясняем словами и оставляем как было"""
        self.auth_button.setEnabled(True)
        self.update_auth_status()
        self.status_bar.showMessage("Вход не выполнен")
        self.log_text.append(f"Вход не выполнен: {message}")
        QMessageBox.warning(self, "Вход в аккаунт", message)

    def fetch_account_email(self, access: str) -> str:
        """Почта вошедшего пользователя или пустая строка"""
        url = f"{self.api_base_url}/backend/api/v1/user/"
        try:
            response = requests.get(
                url, headers={"Authorization": f"Bearer {access}"},
                timeout=HTTP_TIMEOUT,
            )
            if response.status_code >= 400:
                logger.warning("Портал не отдал профиль (HTTP %d)", response.status_code)
                return ""
            data = response.json()
        except (requests.RequestException, ValueError) as e:
            logger.warning("Не удалось прочитать профиль пользователя: %s", e)
            return ""

        if isinstance(data, dict):
            return str(data.get("email") or data.get("username") or "")
        return ""

    def refresh_access_token(self) -> Optional[str]:
        """
        Обновляет токен доступа — портал зовёт это сам при 401

        Возвращается новый токен или None. None означает, что вход протух
        целиком: старые токены тогда забываются, чтобы кнопка снова
        предлагала войти, а не молча упиралась в отказы.
        """
        refresh = self.stored_refresh_token()
        if not refresh:
            return None

        url = f"{self.api_base_url}/api/token/refresh/"
        try:
            response = requests.post(url, json={"refresh": refresh},
                                     timeout=HTTP_TIMEOUT)
        except requests.RequestException as e:
            logger.error("Не удалось обновить токен доступа: %s", e)
            return None

        if response.status_code >= 400:
            logger.error("Портал не обновил токен (HTTP %d): нужен повторный вход",
                         response.status_code)
            self.forget_authorization()
            return None

        try:
            data = response.json()
        except ValueError:
            logger.error("Портал ответил на обновление токена не в JSON")
            return None

        access = (data or {}).get("access") or ""
        if not access:
            return None

        self.settings.setValue("auth_access_token", access)
        # Часть установок SimpleJWT обновляет заодно и refresh-токен
        if (data or {}).get("refresh"):
            self.settings.setValue("auth_refresh_token", data["refresh"])
        lifetime = (data or {}).get("lifetime")
        if lifetime:
            try:
                self.settings.setValue("auth_expires_at", time.time() + float(lifetime))
            except (TypeError, ValueError):
                pass
        logger.info("Токен доступа обновлён")
        return access

    def require_authorization(self, action: str) -> bool:
        """
        Проверяет вход до сетевого вызова, а не после отказа портала

        Отправить и получить 401 — тоже способ узнать, что вход нужен, но
        человек увидел бы сетевую ошибку вместо понятной причины, а справочники
        успели бы уехать наполовину.
        """
        if self.is_authorized():
            return True

        reply = QMessageBox.question(
            self, "Нужен вход в аккаунт",
            f"{action} доступна только вошедшему пользователю nizamov.school.\n\n"
            "Вход открывает страницу подтверждения в браузере — пароль "
            "приложение не спрашивает.\n\nВойти сейчас?"
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.start_authorization()
        else:
            self.status_bar.showMessage("Отменено: нужен вход в аккаунт портала")
        return False

    def save_settings(self):
        """Сохраняет настройки приложения"""
        # Сохраняем основные параметры
        self.settings.setValue("inference", self.inference_combo.currentText())
        self.settings.setValue("model", self.model_combo.currentText())
        self.settings.setValue("base_url", self.base_url_edit.text())
        self.settings.setValue("launch", self.launch_edit.text())
        self.settings.setValue("api_key", self.api_key_edit.text())
        self.settings.setValue("description", self.description_edit.text())
        self.settings.setValue("parallel", self.parallel_spin.value())
        self.settings.setValue("runs", self.runs_spin.value())
        self.settings.setValue("inference_version", self.inference_version_combo.currentText())
        self.settings.setValue("is_docker", self.docker_checkbox.isChecked())
        self.settings.setValue("long_tokens", self.long_tokens_spin.value())

        # Транспорт и доступ к агенту. Токен ложится в реестр Windows
        # открытым текстом — это приемлемо для доступа к собственному серверу
        # в туннеле, и об этом прямо сказано в readme
        self.settings.setValue("transport", self.transport_mode)
        self.settings.setValue("service_url", self.service_url_edit.text())
        self.settings.setValue("service_token", self.service_token_edit.text())

        # Набор тестов — под теми же ключами, что и до расслоения: иначе
        # пользователь потеряет выбранный набор
        for test_id, checkbox in self.test_checkboxes.items():
            self.settings.setValue(f"run_{test_id}", checkbox.isChecked())

        # Сохраняем данные таблицы GPU
        gpu_data = []
        for row in range(self.gpu_table.rowCount()):
            combo_widget = self.gpu_table.cellWidget(row, 0)
            spin_widget = self.gpu_table.cellWidget(row, 1)

            if combo_widget and spin_widget:
                gpu_data.append({
                    "model": combo_widget.currentText(),
                    "count": spin_widget.value()
                })

        self.settings.setValue("gpu_data", gpu_data)

    def load_settings(self):
        """Загружает настройки приложения"""
        # Загружаем основные параметры
        if self.settings.contains("inference"):
            inference = self.settings.value("inference")
            index = self.inference_combo.findText(inference)
            if index >= 0:
                self.inference_combo.setCurrentIndex(index)

        if self.settings.contains("model"):
            model = self.settings.value("model")
            # Ищем индекс модели в списке
            index = self.model_combo.findText(model)
            if index >= 0:
                # Устанавливаем индекс - это правильно выберет элемент с его ID
                self.model_combo.setCurrentIndex(index)
                logger.debug("load_settings: Восстановлена модель: '%s' (индекс: %d, ID: %s)", model, index, self.model_combo.itemData(index))
            else:
                # Если не найдено в списке, просто устанавливаем текст
                self.model_combo.setCurrentText(model)
                logger.debug("load_settings: Модель '%s' не найдена в списке, установлен текст вручную", model)

        if self.settings.contains("base_url"):
            self.base_url_edit.setText(self.settings.value("base_url"))

        if self.settings.contains("launch"):
            self.launch_edit.setText(self.settings.value("launch"))

        if self.settings.contains("api_key"):
            self.api_key_edit.setText(self.settings.value("api_key"))

        if self.settings.contains("description"):
            self.description_edit.setText(self.settings.value("description"))

        if self.settings.contains("parallel"):
            self.parallel_spin.setValue(int(self.settings.value("parallel")))

        if self.settings.contains("runs"):
            self.runs_spin.setValue(int(self.settings.value("runs")))

        if self.settings.contains("inference_version"):
            self.inference_version_combo.setCurrentText(self.settings.value("inference_version"))

        if self.settings.contains("is_docker"):
            self.docker_checkbox.setChecked(self.settings.value("is_docker", type=bool))

        for test_id, checkbox in self.test_checkboxes.items():
            key = f"run_{test_id}"
            if self.settings.contains(key):
                checkbox.setChecked(self.settings.value(key, type=bool))

        if self.settings.contains("long_tokens"):
            self.long_tokens_spin.setValue(int(self.settings.value("long_tokens")))

        if self.settings.contains("service_url"):
            self.service_url_edit.setText(self.settings.value("service_url"))

        if self.settings.contains("service_token"):
            self.service_token_edit.setText(self.settings.value("service_token"))

        # Транспорт восстанавливаем последним: он прячет и показывает поля,
        # которые выше только что заполнились
        if self.settings.contains("transport"):
            index = self.transport_combo.findData(self.settings.value("transport"))
            if index >= 0:
                self.transport_combo.setCurrentIndex(index)
        self.on_transport_changed()

        # Загружаем данные таблицы GPU
        if self.settings.contains("gpu_data"):
            gpu_data = self.settings.value("gpu_data")
            if gpu_data:
                for gpu_entry in gpu_data:
                    self.add_gpu_row(gpu_entry["model"], gpu_entry["count"])

    def load_references_data(self):
        """Перерисовывает таблицы справочников по тому, что прочитано из базы"""
        for kind, table in getattr(self, 'reference_tables', {}).items():
            entries = self.refs.get(self.REFERENCE_BUCKETS[kind]) or []
            table.setRowCount(0)
            for entry in entries:
                row = table.rowCount()
                table.insertRow(row)

                values = [str(entry['id'])]
                if kind == references.KIND_VERSION:
                    values.append(entry.get('inference_display') or "")
                    values.append(entry.get('version') or "")
                else:
                    values.append(entry.get('name') or "")
                # Сборка без базовой модели — не поломка, но и не норма: на
                # витрине она встанет отдельной строкой вместо того, чтобы
                # сойтись с остальными сборками тех же весов
                base_column = None
                if kind == references.KIND_MODEL:
                    base_column = len(values)
                    values.append(entry.get('base_model') or "—")
                portal_id = entry.get('portal_id')
                values.append(str(portal_id) if portal_id else "—")

                for column, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    # Незаполненное гасим: и номер портала, и базовую модель
                    # человек читает одинаково — «сюда ещё надо вернуться»
                    unfilled = (column == len(values) - 1 and not portal_id) or (
                        column == base_column and not entry.get('base_model'))
                    if unfilled:
                        item.setForeground(QColor(COLOR_MUTED))
                    table.setItem(row, column, item)

    def _selected_reference(self, kind: str) -> Optional[Dict]:
        """Запись справочника, выбранная в таблице этого вида"""
        table = self.reference_tables[kind]
        rows = sorted({index.row() for index in table.selectedIndexes()})
        if len(rows) != 1:
            QMessageBox.information(
                self, "Справочники",
                f"Выберите строку в таблице «{table.parent().title()}»"
            )
            return None

        entries = self.refs.get(self.REFERENCE_BUCKETS[kind]) or []
        if rows[0] >= len(entries):
            return None
        return entries[rows[0]]

    def add_reference(self, kind: str):
        """Заводит новую запись справочника в локальной базе"""
        inference_id = None

        if kind == references.KIND_VERSION:
            engines = self.refs.get('inference_types') or []
            if not engines:
                QMessageBox.warning(
                    self, "Справочники",
                    "Сначала заведите движок инференса — версия принадлежит ему"
                )
                return
            names = [engine['name'] for engine in engines]
            engine_name, ok = QInputDialog.getItem(
                self, "Добавить версию", "Движок:", names, 0, False
            )
            if not ok:
                return
            inference_id = next(
                (engine['id'] for engine in engines if engine['name'] == engine_name), None
            )
            prompt = f"Версия {engine_name}:"
        else:
            prompts = {
                references.KIND_INFERENCE: "Название движка (например, llama.cpp):",
                references.KIND_BASE_MODEL: "Название базовой модели "
                                            "(например, Qwen3-32B):",
                references.KIND_MODEL: "Название модели:",
                references.KIND_GPU: "Название карты (например, RTX 4090):",
            }
            prompt = prompts[kind]

        title = self.REFERENCE_TITLES[kind]
        name, ok = QInputDialog.getText(self, f"Добавить {title}", prompt)
        if not ok or not name.strip():
            return

        local_id = self._ensure_reference(kind, name, inference_id=inference_id,
                                          ask_base=True)
        if not local_id:
            QMessageBox.warning(self, "Справочники", "Запись не удалось завести")
            return

        self.update_combos()
        self.load_references_data()
        self.status_bar.showMessage(f"Запись «{name.strip()}» добавлена в справочник")

    def rename_reference(self, kind: str):
        """Переименовывает запись справочника"""
        entry = self._selected_reference(kind)
        if entry is None:
            return

        current = entry.get('version') if kind == references.KIND_VERSION else entry.get('name')
        title = self.REFERENCE_TITLES[kind]
        name, ok = QInputDialog.getText(
            self, f"Переименовать {title}", "Новое название:", text=current or ""
        )
        if not ok or not name.strip():
            return

        try:
            references.rename(kind, entry['id'], name)
        except (ValueError, KeyError) as e:
            QMessageBox.warning(self, "Справочники", str(e))
            return

        # Прогоны хранят названия строками, и старые строки истории останутся
        # с прежним написанием: переименование меняет справочник, а не архив
        self.refs = references.all_references()
        self.update_combos()
        self.load_references_data()
        self.status_bar.showMessage(f"Запись переименована в «{name.strip()}»")

    def delete_reference(self, kind: str):
        """Удаляет запись справочника"""
        entry = self._selected_reference(kind)
        if entry is None:
            return

        title = self.REFERENCE_TITLES[kind]
        name = entry.get('version') if kind == references.KIND_VERSION else entry.get('name')
        extra = ("\n\nВместе с движком пропадут и все его версии."
                 if kind == references.KIND_INFERENCE else "")
        reply = QMessageBox.question(
            self, f"Удалить {title}",
            f"Убрать «{name}» из справочника?{extra}\n\n"
            "Прогоны в истории это не затронет: они хранят названия строками. "
            "Запись на портале тоже останется."
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        if not references.delete(kind, entry['id']):
            QMessageBox.warning(self, "Справочники", "Запись уже удалена")

        self.refs = references.all_references()
        self.update_combos()
        self.load_references_data()
        self.status_bar.showMessage(f"Запись «{name}» удалена из справочника")

    def pull_references_from_portal(self):
        """Забирает справочники с портала и сливает их с локальными"""
        self.pull_references_btn.setEnabled(False)
        self.status_bar.showMessage("Читаю справочники портала...")
        try:
            counts = pull_references(self.api_manager)
        except PortalError as e:
            self.status_bar.showMessage(f"Портал недоступен: {e}")
            QMessageBox.warning(
                self, "Портал",
                f"Не удалось прочитать справочники портала:\n{e}\n\n"
                "Локальные справочники это не затронуло — работать можно дальше."
            )
            return
        except Exception as e:  # noqa: BLE001 — сеть отказывает по-разному
            logger.error("Ошибка загрузки справочников с портала: %s", e)
            QMessageBox.critical(self, "Портал", f"Ошибка загрузки:\n{e}")
            return
        finally:
            self.pull_references_btn.setEnabled(True)

        self.load_references()
        QMessageBox.information(
            self, "Портал",
            f"Справочники слиты с порталом.\n\n"
            f"Добавлено записей: {counts.get('added', 0)}\n"
            f"Связано с порталом: {counts.get('linked', 0)}"
        )

    def push_references_to_portal(self):
        """Отправляет на портал записи, которых там ещё нет"""
        if not self.require_authorization("Выгрузка справочников на портал"):
            return

        pending = references.pending()
        total = sum(len(rows) for rows in pending.values())
        if not total:
            QMessageBox.information(
                self, "Портал", "Все записи справочников уже есть на портале"
            )
            return

        # Последний момент, когда базовую модель ещё можно проставить: портал
        # не умеет править записи справочника, и сборка, уехавшая туда без
        # базовой, останется отдельной строкой витрины до следующей выгрузки
        for entry in list(pending.get('models') or []):
            if not entry.get('base_model_id'):
                self._ensure_base_model(entry)
        pending = references.pending()

        reply = QMessageBox.question(
            self, "Выгрузка справочников",
            f"Отправить на портал записей: {total}?\n\n"
            "Удалять и переименовывать записи портал не умеет, поэтому "
            "отправленное там останется навсегда."
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self.push_references_btn.setEnabled(False)
        self.status_bar.showMessage("Отправка справочников на портал...")
        try:
            report = push_references(self.api_manager)
        except Exception as e:  # noqa: BLE001 — сеть отказывает по-разному
            logger.error("Ошибка выгрузки справочников: %s", e)
            QMessageBox.critical(self, "Портал", f"Ошибка отправки:\n{e}")
            return
        finally:
            self.push_references_btn.setEnabled(True)
            # Отметки читаем в любом случае: отправка могла оборваться
            # посередине, и уже уехавшие записи обязаны показать свой номер
            self.load_references()

        failed = report.get('failed') or []
        if failed:
            listing = "\n".join(f"• {item}" for item in failed[:10])
            QMessageBox.warning(
                self, "Портал",
                f"Создано записей: {report.get('created', 0)}.\n"
                f"Не удалось отправить: {len(failed)}.\n\n{listing}"
            )
        else:
            QMessageBox.information(
                self, "Портал",
                f"Справочники выгружены. Создано записей: {report.get('created', 0)}"
            )

    def _history_item(self, row: int) -> Dict:
        """
        Строка истории словарём

        Таблица показывает историю, но работает всё по значениям из базы:
        позиция строки больше ничего не значит, а у каждой строки есть свой
        идентификатор.
        """
        if 0 <= row < len(self.history_rows):
            return self.history_rows[row]
        return {}

    def _history_text(self, column, item: Dict) -> str:
        """Ячейка истории: число с нужной точностью, текст или пусто"""
        value = item.get(column.key)
        if value in (None, ""):
            return ""
        if column.is_number:
            try:
                return f"{float(value):.{column.digits}f}"
            except (TypeError, ValueError):
                return str(value)
        return str(value)

    def _methodology_of(self, row: int) -> int:
        """
        Версия методики выбранной строки истории

        Пустое значение — строка снята до появления версий, то есть по
        методике 1, где префилл считался из TTFT одного запроса и занижен
        в 5–7 раз.
        """
        try:
            return int(self._history_item(row).get('methodology_version'))
        except (TypeError, ValueError):
            return 1

    def _same_methodology(self, rows: list) -> bool:
        """
        Пускает к сравнению только строки одной версии методики

        Молчаливое сравнение строк, посчитанных по разным формулам, — худшее,
        что этот инструмент может сделать: цифры выглядят соизмеримыми,
        подсветка «лучшего» работает, а вывод из такой таблицы получается
        ровно обратный правде.
        """
        versions = {}
        for row in rows:
            versions.setdefault(self._methodology_of(row), []).append(row)

        if len(versions) < 2:
            return True

        listing = "\n".join(
            f"    версия {version}: строк {len(found)}"
            for version, found in sorted(versions.items())
        )
        QMessageBox.warning(
            self, "Сравнение невозможно",
            "Выбраны прогоны с разной версией методики, а их числа посчитаны "
            "по разным формулам:\n\n"
            f"{listing}\n\n"
            "В методике 1 префилл считался как «токены промпта, делённые "
            "на время до первого токена», и занижен в 5–7 раз. В методике 2 "
            "он берётся из наклона прямой на лестнице длин, а постоянные "
            "накладные расходы вычитаются.\n\n"
            "Сравнивайте строки одной версии: она указана в колонке "
            "«Версия методики»."
        )
        return False

    def compare_selected_runs(self):
        """Сравнивает выбранные запуски в отдельном окне"""
        selected_rows = sorted(set(idx.row() for idx in self.history_table.selectedIndexes()))

        if len(selected_rows) < 2:
            QMessageBox.warning(self, "Сравнение", "Выберите минимум 2 строки для сравнения")
            return

        if not self._same_methodology(selected_rows):
            return

        # Что параметр, а что метрика, решает `storage.db` — там же, где схема
        # базы. Окно только показывает
        params = [column for column in self.history_columns if not column.is_metric]
        metrics = [column for column in self.history_columns if column.is_metric]

        # Собираем данные
        runs_data = [self._history_item(row) for row in selected_rows]

        # Лучшие значения по каждой метрике, пропуская пустые и нулевые:
        # у TTFT и накладных расходов лучше меньшее значение, у скоростей —
        # большее, а текстовую метрику числом не сравнить вовсе
        best_values = {}
        for column in metrics:
            if not column.is_number:
                continue
            values = []
            for item in runs_data:
                try:
                    value = float(item.get(column.key))
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    values.append(value)
            if values:
                best_values[column.key] = (min(values) if column.lower_is_better
                                           else max(values))

        # Создаём диалог
        dialog = QDialog(self)
        dialog.setWindowTitle("Сравнение запусков")
        dialog.setMinimumSize(800, 500)
        apply_dark_title_bar(dialog)

        layout = QVBoxLayout(dialog)

        # Таблица: строки — параметры/метрики, столбцы — запуски
        num_runs = len(runs_data)
        all_columns = params + metrics
        table = QTableWidget(len(all_columns), num_runs + 1)

        # Заголовки столбцов
        header_labels = ["Параметр"]
        for item in runs_data:
            model = item.get('model') or "?"
            date = str(item.get('saved_at') or "").split(" ")[0]
            header_labels.append(f"{model}\n{date}")
        table.setHorizontalHeaderLabels(header_labels)

        # Заполняем таблицу
        best_color = QColor(80, 250, 123)  # #50fa7b — зелёный из Dracula

        for row_idx, column in enumerate(all_columns):
            # Первый столбец — название параметра
            label_item = QTableWidgetItem(column.title)
            label_item.setFont(QFont("", -1, QFont.Weight.Bold))
            table.setItem(row_idx, 0, label_item)

            for run_idx, item in enumerate(runs_data):
                cell = QTableWidgetItem(self._history_text(column, item))
                best = best_values.get(column.key)
                try:
                    value = float(item.get(column.key))
                except (TypeError, ValueError):
                    value = 0.0
                if best is not None and value > 0 and value == best:
                    cell.setForeground(best_color)
                    cell.setFont(QFont("", -1, QFont.Weight.Bold))
                table.setItem(row_idx, run_idx + 1, cell)

        # Настройка таблицы
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for i in range(1, num_runs + 1):
            table.horizontalHeader().setSectionResizeMode(i, QHeaderView.ResizeMode.Stretch)

        layout.addWidget(table)

        close_btn = QPushButton("Закрыть")
        close_btn.clicked.connect(dialog.accept)
        layout.addWidget(close_btn)

        dialog.exec()

    def load_history_row_to_results(self):
        """
        Поднимает выбранное из истории на вкладку «Результаты»

        Одна строка — обычный отчёт о прогоне, который можно отправить
        на портал. Несколько строк — сводный отчёт сравнения: те же графики,
        но по колонке на прогон.
        """
        selected_rows = sorted(set(idx.row() for idx in self.history_table.selectedIndexes()))

        if not selected_rows:
            QMessageBox.warning(
                self, "Загрузка",
                "Выберите строку истории. Несколько строк дадут сводный отчёт "
                "со сравнением прогонов"
            )
            return

        if len(selected_rows) > 1:
            self.load_history_comparison(selected_rows)
            return

        item = self._history_item(selected_rows[0])
        run_pk = item.get('id')
        if not run_pk:
            QMessageBox.warning(self, "Загрузка", "Строка истории не связана с базой")
            return

        stored = db.config_of(run_pk)
        results = db.results_of(run_pk)

        # История хранит названия строками. Отсутствие записи в справочнике
        # больше не мешает: она заведётся сама — здесь локально, а при отправке
        # и на портале. Раньше такая строка загружалась с погашенной кнопкой
        model_name = stored.get('model') or ""
        inference_name = stored.get('inference') or ""
        gpu_names = list(stored.get('gpu_models') or [])

        inference_ref_id = self._ensure_reference(references.KIND_INFERENCE, inference_name)
        model_ref_id = self._ensure_reference(references.KIND_MODEL, model_name)
        gpu_ref_ids = [
            gpu_id for gpu_id in
            (self._ensure_reference(references.KIND_GPU, name) for name in gpu_names)
            if gpu_id
        ]
        version_name = stored.get('inference_version')
        version_ref_id = self._ensure_reference(
            references.KIND_VERSION, version_name, inference_id=inference_ref_id
        ) if version_name else None

        self.load_references_data()

        self.current_config = {
            'inference': inference_name,
            'inference_ref_id': inference_ref_id,
            'model': model_name,
            'model_ref_id': model_ref_id,
            'quantization': stored.get('quantization'),
            'engine_build': stored.get('engine_build'),
            'meta_sources': stored.get('meta_sources'),
            'base_url': stored.get('base_url') or self.base_url_edit.text(),
            'launch': stored.get('launch') or "",
            'gpu_count': stored.get('gpu_count') or len(gpu_names),
            'gpu_models': gpu_names,
            'gpu_ref_ids': gpu_ref_ids,
            'api_key': self.api_key_edit.text(),
            'description': stored.get('description') or "",
            'parallel': stored.get('parallel') or 1,
            'runs': stored.get('runs') or self.runs_spin.value(),
            'long_tokens': stored.get('long_tokens') or self.long_tokens_spin.value(),
            'inference_version': version_name,
            'inference_version_ref_id': version_ref_id,
            'is_docker': bool(stored.get('is_docker')),
            # Режим замера едет из строки, а не из текущего переключателя:
            # перезаписав его, мы соврали бы о том, чем прогон был снят
            'measure_mode': results.get('measure_mode') or MODE_NETWORK,
            # Отправлялся ли прогон на портал и под каким номером: без этого
            # вторая отправка молча завела бы на портале дубль
            'portal_id': stored.get('portal_id'),
            'portal_sent_at': stored.get('portal_sent_at'),
        }

        # Полная схема прогона поднимается из базы, если она там есть: вместе
        # с ней возвращаются статусы тестов, разброс замеров и точки лестницы.
        # В CSV этого не было и быть не могло — там лежали одни медианы
        self.current_run = db.run_result_of(run_pk)
        self.current_run_pk = run_pk
        self.current_results = results
        # Паспорт машины лежит в базе отдельными таблицами, а не внутри JSON
        # прогона: снят он был на сервере, а строку сохраняло приложение
        self.show_report(hardware=self._hardware_passport(run_pk))
        self.send_to_api_btn.setEnabled(True)
        self.tab_widget.setCurrentIndex(1)

        date_time = str(item.get('saved_at') or "")
        self.status_bar.showMessage(
            f"Запуск от {date_time} загружен в результаты — можно отправлять на портал"
        )

    def load_history_comparison(self, selected_rows: list):
        """
        Строит сводный отчёт по нескольким строкам истории

        Отдельная кнопка для этого не нужна: человек выделяет в истории то,
        что хочет сравнить, и жмёт ту же «Загрузить в результаты». Отправлять
        сводный отчёт на портал некуда — портал принимает один прогон, — поэтому
        кнопка отправки гаснет.
        """
        if not self._same_methodology(selected_rows):
            return

        runs = []
        for row in selected_rows:
            item = self._history_item(row)
            run_pk = item.get('id')
            if not run_pk:
                continue

            stored = db.config_of(run_pk)
            result = db.run_result_of(run_pk)
            date = str(item.get('saved_at') or "").split(" ")[0]
            label = " · ".join(part for part in (
                stored.get('model') or "?",
                stored.get('inference') or "",
                date,
            ) if part)

            runs.append({
                'label': label,
                'data': result.to_dict() if result else None,
                'params': {
                    'model': stored.get('model'),
                    'inference': stored.get('inference'),
                    'inference_version': stored.get('inference_version'),
                    'quantization': stored.get('quantization'),
                    'launch': stored.get('launch'),
                    'description': stored.get('description'),
                    'gpu_count': stored.get('gpu_count'),
                    'gpu_models': stored.get('gpu_models'),
                    'parallel': stored.get('parallel'),
                    'measure_mode': item.get('measure_mode'),
                    'methodology_version': self._methodology_of(row),
                    'saved_at': item.get('saved_at'),
                },
                'metrics': db.results_of(run_pk),
                'hardware': self._hardware_passport(run_pk),
            })

        if len(runs) < 2:
            QMessageBox.warning(
                self, "Сравнение",
                "Для сводного отчёта нужны хотя бы два прогона из базы"
            )
            return

        report = build_comparison_report(runs)
        self.report_view.show_report(report)

        # Сводный отчёт — не прогон: сохранять и отправлять его некуда
        self.current_run = None
        self.current_run_pk = None
        self.current_results = None
        self.current_config = None
        self.send_to_api_btn.setEnabled(False)
        self.tab_widget.setCurrentIndex(1)
        self.status_bar.showMessage(f"Сводный отчёт: прогонов в сравнении {len(runs)}")

    @staticmethod
    def _bandwidth_title(hardware: Dict) -> str:
        """Подпись замера памяти из разложенных по колонкам чисел"""
        copy = hardware.get('mem_copy_gbps')
        if not copy:
            return ""
        parts = [f"копирование {copy:.1f}"]
        if hardware.get('mem_read_gbps'):
            parts.append(f"чтение {hardware['mem_read_gbps']:.1f}")
        if hardware.get('mem_write_gbps'):
            parts.append(f"запись {hardware['mem_write_gbps']:.1f}")
        threads = hardware.get('mem_bench_threads')
        tail = f" ({threads} пот.)" if threads else ""
        return ", ".join(parts) + f" ГБ/с{tail}"

    @staticmethod
    def _hardware_passport(run_pk: Optional[int]) -> Optional[Dict]:
        """
        Паспорт машины из базы в том виде, в каком его ждёт отчёт

        В базе он разложен по колонкам и трём таблицам, а в JSON прогона лежит
        вложенными объектами. Отчёт знает второй вид, поэтому строка истории
        собирается обратно здесь — иначе пришлось бы учить отчёт схеме базы.
        """
        if not run_pk:
            return None
        details = db.run_details(run_pk) or {}
        hardware = details.get('hardware') or {}
        if not hardware:
            return None

        return {
            'hostname': hardware.get('hostname'),
            'os': hardware.get('os_name'),
            'kernel': hardware.get('kernel'),
            'driver_version': hardware.get('driver_version'),
            'cuda_version': hardware.get('cuda_version'),
            'engine_command': hardware.get('engine_command'),
            'engine_version': hardware.get('engine_version'),
            'engine_context_limit': hardware.get('engine_context_limit'),
            'engine_slots': hardware.get('engine_slots'),
            'board': {
                'vendor': hardware.get('board_vendor'),
                'name': hardware.get('board_name'),
                'version': hardware.get('board_version'),
                'bios_vendor': hardware.get('bios_vendor'),
                'bios_version': hardware.get('bios_version'),
                'bios_date': hardware.get('bios_date'),
                'system_vendor': hardware.get('system_vendor'),
                'product_name': hardware.get('product_name'),
            },
            'cpu': {
                'model': hardware.get('cpu_model'),
                'vendor': hardware.get('cpu_vendor'),
                'sockets': hardware.get('cpu_sockets'),
                'cores': hardware.get('cpu_cores'),
                'threads': hardware.get('cpu_threads'),
                'max_mhz': hardware.get('cpu_max_mhz'),
                'numa_nodes': hardware.get('numa_nodes'),
            },
            'memory': {
                'total_mb': hardware.get('ram_total_mb'),
                'kind': hardware.get('ram_kind'),
                'configured_mts': hardware.get('ram_configured_mts'),
                'slots_total': hardware.get('ram_slots_total'),
                'timings': hardware.get('ram_timings'),
                'timings_source': hardware.get('ram_timings_source'),
                'controller': {
                    'command_rate': hardware.get('ram_command_rate'),
                    'gdm': (None if hardware.get('ram_gdm') is None
                            else bool(hardware.get('ram_gdm'))),
                    'trc': hardware.get('ram_trc'),
                    'trfc_ns': hardware.get('ram_trfc_ns'),
                } if hardware.get('ram_command_rate') else None,
                'bandwidth': {
                    'copy_gbps': hardware.get('mem_copy_gbps'),
                    'read_gbps': hardware.get('mem_read_gbps'),
                    'write_gbps': hardware.get('mem_write_gbps'),
                    'threads': hardware.get('mem_bench_threads'),
                    'title': MainWindow._bandwidth_title(hardware),
                } if hardware.get('mem_copy_gbps') else None,
                'modules': details.get('modules') or [],
            },
            'gpus': [
                {
                    'index': card.get('card_index'),
                    'name': card.get('name'),
                    'full_name': card.get('full_name') or card.get('name'),
                    'pci_ids': card.get('pci_ids'),
                    'memory_total_mb': card.get('memory_total_mb'),
                    'power_limit_w': card.get('power_limit_w'),
                    'vbios': card.get('vbios'),
                    'link': {
                        'gen_current': card.get('link_gen_current'),
                        'width_current': card.get('link_width_current'),
                        'observed_gen': card.get('link_observed_gen'),
                        'observed_width': card.get('link_observed_width'),
                        'gen_max': card.get('link_gen_max'),
                        'width_max': card.get('link_width_max'),
                        'limited_by_slot': card.get('limited_by_slot'),
                    },
                    'nvlink_links': card.get('nvlink_links'),
                    'nvlink_gbps': card.get('nvlink_gbps'),
                }
                for card in (details.get('gpus') or [])
            ],
        }

    @staticmethod
    def _hardware_lines(details: Dict) -> list:
        """
        Паспорт машины строками для окна деталей

        Показывается только то, что и правда снято: пустая плата означает,
        что прогон шёл по сети из приложения, и выдумывать за сервер железо
        неоткуда.
        """
        hardware = details.get('hardware') or {}
        lines = []

        board = " ".join(x for x in (hardware.get('board_vendor'),
                                     hardware.get('board_name')) if x)
        if board:
            bios = hardware.get('bios_version') or ""
            date = hardware.get('bios_date') or ""
            lines.append(f"Материнская плата:  {board}"
                         + (f"   (BIOS {bios} {date})".rstrip() if bios else ""))

        if hardware.get('cpu_model'):
            cores = hardware.get('cpu_cores')
            threads = hardware.get('cpu_threads')
            sockets = hardware.get('cpu_sockets') or 1
            counts = []
            if sockets and sockets > 1:
                counts.append(f"{sockets} сокета")
            if cores:
                counts.append(f"{cores} ядер")
            if threads:
                counts.append(f"{threads} потоков")
            lines.append(f"Процессор:  {hardware['cpu_model']}"
                         + (f"   ({', '.join(counts)})" if counts else ""))

        total_mb = hardware.get('ram_total_mb')
        if total_mb:
            ram = f"{round(total_mb / 1024)} ГБ"
            kind = hardware.get('ram_kind') or ""
            speed = hardware.get('ram_configured_mts')
            slots_used = hardware.get('ram_slots_used')
            slots_total = hardware.get('ram_slots_total')
            if kind:
                ram += f" {kind}"
            if speed:
                ram += f" {speed} MT/s"
            if slots_used and slots_total:
                ram += f", слотов занято {slots_used} из {slots_total}"
            lines.append(f"Оперативная память:  {ram}")
            # Тайминги и замеренная пропускная способность: частота одна
            # про память не рассказывает
            if hardware.get('ram_timings'):
                # Профиль рядом с числами обязателен: «3600 CL18» из XMP
                # и «2666 CL19» из JEDEC — это одни и те же планки
                source = hardware.get('ram_timings_source')
                suffix = f" ({source})" if source else ""
                lines.append(f"    Тайминги:  {hardware['ram_timings']}{suffix}")
                # Командной скорости и tRFC в SPD нет: их знает только
                # контроллер, а на латентности памяти они видны
                extra = [str(value) for value in (
                    hardware.get('ram_command_rate'),
                    None if hardware.get('ram_gdm') is None
                    else ('GDM вкл.' if hardware['ram_gdm'] else 'GDM выкл.'),
                    f"tRC {hardware['ram_trc']}" if hardware.get('ram_trc')
                    else None,
                    f"tRFC {hardware['ram_trfc_ns']} нс"
                    if hardware.get('ram_trfc_ns') else None,
                ) if value]
                if extra:
                    lines.append(f"    Подробности:  {', '.join(extra)}")
            bandwidth = MainWindow._bandwidth_title(hardware)
            if bandwidth:
                lines.append(f"    Пропускная способность:  {bandwidth}")

        for module in details.get('modules') or []:
            size = module.get('size_mb')
            size_text = f"{round(size / 1024)} ГБ" if size else "?"
            speed = module.get('configured_mts') or module.get('speed_mts')
            lines.append(
                f"    {module.get('locator') or '?'}:  {size_text} "
                f"{module.get('kind') or ''} {speed or '?'} MT/s "
                f"{module.get('timings') or ''}"
                f"{(' (' + module['timings_source'] + ')') if module.get('timings_source') else ''} "
                f"{module.get('manufacturer') or ''} "
                f"{module.get('part_number') or ''}".rstrip()
            )

        for card in details.get('gpus') or []:
            memory = card.get('memory_total_mb')
            memory_text = f"{round(memory / 1024)} ГБ" if memory else "?"
            # Полное имя знает PCI: драйвер называет только чип, а плату
            # спаяли ASUS, Palit или Gigabyte, и это разные карты
            name = card.get('full_name') or card.get('name') or '?'
            lines.append(f"GPU {card.get('card_index')}:  {name}"
                         f"   {memory_text}   {card.get('pci_bus_id') or ''}".rstrip())
            if card.get('pci_ids'):
                lines.append(f"    Идентификаторы PCI:  {card['pci_ids']}")

            # Наблюдавшийся линк важнее текущего: снимок на простое показывает
            # энергосбережение, а не шину
            gen = card.get('link_observed_gen') or card.get('link_gen_current')
            width = card.get('link_observed_width') or card.get('link_width_current')
            limits = []
            if card.get('slot_max_gen') or card.get('slot_max_width'):
                limits.append(f"слот до Gen{card.get('slot_max_gen') or '?'} "
                              f"x{card.get('slot_max_width') or '?'}")
            if card.get('link_gen_gpu_max') or card.get('link_gen_max'):
                limits.append(f"карта до Gen"
                              f"{card.get('link_gen_gpu_max') or card.get('link_gen_max')}")
            if gen or width:
                line = f"    PCIe:  Gen{gen or '?'} x{width or '?'} под нагрузкой"
                if limits:
                    line += "   (" + ", ".join(limits) + ")"
                if card.get('limited_by_slot'):
                    line += "   ← карта упирается в плату"
                lines.append(line)
            if card.get('nvlink_links'):
                lines.append(f"    NVLink:  линий {card['nvlink_links']}, "
                             f"{card.get('nvlink_gbps') or '?'} ГБ/с")

        return lines

    def on_history_double_click(self, index):
        """Показывает детальную информацию о выбранном запуске"""
        item = self._history_item(index.row())
        run_pk = item.get('id')
        details = db.run_details(run_pk) if run_pk else {}
        hardware = details.get('hardware') or {}

        model = item.get('model') or ""
        engine = f"{item.get('inference') or ''} " \
                 f"{item.get('inference_version') or ''}".strip()

        metric_lines = []
        for column in self.history_columns:
            if not column.is_metric:
                continue
            value = self._history_text(column, item)
            if value:
                metric_lines.append(f"{column.title}:  {value}")

        hardware_lines = self._hardware_lines(details)
        portal = item.get('portal_state') or "не отправлялся"
        if item.get('portal_sent_at'):
            portal += f"   ({item['portal_sent_at']})"

        detail_text = (
            f"Дата и время:  {item.get('saved_at') or ''}\n"
            f"Модель:  {model}\n"
            f"Инференс:  {engine}\n"
            f"Описание:  {item.get('description') or ''}\n"
            f"\n"
            f"Параметры запуска:\n{item.get('launch') or ''}\n"
            f"\n"
            f"GPU:  {item.get('gpu_count') or ''}x {item.get('gpu_models') or ''}\n"
            f"Параллельных запросов:  {item.get('parallel') or ''}\n"
            f"Версия методики:  {item.get('methodology_version') or '?'}\n"
            f"Режим замера:  {item.get('measure_mode_title') or ''}\n"
            f"Портал:  {portal}\n"
        )

        if hardware_lines:
            detail_text += (f"\n{'─' * 40}\nЖелезо:\n{'─' * 40}\n"
                            + "\n".join(hardware_lines) + "\n")
        elif item.get('measure_mode') != MODE_LOCAL:
            detail_text += ("\nЖелезо не снималось: прогон шёл по сети из "
                            "приложения, а плату, память и шину знает только "
                            "агент на самом сервере.\n")

        if hardware.get('engine_command'):
            detail_text += (f"\n{'─' * 40}\nКомандная строка движка:\n"
                            f"{'─' * 40}\n{hardware['engine_command']}\n")

        detail_text += (f"\n{'─' * 40}\nРезультаты:\n{'─' * 40}\n"
                        + "\n".join(metric_lines) + "\n")

        if hardware.get('notes'):
            detail_text += (f"\n{'─' * 40}\nЧего узнать не удалось:\n"
                            f"{'─' * 40}\n{hardware['notes']}\n")

        dialog = QDialog(self)
        dialog.setWindowTitle(f"Детали запуска — {model}")
        dialog.setMinimumSize(550, 400)
        apply_dark_title_bar(dialog)

        layout = QVBoxLayout(dialog)

        text_edit = QTextEdit()
        text_edit.setPlainText(detail_text)
        text_edit.setReadOnly(True)
        layout.addWidget(text_edit)

        close_btn = QPushButton("Закрыть")
        close_btn.clicked.connect(dialog.accept)
        layout.addWidget(close_btn)

        dialog.exec()

    def load_history(self):
        """Загружает историю прогонов из базы; новые строки идут первыми"""
        self.history_table.setRowCount(0)
        self.history_rows = []

        try:
            self.history_rows = db.list_runs()
        except Exception as e:
            logger.error("Ошибка при загрузке истории: %s", e)
            import traceback
            logger.error(traceback.format_exc())

            self.status_bar.showMessage(f"Ошибка при загрузке истории: {e}")
            return

        if not self.history_rows:
            self.status_bar.showMessage(
                "История пуста. Первый прогон появится здесь после кнопки "
                "«Сохранить результаты в базу»."
            )
            return

        self.history_table.setRowCount(len(self.history_rows))
        for row, item in enumerate(self.history_rows):
            for col, column in enumerate(self.history_columns):
                self.history_table.setItem(
                    row, col, QTableWidgetItem(self._history_text(column, item))
                )

        self.status_bar.showMessage(
            f"Загружено {len(self.history_rows)} прогонов из базы"
        )

    def export_history_to_csv(self):
        """
        Выгружает историю в CSV прежнего формата

        Формат оставлен тем же, каким был до перехода на базу: его читают
        внешние таблицы и скрипты, и менять его заодно с хранилищем — значит
        сломать две вещи вместо одной.
        """
        if not self.history_rows:
            QMessageBox.information(self, "Выгрузка", "История пуста, выгружать нечего")
            return

        target = db.DB_FILE.parent / "benchmark_results.csv"
        try:
            count = db.export_csv(target)
        except Exception as e:
            logger.error("Ошибка выгрузки истории в CSV: %s", e)
            QMessageBox.critical(self, "Ошибка",
                                 f"Не удалось выгрузить историю в CSV:\n{e}")
            return

        self.status_bar.showMessage(f"Выгружено {count} строк в {target}")
        QMessageBox.information(self, "Выгрузка",
                                f"Выгружено строк: {count}\n\nФайл:\n{target}")

    def delete_selected_run(self):
        """Удаляет выбранный прогон из базы — с подтверждением"""
        selected_rows = sorted(set(idx.row() for idx in self.history_table.selectedIndexes()))
        if len(selected_rows) != 1:
            QMessageBox.warning(self, "Удаление", "Выберите ровно одну строку истории")
            return

        item = self._history_item(selected_rows[0])
        run_pk = item.get('id')
        if not run_pk:
            return

        portal = item.get('portal_state')
        reply = QMessageBox.question(
            self, "Удаление прогона",
            f"Удалить прогон от {item.get('saved_at')} "
            f"({item.get('model') or '?'}) из базы?\n\n"
            "Вместе с ним удалятся метрики, статусы тестов и паспорт железа. "
            "Отменить это нельзя."
            + (f"\n\nЗапись на портале ({portal}) останется на месте: "
               "удалять её приложение не умеет." if portal else "")
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            db.delete_run(run_pk)
        except Exception as e:
            logger.error("Не удалось удалить прогон %s: %s", run_pk, e)
            QMessageBox.critical(self, "Ошибка", f"Не удалось удалить прогон:\n{e}")
            return

        # Строка, поднятая на «Результаты», больше ни к чему не относится:
        # оставить её номер значило бы позволить пометить удалённый прогон
        if self.current_run_pk == run_pk:
            self.current_run_pk = None

        self.load_history()
        self.status_bar.showMessage("Прогон удалён из базы")

    def closeEvent(self, event):
        """Обработка события закрытия окна"""
        if self.router_tab.worker and self.router_tab.worker.isRunning():
            self.router_tab.stop_test()
            self.router_tab.worker.finished.connect(self.close)
            event.ignore()
            return
        self.router_tab.save_settings()
        self.save_settings()
        event.accept()
