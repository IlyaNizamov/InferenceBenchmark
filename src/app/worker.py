"""
Поток прогона: единственное место, где интерфейс встречается с транспортом

Ничего, кроме вызова и проброса сигналов, здесь быть не должно. Оркестрация
живёт в `runner.run`, а выбор исполнителя — в `app.transport` — иначе прогон
из приложения и прогон из сервиса на GPU-сервере разъедутся в мелочах,
а числа перестанут быть сравнимыми.
"""

import logging
from typing import Dict

from PyQt6.QtCore import QThread, pyqtSignal

from app.oauth import (
    DEFAULT_API_BASE_URL,
    DEFAULT_CLIENT_ID,
    DEFAULT_SITE_BASE_URL,
    DEFAULT_TIMEOUT,
    AuthError,
    run_loopback_authorization,
)
from app.transport import Transport, TransportError
from core.context import RunConfig
from core.express import run_express

logger = logging.getLogger(__name__)


class BenchmarkWorker(QThread):
    """Поток для выполнения бенчмарка выбранным транспортом"""

    progress = pyqtSignal(str)
    # Результат — объект RunResult, а не словарь: в нём статусы тестов
    # и подробности, которые в словарь метрик не помещаются
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, config: Dict, transport: Transport):
        super().__init__()
        self.config = config
        self.transport = transport

    def run(self):
        try:
            result = self.transport.run(
                RunConfig.from_dict(self.config), progress=self.progress.emit
            )
        except TransportError as e:
            # Сюда приходит и падение самого замера, и обрыв связи с сервисом:
            # оба случая для окна одинаковы — прогон не дал результата
            self.error.emit(str(e))
        except Exception as e:  # noqa: BLE001 — поток не имеет права умереть молча
            logger.exception("Прогон упал вне обработчика транспорта")
            self.error.emit(f"{type(e).__name__}: {e}")
        else:
            self.finished.emit(result)


class ExpressWorker(QThread):
    """
    Поток экспресс-замера генерации

    Транспорта у него нет: замер идёт прямо к движку по тому же адресу, что
    указан на «Параметрах». Через агент его гонять незачем — экспресс нужен,
    чтобы за полминуты сравнить два флага запуска, а не чтобы получить
    сопоставимую с остальными строку.
    """

    progress = pyqtSignal(str)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, options: Dict):
        super().__init__()
        self.options = options

    def run(self):
        try:
            result = run_express(
                self.options['base_url'],
                self.options['model'],
                self.options.get('api_key', 'local'),
                prompt=self.options['prompt'],
                max_tokens=self.options['max_tokens'],
                parallel=self.options['parallel'],
                cold=self.options['cold'],
                progress=self.progress.emit,
            )
        except Exception as e:  # noqa: BLE001 — поток не имеет права умереть молча
            logger.exception("Экспресс-замер упал")
            self.error.emit(f"{type(e).__name__}: {e}")
        else:
            self.finished.emit(result)


class AuthWorker(QThread):
    """
    Поток входа в аккаунт портала через браузер

    Вход блокирует вызывающего надолго: он ждёт, пока человек подтвердит
    доступ в браузере, а перед этим может ещё и войти на сайт. В потоке
    интерфейса такое ожидание заморозило бы окно целиком.
    """

    progress = pyqtSignal(str)
    # Результат — объект AuthResult: пара токенов и срок жизни доступа
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, site_base_url: str = DEFAULT_SITE_BASE_URL,
                 api_base_url: str = DEFAULT_API_BASE_URL,
                 client_id: str = DEFAULT_CLIENT_ID,
                 timeout: float = DEFAULT_TIMEOUT):
        super().__init__()
        self.site_base_url = site_base_url
        self.api_base_url = api_base_url
        self.client_id = client_id
        self.timeout = timeout

    def run(self):
        try:
            result = run_loopback_authorization(
                site_base_url=self.site_base_url,
                api_base_url=self.api_base_url,
                client_id=self.client_id,
                timeout=self.timeout,
                progress=self.progress.emit,
            )
        except AuthError as e:
            # Отказ человека, подменённый ответ и молчание браузера для окна
            # одинаковы: входа нет, и текст отказа уже написан для человека
            self.error.emit(str(e))
        except Exception as e:  # noqa: BLE001 — поток не имеет права умереть молча
            logger.exception("Вход в аккаунт упал вне обработчика")
            self.error.emit(f"{type(e).__name__}: {e}")
        else:
            self.finished.emit(result)
