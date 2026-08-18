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
