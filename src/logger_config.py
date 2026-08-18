"""
Конфигурация логгера для проекта бенчмарка LLM
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logger(name: str = None, level: int = logging.INFO, log_file: Path = None) -> logging.Logger:
    """
    Настраивает и возвращает логгер

    Args:
        name: имя логгера (None для корневого)
        level: уровень логирования
        log_file: путь к файлу для записи логов (опционально)

    Returns:
        настроенный логгер
    """
    logger = logging.getLogger(name)

    # Не добавляем обработчики повторно
    if logger.handlers:
        return logger

    logger.setLevel(level)

    # Формат сообщений
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Обработчик для вывода в консоль
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Обработчик для записи в файл (если указан)
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = None) -> logging.Logger:
    """
    Возвращает логгер по имени

    Args:
        name: имя логгера

    Returns:
        логгер
    """
    return logging.getLogger(name)


# Сколько лога держать на диске. Один прогон с лестницей длин пишет сотни
# строк, и разбирать по ним упавший движок приходится уже задним числом:
# трёх файлов по пять мегабайт хватает на десятки прогонов
LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUPS = 3


def configure_root_logger(level: int = logging.INFO, log_file: Path = None):
    """
    Настраивает корневой логгер для всего приложения

    Файл дописывается, а не перезаписывается: разбирать, на каком тесте
    отвалился движок, приходится после того, как окно уже закрыли, — а
    консоль к этому времени не сохранилась. Ротация не даёт логу расти
    бесконечно.

    Args:
        level: уровень логирования
        log_file: путь к файлу для записи логов (опционально)
    """
    handlers = [logging.StreamHandler(sys.stdout)]

    if log_file:
        try:
            handlers.append(RotatingFileHandler(
                log_file, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS,
                encoding='utf-8'))
        except OSError as e:
            # Каталог только для чтения или файл занят — приложение всё равно
            # обязано подняться: лог в консоли останется
            print(f"Лог в файл {log_file} не пишется: {e}", file=sys.stderr)

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )
