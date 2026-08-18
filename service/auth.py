"""
Токен доступа к сервису замеров

Сервис гоняет запросы к движку и читает окружение машины. Даже без права
что-либо запускать это достаточно, чтобы занять GPU на четверть часа
и прочитать командную строку рабочего процесса, поэтому вход закрыт всегда.

Дефолтного значения токена нет и быть не может: сервис с известным паролем
защищён ровно так же, как сервис без пароля. Не нашли токен — процесс
не стартует, а не поднимается «в открытом режиме».

Здесь нет ни FastAPI, ни HTTP: это чистая проверка, и самопроверка
`scripts/check_service_math.py` гоняет её без установленных зависимостей
сервиса.
"""

import hmac
import os
import stat
from typing import Optional

# Заголовок запроса с токеном. Не `Authorization`: там ждут схему Bearer
# и промежуточные прокси иногда её переписывают
HEADER_NAME = "X-Benchmark-Token"

# Переменная окружения — основной способ передать токен
ENV_VAR = "BENCHMARK_TOKEN"

# Короткий токен подбирается перебором быстрее, чем идёт один замер, и
# наличие такого токена создаёт ложное ощущение защиты
MIN_TOKEN_LENGTH = 16


class TokenError(RuntimeError):
    """Токен не задан, слишком короток или лежит в файле с чужими правами"""


def _check_file_mode(path: str):
    """
    Файл с токеном обязан быть закрыт от посторонних (права `600`)

    Проверка только там, где права что-то значат: на Windows биты доступа
    в `st_mode` не отражают ACL, и отказ по ним был бы ложным.
    """
    if os.name != "posix":
        return
    mode = os.stat(path).st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise TokenError(
            f"файл токена {path} доступен группе или всем остальным. "
            "Закройте его: chmod 600 " + path
        )


def read_token_file(path: str) -> str:
    """Читает токен из файла, проверив права доступа"""
    try:
        _check_file_mode(path)
        with open(path, encoding="utf-8") as f:
            token = f.read().strip()
    except OSError as e:
        raise TokenError(f"файл токена {path} не прочитан: {e}") from e
    return token


def validate_token(token: str) -> str:
    """Проверяет, что токен пригоден; возвращает его же"""
    token = (token or "").strip()
    if not token:
        raise TokenError(
            "токен не задан. Задайте переменную окружения "
            f"{ENV_VAR} или укажите --token-file. Значения по умолчанию нет: "
            "сервис с известным паролем защищён так же, как сервис без пароля"
        )
    if len(token) < MIN_TOKEN_LENGTH:
        raise TokenError(
            f"токен короче {MIN_TOKEN_LENGTH} символов: такой подбирается "
            "перебором быстрее, чем идёт один замер"
        )
    return token


def load_token(token_file: Optional[str] = None,
               environ: Optional[dict] = None) -> str:
    """
    Достаёт токен из файла или переменной окружения

    Файл важнее переменной: переменные окружения видны в `/proc/<pid>/environ`
    и утекают в логи менеджеров процессов, а файл с правами `600` — нет.

    Raises:
        TokenError: токена нет, он короток или файл открыт посторонним
    """
    environ = os.environ if environ is None else environ
    if token_file:
        return validate_token(read_token_file(token_file))
    return validate_token(environ.get(ENV_VAR, ""))


def token_ok(provided: Optional[str], expected: str) -> bool:
    """
    Совпадает ли присланный токен с ожидаемым

    Сравнение постоянного времени: обычное `==` выходит из цикла на первом
    несовпавшем символе, и по времени ответа токен подбирается посимвольно.

    Сравниваются байты, а не строки: `compare_digest` на строках с не-ASCII
    роняет TypeError, и присланная кириллица в заголовке превратилась бы
    из отказа в пятисотую ошибку.
    """
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.strip().encode("utf-8"),
                               expected.encode("utf-8"))
