"""
Портал nizamov.school: справочники и отправка результатов

Состав payload выводится из реестра тестов. Метрики делятся на два блока:
те, что портал принимает с первой версии, и те, что появились позже. Сервер
про новые может не знать, поэтому отправка устроена с откатом — сначала
полный payload, при отказе прежний набор полей. Без этого добавление метрики
в приложении молча ломало бы публикацию всех результатов.
"""

import json
import logging
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import requests

from core.capacity import CapacityCurve
from core.context import MODE_NETWORK, RunConfig
from core.registry import (
    METHODOLOGY_VERSION,
    OWNER_BY_METRIC,
    PORTAL_BASE,
    PORTAL_EXTENDED,
    PORTAL_SPECIAL,
    STATUS_FAILED,
    STATUS_SKIPPED,
    STATUS_UNRELIABLE,
    TESTS_BY_ID,
    all_metrics,
)
from storage import references

if TYPE_CHECKING:  # только ради подсказки типа: разбору нужны одни статусы
    from runner.result import RunResult

logger = logging.getLogger(__name__)


BASE_API_URL = "https://nizamov.school/inference_benchmark/"
RESULTS_API_URL = BASE_API_URL + "results/"


def bearer_headers(token: Optional[str]) -> Dict[str, str]:
    """
    Заголовок с токеном доступа — или пустой набор, если токена нет

    Портал перестал принимать записи от анонимов, и создание строки уходит
    с токеном, полученным входом через браузер (`app.oauth`). Чтение
    справочников осталось открытым: токен там не нужен и не подставляется.

    Отдельно проверяется алфавит токена. HTTP-заголовки передаются в latin-1,
    и значение с кириллицей роняет `http.client` изнутри `requests` обычным
    `UnicodeEncodeError` — не `RequestException`, поэтому мимо разбора сетевых
    отказов он прошёл бы наружу трассировкой. Тем же приёмом защищён токен
    сервиса в `app.transport._check_ready`; JWT не-ASCII содержать не должен,
    но проверка стоит копейки, а поймать такое в бою нечем.
    """
    if not token:
        return {}
    try:
        token.encode("latin-1")
    except UnicodeEncodeError:
        logger.error("В токене доступа есть буквы вне латиницы — заголовок HTTP "
                     "такое не передаёт, запрос уйдёт без авторизации")
        return {}
    return {"Authorization": f"Bearer {token}"}


def _fields(mode: str) -> tuple:
    """Поля портала одного вида в порядке реестра"""
    return tuple(m.portal_field for m in all_metrics()
                 if m.portal_field and m.portal_mode == mode)


# Метрики, которых не было в первых версиях портала. Сервер их может не хранить,
# и при отказе этот блок отбрасывается целиком
EXTENDED_METRIC_FIELDS = (
    _fields(PORTAL_EXTENDED) + _fields(PORTAL_SPECIAL)
    + ('methodology_version', 'measure_mode', 'context_curve', 'prefill_curve', 'capacity_curve',
       'environment', 'environment_mismatch')
)
CAPACITY_PORTAL_FIELDS = ("capacity_curve", *(metric.portal_field
                          for metric in TESTS_BY_ID["concurrency"].metrics if metric.portal_field))

# Тесты, детали которых держат кривые по ступеням: длины контекста и префилл
CONTEXT_TEST_ID = 'context_scaling'
PREFILL_TEST_ID = 'prefill'


def _steps(run: Optional["RunResult"], test_id: str, key: str) -> Optional[List]:
    """
    Ступени лестницы из деталей теста — или `None`, если теста не было

    Пустой список приравнивается к отсутствию: на портале он значил бы
    «померили и не вышло ни одной точки», а это другое.
    """
    outcome = run.tests.get(test_id) if run is not None else None
    steps = (outcome.details or {}).get(key) if outcome else None
    return steps or None


def _field(point, name):
    """
    Поле ступени независимо от того, датакласс это или уже словарь

    Свежий прогон держит точки датаклассами, поднятый из истории — словарями
    после `jsonable`. Отправка работает и там, и там.
    """
    if isinstance(point, dict):
        return point.get(name)
    return getattr(point, name, None)


def context_curve_payload(run: Optional["RunResult"]) -> Optional[List[Dict]]:
    """
    Ступени лестницы длин для портала: длина, скорости и признак иголки

    На портале из этой кривой рисуется график «контекст — скорость», а обе
    просадки становятся подписями к нему. Множитель на удвоение длины,
    который уезжал до сих пор, одинаково описывает и ровный спад, и обрыв на
    последней ступени — по нему не видно, где сборка ломается.

    Ответы модели и фактические глубины проб остаются в локальной истории:
    поле на портале публичное и ограничено по размеру, а графику нужен только
    признак «иголка нашлась».

    Args:
        run: схема прогона; `None` — истории прогона нет (строка поднята
            из времён CSV), слать нечего.

    Returns:
        Список ступеней или `None` — тест лестницы не гнали. Пустой список
        сюда возвращать нельзя: на портале он значит «померили и не вышло
        ни одной точки», а это другое.
    """
    points = _steps(run, CONTEXT_TEST_ID, 'curves')
    if not points:
        return None

    return [
        {
            'target_tokens': _field(point, 'target_tokens'),
            'prompt_tokens': _field(point, 'prompt_tokens'),
            'ttft_s': _field(point, 'ttft_s'),
            'prefill_tps': _field(point, 'prefill_tps'),
            'decode_tps': _field(point, 'decode_tps'),
            'needle': [
                {'depth': _field(probe, 'depth'),
                 'found': bool(_field(probe, 'found'))}
                for probe in _field(point, 'needle') or []
            ],
        }
        for point in points
        if _field(point, 'prompt_tokens')
    ]


def capacity_curve_payload(run: Optional["RunResult"]) -> Optional[Dict]:
    curve = CapacityCurve.from_run(run)
    return curve.published() if curve and curve.steps else None


def prefill_curve_payload(run: Optional["RunResult"]) -> Optional[List[Dict]]:
    """
    Ступени лестницы префилла для портала: TTFT входа и скорость на отрезке

    В метрику из этой лестницы идёт наклон прямой по всем точкам сразу
    (`prefill_tps`), и он усредняет форму кривой: движок, читающий короткий
    промпт вдвое быстрее длинного, показывает то же число, что и движок с
    честной постоянной скоростью. Портал рисует по ступеням график
    «длина промпта — TTFT», и разница становится видна.

    Повторы серии уезжают целиком: по ним портал считает разброс точки, а
    ограничение размера поля они не пробивают — их единицы на ступень. Номера
    и время токенов, полученные от самого движка, остаются в истории: на
    графике для них нет ни оси, ни колонки.

    Кривая шлётся и с недостоверного замера. Сводное число там не публикуется,
    а форма кривой как раз и показывает, чем замер плох.

    Args:
        run: схема прогона; `None` — истории прогона нет, слать нечего.

    Returns:
        Список ступеней или `None` — лестницу не гнали.
    """
    points = _steps(run, PREFILL_TEST_ID, 'points')
    if not points:
        return None

    return [
        {
            'target_tokens': _field(point, 'target_tokens'),
            'prompt_tokens': _field(point, 'prompt_tokens'),
            'ttft': _field(point, 'ttft'),
            'samples': list(_field(point, 'samples') or []),
            'segment_tps': _field(point, 'segment_tps'),
            'cached_tokens': _field(point, 'cached_tokens'),
        }
        for point in points
        if _field(point, 'prompt_tokens') and _field(point, 'ttft') is not None
    ]


# Поля снимка, по которым машину можно опознать: имя хоста и заводские номера
# карт. Портал публичный — `GET /api/v1/benchmarks/<id>/` отдаёт `environment`
# целиком и без токена, — а железо от этих полей не зависит: ширина линка PCIe,
# температура и расход видеопамяти одинаковы что с серийником, что без. Список
# срезаемого — часть протокола публикации, он закреплён самопроверкой
PRIVATE_ENVIRONMENT_FIELDS = ("hostname", "uuid", "serial")

# Заметки о настройке самого стенда (`core.hardware.SetupNote`): «нужна копия
# core/umc.py в /usr/local/sbin и правило sudoers на …», «нужен modprobe
# ee1004». Они адресованы владельцу машины, называют её пути и на витрине
# бенчмарка читателю ни к чему — в отличие от фактов вида «тайминги ОЗУ
# неизвестны: модуль работает на 3266 MT/s, а в SPD такого профиля нет»,
# которые объясняют пустое поле и остаются
LOCAL_ENVIRONMENT_FIELDS = ("setup_notes",)


def _without_private(value):
    """Копия снимка без полей, которым на портале не место, — на любой глубине

    Карты лежат в трёх местах сразу (`gpus`, `gpus_after`, `hardware.gpus`), и
    обходить их поимённо значило бы забыть четвёртое, когда клиент его заведёт.
    """
    if isinstance(value, dict):
        return {key: _without_private(item) for key, item in value.items()
                if key not in PRIVATE_ENVIRONMENT_FIELDS
                and key not in LOCAL_ENVIRONMENT_FIELDS}
    if isinstance(value, list):
        return [_without_private(item) for item in value]
    return value


def environment_payload(run: Optional["RunResult"]) -> Optional[Dict]:
    """
    Снимок стенда для портала: железо, система и факты о движке

    Портал показывает его разобранным — плата и BIOS, процессор, память
    с таймингами и замером пропускной, карты с шириной линка PCIe и телеметрией
    до и после нагрузки. Собирается всё это давно, а до портала не доезжало:
    в теле POST снимка не было вовсе, и карточка прогона оставалась без единого
    факта о железе. Строка стенда, набранная человеком в поле «описание», —
    не замена: в ней ошибаются, и проверить её нечем.

    Пустой снимок полем не становится. Замер по сети окружения сервера не видит
    (`RunResult.environment` заполняется только на самом стенде), и `{}` на
    портале читался бы как «сняли и получилось пусто».

    Работает на копии: снимок остаётся в локальной истории целиком, включая
    имя хоста и серийные номера — там они и нужны, чтобы отличить одну машину
    от другой.
    """
    environment = getattr(run, "environment", None) if run is not None else None
    if not environment:
        return None
    return _without_private(dict(environment))


def environment_mismatch_payload(run: Optional["RunResult"]) -> Optional[List[str]]:
    """
    Расхождения окружения отдельным полем портала

    «Движок поднялся с четырьмя слотами» или «контекст меньше заявленного»
    меняет смысл всех чисел прогона, и портал показывает такие строки
    предупреждением над карточкой, а не внутри снимка. Пустой список не
    отправляется: у прогона это поле и так пустое, а отправленный он значил бы
    «проверяли и ничего не нашли» ровно там, где проверки не было.
    """
    environment = getattr(run, "environment", None) if run is not None else None
    mismatch = (environment or {}).get("environment_mismatch")
    return list(mismatch) if mismatch else None


def extended_metrics_payload(results: Dict) -> Dict:
    """Собирает новые метрики для отправки на портал, пропуская незапущенные тесты"""
    payload = {}
    for metric in all_metrics():
        if metric.portal_mode != PORTAL_EXTENDED:
            continue
        value = results.get(metric.key)
        if value or (value == 0 and metric.portal_field in CAPACITY_PORTAL_FIELDS):
            digits = metric.portal_digits if metric.portal_digits is not None else metric.digits
            payload[metric.portal_field] = round(value, digits)

    # Кэш префикса собирается вручную: три поля выводятся из одного результата,
    # и типы у них разные — признак, целое число и множитель
    if results.get('prefix_cache_status'):
        payload['prefix_cache_hit'] = bool(results.get('prefix_cache_hit'))
        payload['prefix_cache_gain'] = round(results.get('prefix_cache_gain') or 0, 2)
        payload['prefix_cache_from_tokens'] = int(results.get('prefix_cache_from_tokens') or 0)

    # Версия методики уходит всегда: без неё принятая порталом строка
    # неотличима от строки, посчитанной по старой формуле
    payload['methodology_version'] = int(results.get('methodology_version')
                                         or METHODOLOGY_VERSION)
    # Режим замера — по той же причине: сетевой прогон и прогон на самой
    # машине с движком сопоставимы по префиллу, но не по всему остальному
    payload['measure_mode'] = str(results.get('measure_mode') or MODE_NETWORK)

    return payload


def base_metrics_payload(results: Dict) -> Dict:
    """
    Метрики, которые портал принимает с самой первой версии

    Незапущенный тест уходит нулём: поля обязательные, null портал
    не принимает. Ноль при этом врёт — он неотличим от замеренного, — поэтому
    отправку такого набора спрашивают у человека. Что именно уедет нулём,
    считает `base_metrics_review`; вызывать её надо **до** сборки payload.
    """
    payload = {}
    for metric in all_metrics():
        if metric.portal_mode != PORTAL_BASE:
            continue
        payload[metric.portal_field] = round(results.get(metric.key) or 0, 2)
    return payload


# Что не так с базовой метрикой перед отправкой
METRIC_MISSING = "missing"
METRIC_UNRELIABLE = "unreliable"


@dataclass(frozen=True)
class BaseMetricNote:
    """Одна базовая метрика, о которой надо предупредить перед отправкой"""

    key: str
    # Поле портала — им строка на портале и будет названа
    field: str
    # Подпись метрики из реестра: человеку она знакома по «Результатам»
    title: str
    # METRIC_MISSING — числа нет вовсе, портал получит ноль;
    # METRIC_UNRELIABLE — число есть, но замер неполон
    kind: str
    # Статус теста-владельца, если схема прогона известна
    status: str
    # Почему так вышло — словами теста, а не нашими
    reason: str


def _missing_reason(status: str) -> str:
    """Объяснение по умолчанию, когда своей причины у теста не нашлось"""
    if status == STATUS_SKIPPED:
        return "тест не запускался"
    if status == STATUS_FAILED:
        return "тест не дал данных"
    return "числа в прогоне нет"


def base_metrics_review(results: Dict,
                        run: Optional["RunResult"] = None) -> List[BaseMetricNote]:
    """
    Базовые метрики, о которых надо предупредить до отправки на портал

    Пока замеры скорости всегда заканчивались статусом `ok`, ветка `or 0`
    в сборке payload была недостижима. Теперь движок, не принявший строгую
    JSON-схему, оставляет метрику пустой — и на портале она навсегда станет
    нулём, неотличимым от честно замеренного. Ни обновить, ни удалить запись
    портал не умеет, поэтому решать надо до отправки.

    Статус теста-владельца берётся из схемы прогона, если она есть. Её нет
    у строк, поднятых из времён CSV, — тогда о метрике известно только то,
    что числа у неё нет, и этого уже достаточно.

    Args:
        results: плоский словарь метрик прогона
        run: схема прогона со статусами тестов; None — статусы неизвестны

    Returns:
        Заметки в порядке реестра — том же, в каком идут колонки: так
        перечисление в окне читается подряд, а не вразнобой. Пустой список
        означает «весь базовый набор замерен, спрашивать не о чем».
    """
    notes = []
    for metric in all_metrics():
        if metric.portal_mode != PORTAL_BASE:
            continue

        outcome = None
        if run is not None:
            outcome = run.tests.get(OWNER_BY_METRIC.get(metric.key, ""))
        status = outcome.status if outcome else ""
        reason = (outcome.reason or outcome.error) if outcome else ""

        # Ноль, посчитанный замером, — честное число: пустым считается только
        # отсутствие значения, а не его величина
        if results.get(metric.key) is None:
            notes.append(BaseMetricNote(
                key=metric.key, field=metric.portal_field, title=metric.title,
                kind=METRIC_MISSING, status=status,
                reason=reason or _missing_reason(status),
            ))
        elif status == STATUS_UNRELIABLE:
            notes.append(BaseMetricNote(
                key=metric.key, field=metric.portal_field, title=metric.title,
                kind=METRIC_UNRELIABLE, status=status,
                reason=reason or "замер неполон",
            ))

    return notes


class PortalError(Exception):
    """Портал недоступен или отказался принимать запись"""


class ApiDataManager:
    """Справочники портала, создание и обновление записей из приложения"""

    BASE_URL = BASE_API_URL

    def __init__(self, token_provider: Optional[Callable[[], Optional[str]]] = None,
                 refresh_callback: Optional[Callable[[], Optional[str]]] = None):
        """
        Args:
            token_provider: откуда брать текущий токен доступа. Функция, а не
                строка, и не `QSettings`: `storage` про Qt не знает и знать
                не должен, а токен между вызовами меняется — после входа
                и после обновления
            refresh_callback: чем обновить протухший токен. Вызывается ровно
                один раз на запрос, при ответе 401
        """
        self._token_provider = token_provider
        self._refresh_callback = refresh_callback
        self.models = []
        self.base_models = []
        self.inference_types = []
        self.inference_versions = []
        self.gpu_models = []
        self.results = []

    @property
    def is_authenticated(self) -> bool:
        """Есть ли токен: спрашивается до отправки, а не после отказа портала"""
        return bool(self._access_token())

    def _access_token(self) -> Optional[str]:
        """Текущий токен доступа или None"""
        if not self._token_provider:
            return None
        try:
            return self._token_provider()
        except Exception as e:  # noqa: BLE001 — источник токена не наша забота
            logger.error("Не удалось получить токен доступа: %s", e)
            return None

    def _request_with_auth(self, method: str, url: str, data: Dict):
        """
        Запрос с токеном и одним повтором после 401

        Повтор ровно один: обновлённый токен, который портал снова не принял,
        обновлять второй раз бессмысленно — получился бы круг на протухшем
        входе вместо честного отказа.

        Метод параметром, а не двумя похожими функциями: создание записи
        и её обновление отличаются только глаголом, а вот повтор после 401
        разъехаться между ними не имеет права.
        """
        response = requests.request(method, url, json=data,
                                    headers=bearer_headers(self._access_token()))
        if response.status_code != 401 or not self._refresh_callback:
            return response

        try:
            token = self._refresh_callback()
        except Exception as e:  # noqa: BLE001 — обновление тоже ходит в сеть
            logger.error("Не удалось обновить токен доступа: %s", e)
            return response
        if not token:
            return response

        logger.info("Портал ответил 401 — токен обновлён, повторяю запрос")
        return requests.request(method, url, json=data,
                                headers=bearer_headers(token))

    def _post_with_auth(self, url: str, data: Dict):
        """POST с токеном: тот же запрос, что и всюду, глаголом создания"""
        return self._request_with_auth("POST", url, data)

    def fetch_data(self):
        """
        Загружает все справочники из API

        Отказ отличается от пустого справочника: раньше `fetch_endpoint`
        проглатывал сетевую ошибку и отдавал пустой список, поэтому мёртвый
        портал выглядел как портал без записей — и слияние сообщало
        «добавлено 0, связано 0» вместо честного «портал недоступен».
        """
        failed = []
        try:
            self.base_models = self.fetch_endpoint("base-models/", failed)
            self.models = self.fetch_endpoint("model-names/", failed)
            self.inference_types = self.fetch_endpoint("inference-types/", failed)
            self.inference_versions = self.fetch_endpoint("inference-versions/", failed)
            self.gpu_models = self.fetch_endpoint("gpu-models/", failed)
            self.results = self.fetch_endpoint("results/", failed)
        except Exception as e:  # noqa: BLE001 — сеть отказывает по-разному
            logger.error("Ошибка при загрузке данных из API: %s", e)
            return False

        # Список результатов справочником не является: без него справочники
        # всё равно пригодны, и валить из-за него всю загрузку незачем
        return not [name for name in failed if name != "results/"]

    def fetch_endpoint(self, endpoint: str, failed: Optional[List[str]] = None) -> List[Dict]:
        """Загружает данные из конкретного эндпоинта"""
        url = self.BASE_URL + endpoint
        try:
            response = requests.get(url)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            logger.error("Ошибка при запросе к %s: %s", url, e)
            if failed is not None:
                failed.append(endpoint)
            return []

    def _capacity_list(self, endpoint: str, **params) -> List[Dict]:
        """Публичный GET для калькулятора. Пустые данные и отказ показываются отдельно."""
        try:
            response = requests.get(f"{self.BASE_URL}{endpoint}", params=params, timeout=(5, 20))
            response.raise_for_status()
            rows = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise PortalError(f"Не удалось прочитать {endpoint} с портала: {exc}") from exc
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise PortalError("Портал вернул данные в неизвестном формате")
        return rows

    def capacity_models(self) -> List[Dict]:
        return self._capacity_list("base-models/")

    def capacity_results(self, base_model: int) -> List[Dict]:
        rows = self._capacity_list("results/", base_model=int(base_model), include="capacity")
        if rows and not any("capacity_curve" in row for row in rows):
            raise PortalError("Эта версия портала ещё не предоставляет кривые нагрузки")
        return rows

    def create_entry(self, endpoint: str, data: Dict) -> Optional[Dict]:
        """Создает новую запись в API"""
        url = self.BASE_URL + endpoint
        try:
            response = self._post_with_auth(url, data)
            if response.status_code == 400:
                # Причину отказа портал пишет в теле: без него в логе остаётся
                # только «400 Bad Request», и какое поле не понравилось —
                # не узнать (так терялось пустое описание стенда)
                logger.error("Портал не принял запись в %s: %s",
                             url, response.text[:500])
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            logger.error("Ошибка при создании записи в %s: %s", url, e)
            return None

    def create_id(self, endpoint: str, data: Dict) -> Optional[int]:
        """
        Создаёт запись и возвращает её номер на портале

        Портал отвечает всей созданной записью, а вызывающему нужен только
        номер. Без разбора ответа словарь уезжал дальше как идентификатор:
        в окне он показывался вместо номера, а в колонку `portal_id` базы
        уходил целиком и ронял запись на `InterfaceError`.
        """
        created = self.create_entry(endpoint, data)
        if not isinstance(created, dict):
            return None
        try:
            return int(created['id'])
        except (KeyError, TypeError, ValueError):
            logger.error("Портал не вернул номер созданной записи: %s", created)
            return None

    def update_entry(self, endpoint: str, portal_id: int,
                     data: Dict) -> Optional[Dict]:
        """
        Обновляет уже созданную запись портала (`PATCH endpoint/{id}/`)

        Отказы здесь разные по смыслу, и молча возвращать `None` на все —
        значит соврать человеку про причину:

        - 401 и 403 — портал не дал править запись. Своя она или чужая,
          решает он сам, и обойти это приложением нельзя;
        - 404 — записи с таким номером на портале нет. Её удалили там руками,
          и обновлять нечего: прогон надо отправлять заново, новой строкой;
        - 405 — эндпоинта правки у портала нет вовсе (старая версия API);
        - 400 — портал не принял тело. Это единственный отказ, который лечится
          повтором с урезанным набором полей, поэтому он и отдаётся `None`,
          как у создания записи.

        Returns:
            обновлённая запись целиком или None, если тело не принято

        Raises:
            PortalError: обновление невозможно, и повтор ничего не изменит
        """
        url = f"{self.BASE_URL}{endpoint}{int(portal_id)}/"
        try:
            response = self._request_with_auth("PATCH", url, data)
        except requests.RequestException as e:
            raise PortalError(f"Портал недоступен: {e}") from e

        if response.status_code in (401, 403):
            raise PortalError(
                f"Портал не разрешил править запись №{portal_id}. Обновлять "
                "результат может только его владелец на сайте — войдите тем же "
                "аккаунтом, которым он отправлялся."
            )
        if response.status_code == 404:
            raise PortalError(
                f"Записи №{portal_id} на портале нет — её удалили там. "
                "Обновлять нечего: прогон можно отправить заново, новой строкой."
            )
        if response.status_code == 405:
            raise PortalError(
                "Портал не умеет обновлять результаты: правка записи у его API "
                "не предусмотрена. Обновление станет возможным после "
                "обновления сайта."
            )
        if response.status_code == 400:
            logger.error("Портал не принял тело обновления записи %s: %s",
                         portal_id, response.text[:500])
            return None

        try:
            response.raise_for_status()
        except requests.RequestException as e:
            raise PortalError(f"Портал отказал в обновлении записи: {e}") from e

        try:
            return response.json()
        except ValueError:
            # Обновление состоялось, но ответ не разобрать. Считать это отказом
            # нельзя: повтор завёл бы на портале вторую строку
            logger.warning("Портал ответил на обновление не-JSON — считаю "
                           "запись обновлённой")
            return {"id": int(portal_id)}

    def update_id(self, endpoint: str, portal_id: int, data: Dict) -> Optional[int]:
        """
        Обновляет запись и возвращает её номер на портале

        Номер тот же, что и был: смысл обновления в том, чтобы он не менялся.
        Возвращается он всё равно из ответа — если портал однажды заведёт
        правку с переносом записи, врать про номер мы не станем.
        """
        updated = self.update_entry(endpoint, portal_id, data)
        if not isinstance(updated, dict):
            return None
        try:
            return int(updated['id'])
        except (KeyError, TypeError, ValueError):
            logger.error("Портал не вернул номер обновлённой записи: %s", updated)
            return int(portal_id)


# --- Справочники: локальная база и портал -------------------------------------
#
# Хозяин справочников — локальная база (`storage.references`). Портал знает
# те же записи под своими номерами, поэтому у каждой локальной записи есть
# необязательный `portal_id`. Обмен идёт по явной команде человека: забрать
# чужое (`pull_references`) и отдать своё (`push_references`). Молчаливой
# синхронизации нет намеренно — иначе приложение снова перестало бы работать
# без сети.

# Эндпоинт портала и ключ в наборе справочников для каждого вида записи
_REF_ENDPOINTS = {
    references.KIND_INFERENCE: ("inference-types/", "inference_types"),
    references.KIND_BASE_MODEL: ("base-models/", "base_models"),
    references.KIND_MODEL: ("model-names/", "models"),
    references.KIND_GPU: ("gpu-models/", "gpu_models"),
    references.KIND_VERSION: ("inference-versions/", "inference_versions"),
}


def pull_references(manager: ApiDataManager, path=None) -> Dict[str, int]:
    """
    Забирает справочники с портала и сливает их в локальную базу

    Слияние идёт по названию: знакомой записи проставляется номер портала,
    незнакомая заводится локально. Локальные записи при этом не пропадают —
    портал их дополняет, а не заменяет.
    """
    if not manager.fetch_data():
        raise PortalError("Портал не ответил на запрос справочников")

    payload = {
        'models': manager.models,
        'base_models': manager.base_models,
        'inference_types': manager.inference_types,
        'inference_versions': manager.inference_versions,
        'gpu_models': manager.gpu_models,
    }
    return references.merge_portal(payload, path=path)


def push_references(manager: ApiDataManager, path=None) -> Dict[str, object]:
    """
    Отправляет на портал локальные записи, которых там ещё нет

    Порядок обязателен дважды. Версия инференса ссылается на движок номером
    портала, поэтому движки уезжают первыми: версию движка, который сам
    не доехал, отправлять некуда — она остаётся ждать следующего раза. Сборка
    модели так же ссылается на базовую, и базовые уезжают раньше сборок.

    Возвращает сводку для окна: сколько создано, сколько не удалось и что
    именно отказало.
    """
    created = 0
    failed: List[str] = []

    pending = references.pending(path=path)

    # Базовые модели идут раньше сборок, движки — раньше своих версий
    for kind in (references.KIND_INFERENCE, references.KIND_BASE_MODEL,
                 references.KIND_MODEL, references.KIND_GPU,
                 references.KIND_VERSION):
        endpoint, bucket = _REF_ENDPOINTS[kind]
        for entry in pending.get(bucket) or []:
            if kind == references.KIND_VERSION:
                owner = _portal_inference_id(entry, path=path)
                if not owner:
                    failed.append(
                        f"версия «{entry.get('version')}»: движок "
                        f"«{entry.get('inference_display')}» ещё не на портале"
                    )
                    continue
                data = {'inference': owner, 'version': entry.get('version')}
                title = f"версия «{entry.get('version')}»"
            elif kind == references.KIND_MODEL:
                data = _model_payload(entry, path=path)
                title = f"«{entry.get('name')}»"
            else:
                data = {'name': entry.get('name')}
                title = f"«{entry.get('name')}»"

            portal_id = manager.create_id(endpoint, data)
            if not portal_id:
                failed.append(title)
                continue

            references.mark_synced(kind, entry['id'], portal_id, path=path)
            created += 1

    return {'created': created, 'failed': failed}


def _portal_inference_id(version: Dict, path=None) -> Optional[int]:
    """Номер портала у движка, которому принадлежит версия"""
    for inference in references.inferences(path=path):
        if inference['id'] == version.get('inference'):
            return inference.get('portal_id')
    return None


def _portal_base_model_id(model: Dict, path=None) -> Optional[int]:
    """
    Номер портала у базовой модели этой сборки

    Читается из базы заново, а не берётся из записи: базовая могла уехать
    на портал минуту назад, в том же проходе выгрузки, — и в записи, снятой
    до его начала, её номера ещё нет.
    """
    local_id = model.get('base_model_id')
    if not local_id:
        return None
    for base in references.base_models(path=path):
        if base['id'] == local_id:
            return base.get('portal_id')
    return None


def _model_payload(model: Dict, path=None) -> Dict:
    """
    Тело сборки для портала: название и номер базовой модели

    Базовая уезжает только своим портальным номером. Локальный туда попасть
    не должен: нумерация там чужая, и подставленный местный номер привязал бы
    сборку к чужим весам — а заметить это было бы некому.

    Базовой нет или она сама ещё не на портале — поле не отправляется вовсе.
    Портал такую сборку заведёт без базовой и дозаполнит её при следующей
    выгрузке: пустое поле он заполняет, заполненное не трогает.
    """
    data = {'name': model.get('name')}
    base_portal_id = _portal_base_model_id(model, path=path)
    if base_portal_id:
        data['base_model'] = int(base_portal_id)
    return data


def portal_id_for(kind: str, local_id: int, manager: ApiDataManager,
                  path=None) -> Optional[int]:
    """
    Номер записи на портале, при необходимости заводя её там

    Нужен при отправке результата: портал принимает справочники только
    числами, а локальная запись могла появиться из данных сервиса и на
    портале ещё не значиться.
    """
    endpoint, bucket = _REF_ENDPOINTS[kind]
    entry = next((row for row in references.all_references(path=path)[bucket]
                  if row['id'] == local_id), None)
    if entry is None:
        return None
    if entry.get('portal_id'):
        return int(entry['portal_id'])

    if kind == references.KIND_VERSION:
        owner = _portal_inference_id(entry, path=path)
        if not owner:
            return None
        data = {'inference': owner, 'version': entry.get('version')}
    elif kind == references.KIND_MODEL:
        # Базовая модель заводится на портале раньше своей сборки: иначе сборка
        # уедет туда без неё, а исправить это можно будет только повторной
        # выгрузкой справочников — портал чужие записи править не даёт
        if entry.get('base_model_id') and not entry.get('base_model_portal_id'):
            portal_id_for(references.KIND_BASE_MODEL, entry['base_model_id'],
                          manager, path=path)
        data = _model_payload(entry, path=path)
    else:
        data = {'name': entry.get('name')}

    portal_id = manager.create_id(endpoint, data)
    if not portal_id:
        return None

    references.mark_synced(kind, local_id, portal_id, path=path)
    return portal_id


class PortalClient:
    """
    Отправка результатов без Qt и без requests — на голом urllib

    Нужен там, где приложения нет: прогон из скрипта и, дальше по планам,
    сервис на GPU-сервере. Справочники здесь заводятся сами, потому что
    портал принимает только идентификаторы, а прогон знает одни имена.
    """

    def __init__(self, base_url: str = BASE_API_URL,
                 token_provider: Optional[Callable[[], Optional[str]]] = None,
                 refresh_callback: Optional[Callable[[], Optional[str]]] = None):
        self.base_url = base_url
        self.results_url = base_url + "results/"
        # Токен здесь тот же и по той же причине, что в `ApiDataManager`:
        # портал больше не принимает записи от анонимов. Клиент пока никем
        # не используется — он для сервиса на GPU-сервере, — но оставить его
        # без авторизации значит подложить грабли тому, кто его подключит
        self._token_provider = token_provider
        self._refresh_callback = refresh_callback

    def _access_token(self) -> Optional[str]:
        """Текущий токен доступа или None"""
        if not self._token_provider:
            return None
        try:
            return self._token_provider()
        except Exception as e:  # noqa: BLE001 — источник токена не наша забота
            logger.error("Не удалось получить токен доступа: %s", e)
            return None

    def _headers(self, token: Optional[str] = None) -> Dict[str, str]:
        """Заголовки записи: тип содержимого и токен, если он есть"""
        headers = {"Content-Type": "application/json"}
        headers.update(bearer_headers(token if token is not None
                                      else self._access_token()))
        return headers

    def _open_with_auth(self, url: str, data: bytes):
        """
        POST с токеном и одним повтором после 401

        Повтор ровно один — по той же причине, что и в `ApiDataManager`:
        обновлённый токен, который портал снова не принял, обновлять второй
        раз бессмысленно.
        """
        try:
            return urlopen(Request(url, data=data, headers=self._headers()))
        except HTTPError as e:
            if e.code != 401 or not self._refresh_callback:
                raise
            try:
                token = self._refresh_callback()
            except Exception as refresh_error:  # noqa: BLE001 — обновление тоже ходит в сеть
                logger.error("Не удалось обновить токен доступа: %s", refresh_error)
                raise e from None
            if not token:
                raise
            logger.info("Портал ответил 401 — токен обновлён, повторяю запрос")
            return urlopen(Request(url, data=data, headers=self._headers(token)))

    def _fetch_api_data(self, endpoint: str) -> List[Dict]:
        """Получает данные из API"""
        url = self.base_url + endpoint
        try:
            req = Request(url, headers={"Content-Type": "application/json"})
            with urlopen(req) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                return data
        except HTTPError as e:
            logger.error("Ошибка при запросе к API %s: HTTP %d — %s", url, e.code, e.reason)
            return []
        except URLError as e:
            logger.error("Не удалось подключиться к %s: %s", url, e.reason)
            return []
        except json.JSONDecodeError as e:
            logger.error("Ошибка при разборе JSON из %s: %s", url, e)
            return []

    def _create_api_entry(self, endpoint: str, data: Dict) -> Optional[int]:
        """Создает новую запись в API и возвращает ID"""
        url = self.base_url + endpoint
        try:
            json_data = json.dumps(data).encode("utf-8")
            with self._open_with_auth(url, json_data) as resp:
                response_data = json.loads(resp.read().decode('utf-8'))
                # Assuming the response contains the created object with an ID
                return response_data.get('id')
        except HTTPError as e:
            logger.error("Ошибка при создании записи в API %s: HTTP %d — %s", url, e.code, e.reason)
            return None
        except URLError as e:
            logger.error("Не удалось подключиться к %s для создания записи: %s", url, e.reason)
            return None
        except json.JSONDecodeError as e:
            logger.error("Ошибка при разборе JSON из %s: %s", url, e)
            return None

    def get_or_create_model_id(self, model_name: str) -> int:
        """Получает или создает ID модели"""
        models = self._fetch_api_data("model-names/")
        for model in models:
            if model['name'] == model_name:
                logger.info("Найдена существующая модель: %s (ID: %d)", model_name, model['id'])
                return model['id']

        # Создаем новую модель
        logger.info("Создание новой модели: %s", model_name)
        new_model_id = self._create_api_entry("model-names/", {"name": model_name})
        if new_model_id:
            logger.info("Создана новая модель: %s (ID: %d)", model_name, new_model_id)
            return new_model_id
        else:
            raise Exception(f"Не удалось создать модель: {model_name}")

    def get_or_create_inference_id(self, inference_type: str) -> int:
        """Получает или создает ID типа инференса"""
        inf_types = self._fetch_api_data("inference-types/")
        for inf_type in inf_types:
            if inf_type['name'] == inference_type:
                logger.info("Найден существующий тип инференса: %s (ID: %d)", inference_type, inf_type['id'])
                return inf_type['id']

        # Создаем новый тип инференса
        logger.info("Создание нового типа инференса: %s", inference_type)
        new_inf_id = self._create_api_entry("inference-types/", {"name": inference_type})
        if new_inf_id:
            logger.info("Создан новый тип инференса: %s (ID: %d)", inference_type, new_inf_id)
            return new_inf_id
        else:
            raise Exception(f"Не удалось создать тип инференса: {inference_type}")

    def get_or_create_inference_version_id(self, inference_id: int, version: str) -> Optional[int]:
        """Получает или создает ID версии инференса"""
        if not version:
            return None

        versions = self._fetch_api_data("inference-versions/")
        for ver in versions:
            if ver['inference'] == inference_id and ver['version'] == version:
                logger.info("Найдена существующая версия инференса: %s (ID: %d)", version, ver['id'])
                return ver['id']

        # Создаем новую версию инференса
        logger.info("Создание новой версии инференса: %s для типа %d", version, inference_id)
        new_ver_id = self._create_api_entry("inference-versions/", {"inference": inference_id, "version": version})
        if new_ver_id:
            logger.info("Создана новая версия инференса: %s (ID: %d)", version, new_ver_id)
            return new_ver_id
        else:
            logger.warning("Не удалось создать версию инференса: %s", version)
            return None

    def get_or_create_gpu_model_ids(self, gpu_models: List[str]) -> List[int]:
        """Получает или создает ID моделей GPU"""
        gpu_model_ids = []
        gpu_list = self._fetch_api_data("gpu-models/")

        for gpu_model in gpu_models:
            found = False
            for gpu in gpu_list:
                if gpu['name'] == gpu_model:
                    logger.info("Найдена существующая модель GPU: %s (ID: %d)", gpu_model, gpu['id'])
                    gpu_model_ids.append(gpu['id'])
                    found = True
                    break

            if not found:
                # Создаем новую модель GPU
                logger.info("Создание новой модели GPU: %s", gpu_model)
                new_gpu_id = self._create_api_entry("gpu-models/", {"name": gpu_model})
                if new_gpu_id:
                    logger.info("Создана новая модель GPU: %s (ID: %d)", gpu_model, new_gpu_id)
                    gpu_model_ids.append(new_gpu_id)
                    gpu_list.append({"name": gpu_model, "id": new_gpu_id})
                else:
                    raise PortalError(f"Не удалось определить модель GPU на портале: {gpu_model}")

        return gpu_model_ids

    def prepare_api_data(self, config: RunConfig, results: Dict,
                         run: Optional["RunResult"] = None) -> Dict:
        """Подготавливает данные для отправки в API

        Схема прогона нужна ради лестницы длин: плоский словарь метрик держит
        только две просадки, а сама кривая лежит в деталях теста. Без неё
        payload остаётся прежним — старые строки истории схемы не имеют.
        """
        # Получаем или создаем все необходимые ID
        model_id = self.get_or_create_model_id(config.model)
        inference_id = self.get_or_create_inference_id(config.inference)
        inference_version_id = (
            self.get_or_create_inference_version_id(inference_id, config.inference_version)
            if config.inference_version else None
        )
        gpu_model_ids = self.get_or_create_gpu_model_ids(
            [gpu.strip() for gpu in config.gpu_models if gpu.strip()]
        )

        payload = {
            "description": config.description[:255],  # ограничение API
            "model_name": model_id,
            "inference": inference_id,
            "inference_version": inference_version_id,
            "launch_params": config.launch,
            "gpu_configs": [{"gpu_model": gpu, "count": count}
                            for gpu, count in Counter(gpu_model_ids).items()],
            "parallel_count": config.parallel,
            "is_docker": config.is_docker,
        }
        payload.update(base_metrics_payload(results))
        payload.update(extended_metrics_payload(results))

        for field, curve in (("context_curve", context_curve_payload(run)),
                             ("prefill_curve", prefill_curve_payload(run)),
                             ("capacity_curve", capacity_curve_payload(run))):
            if curve:
                payload[field] = curve

        # Снимок стенда: железо, система и факты о движке. Без него карточка
        # прогона на портале знает о машине только строку описания
        for field, value in (("environment", environment_payload(run)),
                             ("environment_mismatch", environment_mismatch_payload(run))):
            if value:
                payload[field] = value

        return payload

    def send_payload(self, payload: Dict) -> bool:
        """Один POST с результатами; True — сервер принял"""
        data = json.dumps(payload).encode("utf-8")
        try:
            with self._open_with_auth(self.results_url, data) as resp:
                logger.info("Результаты отправлены на %s (HTTP %d)", self.results_url, resp.status)
                return True
        except HTTPError as e:
            if e.code == 400 and any(field in payload for field in EXTENDED_METRIC_FIELDS):
                # Портал ещё не знает про новые метрики — шлём прежний набор полей
                logger.warning("Портал отклонил расширенный payload (HTTP 400), "
                               "повторяю отправку без новых метрик")
                trimmed = {k: v for k, v in payload.items() if k not in EXTENDED_METRIC_FIELDS}
                return self.send_payload(trimmed)
            if e.code == 401:
                logger.error("Портал не принял результаты: нужен вход в аккаунт "
                             "nizamov.school (кнопка «Войти» на «Параметрах»)")
                return False
            logger.error("Ошибка при отправке результатов: HTTP %d — %s", e.code, e.reason)
            return False
        except URLError as e:
            logger.error("Не удалось подключиться к %s: %s", self.results_url, e.reason)
            return False

    def post_results(self, config: RunConfig, results: Dict,
                     run: Optional["RunResult"] = None) -> bool:
        """Отправляет результаты POST-запросом на сервер"""
        return self.send_payload(self.prepare_api_data(config, results, run))
