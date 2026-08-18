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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import requests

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
    all_metrics,
)
from storage import references

if TYPE_CHECKING:  # только ради подсказки типа: разбору нужны одни статусы
    from runner.result import RunResult

logger = logging.getLogger(__name__)


BASE_API_URL = "https://nizamov.school/inference_benchmark/"
RESULTS_API_URL = BASE_API_URL + "results/"


def _fields(mode: str) -> tuple:
    """Поля портала одного вида в порядке реестра"""
    return tuple(m.portal_field for m in all_metrics()
                 if m.portal_field and m.portal_mode == mode)


# Метрики, которых не было в первых версиях портала. Сервер их может не хранить,
# и при отказе этот блок отбрасывается целиком
EXTENDED_METRIC_FIELDS = (
    _fields(PORTAL_EXTENDED) + _fields(PORTAL_SPECIAL)
    + ('methodology_version', 'measure_mode')
)


def extended_metrics_payload(results: Dict) -> Dict:
    """Собирает новые метрики для отправки на портал, пропуская незапущенные тесты"""
    payload = {}
    for metric in all_metrics():
        if metric.portal_mode != PORTAL_EXTENDED:
            continue
        value = results.get(metric.key)
        if value:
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


class ApiDataManager:
    """Справочники портала и создание записей из настольного приложения"""

    BASE_URL = BASE_API_URL

    def __init__(self):
        self.models = []
        self.inference_types = []
        self.inference_versions = []
        self.gpu_models = []
        self.results = []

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

    def create_entry(self, endpoint: str, data: Dict) -> Optional[Dict]:
        """Создает новую запись в API"""
        url = self.BASE_URL + endpoint
        try:
            response = requests.post(url, json=data)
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


class PortalError(Exception):
    """Портал недоступен или отказался принимать справочник"""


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
        'inference_types': manager.inference_types,
        'inference_versions': manager.inference_versions,
        'gpu_models': manager.gpu_models,
    }
    return references.merge_portal(payload, path=path)


def push_references(manager: ApiDataManager, path=None) -> Dict[str, object]:
    """
    Отправляет на портал локальные записи, которых там ещё нет

    Порядок обязателен: версия инференса ссылается на движок номером портала,
    поэтому движки уезжают первыми. Версию движка, который сам не доехал,
    отправлять некуда — она остаётся ждать следующего раза.

    Возвращает сводку для окна: сколько создано, сколько не удалось и что
    именно отказало.
    """
    created = 0
    failed: List[str] = []

    pending = references.pending(path=path)

    # Движки, модели и карты независимы друг от друга, версии идут последними
    for kind in (references.KIND_INFERENCE, references.KIND_MODEL,
                 references.KIND_GPU, references.KIND_VERSION):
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

    def __init__(self, base_url: str = BASE_API_URL):
        self.base_url = base_url
        self.results_url = base_url + "results/"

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
            req = Request(url, data=json_data, headers={"Content-Type": "application/json"})
            with urlopen(req) as resp:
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
                else:
                    logger.error("Не удалось создать модель GPU: %s", gpu_model)
                    # Вместо исключения, добавляем заглушку
                    gpu_model_ids.append(1)  # используем ID 1 как fallback

        return gpu_model_ids

    def prepare_api_data(self, config: RunConfig, results: Dict) -> Dict:
        """Подготавливает данные для отправки в API"""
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

        # Возвращаем ID первой GPU модели, как того требует API
        first_gpu_id = gpu_model_ids[0] if gpu_model_ids else 1

        payload = {
            "description": config.description[:255],  # ограничение API
            "model_name": model_id,
            "inference": inference_id,
            "inference_version": inference_version_id,
            "launch_params": config.launch,
            "gpu_count": config.gpu_count,
            "parallel_count": config.parallel,
            "gpu_model": first_gpu_id,  # API принимает только один ID GPU
            "is_docker": config.is_docker,
        }
        payload.update(base_metrics_payload(results))
        payload.update(extended_metrics_payload(results))
        return payload

    def send_payload(self, payload: Dict) -> bool:
        """Один POST с результатами; True — сервер принял"""
        data = json.dumps(payload).encode("utf-8")
        req = Request(self.results_url, data=data, headers={"Content-Type": "application/json"})
        try:
            with urlopen(req) as resp:
                logger.info("Результаты отправлены на %s (HTTP %d)", self.results_url, resp.status)
                return True
        except HTTPError as e:
            if e.code == 400 and any(field in payload for field in EXTENDED_METRIC_FIELDS):
                # Портал ещё не знает про новые метрики — шлём прежний набор полей
                logger.warning("Портал отклонил расширенный payload (HTTP 400), "
                               "повторяю отправку без новых метрик")
                trimmed = {k: v for k, v in payload.items() if k not in EXTENDED_METRIC_FIELDS}
                return self.send_payload(trimmed)
            logger.error("Ошибка при отправке результатов: HTTP %d — %s", e.code, e.reason)
            return False
        except URLError as e:
            logger.error("Не удалось подключиться к %s: %s", self.results_url, e.reason)
            return False

    def post_results(self, config: RunConfig, results: Dict) -> bool:
        """Отправляет результаты POST-запросом на сервер"""
        return self.send_payload(self.prepare_api_data(config, results))
