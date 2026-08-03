"""
Модуль с классом LLMBenchmark для тестирования производительности LLM моделей
"""

import time
import asyncio
import logging
import csv
import json
import sys
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
from typing import Dict, List, Optional
from statistics import mean, stdev
from datetime import datetime
from pathlib import Path

from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from metrics import Stats
from prefix_cache import PrefixCacheResult, PrefixCacheTester
from streaming import StreamClient, StreamOptions, StreamResult
from prompts import (
    LONG_GENERATION_PROMPT,
    LONG_PROMPT_CASE,
    SHORT_QUESTIONS,
    TEST_CASES,
    TestCase,
)

logger = logging.getLogger(__name__)


def _fmt_optional(value: Optional[float], digits: int = 2) -> str:
    """Число или прочерк — часть замеров не состоится на любом движке"""
    return f"{value:.{digits}f}" if value is not None else "—"


# Потолок ответа в замерах TTFT. Первый токен — единственное, что здесь
# измеряется, дочитывать ответ незачем; заодно короткий ответ держит запрос
# далеко от конца контекста (см. модуль streaming о крахе спекулятивного
# декодирования на этой границе).
TTFT_MAX_TOKENS = 32


# Метрики латентности и кэша префикса, которых не было в первых версиях портала.
# Сервер их пока не хранит, поэтому отправка устроена так: сначала полный payload,
# при отказе — прежний набор полей (см. post_results_payload).
EXTENDED_METRIC_FIELDS = (
    'ttft_short',
    'ttft_prompt',
    'prefill_tps',
    'generation_tps',
    'decode_tps',
    'prefix_cache_hit',
    'prefix_cache_gain',
    'prefix_cache_from_tokens',
)


def extended_metrics_payload(results: Dict) -> Dict:
    """Собирает новые метрики для отправки на портал, пропуская незапущенные тесты"""
    mapping = {
        'ttft_short': ('ttft_short', 3),
        'ttft_prompt': ('ttft_prompt', 3),
        'prefill_tps': ('prefill_tps', 1),
        'generation_tps': ('gen_tps', 2),
        'decode_tps': ('decode_tps', 2),
    }

    payload = {}
    for field, (key, digits) in mapping.items():
        value = results.get(key)
        if value:
            payload[field] = round(value, digits)

    if results.get('prefix_cache_status'):
        payload['prefix_cache_hit'] = bool(results.get('prefix_cache_hit'))
        payload['prefix_cache_gain'] = round(results.get('prefix_cache_gain') or 0, 2)
        payload['prefix_cache_from_tokens'] = int(results.get('prefix_cache_from_tokens') or 0)

    return payload


def get_app_path() -> Path:
    """Возвращает путь к директории приложения (работает и для exe, и для .py)"""
    if getattr(sys, 'frozen', False):
        # Запуск из exe (PyInstaller)
        return Path(sys.executable).parent
    else:
        # Запуск из исходников
        return Path(__file__).resolve().parent


class LLMBenchmark:
    """
    Класс для бенчмаркинга LLM модели

    Поддерживает последовательные и параллельные тесты производительности
    """

    CSV_FILE = get_app_path() / "benchmark_results.csv"
    BASE_API_URL = "https://nizamov.school/inference_benchmark/"
    RESULTS_API_URL = BASE_API_URL + "results/"

    # Порядок колонок фиксирован: история читается по позиции, новые метрики
    # только дописываются в конец, чтобы старые файлы остались читаемыми
    CSV_HEADER = [
        'Дата и время',
        'Описание',
        'Модель',
        'Инференс',
        'Параметры запуска',
        'GPU кол-во',
        'GPU модели',
        'Параллельных запросов',
        'Послед. без SO (ток/сек)',
        'Послед. с SO (ток/сек)',
        'Паралл. без SO (ток/сек)',
        'Паралл. с SO (ток/сек)',
        'Пропускная без SO (ток/сек)',
        'Пропускная с SO (ток/сек)',
        'TTFT короткий (с)',
        'TTFT деловой промпт (с)',
        'Prefill (ток/сек)',
        'Генерация (ток/сек)',
        'Декодирование (ток/сек)',
        'Кэш префикса',
        'Выигрыш кэша (x)',
        'Версия инференса',
    ]

    # Версия инференса стоит после метрик — только там её и можно было добавить,
    # не сдвинув накопленную историю. Индекс нужен тем, кто выводит колонки
    # списком: версию из перечисления метрик надо исключать
    CSV_INFERENCE_VERSION_COL = CSV_HEADER.index('Версия инференса')

    def __init__(self, inference: str, model: str, base_url: str, launch: str,
                 gpu_count: int, gpu_models: list,
                 api_key: str = "local", description: str = "",
                 parallel: int = 10, inference_version: Optional[str] = None,
                 is_docker: bool = False):
        """
        Инициализация бенчмарка

        Args:
            inference: движок инференса (vllm, ollama, llama_cpp)
            model: имя модели
            base_url: URL API сервера
            launch: параметры запуска инференса
            gpu_count: количество GPU
            gpu_models: список моделей GPU
            api_key: ключ API
            description: описание теста
            parallel: количество параллельных запросов
            inference_version: версия инференса
            is_docker: запуск в Docker
        """
        self.inference_engine = inference
        self.model_name_from_config = model
        self.launch_params = launch
        self.description = description
        self.gpu_count = gpu_count
        self.gpu_models = ", ".join(gpu_models)
        self.parallel = parallel
        self.inference_version = inference_version
        self.is_docker = is_docker
        self.base_url = base_url
        self.api_key = api_key
        self.is_ollama = inference.lower() == "ollama"
        # Замеры латентности ходят мимо langchain: он выбрасывает из потока
        # reasoning_content, без которого TTFT reasoning-модели не измерить
        self._stream_client: Optional[StreamClient] = None

        if self.is_ollama:
            self.llm = ChatOllama(base_url=base_url, model=model, temperature=0.1)
        else:
            self.llm = ChatOpenAI(
                base_url=base_url, api_key=api_key, model=model,
                temperature=0.1, timeout=180, max_retries=0
            )

        # Кеш SO-обёрток для каждой схемы из тестовых сценариев
        self._so_cache = {}
        for tc in TEST_CASES:
            if tc.schema not in self._so_cache:
                self._so_cache[tc.schema] = self.llm.with_structured_output(
                    schema=tc.schema, include_raw=True, method="json_mode"
                )

        self.model_name = self._get_model_name()

        # IDs для API
        self.model_id = None
        self.inference_id = None
        self.inference_version_id = None
        self.gpu_model_ids = []

    def _get_model_name(self) -> str:
        """
        Получает имя модели из метаданных LLM клиента

        Returns:
            имя модели или "Unknown Model"
        """
        try:
            # Пытаемся получить имя модели из wrapped клиента
            if hasattr(self.llm, 'bound'):
                llm_model = self.llm.bound
            else:
                llm_model = self.llm

            # Для ChatOpenAI и подобных
            if hasattr(llm_model, 'model_name'):
                return llm_model.model_name
            elif hasattr(llm_model, 'model'):
                return llm_model.model
            else:
                return "Unknown Model"
        except Exception as e:
            return f"Unknown Model (ошибка: {str(e)})"

    def _fetch_api_data(self, endpoint: str) -> List[Dict]:
        """Получает данные из API"""
        url = self.BASE_API_URL + endpoint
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
        url = self.BASE_API_URL + endpoint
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

    def _migrate_csv(self):
        """
        Дописывает новые колонки в CSV, оставшийся от прежних версий

        Заголовок раньше писался только при создании файла, поэтому у накопленной
        истории он короткий. Без миграции новые значения встали бы под старыми
        названиями и история читалась бы со сдвигом.
        """
        if not self.CSV_FILE.exists():
            return

        with open(self.CSV_FILE, 'r', newline='', encoding='utf-8') as f:
            rows = list(csv.reader(f, delimiter=';'))

        if not rows or len(rows[0]) >= len(self.CSV_HEADER):
            return

        logger.info("Миграция CSV: было %d колонок, стало %d", len(rows[0]), len(self.CSV_HEADER))
        width = len(self.CSV_HEADER)
        migrated = [self.CSV_HEADER] + [row + [''] * (width - len(row)) for row in rows[1:]]

        with open(self.CSV_FILE, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f, delimiter=';').writerows(migrated)

    def _save_to_csv(self, results: Dict):
        """Сохраняет результаты в CSV файл"""
        self._migrate_csv()
        file_exists = self.CSV_FILE.exists()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        def num(key: str, digits: int = 2) -> str:
            """Значение метрики или пустая ячейка, если тест не запускался"""
            value = results.get(key)
            return f"{value:.{digits}f}" if value else ""

        with open(self.CSV_FILE, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, delimiter=';')

            if not file_exists:
                writer.writerow(self.CSV_HEADER)

            writer.writerow([
                timestamp,
                self.description,
                self.model_name_from_config,
                self.inference_engine,
                self.launch_params,
                self.gpu_count,
                self.gpu_models,
                self.parallel,
                num('seq_no_so'),
                num('seq_so'),
                num('par_no_so'),
                num('par_so'),
                num('throughput_no_so'),
                num('throughput_so'),
                num('ttft_short', 3),
                num('ttft_prompt', 3),
                num('prefill_tps', 0),
                num('gen_tps'),
                num('decode_tps'),
                results.get('prefix_cache_status', ''),
                num('prefix_cache_gain', 1),
                self.inference_version or '',
            ])

        logger.info("Результаты добавлены в %s", self.CSV_FILE)

    def prepare_api_data(self):
        """Подготавливает данные для отправки в API"""
        # Получаем или создаем все необходимые ID
        self.model_id = self.get_or_create_model_id(self.model_name_from_config)
        self.inference_id = self.get_or_create_inference_id(self.inference_engine)
        self.inference_version_id = self.get_or_create_inference_version_id(self.inference_id, self.inference_version) if self.inference_version else None
        self.gpu_model_ids = self.get_or_create_gpu_model_ids([gpu.strip() for gpu in self.gpu_models.split(",") if gpu.strip()])

        # Возвращаем ID первой GPU модели, как того требует API
        first_gpu_id = self.gpu_model_ids[0] if self.gpu_model_ids else 1

        def metric(key: str) -> float:
            """Незапущенный тест уходит нулём — портал не принимает null"""
            return round(self.results.get(key) or 0, 2)

        payload = {
            "description": self.description[:255],  # ограничение API
            "model_name": self.model_id,
            "inference": self.inference_id,
            "inference_version": self.inference_version_id,
            "launch_params": self.launch_params,
            "gpu_count": self.gpu_count,
            "parallel_count": self.parallel,
            "gpu_model": first_gpu_id,  # API принимает только один ID GPU
            "is_docker": self.is_docker,
            "sequential_no_so": metric('seq_no_so'),
            "sequential_with_so": metric('seq_so'),
            "parallel_no_so": metric('par_no_so'),
            "parallel_with_so": metric('par_so'),
            "throughput_no_so": metric('throughput_no_so'),
            "throughput_with_so": metric('throughput_so'),
        }
        payload.update(extended_metrics_payload(self.results))
        return payload

    def _send_payload(self, payload: Dict) -> bool:
        """Один POST с результатами; True — сервер принял"""
        data = json.dumps(payload).encode("utf-8")
        req = Request(self.RESULTS_API_URL, data=data, headers={"Content-Type": "application/json"})
        try:
            with urlopen(req) as resp:
                logger.info("Результаты отправлены на %s (HTTP %d)", self.RESULTS_API_URL, resp.status)
                return True
        except HTTPError as e:
            if e.code == 400 and any(field in payload for field in EXTENDED_METRIC_FIELDS):
                # Портал ещё не знает про новые метрики — шлём прежний набор полей
                logger.warning("Портал отклонил расширенный payload (HTTP 400), "
                               "повторяю отправку без новых метрик")
                trimmed = {k: v for k, v in payload.items() if k not in EXTENDED_METRIC_FIELDS}
                return self._send_payload(trimmed)
            logger.error("Ошибка при отправке результатов: HTTP %d — %s", e.code, e.reason)
            return False
        except URLError as e:
            logger.error("Не удалось подключиться к %s: %s", self.RESULTS_API_URL, e.reason)
            return False

    def _post_results(self, results: Dict):
        """Отправляет результаты POST-запросом на сервер"""
        # Сохраняем результаты для использования в prepare_api_data
        self.results = results
        self._send_payload(self.prepare_api_data())

    def single_request(self, test_case: TestCase, use_structured_output: bool = False) -> Dict:
        """
        Выполняет один запрос к модели и возвращает статистику

        Args:
            test_case: тестовый сценарий (промпт + схема)
            use_structured_output: использовать ли structured output

        Returns:
            словарь со статистикой (время, токены, скорость)
        """
        start_time = time.time()

        try:
            if use_structured_output:
                so = self._so_cache[test_case.schema]
                result = so.invoke(test_case.prompt)
                raw_response = result["raw"]
            else:
                raw_response = self.llm.invoke(test_case.prompt)
        except Exception as e:
            total_time = time.time() - start_time
            logger.error("Ошибка при запросе к модели (тест '%s', SO=%s): %s: %s",
                         test_case.name, use_structured_output, type(e).__name__, e)
            return {
                "time": total_time,
                "input_tokens": 0,
                "output_tokens": 0,
                "tokens_per_second": 0
            }

        total_time = time.time() - start_time

        usage = getattr(raw_response, "usage_metadata", None)
        if usage:
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)
        else:
            input_tokens = 0
            output_tokens = 0
            logger.warning("usage_metadata отсутствует в ответе модели (тест '%s', SO=%s). "
                           "Проверьте совместимость движка инференса.",
                           test_case.name, use_structured_output)

        if output_tokens == 0 and usage:
            logger.warning("output_tokens = 0 при наличии usage_metadata (тест '%s', SO=%s). "
                           "usage_metadata: %s", test_case.name, use_structured_output, usage)

        tokens_per_second = output_tokens / total_time if total_time > 0 and output_tokens > 0 else 0

        return {
            "time": total_time,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "tokens_per_second": tokens_per_second
        }

    @property
    def stream_client(self) -> StreamClient:
        """Общий SSE-клиент для замеров латентности (создаётся при первом обращении)"""
        if self._stream_client is None:
            self._stream_client = StreamClient(
                self.base_url, self.model_name_from_config, self.api_key
            )
        return self._stream_client

    def stream_request(self, prompt: str, max_tokens: int,
                       label: str = "") -> Dict:
        """
        Стриминговый запрос с разбивкой времени на prefill и генерацию

        TTFT (time to first token) — время до первого токена потока. Именно оно
        определяет, через сколько пользователь увидит, что модель ответила, и
        именно в нём сидит обработка входного промпта. У reasoning-модели поток
        начинается с рассуждений, поэтому они считаются наравне с ответом:
        иначе TTFT мерил бы длину размышлений, а не prefill.

        Скорость генерации считается от начала запроса, а не от первого токена:
        движок может отдавать чанки пачками (короткий ответ прилетает одним
        куском), и деление на «время после TTFT» даёт бессмысленные тысячи
        токенов в секунду.

        Args:
            prompt: текст запроса
            max_tokens: потолок длины ответа — обязателен, см. модуль streaming
            label: имя сценария для логов

        Returns:
            словарь с ttft, total, токенами и скоростями
        """
        result = self.stream_client.chat(
            [{"role": "user", "content": prompt}],
            StreamOptions(max_tokens=max_tokens),
            label=label,
        )

        if result.error:
            return {
                "ttft": None, "time": result.total, "input_tokens": 0, "output_tokens": 0,
                "e2e_tps": 0.0, "prefill_tps": None, "decode_tps": None, "chunks": 0,
                "error": result.error, "network_error": result.network_error,
            }

        if result.reasoning_chunks and not result.visible_chunks:
            # Рассуждения отключить не удалось, и потолок токенов кончился
            # раньше самого ответа: замер прошёл, но TTFT относится к началу
            # размышлений — на сопоставимость с не-reasoning движками не влияет
            logger.info("Ответ (%s) состоит только из рассуждений: %d чанк(ов) reasoning",
                        label or "без имени", result.reasoning_chunks)

        if not result.prompt_tokens or (not result.completion_tokens and result.chunks == 0):
            logger.warning("Движок не прислал usage (%s), часть метрик будет пустой",
                           label or "без имени")

        total_time = result.total
        output_tokens = result.completion_tokens
        ttft = result.ttft

        e2e_tps = output_tokens / total_time if total_time > 0 and output_tokens else 0.0
        prefill_tps = result.prompt_tokens / ttft if ttft and ttft > 0 and result.prompt_tokens else None

        # Скорость декодирования имеет смысл только при настоящем стриминге:
        # если ответ пришёл одним-двумя кусками, знаменатель случайный
        decode_time = total_time - ttft if ttft else 0.0
        if result.chunks >= 3 and decode_time > 0.05 and output_tokens:
            decode_tps = output_tokens / decode_time
        else:
            decode_tps = None

        return {
            "ttft": ttft,
            "time": total_time,
            "input_tokens": result.prompt_tokens,
            "output_tokens": output_tokens,
            "e2e_tps": e2e_tps,
            "prefill_tps": prefill_tps,
            "decode_tps": decode_tps,
            "chunks": result.chunks,
            "error": "",
            "network_error": False,
        }

    def run_latency(self, num_runs: int = 3, long_tokens: int = 300) -> Dict[str, Stats]:
        """
        Замер латентности: TTFT на коротком и длинном промпте, скорость генерации

        Три блока отвечают на разные вопросы:
        - короткая реплика: сколько стоит сам запуск запроса (очередь + минимальный prefill);
        - деловое письмо (~700 токенов): во сколько обходится prefill рабочего промпта;
        - длинная генерация с потолком токенов: чистая скорость декодирования,
          сопоставимая между конфигурациями, потому что длина ответа зафиксирована.

        Каждый запрос ограничен по длине ответа: в первых двух блоках меряется
        только первый токен, а неограниченная генерация reasoning-модели уходит
        к концу контекста и роняет движок (см. модуль streaming).

        Args:
            num_runs: число замеров в первых двух блоках
            long_tokens: потолок токенов в блоке длинной генерации

        Returns:
            словарь Stats по каждой метрике
        """
        logger.info("Тест латентности: %d замеров, TTFT до %d токенов, "
                    "длинный прогон до %d токенов",
                    num_runs, TTFT_MAX_TOKENS, long_tokens)

        # Сервер, оборвавший связь, не оживёт к следующему замеру: серию
        # прерываем, чтобы не молотить в мёртвый порт и не выдать нули за результат
        aborted = False

        short_ttft: List[float] = []
        for i in range(num_runs):
            question = SHORT_QUESTIONS[i % len(SHORT_QUESTIONS)]
            result = self.stream_request(question, max_tokens=TTFT_MAX_TOKENS,
                                         label=f"короткий #{i + 1}")
            if result.get("network_error"):
                aborted = True
                break
            if result["ttft"] is not None:
                short_ttft.append(result["ttft"])
            logger.debug("Короткий промпт %d/%d: TTFT %s, %d ток., %.2f ток/сек",
                         i + 1, num_runs, _fmt_optional(result["ttft"], 3),
                         result["output_tokens"], result["e2e_tps"])

        prompt_ttft: List[float] = []
        prefill: List[float] = []
        for i in range(num_runs):
            if aborted:
                break
            result = self.stream_request(LONG_PROMPT_CASE.prompt, max_tokens=TTFT_MAX_TOKENS,
                                         label=f"prefill #{i + 1}")
            if result.get("network_error"):
                aborted = True
                break
            if result["ttft"] is not None:
                prompt_ttft.append(result["ttft"])
            if result["prefill_tps"] is not None:
                prefill.append(result["prefill_tps"])
            logger.debug("Длинный промпт %d/%d: TTFT %s, вход %d ток., prefill %s ток/сек",
                         i + 1, num_runs, _fmt_optional(result["ttft"], 3),
                         result["input_tokens"], _fmt_optional(result["prefill_tps"], 0))

        gen_tps: List[float] = []
        decode_tps: List[float] = []
        for i in range(2):
            if aborted:
                break
            result = self.stream_request(LONG_GENERATION_PROMPT, max_tokens=long_tokens,
                                         label=f"генерация #{i + 1}")
            if result.get("network_error"):
                aborted = True
                break
            if result["e2e_tps"]:
                gen_tps.append(result["e2e_tps"])
            if result["decode_tps"] is not None:
                decode_tps.append(result["decode_tps"])
            logger.debug("Длинная генерация %d/2: %d ток. за %.2f с, %.2f ток/сек",
                         i + 1, result["output_tokens"], result["time"], result["e2e_tps"])

        if aborted:
            logger.error("Тест латентности прерван: движок инференса перестал отвечать. "
                         "Незаполненные метрики останутся пустыми, а не нулевыми.")

        stats = {
            "ttft_short": Stats.of(short_ttft),
            "ttft_prompt": Stats.of(prompt_ttft),
            "prefill_tps": Stats.of(prefill),
            "gen_tps": Stats.of(gen_tps),
            "decode_tps": Stats.of(decode_tps),
        }

        def value(key: str, digits: int) -> str:
            """Метрика без единого удачного замера показывается прочерком"""
            return _fmt_optional(stats[key].median if stats[key].count else None, digits)

        logger.info("TTFT короткий промпт: %s", stats["ttft_short"].format("с", 3))
        logger.info("TTFT деловой промпт: %s", stats["ttft_prompt"].format("с", 3))
        logger.info("Prefill %s ток/сек, генерация %s ток/сек (декодирование %s)",
                    value("prefill_tps", 0), value("gen_tps", 1), value("decode_tps", 1))

        return stats

    def run_prefix_cache(self, progress=None) -> PrefixCacheResult:
        """
        Проверяет, переиспользует ли движок KV общего начала промпта

        Ollama по нативному API сюда не подходит: тест ходит напрямую
        в /v1/chat/completions, чтобы прочитать cached_tokens и /metrics.
        """
        tester = PrefixCacheTester(self.base_url, self.model_name_from_config, self.api_key)
        try:
            return tester.run(progress=progress)
        finally:
            tester.close()

    async def _parallel_request(self, test_case: TestCase, request_id: int, use_structured_output: bool = True) -> Dict:
        """Асинхронный запрос к модели (для параллельного выполнения)"""
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None, self.single_request, test_case, use_structured_output
        )
        result["request_id"] = request_id
        return result

    async def run_parallel(self, num_parallel: int, use_structured_output: bool = True) -> Dict:
        """
        Запускает несколько параллельных запросов к модели

        Args:
            num_parallel: количество параллельных запросов
            use_structured_output: использовать ли structured output

        Returns:
            словарь с результатами: avg_speed и throughput
        """
        so_label = "с SO" if use_structured_output else "без SO"
        logger.info("Параллельный тест: %d запросов (%s)", num_parallel, so_label)

        start_time = time.time()

        tasks = [
            self._parallel_request(TEST_CASES[i % len(TEST_CASES)], i + 1, use_structured_output)
            for i in range(num_parallel)
        ]
        results = await asyncio.gather(*tasks)

        total_time = time.time() - start_time

        total_output_tokens = 0
        for result in results:
            logger.debug("Запрос #%d: %.2f сек, %d токенов, %.2f ток/сек",
                         result['request_id'], result['time'],
                         result['output_tokens'], result['tokens_per_second'])
            total_output_tokens += result['output_tokens']

        avg_speed = mean([r['tokens_per_second'] for r in results])
        throughput = total_output_tokens / total_time

        logger.info("Параллельный итог: %.2f сек, %d токенов, "
                    "средняя скорость %.2f ток/сек, пропускная способность %.2f ток/сек",
                    total_time, total_output_tokens, avg_speed, throughput)

        # Возвращаем результаты для CSV
        return {
            'avg_speed': avg_speed,
            'throughput': throughput
        }

    def warmup(self):
        """Прогревочный запрос"""
        result = self.single_request(TEST_CASES[0])
        logger.debug("Прогрев: %.2f сек (%.2f ток/сек)",
                     result['time'], result['tokens_per_second'])

    def run_sequential(self, num_runs: int = 3, use_structured_output: bool = False) -> Dict:
        """
        Последовательный бенчмарк. Сценарии чередуются по кругу (round-robin).

        Args:
            num_runs: количество замеров
            use_structured_output: использовать ли structured output

        Returns:
            словарь с avg_speed
        """
        label = "с SO" if use_structured_output else "без SO"
        logger.info("Последовательный тест (%s): %d замеров", label, num_runs)

        results = []
        for i in range(num_runs):
            tc = TEST_CASES[i % len(TEST_CASES)]
            result = self.single_request(tc, use_structured_output=use_structured_output)
            results.append(result)
            logger.debug("Замер %s %d/%d [%s]: %.2f сек, %d токенов, %.2f ток/сек",
                         label, i + 1, num_runs, tc.name, result['time'],
                         result['output_tokens'], result['tokens_per_second'])

        speeds = [r['tokens_per_second'] for r in results]
        std = stdev(speeds) if len(speeds) > 1 else 0
        logger.info("Последовательный (%s): средняя %.2f ток/сек (мин %.2f, макс %.2f, std %.2f)",
                    label, mean(speeds), min(speeds), max(speeds), std)

        return {'avg_speed': mean(speeds)}