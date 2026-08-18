"""
Пропускная способность: последовательные и параллельные прогоны

Здесь живёт всё, что меряется через langchain и обычный, не стриминговый
запрос: скорость генерации на одном пользователе и под нагрузкой, с ответом
по JSON-схеме и без неё. Стриминг и разбор SSE сюда не заходят — им нужен
`reasoning_content`, которого langchain из потока не отдаёт (см. модуль
`core.streaming`), и они живут в `core.latency`.

Код перенесён из `LLMBenchmark` без изменения формул и порядка запросов:
средняя скорость по замерам, пропускная способность как сумма выданных
токенов на общее время, сценарии по кругу (round-robin).
"""

import asyncio
import logging
import time
from statistics import mean, stdev
from typing import Dict, Optional

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI


from core.prompts import SHORT_QUESTIONS, TEST_CASES, TestCase
from core.sampling import SamplingProfile, engine_defaults

# Потолок ответа в прогреве: он не замер, ему нужен только факт первого запроса
WARMUP_MAX_TOKENS = 16

logger = logging.getLogger(__name__)


class ThroughputTester:
    """Последовательные и параллельные замеры скорости генерации"""

    def __init__(self, inference: str, model: str, base_url: str,
                 api_key: str = "local",
                 sampling: Optional[SamplingProfile] = None):
        """
        Args:
            inference: движок инференса — от него зависит только выбор клиента
            model: имя модели в движке
            base_url: адрес API
            api_key: ключ API, у локальных движков произвольный
            sampling: профиль сэмплирования прогона; None — значения задаёт
                движок из настроек модели

        Сэмплирование раньше задавалось здесь константой `temperature=0.1`,
        и она молча расходилась с нулём в SSE-клиенте: скорость и латентность
        мерились в разных режимах выбора токена, хотя отчёт показывал их
        рядом как одно измерение. Теперь профиль один на прогон и приходит
        снаружи.
        """
        self.model_name_from_config = model
        self.is_ollama = inference.lower() == "ollama"
        self.sampling = sampling or engine_defaults()

        # Незаданные поля не передаются вовсе: у langchain они по умолчанию
        # None и в тело запроса не попадают, а значит движок применит
        # собственные значения — ровно то же, что делает SSE-клиент
        params = dict(self.sampling.body_fields())
        top_k = params.pop("top_k", None)
        if self.sampling.seed is not None:
            params["seed"] = self.sampling.seed

        if self.is_ollama:
            # У ChatOllama `top_k` — обычный параметр, отдельного места не надо
            if top_k is not None:
                params["top_k"] = top_k
            self.llm = ChatOllama(base_url=base_url, model=model, **params)
        else:
            if top_k is not None:
                # `top_k` нет в схеме OpenAI, и langchain кладёт такие поля
                # в тело только через `extra_body`
                params["extra_body"] = {"top_k": top_k}
            self.llm = ChatOpenAI(
                base_url=base_url, api_key=api_key, model=model,
                timeout=180, max_retries=0, **params
            )

        # Кеш SO-обёрток для каждой схемы из тестовых сценариев
        self._so_cache = {}
        for tc in TEST_CASES:
            if tc.schema not in self._so_cache:
                self._so_cache[tc.schema] = self.llm.with_structured_output(
                    schema=tc.schema, include_raw=True, method="json_mode"
                )

        self.model_name = self._get_model_name()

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

    async def _parallel_request(self, test_case: TestCase, request_id: int,
                                use_structured_output: bool = True) -> Dict:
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
        """
        Прогревочный запрос: движок платит за CUDA-графы и подгрузку весов

        Потолок ответа обязателен (см. `docs/00-determinism.md`). Раньше прогрев
        шёл по первому сценарию — переводу делового письма целиком, без потолка
        вовсе. На обычной модели это лишние тысячи токенов, а на reasoning-модели
        прогрев упирался в таймаут в 180 секунд. Прогревать надо движок,
        а не терпение: для этого хватает короткого вопроса.

        Потолок задаётся привязкой к вызову, а не полю `self.llm`: сами замеры
        пропускной способности обязаны идти без ограничения длины.
        """
        # У Ollama потолок называется иначе, и чужое имя она молча проигнорирует
        limit = ({"num_predict": WARMUP_MAX_TOKENS}
                 if isinstance(self.llm, ChatOllama)
                 else {"max_tokens": WARMUP_MAX_TOKENS})

        started = time.time()
        self.llm.bind(**limit).invoke(SHORT_QUESTIONS[0])
        logger.debug("Прогрев: %.2f сек", time.time() - started)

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
