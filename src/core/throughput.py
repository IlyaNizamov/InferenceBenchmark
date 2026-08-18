"""
Пропускная способность: последовательные и параллельные прогоны

Здесь живёт всё, что меряется через langchain и обычный, не стриминговый
запрос: скорость генерации на одном пользователе и под нагрузкой, с ответом
по JSON-схеме и без неё. Стриминг и разбор SSE сюда не заходят — им нужен
`reasoning_content`, которого langchain из потока не отдаёт (см. модуль
`core.streaming`), и они живут в `core.latency`.

Формулы и порядок запросов достались от `LLMBenchmark` и с тех пор
не менялись: средняя скорость по замерам, пропускная способность как сумма
выданных токенов на общее время, сценарии по кругу (round-robin).

А вот тело запроса менялось, и трижды по одной причине — оно расходилось
с телом SSE-клиента, хотя обе метрики читаются в отчёте рядом как одно
измерение. Ушли: рассуждения, которые выключал только SSE-клиент (здесь
их не выключал никто, и на Qwen3 скорость мерилась вместе с блоком
размышлений); отсутствие потолка ответа, из-за которого доля префилла
в числе зависела от того, сколько модель решила написать; и свободный JSON
вместо строгой схемы, из-за которого «с SO» означало в тестах скорости
более лёгкий режим, чем в проверке исправности сборки.

Оттуда же взят и откат на минимальное тело: движок, ответивший 400 на
необязательное поле, получает повтор без всех сразу, а флаг держится до конца
прогона (`docs/00-determinism.md`, `StreamClient._minimal_body`). Без отката
прогон умирал на прогреве — вместе с латентностью, префиллом, кэшем
и траекторией, которые тот же движок переживают.
"""

import asyncio
import logging
import re
import time
from statistics import mean, stdev
from typing import Dict, List, Optional

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI


from core.prompts import (
    SHORT_QUESTIONS,
    TEST_CASES,
    TestCase,
    json_schema_format,
)
from core.sampling import SamplingProfile, engine_defaults

# Потолок ответа в прогреве: он не замер, ему нужен только факт первого запроса
WARMUP_MAX_TOKENS = 16

# Потолок ответа в измерительных запросах скорости.
#
# `docs/00-determinism.md` требует задавать его всегда, и SSE-клиент это
# соблюдает, а здесь потолка не было вовсе. Пока сэмплирование задавала
# методика (`temperature 0.0`), длина ответа держалась почти постоянной,
# и нарушение было незаметным. С версии методики 3 значения задаёт движок,
# длина гуляет от запроса к запросу, а скорость считается от начала запроса —
# значит доля префилла в итоговом числе зависит от того, сколько токенов
# модель решила написать. Замер без потолка перестал быть повторяемым.
#
# 512 выбраны так: типичный ответ на деловое письмо (перевод, саммари,
# ответное письмо) в них укладывается целиком, а уход модели в бесконечный
# повтор обрезается, не съедая ни минуты замера, ни контекста. Обрыв по
# потолку для тестов скорости — норма, а не сбой: меряется скорость выдачи
# токенов, а не полнота ответа.
GENERATION_MAX_TOKENS = 512

# Коды, по которым отказ движка читается как «строгую схему не понимаю»,
# а не как поломка. Список тот же, что в `core.quality`: пятисотые сюда
# не входят — 500 на грамматике означает «умею, но падаю», и молчать
# о таком нельзя
UNSUPPORTED_CODES = (400, 404, 405, 422, 501)

logger = logging.getLogger(__name__)


def http_status(error: Exception) -> Optional[int]:
    """
    Код ответа движка из исключения клиента; None — ошибка не про HTTP

    Три источника подряд, потому что клиенты разные: у `openai` код лежит
    в `status_code`, у httpx — в `response.status_code`, а Ollama доносит
    его только текстом сообщения. Разбирать текст «по любому трёхзначному
    числу» нельзя: в сообщении движка их бывает сколько угодно.
    """
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status
    status = getattr(getattr(error, "response", None), "status_code", None)
    if isinstance(status, int):
        return status
    match = re.search(r"(?:rror code|status code|status)[:\s]+(\d{3})", str(error))
    return int(match.group(1)) if match else None


def measured_speeds(results: List[Dict]) -> List[float]:
    """
    Скорости состоявшихся замеров — только они идут в среднюю

    Не дошедший до движка запрос в среднюю не идёт: его ноль занизил бы
    скорость остальных, и разбирать потом было бы нечего — число в колонке
    выглядело бы законным замером.

    Замер без токенов ответа считается тем же не состоявшимся запросом.
    Ответ без `usage_metadata` (движок их не прислал) или с нулём в
    `output_tokens` приходит с пустым `error` и нулевой скоростью: фильтр
    по одному `error` пропускал его в среднюю, и тест, ничего не измеривший,
    получал статус «ok» с честной на вид цифрой.
    """
    return [r['tokens_per_second'] for r in results
            if not r.get('error') and r.get('output_tokens')]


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
        self.base_url = base_url
        self.api_key = api_key
        # Почему движок отказался принуждать формат строгой схемой. Пустая
        # строка — отказа не было. Флаг живёт на клиенте, а не на замере:
        # отказ детерминирован, и второй тест «с SO» повторять его незачем
        self.schema_rejected = ""
        # Движок отклонил необязательные поля тела, и они больше не шлются
        # до конца прогона — тот же механизм, что у `StreamClient._minimal_body`
        self._minimal_body = False
        # Хоть один запрос без строгой схемы движок принял. Без этого факта
        # отказ на запросе со схемой нельзя списывать на саму схему: 400 мог
        # прийти на любое другое поле тела, и диагноз оказался бы выдуманным
        self._plain_ok = False

        # Незаданные поля не передаются вовсе: у langchain они по умолчанию
        # None и в тело запроса не попадают, а значит движок применит
        # собственные значения — ровно то же, что делает SSE-клиент
        params = dict(self.sampling.body_fields())
        self._top_k = params.pop("top_k", None)
        if self.sampling.seed is not None:
            params["seed"] = self.sampling.seed
        self._sampling_params = params

        self._build_client()
        self.model_name = self._get_model_name()

    def _build_client(self):
        """
        Собирает клиента langchain и кэш обёрток по текущему набору полей

        Вызывается второй раз при откате на минимальное тело: у langchain
        сэмплирование и `seed` задаются полями клиента, и снять их привязкой
        нельзя — клиент пересобирается целиком.
        """
        minimal = self._minimal_body
        params = {} if minimal else dict(self._sampling_params)
        top_k = None if minimal else self._top_k

        # Поля, которых нет в схеме OpenAI и которые langchain кладёт в тело
        # только через `extra_body`. Собраны в одном месте, потому что при
        # каждой привязке (`bind`) их приходится подставлять целиком: bind
        # не дополняет `extra_body`, а заменяет его
        self.extra_body: Dict = {}
        # То же самое для Ollama: она собирает настройки генерации в объект
        # `options`, и подменить в нём одно поле привязкой нельзя — привязанный
        # `options` заменяет весь объект целиком
        self.ollama_options: Dict = {}

        if self.is_ollama:
            # У ChatOllama `top_k` — обычный параметр, отдельного места не надо
            if top_k is not None:
                params["top_k"] = top_k
            self.ollama_options = {"num_predict": GENERATION_MAX_TOKENS, **params}
            # `think: false` — родной способ выключить рассуждения. Ollama
            # сама включает их у каждой думающей модели, если поле не
            # прислали вовсе, и тесты скорости мерили бы генерацию вместе
            # с блоком размышлений, а латентность — без него. Модели без
            # рассуждений `false` не мешает: Ollama ругается только на
            # `think: true` у модели, которая так не умеет. В минимальном теле
            # поля нет: оно необязательное, и откат роняет их все разом
            reasoning = {} if minimal else {"reasoning": False}
            self.llm = ChatOllama(
                base_url=self.base_url, model=self.model_name_from_config,
                # Потолок ответа у Ollama зовётся `num_predict`
                num_predict=GENERATION_MAX_TOKENS,
                **reasoning, **params
            )
        else:
            # Потолок ответа уезжает не полем `max_tokens` клиента, а прямо
            # в тело. Причина в langchain: поле `max_tokens` он переименовывает
            # в `max_completion_tokens` (`_get_request_payload`), а это имя
            # понимают не все сборки — llama.cpp завёл его алиасом к `n_predict`
            # недавно, и на сборке постарше потолок молча не применился бы.
            # `max_tokens` же понимают все четыре движка, и ровно его шлёт
            # SSE-клиент: тело запроса у двух клиентов совпадает.
            #
            # В минимальном теле потолок остаётся: у SSE-клиента он тоже стоит
            # в обязательной части (`StreamClient.build_body`), а запрос без
            # него роняет SGLang со спекулятивным декодированием
            self.extra_body["max_tokens"] = GENERATION_MAX_TOKENS
            if not minimal:
                # То же поле, что кладёт `StreamClient.build_body`: без него
                # тесты скорости мерили бы генерацию вместе с рассуждениями,
                # а латентность — без них
                self.extra_body["chat_template_kwargs"] = {"enable_thinking": False}
                if top_k is not None:
                    self.extra_body["top_k"] = top_k
            params["extra_body"] = dict(self.extra_body)
            self.llm = ChatOpenAI(
                base_url=self.base_url, api_key=self.api_key,
                model=self.model_name_from_config,
                timeout=180, max_retries=0, **params
            )

        # Кеш обёрток «ответ строго по схеме» для каждой схемы сценариев
        self._so_cache = {}
        for tc in TEST_CASES:
            if tc.schema not in self._so_cache:
                self._so_cache[tc.schema] = self._bind_schema(tc.schema)

    def _retry_minimal(self, error: Exception, use_structured_output: bool) -> bool:
        """
        Откат на минимальное тело запроса — тот же, что у `StreamClient`

        `docs/00-determinism.md`: движок, отклонивший неизвестное поле, получает
        повтор без **всех** необязательных полей сразу, а не серию проб по
        одному полю; флаг держится до конца прогона. Необязательных полей здесь
        четыре — сэмплирование, `seed`, `top_k` и `chat_template_kwargs`
        (у Ollama вместо последнего `think`), и роняются они вместе.

        Отката не будет ровно в одном случае: запрос шёл со строгой схемой,
        а тело без схемы тот же движок уже принял. Тогда 400 объясняется схемой,
        и ронять ради него `seed` со всеми замерами прогона незачем.

        Returns:
            повторять ли запрос
        """
        if self._minimal_body or http_status(error) != 400:
            return False
        if use_structured_output and self._plain_ok:
            return False

        self._minimal_body = True
        logger.warning("Движок отклонил необязательные поля тела (сэмплирование, "
                       "seed, top_k, отключение рассуждений), повтор без них: "
                       "рассуждения останутся включёнными, сэмплирование останется "
                       "за движком, детерминизм не гарантирован. Ответ движка: %s",
                       error)
        self._build_client()
        return True

    @property
    def determinism_guaranteed(self) -> bool:
        """
        Ушёл ли `seed` в измерительные запросы

        False означает, что тело уехало усечённым: ответы между прогонами
        могут разойтись, и такие строки нельзя класть в одну таблицу
        с обычными.
        """
        return not (self._minimal_body and self.sampling.seed is not None)

    def _bind_schema(self, schema: type):
        """
        Клиент, принуждённый отвечать строго по схеме

        Раньше здесь стоял `with_structured_output(method="json_mode")` —
        свободный JSON без схемы (`response_format: {"type": "json_object"}`).
        Проверка исправности сборки при этом принуждала формат грамматикой
        по схеме, и «с SO» означало в двух тестах разные вещи: грамматика
        дороже свободного JSON, и метрика показывала цену более лёгкого режима,
        чем обещало её пояснение.

        Схема кладётся в тело сама, а не через `with_structured_output`,
        по двум причинам. Первая: обёртка langchain разбирает ответ в объект
        Pydantic, а замеру скорости нужны только токены и время — разбор был
        бы лишней работой на каждом запросе. Вторая важнее: при `response_format`
        в теле langchain уходит на путь `chat.completions.parse` клиента openai,
        а тот бросает `LengthFinishReasonError` на любом ответе с
        `finish_reason == "length"`. С потолком в `GENERATION_MAX_TOKENS`
        обрыв — обычное дело, и каждый такой замер превращался бы
        в исключение, то есть в нулевую скорость в среднем.
        """
        if self.is_ollama:
            # У Ollama строгая схема — это поле `format` родного API, тот же
            # `model_json_schema()`, что уезжает в `response_format` остальным
            return self.llm.bind(format=schema.model_json_schema())
        return self.llm.bind(extra_body={
            **self.extra_body,
            "response_format": json_schema_format(schema),
        })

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
            словарь со статистикой (время, токены, скорость). У неудавшегося
            запроса заполнено `error`, а `unsupported` означает, что движок
            отказался принуждать формат схемой — это не сбой замера, а его
            свойство, и отличать одно от другого обязан вызывающий
        """
        # Две попытки, и вторая — только после отката на минимальное тело:
        # движок, ругнувшийся на необязательное поле, обязан домерить замер,
        # а не считаться сбоем. Время после отката считается заново — в него
        # не должен входить отказ, пришедший за миллисекунды
        for attempt in (1, 2):
            client = (self._so_cache[test_case.schema] if use_structured_output
                      else self.llm)
            start_time = time.time()
            try:
                raw_response = client.invoke(test_case.prompt)
                break
            except Exception as e:
                if attempt == 1 and self._retry_minimal(e, use_structured_output):
                    continue
                total_time = time.time() - start_time
                status = http_status(e)
                # Схему объявляем неподдержанной, только если тело без неё
                # тот же движок принял. Иначе причина неизвестна: 400 мог
                # прийти на любое другое поле, а ложный диагноз уехал бы
                # в отчёт и в базу
                unsupported = (use_structured_output and self._plain_ok
                               and status in UNSUPPORTED_CODES)
                logger.error("Ошибка при запросе к модели (тест '%s', SO=%s): %s: %s",
                             test_case.name, use_structured_output, type(e).__name__, e)
                if unsupported and not self.schema_rejected:
                    self.schema_rejected = (
                        f"движок ответил {status} на запрос с response_format по строгой "
                        f"JSON-схеме, а тот же запрос без схемы принял: принуждать "
                        f"формат так, как это делает проверка исправности сборки, "
                        f"он не умеет. Мерить «с SO» свободным JSON нельзя — "
                        f"в колонке оказалось бы число другого режима"
                    )
                    logger.warning("Строгая схема движком не принята: %s", e)
                return {
                    "time": total_time,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "tokens_per_second": 0,
                    "error": f"{type(e).__name__}: {e}",
                    "unsupported": unsupported,
                }

        total_time = time.time() - start_time
        if not use_structured_output:
            # Тело без схемы движок принял: теперь отказ на запросе со схемой
            # объясняется схемой, а не набором полей
            self._plain_ok = True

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
            "tokens_per_second": tokens_per_second,
            "error": "",
            "unsupported": False,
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
            словарь с результатами: avg_speed и throughput, а рядом — сколько
            запросов ушло, сколько не дошло и отказался ли движок от схемы
        """
        so_label = "с SO" if use_structured_output else "без SO"
        logger.info("Параллельный тест: %d запросов (%s)", num_parallel, so_label)

        if use_structured_output and self.schema_rejected:
            # Отказ движка от схемы уже получен на соседнем тесте, и повторять
            # его десятью одновременными запросами незачем
            return self._rejected_result(parallel=True)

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

        speeds = measured_speeds(results)
        avg_speed = mean(speeds) if speeds else 0.0
        throughput = total_output_tokens / total_time if total_time > 0 else 0.0

        logger.info("Параллельный итог: %.2f сек, %d токенов, "
                    "средняя скорость %.2f ток/сек, пропускная способность %.2f ток/сек",
                    total_time, total_output_tokens, avg_speed, throughput)

        # Возвращаем результаты для CSV
        return {
            'avg_speed': avg_speed,
            'throughput': throughput,
            'attempted': len(results),
            'failed': len(results) - len(speeds),
            'schema_rejected': self.schema_rejected if use_structured_output else "",
            'determinism_guaranteed': self.determinism_guaranteed,
        }

    def warmup(self):
        """
        Прогревочный запрос: движок платит за CUDA-графы и подгрузку весов

        Потолок ответа обязателен (см. `docs/00-determinism.md`). Раньше прогрев
        шёл по первому сценарию — переводу делового письма целиком, без потолка
        вовсе. На обычной модели это лишние тысячи токенов, а на reasoning-модели
        прогрев упирался в таймаут в 180 секунд. Прогревать надо движок,
        а не терпение: для этого хватает короткого вопроса.

        Потолок здесь свой и ниже измерительного: прогреву хватает факта
        первого запроса, а не ответа. Задаётся он привязкой к вызову, потому
        что измерительные запросы идут со своим потолком, объявленным на
        клиенте (`GENERATION_MAX_TOKENS`).

        Прогрев тоже откатывается на минимальное тело. Он идёт до первого теста
        и наружу ничего не ловит: движок, ругнувшийся на необязательное поле,
        ронял бы весь прогон целиком — вместе с латентностью, префиллом, кэшем
        и траекторией, которые тот же запрос переживают своим откатом.
        """
        started = time.time()
        for attempt in (1, 2):
            try:
                self.llm.bind(**self._warmup_limit()).invoke(SHORT_QUESTIONS[0])
                break
            except Exception as e:
                if attempt == 1 and self._retry_minimal(e, use_structured_output=False):
                    started = time.time()
                    continue
                raise
        # Тело без схемы движок принял — на прогреве это выясняется раньше
        # всего, и дальше отказ на запросе со схемой объясняется схемой
        self._plain_ok = True
        logger.debug("Прогрев: %.2f сек", time.time() - started)

    def _warmup_limit(self) -> Dict:
        """Чем прогревочный запрос отличается от измерительного — своим потолком"""
        if self.is_ollama:
            # Потолок у Ollama живёт внутри `options`, и привязать его отдельным
            # полем нельзя дважды: `bind(num_predict=...)` кладёт имя в корень
            # запроса, а `ollama.Client.chat` такого аргумента не знает вовсе —
            # прогрев падал бы на `TypeError`. Объект настроек подставляется
            # целиком, потому что привязанный `options` заменяет собой всё,
            # что задано полями клиента
            return {"options": {**self.ollama_options,
                                "num_predict": WARMUP_MAX_TOKENS}}
        # `extra_body` при привязке заменяется целиком, поэтому остальные
        # поля тела подставляются заново: без них прогрев ушёл бы с
        # включёнными рассуждениями, то есть не тем запросом, что замеры
        return {"extra_body": {**self.extra_body,
                               "max_tokens": WARMUP_MAX_TOKENS}}

    def _rejected_result(self, parallel: bool = False) -> Dict:
        """Итог теста «с SO», который не гнали: движок уже отказал схеме"""
        result = {
            'avg_speed': 0.0,
            'attempted': 0,
            'failed': 0,
            'schema_rejected': self.schema_rejected,
            'determinism_guaranteed': self.determinism_guaranteed,
        }
        if parallel:
            result['throughput'] = 0.0
        return result

    def run_sequential(self, num_runs: int = 3, use_structured_output: bool = False) -> Dict:
        """
        Последовательный бенчмарк. Сценарии чередуются по кругу (round-robin).

        Args:
            num_runs: количество замеров
            use_structured_output: использовать ли structured output

        Returns:
            словарь с avg_speed, числом ушедших и не дошедших запросов
            и причиной отказа движка от схемы, если он был
        """
        label = "с SO" if use_structured_output else "без SO"
        logger.info("Последовательный тест (%s): %d замеров", label, num_runs)

        if use_structured_output and self.schema_rejected:
            return self._rejected_result()

        results = []
        for i in range(num_runs):
            tc = TEST_CASES[i % len(TEST_CASES)]
            result = self.single_request(tc, use_structured_output=use_structured_output)
            results.append(result)
            logger.debug("Замер %s %d/%d [%s]: %.2f сек, %d токенов, %.2f ток/сек",
                         label, i + 1, num_runs, tc.name, result['time'],
                         result['output_tokens'], result['tokens_per_second'])
            if result.get('unsupported'):
                # Отказ движка от схемы детерминирован: остальные замеры серии
                # повторили бы его слово в слово, только потратив время
                logger.warning("Серия «%s» прервана: движок не принял строгую схему",
                               label)
                break

        # Не дошедшие запросы в среднюю не идут: нулём они занизили бы скорость
        # остальных, а «замер не состоялся» и «движок медленный» — разные вещи
        speeds = measured_speeds(results)
        if speeds:
            std = stdev(speeds) if len(speeds) > 1 else 0
            logger.info("Последовательный (%s): средняя %.2f ток/сек "
                        "(мин %.2f, макс %.2f, std %.2f)",
                        label, mean(speeds), min(speeds), max(speeds), std)
        else:
            logger.error("Последовательный (%s): ни один запрос не дошёл", label)

        return {
            'avg_speed': mean(speeds) if speeds else 0.0,
            'attempted': len(results),
            'failed': len(results) - len(speeds),
            'schema_rejected': self.schema_rejected if use_structured_output else "",
            'determinism_guaranteed': self.determinism_guaranteed,
        }
