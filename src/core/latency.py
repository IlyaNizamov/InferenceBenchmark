"""
Латентность: время до первого токена, скорость генерации и префилл

Отделено от `core.throughput`, потому что меряется другим способом: здесь
идут прямые SSE-запросы в обход langchain. Причина в модуле `core.streaming` —
langchain выбрасывает из потока `reasoning_content`, а без него TTFT
reasoning-модели измерить нечем.

Порядок блоков внутри `run_latency` — часть методики, а не деталь реализации:
короткие промпты, деловой промпт, длинная генерация, лестница длин. Замеры
идут по одному соединению, и перестановка блоков меняет то, что лежит в кэше
движка на момент следующего замера.
"""

import logging
from typing import Dict, List, Optional

from core.metrics import Stats
from core.prefill import (
    DEFAULT_LADDER,
    PrefillResult,
    PrefillTester,
    anti_cache_marker,
)
from core.prompts import (
    LONG_GENERATION_PROMPT,
    LONG_PROMPT_CASE,
    SHORT_QUESTIONS,
)
from core.sampling import SamplingProfile
from core.streaming import StreamClient, StreamOptions

logger = logging.getLogger(__name__)


# Потолок ответа в замерах TTFT. Первый токен — единственное, что здесь
# измеряется, дочитывать ответ незачем; заодно короткий ответ держит запрос
# далеко от конца контекста (см. модуль streaming о крахе спекулятивного
# декодирования на этой границе).
TTFT_MAX_TOKENS = 32


def _fmt_optional(value: Optional[float], digits: int = 2) -> str:
    """Число или прочерк — часть замеров не состоится на любом движке"""
    return f"{value:.{digits}f}" if value is not None else "—"


class LatencyTester:
    """Стриминговые замеры отзывчивости и скорости обработки входа"""

    def __init__(self, base_url: str, model: str, api_key: str = "local",
                 run_id: str = "", sampling: Optional[SamplingProfile] = None):
        """
        Args:
            base_url: адрес API движка
            model: имя модели
            api_key: ключ API
            run_id: идентификатор прогона; из него собираются анти-кэш-маркеры
                лестницы длин, поэтому прогон воспроизводится байт в байт
            sampling: профиль сэмплирования прогона; None — значения задаёт
                движок из настроек модели
        """
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.run_id = run_id
        self.sampling = sampling
        # Клиент создаётся при первом обращении: тесты пропускной способности
        # ходят через langchain и SSE-сессия им не нужна
        self._stream_client: Optional[StreamClient] = None

    @property
    def stream_client(self) -> StreamClient:
        """Общий SSE-клиент для замеров латентности (создаётся при первом обращении)"""
        if self._stream_client is None:
            self._stream_client = StreamClient(
                self.base_url, self.model, self.api_key,
                sampling=self.sampling,
            )
        return self._stream_client

    def stream_request(self, prompt: str, max_tokens: int,
                       label: str = "") -> Dict:
        """
        Стриминговый запрос с замером TTFT и скорости генерации

        TTFT (time to first token) — время до первого токена потока. Именно оно
        определяет, через сколько пользователь увидит, что модель ответила.
        У reasoning-модели поток начинается с рассуждений, поэтому они считаются
        наравне с ответом: иначе TTFT мерил бы длину размышлений.

        Скорость префилла отсюда не выводится. В TTFT кроме обработки входа
        сидят HTTP-запрос, постановка в слот, токенизация и флаш чанка, и на
        коротком ответе они занимают большую часть времени. Префилл меряет
        `prefill.py` по наклону прямой на лестнице длин.

        Скорость генерации считается от начала запроса, а не от первого токена:
        движок может отдавать чанки пачками (короткий ответ прилетает одним
        куском), и деление на «время после TTFT» даёт бессмысленные тысячи
        токенов в секунду.

        Args:
            prompt: текст запроса
            max_tokens: потолок длины ответа — обязателен, см. модуль streaming
            label: имя сценария для логов

        Returns:
            словарь с ttft, total, токенами и скоростями генерации
        """
        result = self.stream_client.chat(
            [{"role": "user", "content": prompt}],
            StreamOptions(max_tokens=max_tokens),
            label=label,
        )

        if result.error:
            return {
                "ttft": None, "time": result.total, "input_tokens": 0, "output_tokens": 0,
                "e2e_tps": 0.0, "decode_tps": None, "chunks": 0,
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
            "decode_tps": decode_tps,
            "chunks": result.chunks,
            "error": "",
            "network_error": False,
        }

    def run_latency(self, num_runs: int = 3, long_tokens: int = 300,
                    measure_prefill: bool = True,
                    prefill_ladder: Optional[tuple] = None,
                    context_limit: Optional[int] = None,
                    progress=None) -> Dict[str, object]:
        """
        Замер латентности: TTFT, скорость генерации и скорость префилла

        Четыре блока отвечают на разные вопросы:
        - короткая реплика: сколько стоит сам запуск запроса, почти без контекста;
        - деловое письмо (~450–500 токенов): сколько ждёт пользователь на реальном
          рабочем запросе. Это метрика отзывчивости, а не скорости префилла:
          вычислить одно из другого нельзя, слишком велика постоянная составляющая;
        - длинная генерация с потолком токенов: чистая скорость декодирования,
          сопоставимая между конфигурациями, потому что длина ответа зафиксирована;
        - лестница длин промпта: собственно префилл и накладные расходы, по
          наклону и свободному члену прямой (модуль `prefill.py`).

        Каждый запрос ограничен по длине ответа: в блоках TTFT меряется только
        первый токен, а неограниченная генерация reasoning-модели уходит
        к концу контекста и роняет движок (см. модуль streaming).

        Args:
            num_runs: число замеров в блоках TTFT
            long_tokens: потолок токенов в блоке длинной генерации
            measure_prefill: гонять ли лестницу длин — она заметно дольше
                остальных блоков, до 16 тысяч токенов на промпт
            prefill_ladder: свои целевые длины вместо базовых
            context_limit: известный потолок контекста, если он есть
            progress: колбэк для сообщений о ходе теста

        Returns:
            словарь Stats по метрикам латентности и PrefillResult под ключом
            «prefill» — типы разные, потому что префилл это не серия замеров
            одной величины, а регрессия по нескольким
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
        for i in range(num_runs):
            if aborted:
                break
            # Маркер в начале обязателен, хотя префилл здесь уже не считают.
            # Без него второй и третий прогоны бьют в KV-кэш от первого, и
            # медиана показывает тёплый отклик: на живом llama.cpp это давало
            # 0.68 с против 1.10 с холодных — то есть метрика отзывчивости
            # на рабочем промпте занижалась почти вдвое
            prompt = (anti_cache_marker(self.run_id, i + 1, 1)
                      + LONG_PROMPT_CASE.prompt)
            result = self.stream_request(prompt, max_tokens=TTFT_MAX_TOKENS,
                                         label=f"деловой промпт #{i + 1}")
            if result.get("network_error"):
                aborted = True
                break
            if result["ttft"] is not None:
                prompt_ttft.append(result["ttft"])
            logger.debug("Деловой промпт %d/%d: TTFT %s, вход %d ток.",
                         i + 1, num_runs, _fmt_optional(result["ttft"], 3),
                         result["input_tokens"])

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

        prefill_result: Optional[PrefillResult] = None
        if measure_prefill and not aborted:
            prefill_result = self.run_prefill(ladder=prefill_ladder,
                                              context_limit=context_limit,
                                              progress=progress)
            if not prefill_result.available:
                aborted = True

        if aborted:
            logger.error("Тест латентности прерван: движок инференса перестал отвечать. "
                         "Незаполненные метрики останутся пустыми, а не нулевыми.")

        stats: Dict[str, object] = {
            "ttft_short": Stats.of(short_ttft),
            "ttft_prompt": Stats.of(prompt_ttft),
            "gen_tps": Stats.of(gen_tps),
            "decode_tps": Stats.of(decode_tps),
            "prefill": prefill_result,
        }

        def value(key: str, digits: int) -> str:
            """Метрика без единого удачного замера показывается прочерком"""
            series: Stats = stats[key]
            return _fmt_optional(series.median if series.count else None, digits)

        logger.info("TTFT короткий промпт: %s", stats["ttft_short"].format("с", 3))
        logger.info("TTFT деловой промпт: %s", stats["ttft_prompt"].format("с", 3))
        logger.info("Генерация %s ток/сек (декодирование %s)",
                    value("gen_tps", 1), value("decode_tps", 1))
        if prefill_result and prefill_result.reliable:
            logger.info("Префилл %.0f ток/сек, накладные %.3f с, R² %.3f",
                        prefill_result.prefill_tps, prefill_result.overhead_s,
                        prefill_result.r_squared)
        elif prefill_result:
            logger.info("Префилл не измерен: %s", prefill_result.reason)

        return stats

    def run_prefill(self, ladder: Optional[tuple] = None,
                    context_limit: Optional[int] = None,
                    progress=None) -> PrefillResult:
        """
        Меряет скорость префилла по лестнице длин промпта

        Идентификатор прогона общий с остальными тестами: по нему собираются
        анти-кэш-маркеры, и весь бенчмарк воспроизводится целиком.
        """
        tester = PrefillTester(self.base_url, self.model, self.api_key,
                               sampling=self.sampling)
        try:
            return tester.run(self.run_id, ladder=ladder or DEFAULT_LADDER,
                              context_limit=context_limit, progress=progress)
        finally:
            tester.close()

    def close(self):
        """Закрывает SSE-сессию, если она открывалась"""
        if self._stream_client is not None:
            self._stream_client.close()
            self._stream_client = None
