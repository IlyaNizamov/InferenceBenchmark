"""
Проверка кэша префикса на OpenAI-совместимом движке инференса

Кэш префикса (prefix caching) переиспользует уже посчитанные KV для общего
начала промпта. Если он работает, повторный запрос с тем же системным промптом
не платит за prefill второй раз — а это главная часть TTFT на длинных промптах.

Метрика проверяет именно конфигурацию, а не модель: один и тот же движок
с `--enable-prefix-caching` и без него даёт разницу в разы. У vLLM кэш ещё
и упирается в `block_size`: если страница attention раздута, короткий префикс
в кэш просто не попадает.

Скорость самого prefill здесь больше не считается: холодный TTFT для этого
не годится, в нём слишком много постоянных накладных расходов. Число даёт
модуль `prefill.py` — по наклону прямой на лестнице длин.

Работает с любым движком, у которого есть `/v1/chat/completions` (vLLM,
llama.cpp, SGLang, TGI). Ollama по нативному API сюда не подходит — для неё
нужен её OpenAI-совместимый эндпоинт.
"""

import logging
import re
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from core.metrics import median
from core.prefill import anti_cache_marker
from core.sampling import SamplingProfile
from core.streaming import StreamClient, StreamOptions, StreamResult

logger = logging.getLogger(__name__)


# ~13 токенов на повтор — длина промпта набирается повторами этой строки
FILLER = "Это справочный контекст для проверки кэша префикса движка инференса. "

# Точки замера: 30 повторов ≈ 400 токенов (типичный системный промпт),
# 260 ≈ 3400 токенов — на такой длине кэш обязан давать заметный выигрыш
DEFAULT_REPEATS = (30, 80, 140, 260)


@dataclass
class PrefixCachePoint:
    """Замер в одной точке длины промпта"""

    prompt_tokens: int
    cold_ttft: float
    warm_ttft: float
    cached_tokens: Optional[int]
    hits_delta: Optional[float]

    @property
    def gain(self) -> float:
        """Во сколько раз повторный запрос быстрее холодного по TTFT"""
        return self.cold_ttft / self.warm_ttft if self.warm_ttft > 0 else 0.0

    @property
    def cache_hit(self) -> bool:
        """Движок подтвердил попадание в кэш — счётчиком или полем cached_tokens"""
        return bool(self.cached_tokens) or bool(self.hits_delta and self.hits_delta > 0)


@dataclass
class PrefixCacheResult:
    """Итог теста кэша префикса по всем точкам"""

    points: List[PrefixCachePoint]
    supported: bool
    error: str = ""
    # Сервер отвечал на запросы. False — движок упал или недоступен, и
    # «кэша нет» в отчёте означало бы неправду про конфигурацию
    available: bool = True

    @property
    def gain(self) -> float:
        """Медианный выигрыш по TTFT на повторном запросе"""
        return median([p.gain for p in self.points]) if self.points else 0.0

    @property
    def detected(self) -> bool:
        """Кэш реально сработал хотя бы в одной точке"""
        return any(p.cache_hit for p in self.points)

    @property
    def hit_from_tokens(self) -> int:
        """С какой длины промпта кэш начинает срабатывать (0 — не сработал)"""
        for point in self.points:
            if point.cache_hit:
                return point.prompt_tokens
        return 0


class PrefixCacheTester:
    """Гоняет пары «холодный/повторный запрос» по промптам растущей длины"""

    def __init__(self, base_url: str, model: str, api_key: str = "local",
                 timeout: float = 180.0,
                 sampling: Optional[SamplingProfile] = None):
        self.client = StreamClient(base_url, model, api_key, timeout,
                                   sampling=sampling)
        self.base_url = self.client.base_url

    def _prefix_hits(self) -> Optional[float]:
        """Счётчик попаданий из /metrics; None — движок его не отдаёт (не vLLM)"""
        text = self.client.get_metrics()
        if text is None:
            return None

        match = re.search(r"^vllm:prefix_cache_hits_total\{[^}]*\} ([0-9.e+-]+)$", text, re.M)
        return float(match.group(1)) if match else None

    def _ask(self, system: str, label: str = "") -> StreamResult:
        """
        Один стриминговый запрос: короткий детерминированный ответ, чтобы мерить prefill

        Рассуждения отключены — иначе первый токен приходит после блока
        размышлений и TTFT перестаёт отражать обработку промпта.
        """
        return self.client.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": "Скажи одно слово."},
            ],
            StreamOptions(max_tokens=8),
            label=label,
        )

    def run(self, run_id: str, repeats: tuple = DEFAULT_REPEATS,
            progress: Optional[Callable[[str], None]] = None) -> PrefixCacheResult:
        """
        Прогоняет тест по всем точкам длины промпта

        Args:
            run_id: идентификатор прогона; из него собирается анти-кэш-маркер,
                и прогон с тем же идентификатором повторяется байт в байт
            repeats: сколько раз повторить FILLER в каждой точке
            progress: колбэк для сообщений о ходе теста
        """
        def report(message: str):
            logger.info(message)
            if progress:
                progress(message)

        points: List[PrefixCachePoint] = []

        # Прогрев: первый запрос процесса платит за CUDA-графы и прочий разогрев,
        # иначе он маскируется под «холодный» замер и завышает выигрыш кэша
        warmup = self._ask("Отвечай одним словом.", label="прогрев")
        if warmup.error:
            logger.warning("Тест кэша префикса недоступен на %s: %s",
                           self.base_url, warmup.error)
            return PrefixCacheResult(points=[], supported=False, error=warmup.error,
                                     available=not warmup.network_error)

        for index, count in enumerate(repeats, start=1):
            # Маркер в начале делает префикс уникальным для этого прогона: иначе
            # «холодный» замер бьёт в кэш, оставшийся от прошлого запуска бенчмарка.
            # Маркер детерминирован — по `run_id` прогон воспроизводится целиком
            system = (anti_cache_marker(run_id, index, 0)
                      + "Отвечай одним словом. " + FILLER * count)

            hits_before = self._prefix_hits()
            cold = self._ask(system, label=f"холодный {count}")
            warm = self._ask(system, label=f"повтор {count}")

            if cold.network_error or warm.network_error:
                # Движок перестал отвечать — остальные точки только повторят обрыв
                logger.error("Тест кэша префикса прерван: движок перестал отвечать (%s)",
                             cold.error or warm.error)
                return PrefixCacheResult(points=points, supported=False,
                                         error=cold.error or warm.error, available=False)

            if cold.error or warm.error:
                logger.error("Ошибка в точке %d повторов: %s", count, cold.error or warm.error)
                continue

            if cold.ttft is None or warm.ttft is None:
                logger.warning("В точке %d повторов движок не прислал ни одного токена", count)
                continue

            time.sleep(1.0)  # метрики публикуются с задержкой
            hits_after = self._prefix_hits()

            delta = None if hits_before is None or hits_after is None else hits_after - hits_before
            point = PrefixCachePoint(
                prompt_tokens=cold.prompt_tokens,
                cold_ttft=cold.ttft,
                warm_ttft=warm.ttft,
                cached_tokens=warm.cached_tokens,
                hits_delta=delta,
            )
            points.append(point)

            report(
                f"Кэш префикса, промпт {point.prompt_tokens} ток.: "
                f"холодный TTFT {point.cold_ttft:.3f} с, повтор {point.warm_ttft:.3f} с "
                f"(выигрыш {point.gain:.1f}x), "
                f"кэш {'—' if point.cached_tokens is None else point.cached_tokens} ток."
            )

        if not points:
            return PrefixCacheResult(points=[], supported=False,
                                     error="Ни одна точка замера не завершилась")

        result = PrefixCacheResult(points=points, supported=True)
        if result.detected:
            report(f"Кэш префикса работает начиная с {result.hit_from_tokens} токенов промпта, "
                   f"медианный выигрыш по TTFT {result.gain:.1f}x")
        else:
            report("Кэш префикса не подтверждён: движок не сообщил ни cached_tokens, "
                   "ни роста prefix_cache_hits_total")
        return result

    def close(self):
        """Закрывает HTTP-сессию"""
        self.client.close()
