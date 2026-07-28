"""
Проверка кэша префикса на OpenAI-совместимом движке инференса

Кэш префикса (prefix caching) переиспользует уже посчитанные KV для общего
начала промпта. Если он работает, повторный запрос с тем же системным промптом
не платит за prefill второй раз — а это главная часть TTFT на длинных промптах.

Метрика проверяет именно конфигурацию, а не модель: один и тот же движок
с `--enable-prefix-caching` и без него даёт разницу в разы. У vLLM кэш ещё
и упирается в `block_size`: если страница attention раздута, короткий префикс
в кэш просто не попадает.

Работает с любым движком, у которого есть `/v1/chat/completions` (vLLM,
llama.cpp, SGLang, TGI). Ollama по нативному API сюда не подходит — для неё
нужен её OpenAI-совместимый эндпоинт.
"""

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from typing import Callable, List, Optional

import requests

from metrics import median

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
    def prefill_tps(self) -> float:
        """Скорость обработки входного промпта, токенов в секунду"""
        return self.prompt_tokens / self.cold_ttft if self.cold_ttft > 0 else 0.0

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

    @property
    def gain(self) -> float:
        """Медианный выигрыш по TTFT на повторном запросе"""
        return median([p.gain for p in self.points]) if self.points else 0.0

    @property
    def prefill_tps(self) -> float:
        """Медианная скорость prefill по точкам"""
        return median([p.prefill_tps for p in self.points]) if self.points else 0.0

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

    def __init__(self, base_url: str, model: str, api_key: str = "local", timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            # У Ollama в настройках стоит корень (http://localhost:11434), а тест
            # ходит по OpenAI-совместимому пути — он живёт в /v1
            self.base_url += "/v1"
        self.model = model
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        })
        self.timeout = timeout
        # Часть движков ругается на неизвестные поля в теле — тогда шлём минимальный набор
        self._minimal_body = False

    def _metrics_root(self) -> str:
        """Корень сервера: /metrics живёт рядом с /v1, а не внутри него"""
        return self.base_url.rsplit("/v1", 1)[0]

    def _prefix_hits(self) -> Optional[float]:
        """Счётчик попаданий из /metrics; None — движок его не отдаёт (не vLLM)"""
        try:
            resp = self.session.get(f"{self._metrics_root()}/metrics", timeout=10.0)
            resp.raise_for_status()
        except requests.RequestException:
            return None

        match = re.search(r"^vllm:prefix_cache_hits_total\{[^}]*\} ([0-9.e+-]+)$", resp.text, re.M)
        return float(match.group(1)) if match else None

    def _build_body(self, system: str) -> dict:
        """Тело запроса: короткий детерминированный ответ, чтобы мерить только prefill"""
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": "Скажи одно слово."},
            ],
            "stream": True,
            "temperature": 0.0,
            "max_tokens": 8,
            "stream_options": {"include_usage": True},
        }
        if not self._minimal_body:
            # Отключаем рассуждения там, где они есть: иначе первый токен приходит
            # после блока размышлений и TTFT перестаёт отражать prefill
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return body

    def _ask(self, system: str) -> tuple:
        """
        Один стриминговый запрос

        Returns:
            (ttft в секундах, размер промпта в токенах, cached_tokens или None)
        """
        url = f"{self.base_url}/chat/completions"
        start = time.perf_counter()
        ttft: Optional[float] = None
        prompt_tokens = 0
        cached: Optional[int] = None

        with self.session.post(url, json=self._build_body(system), stream=True, timeout=self.timeout) as resp:
            if resp.status_code == 400 and not self._minimal_body:
                # Движок не понял chat_template_kwargs — повторяем без него
                self._minimal_body = True
                resp.close()
                return self._ask(system)
            resp.raise_for_status()

            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    continue
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                usage = obj.get("usage")
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    details = usage.get("prompt_tokens_details") or {}
                    if details.get("cached_tokens") is not None:
                        cached = details["cached_tokens"]

                for choice in obj.get("choices", []):
                    delta = choice.get("delta") or {}
                    if delta.get("content") and ttft is None:
                        ttft = time.perf_counter() - start

        return ttft or -1.0, prompt_tokens, cached

    def run(self, repeats: tuple = DEFAULT_REPEATS,
            progress: Optional[Callable[[str], None]] = None) -> PrefixCacheResult:
        """
        Прогоняет тест по всем точкам длины промпта

        Args:
            repeats: сколько раз повторить FILLER в каждой точке
            progress: колбэк для сообщений о ходе теста
        """
        def report(message: str):
            logger.info(message)
            if progress:
                progress(message)

        points: List[PrefixCachePoint] = []

        try:
            # Прогрев: первый запрос процесса платит за CUDA-графы и прочий разогрев,
            # иначе он маскируется под «холодный» замер и завышает выигрыш кэша
            self._ask("Отвечай одним словом.")
        except requests.RequestException as e:
            logger.warning("Тест кэша префикса недоступен на %s: %s", self.base_url, e)
            return PrefixCacheResult(points=[], supported=False, error=str(e))

        for count in repeats:
            # Маркер в начале делает префикс уникальным для этого прогона: иначе
            # «холодный» замер бьёт в кэш, оставшийся от прошлого запуска бенчмарка
            system = f"Отвечай одним словом. Сессия {uuid.uuid4()}. " + FILLER * count

            try:
                hits_before = self._prefix_hits()
                cold, prompt_tokens, _ = self._ask(system)
                warm, _, cached = self._ask(system)
                time.sleep(1.0)  # метрики публикуются с задержкой
                hits_after = self._prefix_hits()
            except requests.RequestException as e:
                logger.error("Ошибка в точке %d повторов: %s", count, e)
                continue

            delta = None if hits_before is None or hits_after is None else hits_after - hits_before
            point = PrefixCachePoint(
                prompt_tokens=prompt_tokens,
                cold_ttft=cold,
                warm_ttft=warm,
                cached_tokens=cached,
                hits_delta=delta,
            )
            points.append(point)

            report(
                f"Кэш префикса, промпт {prompt_tokens} ток.: "
                f"холодный TTFT {cold:.3f} с, повтор {warm:.3f} с "
                f"(выигрыш {point.gain:.1f}x), prefill {point.prefill_tps:.0f} ток/сек, "
                f"кэш {'—' if cached is None else cached} ток."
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
        self.session.close()
