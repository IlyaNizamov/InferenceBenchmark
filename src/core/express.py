"""
Экспресс-замер генерации: одна задача, один ответ, тридцать секунд

Обычный прогон отвечает на вопрос «какая эта сборка», и потому идёт долго:
серии, лестницы, повторы. Здесь вопрос другой — «стало лучше или хуже после
того, как я поменял один флаг запуска». Для него нужен самый быстрый цикл:
поменял `--parallel`, нажал кнопку, сравнил с предыдущей строкой.

Поэтому замер намеренно нестрогий и в общие показатели не входит. Он не
пишется в CSV, не уезжает на портал и не кладётся в базу: числа сняты на
одном промпте, без прогрева и без лестниц, и класть их в одну таблицу
с результатами полного прогона было бы враньём.

Что здесь всё-таки соблюдается — сопоставимость двух соседних замеров.
Потолок ответа фиксирован, температура нулевая, seed постоянный, а в начало
промпта по умолчанию ставится анти-кэш-маркер: без него второй запуск той же
задачи попал бы в KV-кэш от первого и показал бы ускорение там, где ничего
не менялось.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from core.metrics import Stats
from core.sampling import SamplingProfile
from core.streaming import StreamClient, StreamOptions, StreamResult

logger = logging.getLogger(__name__)


# Задача по умолчанию. Просят именно код: он длинный, однородный и модель
# не сваливается в рассуждения, а значит потолок токенов почти всегда
# выбирается целиком — знаменатель скорости выходит честным
DEFAULT_PROMPT = ("Напиши нейронку распознавания рукописных цифр на Keras: "
                  "загрузка MNIST, свёрточная сеть, обучение и оценка "
                  "точности. Только код с короткими комментариями.")

# Потолок ответа. Ответ такой длины пишется десятками секунд на медленной
# сборке и единицами — на быстрой, то есть разница видна сразу
DEFAULT_MAX_TOKENS = 512

# Те же пороги, что в замерах латентности: ответ, пришедший двумя кусками,
# даёт бессмысленные тысячи токенов в секунду
MIN_DECODE_CHUNKS = 3
MIN_DECODE_TIME = 0.05


def anti_cache_marker(stamp: str) -> str:
    """
    Уникальное начало промпта: следующий замер не должен читать чужой KV

    Метка идёт в самое начало: кэш префикса переиспользует общее начало
    промпта, и маркер в конце ничего бы не расхолодил.
    """
    return f"[экспресс {stamp}] "


@dataclass
class ExpressRequest:
    """Один запрос замера"""

    ttft: Optional[float] = None
    total_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: Optional[int] = None
    chunks: int = 0
    gen_tps: Optional[float] = None
    decode_tps: Optional[float] = None
    finish_reason: str = ""
    text: str = ""
    error: str = ""
    # Движок принял seed: без него два одинаковых замера разойдутся сами
    # по себе, и сравнивать флаги запуска по ним нельзя
    determinism_guaranteed: bool = True


@dataclass
class ExpressResult:
    """Итог экспресс-замера"""

    prompt: str
    max_tokens: int
    parallel: int
    cold: bool
    requests: List[ExpressRequest] = field(default_factory=list)
    # Время всей серии: при параллельном запуске это не сумма запросов,
    # а стена от первого до последнего
    wall_s: float = 0.0
    # Когда замер закончился — часами и минутами. Нужно таблице сравнения:
    # без времени два соседних замера не отличить друг от друга
    finished_at: str = ""
    error: str = ""

    @property
    def determinism_guaranteed(self) -> bool:
        """Движок принял seed на всех состоявшихся запросах"""
        return all(item.determinism_guaranteed for item in self.ok)

    @property
    def ok(self) -> List[ExpressRequest]:
        """Запросы, которые состоялись"""
        return [item for item in self.requests if not item.error and item.completion_tokens]

    @property
    def ttft(self) -> Optional[float]:
        """Медиана времени до первого токена"""
        return Stats.of([r.ttft for r in self.ok if r.ttft is not None]).median or None

    @property
    def gen_tps(self) -> Optional[float]:
        """Медиана скорости одного запроса от начала до конца"""
        return Stats.of([r.gen_tps for r in self.ok if r.gen_tps]).median or None

    @property
    def decode_tps(self) -> Optional[float]:
        """Медиана скорости выдачи после первого токена"""
        return Stats.of([r.decode_tps for r in self.ok if r.decode_tps]).median or None

    @property
    def completion_tokens(self) -> int:
        """Сколько токенов сгенерировано всего"""
        return sum(r.completion_tokens for r in self.ok)

    @property
    def prompt_tokens(self) -> int:
        """Длина входа — у всех запросов серии она одна и та же"""
        return self.ok[0].prompt_tokens if self.ok else 0

    @property
    def throughput_tps(self) -> Optional[float]:
        """
        Суммарная скорость сервера на серии

        Считается от стены, а не от суммы времён запросов: при параллельном
        запуске это и есть та цифра, ради которой параллель включают.
        """
        if not self.ok or self.wall_s <= 0:
            return None
        return self.completion_tokens / self.wall_s

    @property
    def truncated(self) -> bool:
        """Ответ упёрся в потолок токенов — для замера это норма, а не сбой"""
        return any(r.finish_reason == "length" for r in self.ok)

    @property
    def cache_hit(self) -> bool:
        """Движок сообщил, что часть промпта взял из кэша"""
        return any(bool(r.cached_tokens) for r in self.ok)

    @property
    def text(self) -> str:
        """Ответ первого удавшегося запроса — посмотреть, что вообще написано"""
        return self.ok[0].text if self.ok else ""


def _measure(client: StreamClient, prompt: str, max_tokens: int,
             label: str) -> ExpressRequest:
    """Один запрос: замер тайминга и разбор ответа"""
    result: StreamResult = client.chat(
        [{"role": "user", "content": prompt}],
        StreamOptions(max_tokens=max_tokens),
        label=label,
    )

    item = ExpressRequest(
        ttft=result.ttft,
        total_s=result.total,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        cached_tokens=result.cached_tokens,
        chunks=result.chunks,
        finish_reason=result.finish_reason or "",
        text=result.text or "",
        error=result.error,
        determinism_guaranteed=result.determinism_guaranteed,
    )
    if item.error or not item.completion_tokens:
        return item

    if item.total_s > 0:
        # Скорость считается от начала запроса — так же, как в основном
        # замере генерации: пользователь ждёт с момента отправки, а не
        # с момента, когда движок соизволил ответить
        item.gen_tps = item.completion_tokens / item.total_s

    if item.ttft is not None:
        decode_time = item.total_s - item.ttft
        if item.chunks >= MIN_DECODE_CHUNKS and decode_time > MIN_DECODE_TIME:
            item.decode_tps = item.completion_tokens / decode_time

    return item


def run_express(base_url: str, model: str, api_key: str = "local", *,
                prompt: str = DEFAULT_PROMPT,
                max_tokens: int = DEFAULT_MAX_TOKENS,
                parallel: int = 1,
                cold: bool = True,
                stamp: str = "",
                timeout: float = 600.0,
                sampling: Optional[SamplingProfile] = None,
                progress: Optional[Callable[[str], None]] = None) -> ExpressResult:
    """
    Гоняет экспресс-замер генерации

    Args:
        prompt: задача; по умолчанию — код нейросети на Keras
        max_tokens: потолок ответа. Фиксирован намеренно: сравнивать скорость
            можно только на одинаковой длине ответа
        parallel: сколько запросов пустить одновременно. Единица отвечает на
            вопрос «быстро ли одному пользователю», больше — «что будет
            под нагрузкой»
        cold: ставить ли анти-кэш-маркер в начало промпта
        stamp: метка замера, из которой собирается маркер. Пусто — берётся
            время: два замера подряд обязаны быть холодными друг для друга
        progress: колбэк для сообщений о ходе замера

    Returns:
        ExpressResult — сырые запросы плюс сводные величины
    """
    def report(message: str):
        logger.info(message)
        if progress:
            progress(message)

    parallel = max(1, int(parallel))
    stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
    result = ExpressResult(prompt=prompt, max_tokens=max_tokens,
                           parallel=parallel, cold=cold)

    report(f"Экспресс-замер: {parallel} запрос(ов), потолок {max_tokens} ток., "
           + ("холодный старт" if cold else "без анти-кэш-маркера"))

    # Клиент на запрос: `StreamClient` держит одну HTTP-сессию и состояние
    # совместимости, и делить его между потоками незачем — соединения
    # всё равно нужны разные
    clients = [StreamClient(base_url, model, api_key, timeout, sampling=sampling)
               for _ in range(parallel)]
    try:
        started = time.perf_counter()
        if parallel == 1:
            text = (anti_cache_marker(stamp) if cold else "") + prompt
            result.requests.append(_measure(clients[0], text, max_tokens,
                                            "экспресс"))
        else:
            with ThreadPoolExecutor(max_workers=parallel) as pool:
                futures = []
                for index, client in enumerate(clients, start=1):
                    # У каждого запроса свой маркер: с общим началом промпта
                    # движок склеил бы их префиксы в кэше, и параллельный
                    # замер мерил бы кэш, а не нагрузку
                    text = ((anti_cache_marker(f"{stamp}-{index}") if cold else "")
                            + prompt)
                    futures.append(pool.submit(_measure, client, text, max_tokens,
                                               f"экспресс #{index}"))
                result.requests = [future.result() for future in futures]
        result.wall_s = time.perf_counter() - started
        result.finished_at = time.strftime("%H:%M:%S")
    finally:
        for client in clients:
            client.close()

    failures = [item.error for item in result.requests if item.error]
    if failures and not result.ok:
        result.error = failures[0]
        report(f"Экспресс-замер не удался: {result.error}")
        return result
    if failures:
        report(f"Часть запросов не состоялась ({len(failures)} из "
               f"{len(result.requests)}): {failures[0]}")

    report(
        f"Готово за {result.wall_s:.1f} с: {result.completion_tokens} ток., "
        f"генерация {_fmt(result.gen_tps)} ток/сек, "
        f"декодирование {_fmt(result.decode_tps)} ток/сек, "
        f"TTFT {_fmt(result.ttft, 3)} с"
        + (f", суммарно {_fmt(result.throughput_tps)} ток/сек"
           if parallel > 1 else "")
    )
    if result.cache_hit and cold:
        report("Движок сообщил о кэшированных токенах: анти-кэш-маркер "
               "не сработал, TTFT занижен")
    if not result.truncated and result.ok:
        report("Ответ закончился раньше потолка токенов: длина ответа задана "
               "моделью, и сравнивать замеры между собой можно только с "
               "оговоркой")

    return result


def _fmt(value: Optional[float], digits: int = 1) -> str:
    """Число или прочерк: часть величин не состоится на любом движке"""
    return f"{value:.{digits}f}" if value is not None else "—"
