"""
Самопроверка времени между токенами и лестницы параллельности

Ни движка, ни сети не нужно: метки времени чанков снимаются тем же разбором
потока, что и в живом запросе (`StreamClient._read_choices`), а время
подменяется, чтобы интервалы были известны заранее.

    .venv/Scripts/python.exe scripts/check_concurrency_math.py
"""

import sys
import time
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import core.streaming as streaming  # noqa: E402
from core.concurrency import (  # noqa: E402
    ITL_THRESHOLD_S,
    MAX_TOKENS,
    ConcurrencyResult,
    ConcurrencyStep,
    ConcurrencyTester,
    capacity_at,
    clip_ladder,
    curve as concurrency_curve,
    estimate_step_seconds,
    plateau_reached,
    queued,
    request_marker,
    summarize_step,
)
from core.concurrency import QUEUE_POLL_S, QueueWatcher  # noqa: E402
from core.engine_metrics import (  # noqa: E402
    SpecDecodeFacts,
    kv_cache_facts,
    metrics_url,
    parse_prometheus,
    queue_sample,
    spec_decode_facts,
)
from core.metrics import median  # noqa: E402
from core.streaming import StreamClient, StreamResult  # noqa: E402


checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


def close(actual: float, expected: float, tolerance: float = 1e-9) -> bool:
    """Сравнение с допуском: считаем в плавающей точке, точного равенства нет"""
    return abs(actual - expected) <= tolerance * max(1.0, abs(expected))


class FakeClock:
    """Подменяет `time.perf_counter` в модуле потока: время идёт по списку"""

    def __init__(self, moments):
        self.moments = list(moments)

    def __call__(self) -> float:
        return self.moments.pop(0)


def replay(chunks, moments) -> StreamResult:
    """
    Прогоняет чанки через разбор потока с заданными моментами прихода

    Начало запроса — ноль; на каждый чанк разбор зовёт часы ровно один раз
    (если в нём есть содержимое) — плюс по разу на первый видимый текст
    """
    result = StreamResult(total=0.0)
    original = streaming.time.perf_counter
    streaming.time.perf_counter = FakeClock(moments)
    try:
        for chunk in chunks:
            StreamClient._read_choices(chunk, result, 0.0)
    finally:
        streaming.time.perf_counter = original
    return result


def delta(**fields):
    """Чанк SSE с одной дельтой"""
    return {"choices": [{"delta": fields}]}


print("Метки времени чанков")

# Рассуждение, затем три чанка видимого текста. Первый видимый чанк зовёт
# часы дважды: для метки и для ttft_visible
moments = [0.40, 0.45, 0.45, 0.47, 0.52]
result = replay(
    [delta(reasoning_content="думаю"), delta(content="Па"), delta(content="ри"),
     delta(content="ж")],
    moments)
assert result.token_times == [0.40, 0.45, 0.47, 0.52], result.token_times
assert result.ttft == 0.40, "TTFT — первый чанк, рассуждение считается"
assert result.chunks == 4
ok("метка ставится на каждый чанк с содержимым, рассуждения считаются")

result = replay([delta(), {"choices": []}, delta(content="x")], [0.3, 0.3])
assert result.token_times == [0.3], "пустая дельта не порождает метку"
ok("пустые чанки меток не получают")


print("Интервалы и перцентили")

result = StreamResult(total=1.0, token_times=[0.40, 0.45, 0.47, 0.52])
intervals = result.itl
assert len(intervals) == 3, "первый интервал — это TTFT, а не ITL"
assert all(close(a, b) for a, b in zip(intervals, [0.05, 0.02, 0.05])), intervals
ok("ITL — разности соседних меток, отсчёт со второй")

# 90 ровных интервалов по 15 мс и 10 рывков по 115 мс — пример из статьи:
# среднее 25 мс выглядит прилично, p95 показывает рывки
times = [0.2]
for gap in [0.015] * 90 + [0.115] * 10:
    times.append(times[-1] + gap)
result = StreamResult(total=times[-1], token_times=times)
mean = sum(result.itl) / len(result.itl)
assert close(mean, 0.025, 1e-6), mean
assert close(result.itl_percentile(0.50), 0.015, 1e-6)
assert close(result.itl_percentile(0.95), 0.115, 1e-6)
ok("среднее 25 мс прячет рывки, p95 их показывает (115 мс)")

assert StreamResult(total=1.0).itl_percentile(0.95) is None
assert StreamResult(total=1.0, token_times=[0.3]).itl_percentile(0.5) is None
ok("без двух меток ITL нет — None, а не ноль")


print("Токенов на чанк")

result = StreamResult(total=1.0, chunks=100, completion_tokens=100)
assert result.tokens_per_chunk == 1.0
result = StreamResult(total=1.0, chunks=25, completion_tokens=100)
assert result.tokens_per_chunk == 4.0, "vLLM склеил по четыре токена"
assert StreamResult(total=1.0).tokens_per_chunk is None
ok("число токенов на чанк считается, без чанков — None")


print("Обрезка лестницы по слотам")

ladder = (1, 2, 4, 8, 16, 32, 64)
assert clip_ladder(ladder, None) == (ladder, None), "слоты неизвестны — лестница целиком"
assert clip_ladder(ladder, 4) == ((1, 2, 4, 8), 8), "одна ступень сверх слотов"
assert clip_ladder(ladder, 6) == ((1, 2, 4, 6, 8), 8), "число слотов само становится ступенью"
assert clip_ladder(ladder, 64) == (ladder, None), "сверх верха лестницы ступени нет"
assert clip_ladder(ladder, 100) == ((1, 2, 4, 8, 16, 32, 64, 100), None)
ok("ступени до слотов, сами слоты и одна сверх")


def wave(wall, *speeds, ttft=0.2, tokens=100, chunks=None):
    """Волна запросов: у каждого ровные интервалы под заданную скорость"""
    results = []
    for speed in speeds:
        if speed is None:
            results.append(StreamResult(total=1.0, error="HTTPError: 500"))
            continue
        gap = 1.0 / speed
        times = [ttft + gap * i for i in range(chunks or tokens)]
        results.append(StreamResult(total=times[-1], ttft=ttft,
                                    completion_tokens=tokens,
                                    chunks=chunks or tokens, token_times=times))
    return wall, results


print("Сводка ступени")

step = summarize_step(2, [wave(2.0, 50.0, 50.0), wave(2.5, 40.0, 40.0)])
assert step.attempted == 4 and step.failed == 0 and step.complete
assert close(step.aggregate_tps, median([200 / 2.0, 200 / 2.5])), step.aggregate_tps
assert close(step.wave_seconds, 2.25)
# Поровну интервалов по 20 и по 25 мс — медиана ровно посередине
assert close(step.itl_p50, 0.0225, 1e-6), step.itl_p50
assert close(step.ttft_p95, 0.2)
ok("суммарная скорость — медиана волн, интервалы — со всех ответов вместе")

step = summarize_step(2, [wave(2.0, 50.0, None)])
assert step.attempted == 2 and step.failed == 1 and not step.complete
assert close(step.aggregate_tps, 100 / 2.0), "упавший запрос не идёт в сумму ни нулём"
ok("не состоявшийся запрос уменьшает число замеров, а не агрегат")

step = summarize_step(8, [wave(2.0, 25.0, tokens=100, chunks=25)])
assert step.tokens_per_chunk == 4.0 and step.itl_by_chunks
assert close(step.itl_p95_per_token, step.itl_p95 / 4.0)
ok("склеенные чанки: ITL помечен «по чанкам» и пересчитан на токен для порога")


def point(n, itl_ms, agg=None, complete=True, over=False):
    """Готовая точка кривой для проверок ёмкости и полки"""
    return ConcurrencyStep(concurrency=n, over_slots=over,
                           aggregate_tps=agg if agg is not None else n * 10.0,
                           itl_p95=itl_ms / 1000, attempted=n,
                           failed=0 if complete else 1, tokens_per_chunk=1.0)


print("Ёмкость")

curve_ok = [point(1, 20), point(2, 25), point(4, 40), point(8, 60), point(16, 45)]
assert capacity_at(curve_ok, ITL_THRESHOLD_S) == 4, \
    "ступень 16 прошла после проваленной 8 — это шум, а не ёмкость"
assert capacity_at(curve_ok, 0.070) == 16
assert capacity_at([point(1, 80)], ITL_THRESHOLD_S) == 0, "медленнее порога даже один"
assert capacity_at([], ITL_THRESHOLD_S) is None
missing_itl = point(1, 20)
missing_itl.itl_p95 = None
assert capacity_at([missing_itl], ITL_THRESHOLD_S) is None
assert capacity_at([point(1, 20), point(2, 20, complete=False), point(4, 20)],
                   ITL_THRESHOLD_S) == 1, "дыра закрывает счёт"
assert capacity_at([point(1, 20), point(4, 30), point(8, 30, over=True)],
                   ITL_THRESHOLD_S) == 4, "ступень сверх слотов в ёмкость не идёт"
ok("счёт снизу вверх до первой ступени, нарушившей порог, дыры или очереди")

result = ConcurrencyResult(steps=[
    ConcurrencyStep(1, per_user_tps=40.0, aggregate_tps=40.0, attempted=1),
    ConcurrencyStep(8, per_user_tps=30.0, aggregate_tps=240.0, attempted=8),
    ConcurrencyStep(16, per_user_tps=20.0, aggregate_tps=320.0, attempted=16, over_slots=True),
])
assert result.peak.concurrency == 8, "пик ищется без ступени сверх слотов"
assert close(result.user_drop, 25.0)
ok("пиковая суммарная скорость и падение скорости на пользователя")


print("Поток, пришедший пачкой")

# Живой случай: vLLM отдал все 87 чанков ответа за одну миллисекунду, на
# отметке 0.863 с. ITL выходил нулевым, ёмкость тривиально проходила порог,
# а скорость после первого токена — тысячи ток/сек
burst = [StreamResult(total=0.864, ttft=0.863, completion_tokens=256, chunks=87,
                      token_times=[0.863 + 0.00001 * i for i in range(87)])]
step = summarize_step(1, [(0.864, burst)])
assert step.buffered and step.burst_share == 1.0, step.burst_share
assert step.itl_p95_per_token is None, "пачка — не измеренный ITL, а не нулевой"
assert close(step.per_user_tps, 256 / 0.864), \
    "скорость на пользователя — от начала запроса, как в тестах № 1–4"
ok("пачка опознана: ITL не измерен, скорость считается от начала запроса")

# Пачка в начале и ровный поток дальше — так тот же движок отдаёт длинный
# ответ. Пока ровных интервалов больше половины, ступень меряет ITL
mixed = [0.9 + 0.00001 * i for i in range(40)]
mixed += [mixed[-1] + 0.01 * (i + 1) for i in range(100)]
step = summarize_step(1, [(2.0, [StreamResult(total=2.0, ttft=0.9, completion_tokens=140,
                                              chunks=140, token_times=mixed)])])
assert not step.buffered and close(step.itl_p95, 0.01, 1e-6), (step.burst_share, step.itl_p95)
ok("пачка в начале ответа при ровном потоке дальше ITL не отменяет")

# Второй живой прогон: на ступенях 1 и 2 сборка так быстра (315 ток/с
# на одного), что ответ уходит пачкой; с батча 4 ITL меряется. Правило
# «пачка закрывает счёт» давало ёмкость 0 — то есть «медленнее порога даже
# один», что ровно наоборот


def buffered(n):
    """Ступень, пришедшая пачкой, с TTFT как у живого vLLM"""
    return ConcurrencyStep(n, itl_p95=0.0, attempted=n, burst_share=0.9,
                           aggregate_tps=300.0 * n, ttft_p95=1.0)


steps = [buffered(1), buffered(2), point(4, 14), point(8, 14)]
assert capacity_at(steps, ITL_THRESHOLD_S) == 8, capacity_at(steps, ITL_THRESHOLD_S)
assert ConcurrencyResult(steps=steps).buffered_steps == [1, 2]
assert capacity_at([buffered(1), buffered(2)], ITL_THRESHOLD_S) is None, \
    "ни одна ступень не измерила ITL — ёмкость неизвестна, а не ноль"
ok("ступень-пачка пропускается, не закрывая счёта; без измеренных — None")


print("Очередь у движка, не объявившего слоты")


def timed(n, ttft):
    """Точка с заданным TTFT p95 при ровном ITL"""
    step = point(n, 14)
    step.ttft_p95 = ttft
    return step


# Живой vLLM: ITL ровный, TTFT p95 1.02 → 1.03 → 3.26 → 7.15 с
live = [timed(1, 1.02), timed(2, 1.02), timed(4, 1.03), timed(8, 3.26), timed(16, 7.15)]
assert capacity_at(live, ITL_THRESHOLD_S) == 4, capacity_at(live, ITL_THRESHOLD_S)
marks = {p["concurrency"]: p["queued"] for p in concurrency_curve(ConcurrencyResult(steps=live))}
assert marks == {1: False, 2: False, 4: False, 8: True, 16: True}, marks
assert not queued(timed(4, 0.09), timed(1, 0.04)), "0.04 → 0.09 с — не очередь"
# Третий живой прогон: на очереди суммарно 632 ток/с против 597 без неё —
# пик там лежит ценой трёх секунд ожидания первого символа
peak_curve = [timed(1, 1.01), timed(4, 1.03), timed(8, 3.17)]
peak_curve[1].aggregate_tps, peak_curve[2].aggregate_tps = 597.0, 632.0
assert ConcurrencyResult(steps=peak_curve).peak.concurrency == 4
ok("пик суммарной скорости ищется без ступени с очередью")
ok("TTFT вырос больше чем вдвое и на полсекунды — очередь, счёт закрыт на 4")


print("Метрики движка")

# Строки сняты живьём с vLLM на 10.10.1.32 (Qwen3.6-35B-A3B-NVFP4), метка
# со списком внутри значения оставлена нарочно: запятая там не разделитель
LIVE_METRICS = '''# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="nvidia/Qwen3.6-35B-A3B-NVFP4"} 4.0
vllm:num_requests_waiting{engine="0",model_name="nvidia/Qwen3.6-35B-A3B-NVFP4"} 4.0
vllm:cache_config_info{_block_size_resolved="True",block_size="2144",cache_dtype="fp8",enable_prefix_caching="True",engine="0",gpu_memory_utilization="0.95",kv_cache_dtype_skip_layers="[]",kv_cache_max_concurrency="3.103896103896104",kv_cache_memory_bytes="None",kv_cache_size_tokens="406833",num_gpu_blocks="239"} 1.0
vllm:spec_decode_num_drafts_total{engine="0",model_name="nvidia/Qwen3.6-35B-A3B-NVFP4"} 25950.0
vllm:spec_decode_num_drafts_created{engine="0",model_name="nvidia/Qwen3.6-35B-A3B-NVFP4"} 1.7931804105533168e+09
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="nvidia/Qwen3.6-35B-A3B-NVFP4"} 77850.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="nvidia/Qwen3.6-35B-A3B-NVFP4"} 50437.0
process_open_fds 74.0
'''
samples = parse_prometheus(LIVE_METRICS)
kv = kv_cache_facts(samples)
assert kv.dtype == "fp8" and kv.capacity_tokens == 406833 and kv.block_size == 2144, kv
assert close(kv.max_concurrency, 3.103896103896104) and kv.prefix_caching is True
ok("KV-кэш из cache_config_info: fp8, 406833 токена, 3.1 запроса на полный контекст")

spec = spec_decode_facts(samples)
assert close(spec.draft_length, 3.0) and close(spec.acceptance, 50437 / 77850)
assert close(spec.tokens_per_step, 1 + 50437 / 25950), spec.tokens_per_step
later = SpecDecodeFacts(drafts=25950 + 100, draft_tokens=77850 + 300,
                        accepted_tokens=50437 + 150)
assert close(later.since(spec).acceptance, 0.5), "доля на своих запросах — по разности"
ok("спекуляция: черновик 3, принято 65%, 2.94 ток. на шаг — столько и в чанке")

assert queue_sample(samples) == (4, 4)
assert queue_sample(parse_prometheus("sglang:num_running_reqs 3\nsglang:num_queue_reqs 0\n")) == (3, 0)
assert queue_sample(parse_prometheus("process_open_fds 74.0\n")) is None
assert kv_cache_facts([]) is None and spec_decode_facts([]) is None
ok("очередь у vLLM и SGLang; движок без счётчиков — None, а не ноль")

assert metrics_url("http://h:8000/v1") == "http://h:8000/metrics"
assert metrics_url("http://h:11434/") == "http://h:11434/metrics"
ok("/metrics ищется в корне сервера, а не внутри /v1")


print("Очередь по счётчикам движка")

engine_queue = point(8, 14)
engine_queue.engine_running_max, engine_queue.engine_waiting_max = 4, 4
assert queued(engine_queue, timed(1, 1.0)), "движок сказал «ждут» — это очередь"
assert capacity_at([timed(1, 1.0), timed(4, 1.0), engine_queue], ITL_THRESHOLD_S) == 4
quiet = point(4, 14)
quiet.engine_running_max, quiet.engine_waiting_max = 4, 0
assert ConcurrencyResult(steps=[quiet, engine_queue]).observed_slots == 4
assert ConcurrencyResult(steps=[quiet]).observed_slots is None, \
    "без ожидающих слоты не видны: в работе было всё, что прислали"
ok("ждущие по счётчику закрывают счёт без догадки по TTFT; слоты — в работе при очереди")


class ScriptedWatcher(QueueWatcher):
    """Наблюдатель с подменённым опросом: отдаёт заданные снимки по кругу"""

    def __init__(self, script):
        super().__init__("http://x")
        self.script = list(script)

    def sample(self):
        found = self.script.pop(0) if self.script else self.last
        self.last = found
        if self.supported is None:
            self.supported = found is not None
        return found


watcher = ScriptedWatcher([(2, 0), (4, 3), (4, 1)])
watcher.start()
time.sleep(QUEUE_POLL_S * 4)
assert watcher.stop() == (4, 3), (watcher.running_max, watcher.waiting_max)
mute = ScriptedWatcher([None])
mute.start()
time.sleep(QUEUE_POLL_S * 2)
assert mute.stop() == (None, None) and mute.supported is False
mute.start()
assert mute._thread is None, "немой движок больше не опрашивается"
watcher.close()
mute.close()
ok("наблюдатель держит наибольшие значения; немой движок выключает его сразу")


print("Полка и бюджет")

assert plateau_reached(point(8, 30, agg=300.0), point(16, 45, agg=310.0))
assert not plateau_reached(point(8, 30, agg=300.0), point(16, 45, agg=400.0))
assert not plateau_reached(point(8, 30, agg=300.0), point(16, 25, agg=310.0)), \
    "скорость не выросла, но и ITL не вырос — это шум, а не полка"
ok("полка — меньше 5% прибавки при росте ITL")

previous = ConcurrencyStep(4, wave_seconds=10.0)
assert close(estimate_step_seconds(previous, 8, repeats=2), 40.0)
ok("оценка следующей ступени — с худшего края, пропорционально батчу")


print("Лестница на подменённом клиенте")


class FakeClient:
    """
    Движок с четырьмя слотами: до четырёх запросов скорость каждого 40 ток/с,
    дальше половина ждёт в очереди
    """

    def __init__(self, network_at=None, fail_at=None):
        self.network_at = network_at
        self.fail_at = fail_at
        self.markers = []
        self.lock = __import__("threading").Lock()
        self.session = None

    def chat(self, messages, options, label=""):
        concurrency = int(label.split()[1].rstrip(","))
        with self.lock:
            self.markers.append(messages[0]["content"].split("]")[0])
        if concurrency == self.network_at:
            return StreamResult(total=0.1, error="ConnectionError", network_error=True)
        if concurrency == self.fail_at and label.endswith("запрос 1"):
            return StreamResult(total=0.1, error="HTTPError: 500")
        assert options.max_tokens == MAX_TOKENS
        speed = 40.0 if concurrency <= 4 else 20.0
        _, results = wave(1.0, speed, tokens=50)
        return results[0]

    def close(self):
        pass


client = FakeClient()
tester = ConcurrencyTester("http://x", "m", client=client)
result = tester.run("R", slots=4)
assert [s.concurrency for s in result.steps] == [1, 2, 4, 8], result.steps
assert result.steps[-1].over_slots and "сверх 4 слотов" in result.stopped_reason
assert len(client.markers) == len(set(client.markers)) == 2 * (1 + 2 + 4 + 8), \
    "у каждого запроса свой маркер"
assert request_marker("R", 1, 0, 0) == client.markers[0] + "] " \
    or client.markers[0] + "] " == request_marker("R", 1, 0, 0)
ok("слоты 4: ступени 1, 2, 4 и одна сверх, маркеры уникальны")

result = ConcurrencyTester("http://x", "m", client=FakeClient(network_at=4)).run("R", slots=8)
assert [s.concurrency for s in result.steps] == [1, 2], "обрыв прекращает лестницу"
assert result.available and "обрыв" in result.stopped_reason
result = ConcurrencyTester("http://x", "m", client=FakeClient(network_at=1)).run("R")
assert not result.available and not result.steps
ok("обрыв связи прекращает лестницу, а не подставляет нули")

result = ConcurrencyTester("http://x", "m", client=FakeClient(fail_at=2)).run("R", slots=8)
assert [s.concurrency for s in result.steps] == [1, 2] and not result.steps[-1].complete
assert result.capacity == 1
ok("ступень с отказом остаётся на кривой, но закрывает счёт ёмкости")

result = ConcurrencyTester("http://x", "m", client=FakeClient()).run("R", slots=4, budget_s=0)
assert [s.concurrency for s in result.steps] == [1] and "бюджет" in result.stopped_reason
ok("ступень, не влезающая в бюджет, не запускается")


print()
print(f"Все проверки пройдены: {checks}")
