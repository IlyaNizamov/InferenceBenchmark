"""Паспортные пределы памяти и оценка decode. GB/s в паспорте десятичные."""

import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuSpec:
    name: str
    gib: float
    gbps: float
    pattern: str = ""


GPU_SPECS = (
    GpuSpec("GeForce RTX 3090", 24, 936, r"\brtx 3090\b(?! ti)"),
    GpuSpec("GeForce RTX 4090", 24, 1008, r"\brtx 4090\b(?! ti)"),
    GpuSpec("GeForce RTX 5070 Ti", 16, 896, r"\brtx 5070 ti\b"),
    GpuSpec("GeForce RTX 5090", 32, 1792, r"\brtx 5090\b(?! ti)"),
    GpuSpec("RTX A6000", 48, 768, r"\brtx a6000\b"),
    GpuSpec("L40S", 48, 864, r"\bl40s\b"),
    GpuSpec("A100 PCIe 80GB", 80, 1935, r"\ba100\b.*pcie.*80gb"),
    GpuSpec("A100 SXM4 80GB", 80, 2039, r"\ba100\b.*sxm4?.*80gb"),
    GpuSpec("A100 40GB", 40, 1555, r"\ba100\b.*40gb"),
    GpuSpec("H100 SXM 80GB", 80, 3350, r"\bh100\b.*(?:sxm|80gb hbm3)"),
    GpuSpec("Instinct MI300X", 192, 5300, r"\bmi300x\b"),
)


def gpu_spec(name):
    name = str(name).lower().replace("-", " ")
    if re.search(r"\b(?:super|laptop|mobile|mig|d)\b|\d+d\b", name):
        return None
    return next((gpu for gpu in GPU_SPECS if re.search(gpu.pattern, name)), None)


def active_fraction(model, moe=False):
    """Пара …-35B-A3B задаёт активную долю; число экспертов само по себе её не задаёт."""
    match = re.search(r"(\d+(?:\.\d+)?)b[-_ ]+a(\d+(?:\.\d+)?)b(?![a-z0-9])", model, re.I)
    if match:
        total, active = map(float, match.groups())
        return active / total if 0 < active <= total else None
    if moe or re.search(r"moe|mixtral|gpt[-_]oss|\d+x\d+b|\ba\d+(?:\.\d+)?b\b", model, re.I):
        return None
    return 1.0


def weight_step_seconds(gpu_shards, tp, host_bytes=0, ram_gbps=None, fraction=1.0):
    """Стадии PP идут последовательно. На стадии TP ждём медленнейший шард."""
    if not fraction or not 0 < fraction <= 1 or tp < 1 or len(gpu_shards) % tp:
        return None
    if host_bytes < 0 or (host_bytes and not ram_gbps):
        return None
    seconds = host_bytes / (ram_gbps * 1e9) if host_bytes else 0.0
    for i in range(0, len(gpu_shards), tp):
        stage = gpu_shards[i:i + tp]
        if any(size < 0 or bw <= 0 for size, bw in stage):
            return None
        seconds += max(size / (bw * 1e9) for size, bw in stage)
    return seconds * fraction if seconds > 0 else None


def report_ceiling(data):
    """Потолок для оборудования прогона, если известны веса и раскладка."""
    env = data.get("environment") or {}
    target = data.get("target") or {}
    placement = env.get("engine_placement") or {}
    cards = {g.get("index"): gpu_spec(g.get("name")) for g in env.get("gpus") or []
             if isinstance(g, dict)}
    launch = target.get("launch_facts") or {}
    shards = []
    host = 0.0
    assumed = False
    if placement.get("buffers_mb"):
        gpu_bytes = {}
        for device, mib in placement["buffers_mb"].items():
            if device.upper().startswith("CPU") or "HOST" in device.upper():
                host += mib * 2**20
                continue
            index = re.fullmatch(r"(?:CUDA|ROCm|HIP|Vulkan)(\d+)", device, re.I)
            if not index or not cards.get(int(index[1])):
                return None
            idx = int(index[1])
            gpu_bytes[idx] = gpu_bytes.get(idx, 0) + mib * 2**20
        shards = [(size, cards[idx].gbps) for idx, size in sorted(gpu_bytes.items())]
    else:
        weights = (env.get("engine_props") or {}).get("model_size")
        if not isinstance(weights, (int, float)) or weights <= 0 or not cards:
            return None
        count = launch.get("replica_gpus") or (1 if len(cards) == 1 else None)
        if not count or count > len(cards) or not all(cards.values()):
            return None
        if count < len(cards) and len(set(cards.values())) > 1:
            return None
        for card in list(cards.values())[:count]:
            shard = weights / count
            if shard > card.gib * 2**30:
                return None
            shards.append((shard, card.gbps))
        assumed = True
    tp = launch.get("tensor_parallel")
    if len(shards) > 1 and not tp:
        split = launch.get("split_mode")
        if split in ("row", "tensor"):
            tp = len(shards)
        elif not (launch.get("pipeline_parallel") or split == "layer"):
            return None
    ram = ((env.get("hardware") or {}).get("memory") or {}).get("bandwidth") or {}
    experts = any("exps" in name for name in placement.get("overridden_examples") or [])
    fraction = active_fraction(target.get("model") or env.get("engine_model") or "", moe=experts)
    step = weight_step_seconds(shards, tp or 1, host, ram.get("read_gbps"), fraction)
    return (1 / step, assumed) if step else None


def estimate_hardware(wish, gpu, tp, pp, weights_gib, kv_bytes, reserve_gib,
                      fraction, first_token_s):
    """Идеальная оценка при полной загрузке памяти и равномерном шардировании."""
    if fraction is None:
        return "Для MoE укажите долю активных весов."
    if not wish.itl_limit_s() or first_token_s > wish.ttft_limit_s:
        return "Заданные пороги времени ответа и первого токена недостижимы при таком TTFT."
    if min(tp, pp, weights_gib, kv_bytes, first_token_s) <= 0 or reserve_gib < 0:
        return "Укажите вес модели, размер KV на токен, TTFT и число карт."
    count = tp * pp
    weights = weights_gib * 2**30
    free = (gpu.gib - reserve_gib) * 2**30 * count - weights
    kv_request = kv_bytes * (wish.prompt_tokens + wish.generated_tokens)
    slots = math.floor(free / kv_request)
    if slots < 1:
        return "Оценка: для весов и KV одного запроса недостаточно VRAM."
    weight_time = weight_step_seconds([(weights / count, gpu.gbps)] * count, tp, fraction=fraction)
    if not weight_time:
        return "Доля активных весов должна быть больше 0 и не больше 100%."
    # Чтение K/V для каждого запроса у конца ответа. PP делит слои, а не время
    # одного decode-шага. Вычисления, обмен и работа планировщика здесь не измерены.
    kv_time = kv_request / (tp * gpu.gbps * 1e9)
    batch = min(slots, math.floor((wish.itl_limit_s() - weight_time) / kv_time))
    ceiling = f"Потолок decode по чтению весов на батче 1 — {1 / weight_time:.1f} ток/с."
    if batch < 1:
        return "Оценка: порог ITL недостижим даже на батче 1. " + ceiling
    itl = weight_time + batch * kv_time
    rps = batch / (first_token_s + wish.generated_tokens * itl)
    replicas = math.ceil(wish.peak_rps * wish.headroom / rps)
    cost = f" При указанной цене — {replicas * wish.replica_price_hour:.2f} в час." if wish.replica_price_hour else ""
    return (f"Теоретическая оценка: от {replicas} реплик, {replicas * count} GPU. "
            f"Батч до {batch}, KV вмещает {slots} запросов. {ceiling} "
            f"При принятом TTFT {first_token_s:g} с — до {rps:.2f} запр/с на реплику.{cost} "
            "Расчёт предполагает полную паспортную пропускную способность памяти. "
            "Задержки вычислений, межкарточного обмена и очереди проверяются нагрузочным тестом.")
