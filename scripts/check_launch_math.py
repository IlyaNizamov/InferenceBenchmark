"""
Самопроверка разбора строки запуска движка

Сети и движка не нужно: разбор — чистая функция над строкой. Первый случай —
настоящая строка запуска vLLM с 10.10.1.32, вставленная из скрипта
с переносами, и в ней же потерянная при копировании `\\` после
`--speculative-config`: разбор обязан пережить и то, и другое.

    .venv/Scripts/python.exe scripts/check_launch_math.py
"""

import sys
from pathlib import Path

# Вывод в UTF-8: Python на Windows пишет stdout в кодировке локали, и русский
# текст превращается в мусор — грабли, на которые в проекте уже наступали
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from core.launch_flags import parse_launch, split_command  # noqa: E402


checks = 0


def ok(message: str):
    """Отмечает пройденную проверку"""
    global checks
    checks += 1
    print(f"  OK  {message}")


LIVE_VLLM = r"""CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 FLASHINFER_DISABLE_VERSION_CHECK=1 \
  vllm serve nvidia/Qwen3.6-35B-A3B-NVFP4 \
    --max-model-len 131072 \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.95 \
    --attention-backend TRITON_ATTN \
    --kv-cache-dtype fp8 \
    --moe-backend marlin \
    --max-num-seqs 4 \
    --max-num-batched-tokens 8192 \
    --speculative-config
  '{"method":"mtp","num_speculative_tokens":3,"attention_backend":"TRITON_ATTN","moe_backend":"triton"}' \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --host 0.0.0.0 --port 8000 \
    --async-scheduling \
    --scheduling-policy priority \
    --trust-remote-code"""


print("vLLM: живая строка запуска")

facts = parse_launch(LIVE_VLLM)
assert facts.slots == 4 and facts.slots_flag == "--max-num-seqs", facts
assert facts.kv_cache_dtype == "fp8"
assert facts.speculative_method == "mtp" and facts.speculative_tokens == 3
assert facts.tensor_parallel == 2 and facts.replica_gpus == 2
assert facts.max_batched_tokens == 8192 and facts.visible_gpus == 2
ok("слоты 4, fp8-кэш, MTP с черновиком 3, TP 2 — реплика на две карты")

# То же, вставленное в однострочное поле «Параметров»: переносы стали
# пробелами, а «\» остались посреди строки
flat = LIVE_VLLM.replace("\n", " ")
assert parse_launch(flat).to_dict() == facts.to_dict()
ok("строка из однострочного поля разбирается так же: «\\» с пробелом склеивается")

assert parse_launch("vllm serve m --max-num-seqs=16 -tp=4 --pipeline-parallel-size 2"
                    ).to_dict()["replica_gpus"] == 8
ok("флаг через «=», короткая форма, TP × PP — карт в реплике")


print("Другие движки")

llama = parse_launch("llama-server -m model.gguf -np 4 -ctk q8_0 -ctv q8_0 "
                     "--model-draft draft.gguf --draft-max 8")
assert llama.slots == 4 and llama.slots_flag == "-np" and llama.kv_cache_dtype == "q8_0"
assert llama.speculative_method == "draft-модель" and llama.speculative_tokens == 8
assert llama.replica_gpus is None, "раскладки нет во флагах — неизвестно, а не одна карта"
ok("llama.cpp: -np, одинаковые K и V одним словом, модель-черновик")

mixed = parse_launch("llama-server -m x.gguf --cache-type-k q8_0 --cache-type-v f16")
assert mixed.kv_cache_dtype == "K q8_0, V f16", mixed.kv_cache_dtype
ok("разные типы K и V пишутся оба")

sglang = parse_launch("python -m sglang.launch_server --model-path m --tp 2 "
                      "--max-running-requests 32 --kv-cache-dtype fp8_e4m3 "
                      "--speculative-algorithm EAGLE --speculative-num-draft-tokens 4")
assert sglang.slots == 32 and sglang.kv_cache_dtype == "fp8_e4m3"
assert sglang.speculative_method == "EAGLE" and sglang.speculative_tokens == 4
assert sglang.tensor_parallel == 2
ok("SGLang: --max-running-requests, --tp, EAGLE")

ollama = parse_launch("OLLAMA_NUM_PARALLEL=2 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve")
assert ollama.slots == 2 and ollama.slots_flag == "OLLAMA_NUM_PARALLEL"
assert ollama.kv_cache_dtype == "q8_0"
ok("Ollama: слоты и тип кэша — переменными окружения")


print("Чего во флагах нет")

bare = parse_launch("vllm serve model")
assert bare.empty and bare.slots is None and not bare.speculative
assert not parse_launch("llama-server --spec-type none --spec-draft-n-max 8").speculative
assert parse_launch("").empty and parse_launch(None).empty
ok("нет флага — None, а не значение по умолчанию: его у каждой версии своё")

broken = parse_launch("vllm serve m --max-num-seqs 8 --speculative-config '{\"method\": ")
assert broken.slots == 8, "незакрытая кавычка не роняет разбор остального"
assert split_command("a 'b") == ["a", "'b"]
assert parse_launch("vllm serve m --speculative-config {oops}").speculative_method \
    == "задан, не разобран"
ok("незакрытая кавычка и битый JSON — разбор по пробелам, спекуляция «не разобрана»")

assert parse_launch("vllm serve m --max-num-seqs --port 8000").slots is None, \
    "флаг без значения не забирает соседний флаг"
ok("флаг без значения не съедает следующий")


print()
print(f"Все проверки пройдены: {checks}")
