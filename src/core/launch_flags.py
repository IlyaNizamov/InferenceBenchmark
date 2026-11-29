"""
Факты из строки запуска движка: слоты, тип KV-кэша, спекуляция, раскладка по картам

Часть настроек сборки движок не сообщает ни по одному эндпоинту. vLLM
не объявляет числа слотов — живой сервер на 10.10.1.32 держал в работе
не больше 4 запросов, и причину показала только строка запуска:
`--max-num-seqs 4`. Карт в реплике тоже не видно снаружи, а калькулятору
это число нужно: «4 пользователя на реплику» при `--tensor-parallel-size 2`
значит 4 пользователя на пару карт.

Строка берётся из `RunConfig.launch` — её вводит человек на «Параметрах»
или сервис снимает с процесса движка через `/proc`. Введённая руками может
устареть, поэтому факты отсюда идут вторым источником: то, что движок
сказал или показал сам, главнее.

Чего во флагах нет, то None: отсутствие `--max-num-seqs` не значит «один
слот», а значит «значение по умолчанию этой версии», и угадывать его нельзя.
"""

import json
import re
import shlex
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

# Имена флагов по движкам. Первое значение побеждает: у одного флага бывает
# короткая и длинная форма, и в строке встретится одна из них
SLOT_FLAGS = (
    "--max-num-seqs",          # vLLM
    "--max-running-requests",  # SGLang
    "--parallel", "-np",       # llama.cpp
)
KV_DTYPE_FLAGS = ("--kv-cache-dtype",)  # vLLM и SGLang
KV_K_FLAGS = ("--cache-type-k", "-ctk")  # llama.cpp
KV_V_FLAGS = ("--cache-type-v", "-ctv")
TP_FLAGS = ("--tensor-parallel-size", "-tp", "--tp-size", "--tp")
PP_FLAGS = ("--pipeline-parallel-size", "-pp", "--pp-size", "--pp")
BATCHED_TOKENS_FLAGS = ("--max-num-batched-tokens", "--chunked-prefill-size")
# Спекуляция: vLLM — JSON в `--speculative-config` (и старые отдельные флаги),
# SGLang — `--speculative-algorithm`, llama.cpp — модель-черновик
SPEC_CONFIG_FLAGS = ("--speculative-config",)
SPEC_METHOD_FLAGS = ("--speculative-algorithm", "--speculative-method", "--spec-type")
SPEC_TOKENS_FLAGS = ("--num-speculative-tokens", "--speculative-num-draft-tokens",
                     "--draft-max", "--draft", "--draft-n", "--spec-draft-n-max")
SPEC_MODEL_FLAGS = ("--speculative-model", "--speculative-draft-model-path",
                    "--model-draft", "-md")

# Переменные окружения в начале строки: `CUDA_VISIBLE_DEVICES=0,1 vllm serve …`
_ENV = re.compile(r"^([A-Z_][A-Z0-9_]*)=(.*)$")


@dataclass
class LaunchFacts:
    """Что известно о сборке из её строки запуска"""

    # Предел одновременных запросов — слоты. Флаг, из которого он взят,
    # пишется рядом: у разных движков он значит одно, а называется по-разному
    slots: Optional[int] = None
    slots_flag: str = ""
    kv_cache_dtype: str = ""
    speculative_method: str = ""
    speculative_tokens: Optional[int] = None
    tensor_parallel: Optional[int] = None
    pipeline_parallel: Optional[int] = None
    split_mode: str = ""
    max_batched_tokens: Optional[int] = None
    # Карт, видимых движку по `CUDA_VISIBLE_DEVICES`
    visible_gpus: Optional[int] = None

    @property
    def speculative(self) -> bool:
        """Спекулятивный декодинг включён строкой запуска"""
        if self.speculative_method.lower() in {"none", "off", "disabled"}:
            return False
        return bool(self.speculative_method or self.speculative_tokens)

    @property
    def replica_gpus(self) -> Optional[int]:
        """
        Карт в одной реплике: тензорный параллелизм на конвейерный

        Без флагов раскладки — None, а не одна карта: llama.cpp по умолчанию
        раскладывает модель на все видимые карты сам
        """
        if self.tensor_parallel is None and self.pipeline_parallel is None:
            return None
        return (self.tensor_parallel or 1) * (self.pipeline_parallel or 1)

    @property
    def empty(self) -> bool:
        return not any(value not in (None, "") for value in self.to_dict().values())

    def to_dict(self) -> Dict[str, object]:
        return {
            "slots": self.slots,
            "slots_flag": self.slots_flag,
            "kv_cache_dtype": self.kv_cache_dtype,
            "speculative_method": self.speculative_method,
            "speculative_tokens": self.speculative_tokens,
            "tensor_parallel": self.tensor_parallel,
            "pipeline_parallel": self.pipeline_parallel,
            "split_mode": self.split_mode,
            "replica_gpus": self.replica_gpus,
            "max_batched_tokens": self.max_batched_tokens,
            "visible_gpus": self.visible_gpus,
        }


def split_command(command: str) -> List[str]:
    """
    Строка запуска — в список аргументов, как их увидит процесс

    Перенос строки с обратной косой чертой склеивается: строку копируют
    из скрипта, а поле на «Параметрах» однострочное, и `\\` с пробелом после
    вставки превращался бы в отдельный аргумент. Незакрытая кавычка не роняет
    разбор — тогда строка делится по пробелам, как раньше делил
    `quantization_from_command`
    """
    text = re.sub(r"\\\s+", " ", command or "")
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _value(args: Sequence[str], flags: Sequence[str]) -> str:
    """Значение первого из флагов: `--flag значение` или `--flag=значение`"""
    for index, arg in enumerate(args):
        name, eq, inline = arg.partition("=")
        if name not in flags:
            continue
        if eq:
            return inline.strip()
        # Следующий аргумент с «-» — уже другой флаг: отрицательных значений
        # у этих флагов не бывает, а JSON начинается с «{»
        if index + 1 < len(args) and not args[index + 1].startswith("-"):
            return args[index + 1].strip()
    return ""


def _int(text: str) -> Optional[int]:
    try:
        number = int(text)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _env(args: Sequence[str]) -> Dict[str, str]:
    """Переменные окружения, стоящие перед самой командой"""
    found: Dict[str, str] = {}
    for arg in args:
        match = _ENV.match(arg)
        if not match:
            break
        found[match.group(1)] = match.group(2)
    return found


def parse_launch(command: str) -> LaunchFacts:
    """Разбирает строку запуска; ничего не узнали — пустые факты, а не исключение"""
    args = split_command(command)
    env = _env(args)
    facts = LaunchFacts()

    for flag in SLOT_FLAGS:
        number = _int(_value(args, (flag,)))
        if number:
            facts.slots, facts.slots_flag = number, flag
            break
    if facts.slots is None:
        # Ollama задаёт слоты переменной, а не флагом
        number = _int(env.get("OLLAMA_NUM_PARALLEL", ""))
        if number:
            facts.slots, facts.slots_flag = number, "OLLAMA_NUM_PARALLEL"

    kv = _value(args, KV_DTYPE_FLAGS) or env.get("OLLAMA_KV_CACHE_TYPE", "")
    if not kv:
        k, v = _value(args, KV_K_FLAGS), _value(args, KV_V_FLAGS)
        kv = k if k == v else ", ".join(part for part in
                                         (f"K {k}" if k else "", f"V {v}" if v else "")
                                         if part)
    facts.kv_cache_dtype = kv

    spec_config = _value(args, SPEC_CONFIG_FLAGS)
    if spec_config:
        try:
            config = json.loads(spec_config)
        except ValueError:
            config = None
        if isinstance(config, dict):
            facts.speculative_method = str(config.get("method") or config.get("model") or "")
            facts.speculative_tokens = _int(str(config.get("num_speculative_tokens") or ""))
        else:
            facts.speculative_method = "задан, не разобран"
    if not facts.speculative_method:
        facts.speculative_method = _value(args, SPEC_METHOD_FLAGS)
    if not facts.speculative_method and _value(args, SPEC_MODEL_FLAGS):
        facts.speculative_method = "draft-модель"
    if facts.speculative_tokens is None:
        facts.speculative_tokens = _int(_value(args, SPEC_TOKENS_FLAGS))

    facts.tensor_parallel = _int(_value(args, TP_FLAGS))
    facts.pipeline_parallel = _int(_value(args, PP_FLAGS))
    facts.split_mode = _value(args, ("--split-mode", "-sm")) or ""
    facts.max_batched_tokens = _int(_value(args, BATCHED_TOKENS_FLAGS))

    devices = env.get("CUDA_VISIBLE_DEVICES", "")
    if devices.strip():
        facts.visible_gpus = len([d for d in devices.split(",") if d.strip()])
    return facts
