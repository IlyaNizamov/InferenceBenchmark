"""CLI для теста выбора ветки диалога из вкладки Decision."""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from core.router_benchmark import (BACKENDS, SYSTEMONE_LOCAL, RouterConfig, benchmark, format_level,
                                   parse_levels, write_report)
from core.routing import DEFAULT_DATASET, PRESETS, STRATEGIES, load_prompt


def main():
    parser = argparse.ArgumentParser(description="Точность и скорость выбора ветки диалога")
    parser.add_argument("--backend", choices=BACKENDS, default="vllm")
    parser.add_argument("--model", help="Имя модели или путь для ONNX/Torch. Автоопределение в llama.cpp и vllm-sr")
    parser.add_argument("--quantization", default="", help="Квантование для отчёта, если его не удалось определить")
    parser.add_argument("--endpoint", help="Полный URL метода. Для llama.cpp и vllm-sr можно указать адрес сервера")
    parser.add_argument("--prompt", choices=PRESETS, default="frida", help="Формат state и базовый промпт")
    parser.add_argument("--prompt-file", type=Path, help="JSON с полями instructions и criteria")
    parser.add_argument("--instructions", help="Заменить только текст инструкции")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Датасет JSONL")
    parser.add_argument("--strategy", choices=STRATEGIES, default="full")
    parser.add_argument("--last-n", type=int, default=8)
    parser.add_argument("--concurrency", default="1", help="Уровни через запятую, например 1,8,32")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--limit", type=int, help="Первые N реплик на каждом уровне")
    parser.add_argument("--output", type=Path, help="Записать подробный отчёт JSON")
    args = parser.parse_args()
    try:
        model, endpoint = BACKENDS[args.backend]
        prompt = load_prompt(args.prompt, args.prompt_file)
        if args.instructions is not None:
            prompt["instructions"] = args.instructions
        cfg = RouterConfig(args.backend, args.model or model, args.endpoint or endpoint,
                           args.prompt, prompt, args.dataset, args.strategy, args.last_n,
                           parse_levels(args.concurrency), args.warmup, args.limit, quantization=args.quantization)
        key = os.getenv("ROUTER_API_KEY") if args.backend in ("vllm", "chat", *SYSTEMONE_LOCAL) else None
        result = asyncio.run(benchmark(cfg, key, progress=print))
        for level in result["runs"]:
            print(format_level(level))
        if args.output:
            write_report(args.output, result)
            print(f"Отчёт сохранён в {args.output}")
        return int(any(level["errors"] for level in result["runs"]))
    except Exception as exc:
        print(f"Ошибка: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
