"""
Прогон-образец для самопроверок отчёта

Числа взяты близкими к тому, что даёт живой llama.cpp: префилл около
2000 ток/сек, деградация к 64k примерно вдвое. Точные значения не важны,
важно, что они правдоподобны — на выдуманных «1, 2, 3» не видно, что
логарифмическая ось и приведение к первой точке работают.

Файл отдельный, потому что образец нужен двум проверкам сразу: арифметике
отчёта (`check_report_math.py`) и живой странице в браузере
(`check_report_live.py`). Второй копии тех же чисел не заводим — разойдутся.

Образцов два. `SAMPLE` описывает полный прогон и на него завязаны проверки
обычного отчёта — его правка ломает их, поэтому он не меняется. `SAMPLE_B` —
второй прогон для сводного отчёта: другая модель, другой движок, заметно
другие числа и намеренные дыры (лестницы контекста нет вовсе, исправность
сборки не запускалась). Без дыр сводный отчёт проверялся бы только на
идеальном входе, а в истории такие строки как раз и лежат.

На `SAMPLE_B` держатся ещё две вещи, которых у `SAMPLE` нет намеренно:
известное квантование и `sources` — пометки о том, что снято с движка,
а что набрано руками. Трёхколоночная шапка «Откуда» бывает только у прогона
с `sources`, а двухколоночная — у прогона без них, поэтому образцов и два.
"""

SAMPLE = {
    "run_id": "20260817-101500",
    "methodology_version": 2,
    "measure_mode": "network",
    "started_at": "2026-08-17T10:15:00",
    "finished_at": "2026-08-17T10:48:12",
    "target": {
        "inference": "llama.cpp",
        "model": "qwen3-30b",
        "base_url": "http://10.10.1.32:8000/v1",
        "launch_args": "--parallel 1 --ctx-size 131072",
        "inference_version": "b4321",
    },
    "determinism": {"seed": 20250815, "guaranteed": True, "notes": []},
    "environment": {
        "hostname": "gpu-01",
        "os": "Ubuntu 24.04",
        "driver_version": "560.35.03",
        "engine_command": "llama-server --parallel 1",
        "engine_context_limit": 131072,
        "engine_slots": 1,
        "gpus": [{"index": 0, "name": "NVIDIA RTX 4090",
                  "full_name": "NVIDIA RTX 4090 (ASUSTeK Computer Inc. "
                               "TUF Gaming GeForce RTX 4090 OC)",
                  "pci_ids": "10de:2684 1043:88bc",
                  "memory_total_mb": 24564, "power_limit_w": 450,
                  "link": {"observed_gen": 4, "observed_width": 16},
                  "vbios": "95.02.3C.40.1B"}],
        "hardware": {
            "board": {"vendor": "ASUS", "name": "WRX80", "bios_version": "1.42"},
            "cpu": {"model": "AMD Ryzen Threadripper PRO", "cores": 32,
                    "threads": 64},
            "memory": {
                "total_mb": 262144, "kind": "DDR4",
                "timings": "3200 CL16-18-18-36",
                "timings_source": "контроллер памяти, профиль XMP 1",
                "controller": {"speed_mts": 3200, "cl": 16, "trcd": 18,
                               "trp": 18, "tras": 36, "trc": 54,
                               "trfc_ns": 350.0, "command_rate": "1T",
                               "gdm": False, "title": "3200 CL16-18-18-36"},
                "bandwidth": {"copy_gbps": 42.7, "read_gbps": 51.2,
                              "write_gbps": 38.4, "threads": 16,
                              "title": "копирование 42.7, чтение 51.2, "
                                       "запись 38.4 ГБ/с (16 пот.)"},
                "modules": [
                    {"locator": "DIMM_A1", "size_mb": 32768, "kind": "DDR4",
                     "speed_mts": 3200, "configured_mts": 2933,
                     "manufacturer": "Samsung", "part_number": "M393A4K40",
                     "timings": {"title": "3200 CL16-18-18-36", "cl": 16,
                                 "source": "XMP 1", "voltage_v": 1.35}},
                ],
            },
        },
        "environment_mismatch": [],
        "notes": [],
    },
    "errors": [],
    "tests": {
        "seq_no_so": {"status": "ok", "metrics": {"seq_no_so": 41.2},
                      "details": {}, "reason": "", "error": ""},
        "seq_so": {"status": "ok", "metrics": {"seq_so": 38.7},
                   "details": {}, "reason": "", "error": ""},
        "par_no_so": {"status": "ok", "metrics": {"par_no_so": 12.4},
                      "details": {}, "reason": "", "error": ""},
        "par_so": {"status": "skipped", "metrics": {}, "details": {},
                   "reason": "", "error": ""},
        "throughput": {"status": "ok", "metrics": {"throughput_no_so": 124.0,
                                                   "throughput_so": 0.0},
                       "details": {}, "reason": "", "error": ""},
        "latency": {
            "status": "ok",
            "metrics": {"ttft_short": 0.284, "ttft_prompt": 0.612,
                        "gen_tps": 39.8, "decode_tps": 42.1},
            "details": {"stats": {
                "ttft_short": {"count": 3, "median": 0.284, "minimum": 0.271,
                               "maximum": 0.318, "p95": 0.311},
                "ttft_prompt": {"count": 3, "median": 0.612, "minimum": 0.588,
                                "maximum": 0.702, "p95": 0.690},
                "gen_tps": {"count": 2, "median": 39.8, "minimum": 39.1,
                            "maximum": 40.4, "p95": 40.3},
                "decode_tps": {"count": 2, "median": 42.1, "minimum": 41.6,
                               "maximum": 42.6, "p95": 42.5},
                "prefill": {
                    "prefill_tps": 2190.0, "overhead_s": 0.241,
                    "r_squared": 0.997, "reliable": True,
                    "points": [
                        {"target_tokens": 512, "prompt_tokens": 476, "ttft": 0.462,
                         "samples": [0.462, 0.488, 0.471], "segment_tps": None},
                        {"target_tokens": 2048, "prompt_tokens": 1988, "ttft": 1.148,
                         "samples": [1.161, 1.148, 1.203], "segment_tps": 2203.79},
                        {"target_tokens": 8192, "prompt_tokens": 8104, "ttft": 3.942,
                         "samples": [3.942, 4.011, 3.968], "segment_tps": 2188.98},
                        {"target_tokens": 16384, "prompt_tokens": 13974, "ttft": 6.621,
                         "samples": [6.702, 6.621, 6.640], "segment_tps": 2190.74},
                    ],
                },
            }},
            "reason": "", "error": "",
        },
        "prefill": {
            "status": "ok",
            "metrics": {"prefill_tps": 2190.0, "prefill_overhead_s": 0.241,
                        "prefill_r2": 0.997},
            "details": {}, "reason": "", "error": "",
        },
        "prefix_cache": {
            "status": "ok",
            "metrics": {"prefix_cache_status": "да, с 1024 ток.",
                        "prefix_cache_hit": True, "prefix_cache_gain": 3.4,
                        "prefix_cache_from_tokens": 1024},
            "details": {"points": [
                {"prompt_tokens": 1024, "cold_ttft": 0.71, "warm_ttft": 0.29,
                 "gain": 2.4},
                {"prompt_tokens": 4096, "cold_ttft": 2.12, "warm_ttft": 0.31,
                 "gain": 6.8},
            ]},
            "reason": "", "error": "",
        },
        "context_scaling": {
            "status": "ok",
            "metrics": {"context_declared": 131072, "context_verified": 65536,
                        "context_prefill_falloff": 1.0601,
                        "context_decode_falloff": 1.0513},
            "details": {
                "context_source": "/props",
                "slots": 1,
                "stopped_reason": "",
                # Падение приведено к удвоению длины, а отрезок замера
                # и отношение концов лежат рядом: одно число без них нечитаемо
                "falloff": {
                    "prefill": {"ratio": 1.0601,
                                 "raw": 1.2628,
                                 "octaves": 4.0000,
                                 "from_tokens": 4180, "to_tokens": 66880},
                    "decode": {"ratio": 1.0513,
                                "raw": 1.3505,
                                "octaves": 6.0028,
                                "from_tokens": 1043, "to_tokens": 66880},
                },
                "token_ratio": 1.0205,
                "ladder": [1024, 4096, 16384, 65536, 131072],
                "curves": [
                    {"target_tokens": 1024, "prompt_tokens": 1043, "ttft_s": 0.72,
                     "prefill_tps": None, "decode_tps": 42.0, "elapsed_s": 12.0,
                     "needle": [{"depth": 0.1, "found": True},
                                {"depth": 0.5, "found": True},
                                {"depth": 0.9, "found": True}]},
                    {"target_tokens": 4096, "prompt_tokens": 4180, "ttft_s": 1.81,
                     "prefill_tps": 2052.0, "decode_tps": 41.2, "elapsed_s": 20.0,
                     "needle": [{"depth": 0.1, "found": True},
                                {"depth": 0.5, "found": True},
                                {"depth": 0.9, "found": True}]},
                    {"target_tokens": 16384, "prompt_tokens": 16720, "ttft_s": 7.71,
                     "prefill_tps": 2091.0, "decode_tps": 38.4, "elapsed_s": 48.0,
                     "needle": [{"depth": 0.1, "found": True},
                                {"depth": 0.5, "found": True},
                                {"depth": 0.9, "found": True}]},
                    {"target_tokens": 65536, "prompt_tokens": 66880, "ttft_s": 37.9,
                     "prefill_tps": 1625.0, "decode_tps": 31.1, "elapsed_s": 190.0,
                     "needle": [{"depth": 0.1, "found": True},
                                {"depth": 0.5, "found": False},
                                {"depth": 0.9, "found": True}]},
                ],
            },
            "reason": "", "error": "",
        },
        "quality": {
            "status": "ok",
            "metrics": {"quality_score": 91.2, "quality_so": 100.0,
                        "quality_tasks": 85.0, "quality_language": 100.0,
                        "quality_repeat": 80.0},
            "details": {"blocks": [
                {"id": "so", "title": "Валидность SO", "status": "ok",
                 "passed": 8, "total": 8, "share": 100.0, "reason": "",
                 "cases": []},
                {"id": "tasks", "title": "Задачи с ответом", "status": "ok",
                 "passed": 17, "total": 20, "share": 85.0, "reason": "",
                 "cases": [{"case_id": "math-3", "category": "арифметика",
                            "repeat": 1, "passed": False,
                            "answer": "42 & <b>", "reason": "ожидалось 41"}]},
            ]},
            "reason": "", "error": "",
        },
        "agent_trajectory": {
            "status": "ok",
            "metrics": {"agent_tool_accuracy": 91.7, "agent_cache_reuse": 88.0,
                        "agent_ttft_growth": 0.6, "agent_turn_median": 2.4},
            "details": {"steps": [
                {"index": 1, "expected_tool": "read_file", "called_tool": "read_file",
                 "passed": True, "ttft": 0.9, "turn_s": 2.1, "prompt_tokens": 1200,
                 "cached_tokens": 0, "cache_share": 0.0},
                {"index": 2, "expected_tool": "grep", "called_tool": "grep",
                 "passed": True, "ttft": 0.5, "turn_s": 2.2, "prompt_tokens": 2400,
                 "cached_tokens": 1100, "cache_share": 0.46},
                {"index": 3, "expected_tool": "write_file", "called_tool": "read_file",
                 "passed": False, "ttft": 0.6, "turn_s": 2.6, "prompt_tokens": 4100,
                 "cached_tokens": 3600, "cache_share": 0.88},
            ]},
            "reason": "", "error": "",
        },
    },
}


# Второй прогон: другая машина, другой движок, другая модель. Числа
# противоположны по смыслу нарочно — на нём быстрее приходит первый токен
# и выше суммарная пропускная, но медленнее генерация одного ответа.
# Сводный отчёт обязан выбрать победителя в обе стороны, а не по одному
# правилу «больше — лучше»
SAMPLE_B = {
    "run_id": "20260817-141200",
    "methodology_version": 2,
    "measure_mode": "local",
    "started_at": "2026-08-17T14:12:00",
    "finished_at": "2026-08-17T14:39:40",
    "target": {
        "inference": "vLLM",
        "model": "llama3-70b-awq",
        "quantization": "AWQ",
        "base_url": "http://10.10.1.40:8000/v1",
        "launch_args": "--tensor-parallel-size 2 --max-model-len 32768",
        "inference_version": "0.6.3",
        "parallel": 8,
        "gpu_models": ["NVIDIA A100 80GB"],
        "gpu_count": 2,
        # Происхождение полей шапки: часть движок назвал сам, часть набрана
        # руками. Оба вида нужны нарочно — колонка «Откуда» с одними
        # «замерами» не показала бы, что она вообще различает источники
        "sources": {
            "model": "engine",
            "quantization": "engine",
            "inference_version": "engine",
            "launch_args": "user",
            "gpu_models": "user",
        },
    },
    "determinism": {"seed": 20250815, "guaranteed": True, "notes": []},
    "environment": {
        "hostname": "gpu-02",
        "os": "Ubuntu 22.04",
        "driver_version": "550.90.07",
        "engine_command": "python -m vllm.entrypoints.openai.api_server",
        "engine_context_limit": 32768,
        "engine_slots": 8,
        "gpus": [
            {"index": 0, "name": "NVIDIA A100 80GB",
             "full_name": "NVIDIA A100 80GB PCIe",
             "memory_total_mb": 81920, "power_limit_w": 300,
             "link": {"observed_gen": 4, "observed_width": 16}},
            {"index": 1, "name": "NVIDIA A100 80GB",
             "full_name": "NVIDIA A100 80GB PCIe",
             "memory_total_mb": 81920, "power_limit_w": 300,
             "link": {"observed_gen": 4, "observed_width": 16}},
        ],
        "hardware": {
            "board": {"vendor": "Supermicro", "name": "H12SSL-i"},
            "cpu": {"model": "Intel Xeon Gold 6338", "cores": 32, "threads": 64},
            "memory": {"total_mb": 524288, "kind": "DDR4",
                       "timings": "3200 CL22-22-22-52",
                       "timings_source": "JEDEC"},
        },
        "environment_mismatch": [],
        "notes": [],
    },
    "errors": [],
    "tests": {
        "seq_no_so": {"status": "ok", "metrics": {"seq_no_so": 28.4},
                      "details": {}, "reason": "", "error": ""},
        "seq_so": {"status": "ok", "metrics": {"seq_so": 26.9},
                   "details": {}, "reason": "", "error": ""},
        "par_no_so": {"status": "ok", "metrics": {"par_no_so": 18.1},
                      "details": {}, "reason": "", "error": ""},
        "par_so": {"status": "ok", "metrics": {"par_so": 17.0},
                   "details": {}, "reason": "", "error": ""},
        "throughput": {"status": "ok",
                       "metrics": {"throughput_no_so": 210.5,
                                   "throughput_so": 190.2},
                       "details": {}, "reason": "", "error": ""},
        "latency": {
            "status": "ok",
            # Первый токен приходит быстрее, чем у первого образца, а сама
            # генерация идёт медленнее: так и выглядит крупная модель на
            # быстром сервере
            "metrics": {"ttft_short": 0.196, "ttft_prompt": 0.441,
                        "gen_tps": 27.9, "decode_tps": 29.3},
            "details": {"stats": {
                "ttft_short": {"count": 3, "median": 0.196, "minimum": 0.181,
                               "maximum": 0.229, "p95": 0.224},
                "ttft_prompt": {"count": 3, "median": 0.441, "minimum": 0.402,
                                "maximum": 0.498, "p95": 0.491},
                "gen_tps": {"count": 2, "median": 27.9, "minimum": 27.2,
                            "maximum": 28.3, "p95": 28.2},
                "decode_tps": {"count": 2, "median": 29.3, "minimum": 28.8,
                               "maximum": 29.9, "p95": 29.8},
                "prefill": {
                    "prefill_tps": 3480.0, "overhead_s": 0.118,
                    "r_squared": 0.999, "reliable": True,
                    "points": [
                        {"target_tokens": 512, "prompt_tokens": 481, "ttft": 0.256,
                         "samples": [0.256, 0.271], "segment_tps": None},
                        {"target_tokens": 2048, "prompt_tokens": 1994, "ttft": 0.691,
                         "samples": [0.702, 0.691], "segment_tps": 3478.16},
                        # Ступень, куда движок всё же переиспользовал KV:
                        # колонка кэша в таблице обязана её пометить
                        {"target_tokens": 8192, "prompt_tokens": 8117, "ttft": 2.451,
                         "samples": [2.451, 2.488], "segment_tps": 3479.0,
                         "cached_tokens": 128},
                        {"target_tokens": 16384, "prompt_tokens": 14002, "ttft": 4.142,
                         "samples": [4.142, 4.201], "segment_tps": 3480.78},
                    ],
                },
            }},
            "reason": "", "error": "",
        },
        "prefill": {
            "status": "ok",
            "metrics": {"prefill_tps": 3480.0, "prefill_overhead_s": 0.118,
                        "prefill_r2": 0.999},
            "details": {}, "reason": "", "error": "",
        },
        "prefix_cache": {
            "status": "ok",
            "metrics": {"prefix_cache_status": "нет", "prefix_cache_hit": False,
                        "prefix_cache_gain": 1.1,
                        "prefix_cache_from_tokens": 0},
            "details": {"points": [
                {"prompt_tokens": 1024, "cold_ttft": 0.44, "warm_ttft": 0.41,
                 "gain": 1.1},
                {"prompt_tokens": 4096, "cold_ttft": 1.29, "warm_ttft": 1.18,
                 "gain": 1.1},
            ]},
            "reason": "", "error": "",
        },
        # Дыры нарочные: лестницы контекста и исправности сборки в этом
        # прогоне нет вовсе. Сводный отчёт обязан пережить и колонку без
        # значения, и график, который есть только у одного прогона
        "agent_trajectory": {
            "status": "ok",
            "metrics": {"agent_tool_accuracy": 100.0, "agent_cache_reuse": None,
                        "agent_ttft_growth": 1.9, "agent_turn_median": 3.1},
            "details": {"steps": [
                {"index": 1, "expected_tool": "read_file", "called_tool": "read_file",
                 "passed": True, "ttft": 0.4, "turn_s": 2.8, "prompt_tokens": 1180,
                 "cached_tokens": 0, "cache_share": None},
                {"index": 2, "expected_tool": "grep", "called_tool": "grep",
                 "passed": True, "ttft": 0.6, "turn_s": 3.1, "prompt_tokens": 2380,
                 "cached_tokens": 0, "cache_share": None},
                {"index": 3, "expected_tool": "write_file", "called_tool": "write_file",
                 "passed": True, "ttft": 0.76, "turn_s": 3.4, "prompt_tokens": 4060,
                 "cached_tokens": 0, "cache_share": None},
            ]},
            "reason": "", "error": "",
        },
    },
}
