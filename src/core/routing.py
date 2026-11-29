"""Размеченные диалоги и промпты для теста выбора ветки."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


DATA_DIR = Path(__file__).with_name("routing_data")
DEFAULT_DATASET = DATA_DIR / "dialogs.jsonl"
PRESETS = ("frida", "jev")
STRATEGIES = ("full", "last_n", "user_only", "current_only")


def load_prompt(preset: str, path: Path | None = None) -> dict:
    if preset not in PRESETS:
        raise ValueError(f"Неизвестный формат промпта: {preset}")
    return json.loads((path or DATA_DIR / f"{preset}.json").read_text(encoding="utf-8-sig"))


def validate_prompt(prompt: dict) -> None:
    if not isinstance(prompt, dict):
        raise ValueError("Промпт должен быть JSON-объектом")
    instructions = prompt.get("instructions")
    criteria = prompt.get("criteria")
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("Введите инструкцию для выбора ветки")
    if not isinstance(criteria, dict) or len(criteria) < 2:
        raise ValueError("Укажите в criteria как минимум две ветки")
    for key, description in criteria.items():
        if not key.strip() or not isinstance(description, (str, dict)) or not description:
            raise ValueError(f"Укажите имя и описание ветки {key!r}")


@dataclass
class Case:
    id: str
    message: str
    history: list[dict]
    expected: str
    drift: bool | None


def load_cases(path: Path, criteria: dict) -> tuple[list[Case], str]:
    raw = path.read_bytes()
    cases = []
    ids = set()
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            data = item["input"]
            case = Case(item["id"], data["current_message"], data["history"],
                        item["expected_output"], item.get("metadata", {}).get("drift"))
            if not isinstance(case.id, str) or not case.id.strip() or case.id in ids:
                raise ValueError("пустой или повторяющийся id")
            if case.expected not in criteria:
                raise ValueError(f"нет ветки {case.expected!r} в промпте")
            if not isinstance(case.message, str) or not case.message.strip():
                raise ValueError("пустое сообщение current_message")
            if not isinstance(case.history, list) or not all(
                isinstance(m, dict) and m.get("role") in ("user", "assistant")
                and isinstance(m.get("content"), str) for m in case.history
            ):
                raise ValueError("история должна содержать реплики user/assistant с полем content")
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path.name}, строка {number}: {exc}") from exc
        ids.add(case.id)
        cases.append(case)
    if not cases:
        raise ValueError(f"Пустой датасет: {path}")
    return cases, hashlib.sha256(raw).hexdigest()


def route_request(case: Case, prompt: dict, preset: str, strategy: str, last_n: int) -> dict:
    history = case.history
    if strategy == "last_n":
        history = history[-last_n:]
    elif strategy == "user_only":
        history = [m for m in history if m["role"] == "user"]
    elif strategy == "current_only":
        history = []

    if preset == "jev":
        state = {"current_message": case.message}
        if history:
            state["history"] = [
                {"speaker": "customer" if m["role"] == "user" else "operator", "text": m["content"]}
                for m in history
            ]
    else:
        lines = [f"Текущее сообщение клиента: {case.message}", ""]
        if history:
            lines.append("Предыдущие реплики диалога (от последней к первой):")
            for msg in reversed(history):
                role = "Клиент" if msg["role"] == "user" else "Оператор"
                lines.append(f"{role}: {msg['content']}")
        state = "\n".join(lines)
    return {"state": state, "questions": {"route": {
        "type": "choice", "instructions": prompt["instructions"], "criteria": prompt["criteria"],
    }}}
