"""
Достаёт из CHANGELOG.md раздел одной версии — телом релиза на GitHub.

Использование:
    python scripts/extract_changelog.py 0.4.0 [CHANGELOG.md]

Печатает содержимое раздела `## [0.4.0] — ...` без самого заголовка.
Если раздела нет, выходит с кодом 1: релиз без описания выпускать незачем.
"""

import re
import sys
from pathlib import Path


def extract(changelog: str, version: str) -> str:
    # Заголовок версии: "## [0.4.0] — 2026-07-29", тире может быть любым.
    start = re.search(rf"^## \[{re.escape(version)}\].*$", changelog, re.MULTILINE)
    if not start:
        raise SystemExit(f"В CHANGELOG.md нет раздела для версии {version}")

    tail = changelog[start.end():]
    # Раздел кончается следующим заголовком версии или списком ссылок в конце.
    end = re.search(r"^## \[|^\[Unreleased\]:", tail, re.MULTILINE)
    body = tail[:end.start()] if end else tail
    return body.strip()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Укажите версию: python scripts/extract_changelog.py 0.4.0")

    version = sys.argv[1].lstrip("v")
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("CHANGELOG.md")

    body = extract(path.read_text(encoding="utf-8"), version)
    if not body:
        raise SystemExit(f"Раздел {version} в CHANGELOG.md пустой")

    # На Windows stdout по умолчанию в кодировке локали — русский текст релиза
    # там превращается в мусор или падает с UnicodeEncodeError.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(body + "\n")


if __name__ == "__main__":
    main()
