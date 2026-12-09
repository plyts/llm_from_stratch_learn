"""Vérifie les fils X de publications/ : chaque message ≤ 280 caractères (comptage X approché :
un emoji compte 2, une URL compte 23) et aucune trace de secret ou de chemin personnel."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = re.compile(r"https?://\S+")
INTERDITS = re.compile(r"/home/|/tmp/|C:\\\\Users|ghp_|api[_-]?key|■", re.I)


def x_len(text: str) -> int:
    text = URL.sub("x" * 23, text)
    return sum(2 if ord(ch) > 0xFFFF else 1 for ch in text)


def posts(path: Path) -> list[str]:
    body = re.sub(r"<!--.*?-->", "", path.read_text(encoding="utf-8"), flags=re.S)
    return [p.strip() for p in re.split(r"^\d+/\d+\s*$", body, flags=re.M) if p.strip()]


def problems() -> list[str]:
    out = []
    for f in sorted((ROOT / "publications").rglob("*.md")):
        text = f.read_text(encoding="utf-8")
        if INTERDITS.search(text):
            out.append(f"{f.name} : motif interdit")
        if "fil" in f.name or "thread" in f.name:
            for i, p in enumerate(posts(f), 1):
                if x_len(p) > 280:
                    out.append(f"{f.name} message {i} : {x_len(p)} > 280")
    return out


if __name__ == "__main__":
    pb = problems()
    for f in sorted((ROOT / "publications").rglob("*fil*.md")) + sorted(
        (ROOT / "publications").rglob("*thread*.md")
    ):
        print(f.relative_to(ROOT), [x_len(p) for p in posts(f)])
    print("\n".join(pb) or "publications : OK")
    sys.exit(1 if pb else 0)
