"""Prépare et scelle un bloc : build/blocks/<BLOC>/ -> locked/<BLOC>.enc.json.

    uv run python scripts/seal_block.py I-2

1. insère les compagnons dans les <textarea data-embed> du guide ;
2. vérifie que le guide et le squelette existent et que le squelette s'importe ;
3. scelle avec la clé de la porte précédente (reconstituée en mémoire, jamais affichée) ;
4. régénère les données du guide (guides/assets/*.js).
Les sources en clair restent dans build/ (ignoré par git).
"""

from __future__ import annotations

import html
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from portelib import core  # noqa: E402
from portelib.pagebuild import inline_assets  # noqa: E402

EMBED_RE = re.compile(r'(<textarea [^>]*data-embed="([^"]+)"[^>]*>)(.*?)(</textarea>)', re.S)


def main() -> int:
    bloc = sys.argv[1]
    src = core.BLOCK_SRC / bloc
    guide = src / "guides" / f"{bloc}.html"
    if not guide.exists():
        print(f"guide absent : {guide}")
        return 1
    text = guide.read_text(encoding="utf-8")

    def embed(m):
        rel = m.group(2)
        p = src / rel if (src / rel).exists() else ROOT / rel
        return m.group(1) + html.escape(p.read_text(encoding="utf-8")) + m.group(4)

    page = inline_assets(EMBED_RE.sub(embed, text), ROOT / "guides" / "assets")
    guide.write_text(page, encoding="utf-8")
    # Captures publiques citées par le guide : jointes au bloc pour que l'aperçu soit complet.
    for rel in sorted(set(re.findall(r'(?:src|href)="\.\./(captures/[^"]+)"', page))):
        if (ROOT / rel).exists() and not (src / rel).exists():
            (src / rel).parent.mkdir(parents=True, exist_ok=True)
            (src / rel).write_bytes((ROOT / rel).read_bytes())
    for sk in (src / "exercises" / bloc).glob("*.py"):
        spec = importlib.util.spec_from_file_location("squelette", sk)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))  # doit s'importer
    prev = [g for g, n in core.NEXT_BLOCK.items() if n == bloc][0]
    out = core.seal_block(bloc, prev, src=src)
    print(f"bloc {bloc} scellé avec la clé de {prev} : {out.relative_to(ROOT)}")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_guides_data.py")], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
