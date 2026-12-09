"""Génère guides/assets/{parcours,gates-data,locked-data}.js depuis python/portelib et locked/.

Ces fichiers ne contiennent que des données publiques : plan, hachages salés des clés,
blocs chiffrés. `--check` échoue si les fichiers commités ne sont pas à jour.
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from portelib import core, parcours  # noqa: E402
from portelib.pagebuild import inline_assets  # noqa: E402

ASSETS = ROOT / "guides" / "assets"


def render() -> dict[Path, str]:
    gates = {}
    for gid in core.REGISTRY:
        if core.gate_path(gid).exists():
            g = core.load_gate(gid)
            gates[gid] = {"bloc_suivant": g["bloc_suivant"], "cle": g["cle"]}
    blocks = {}
    for p in sorted(core.LOCKED.glob("*.enc.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        blocks[rec["bloc"]] = rec
    head = "/* Fichier généré par scripts/build_guides_data.py — ne pas éditer. */\n"
    return {
        ASSETS / "parcours.js": head
        + "window.PARCOURS = "
        + json.dumps(parcours.as_js_data(), ensure_ascii=False, indent=1)
        + ";\n",
        ASSETS / "gates-data.js": head + "window.GATES = " + json.dumps(gates, indent=1) + ";\n",
        ASSETS / "locked-data.js": head + "window.LOCKED_BLOCKS = " + json.dumps(blocks) + ";\n",
    }


EMBED_RE = re.compile(r'(<textarea [^>]*data-embed="([^"]+)"[^>]*>)(.*?)(</textarea>)', re.S)


def render_embeds(assets: dict[Path, str]) -> dict[Path, str]:
    """Insère les compagnons dans les <textarea data-embed=...>, puis intègre CSS et JS (page autonome)."""
    override = {p.name: c for p, c in assets.items()}
    out = {}
    for page in sorted((ROOT / "guides").glob("*.html")):
        src = page.read_text(encoding="utf-8")
        new = EMBED_RE.sub(
            lambda m: (
                m.group(1)
                + html.escape((ROOT / m.group(2)).read_text(encoding="utf-8"))
                + m.group(4)
            ),
            src,
        )
        out[page] = inline_assets(new, ASSETS, override)
    return out


def main() -> int:
    check = "--check" in sys.argv
    stale = []
    assets = render()
    for path, content in {**assets, **render_embeds(assets)}.items():
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                stale.append(path.name)
        else:
            path.write_text(content, encoding="utf-8")
            print("écrit", path.relative_to(ROOT))
    if stale:
        print("fichiers non à jour :", ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
