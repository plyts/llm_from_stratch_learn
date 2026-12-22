"""Génère guides/assets/{parcours,gates-data}.js et guides/assets/locked/<bloc>.js depuis
python/portelib et locked/.

Ces fichiers ne contiennent que des données publiques : plan, hachages salés des clés, liste des
blocs scellés, blocs chiffrés. Un fichier par bloc chiffré, chargé à la demande par app.js : un
nouveau bloc ajoute un fichier sans réécrire les autres (l'historique git ne grossit que de ce
bloc, et la page d'accueil ne charge plus tous les blocs). `--check` échoue si les fichiers
commités ne sont pas à jour, ou si un fichier de bloc est en trop.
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
from portelib.pagebuild import capture_reader, inline_assets, inline_captures  # noqa: E402

ASSETS = ROOT / "guides" / "assets"
LOCKED_JS = ASSETS / "locked"
OBSOLETE = [ASSETS / "locked-data.js"]  # ancien fichier unique (tous les blocs), remplacé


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
    out = {
        ASSETS / "parcours.js": head
        + "window.PARCOURS = "
        + json.dumps(parcours.as_js_data(), ensure_ascii=False, indent=1)
        + ";\n",
        ASSETS / "gates-data.js": head
        + "window.GATES = "
        + json.dumps(gates, indent=1)
        + ";\nwindow.SEALED_BLOCKS = "
        + json.dumps(sorted(blocks))
        + ";\n",
    }
    for bid, rec in blocks.items():
        out[LOCKED_JS / f"{bid}.js"] = (
            head
            + "(window.LOCKED_BLOCKS = window.LOCKED_BLOCKS || {})["
            + json.dumps(bid)
            + "] = "
            + json.dumps(rec)
            + ";\n"
        )
    return out


EMBED_RE = re.compile(r'(<textarea [^>]*data-embed="([^"]+)"[^>]*>)(.*?)(</textarea>)', re.S)


def render_embeds(assets: dict[Path, str]) -> dict[Path, str]:
    """Insère les compagnons dans les <textarea data-embed=...>, puis intègre CSS, JS et captures
    (page autonome : elle s'affiche complète même ouverte seule)."""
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
        new, missing = inline_captures(inline_assets(new, ASSETS, override), capture_reader(ROOT))
        if missing:
            raise SystemExit(f"{page.name} : captures introuvables {missing}")
        out[page] = new
    return out


def main() -> int:
    check = "--check" in sys.argv
    stale = []
    assets = render()
    extra = [p for p in OBSOLETE if p.exists()]
    extra += [p for p in sorted(LOCKED_JS.glob("*.js")) if p not in assets]
    for path, content in {**assets, **render_embeds(assets)}.items():
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                stale.append(path.name)
        elif not path.exists() or path.read_text(encoding="utf-8") != content:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            print("écrit", path.relative_to(ROOT))
    for path in extra:
        if check:
            stale.append(f"{path.name} (en trop)")
        else:
            path.unlink()
            print("retiré", path.relative_to(ROOT))
    if stale:
        print("fichiers non à jour :", ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
