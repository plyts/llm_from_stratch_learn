"""Capture de terminal réelle : exécute une commande, enregistre la sortie brute et une image.

    uv run python scripts/capture.py CAP-000 "uv run python scripts/check_env.py" \
        --titre "Environnement de l'IA (cloud CPU)"

Écrit captures/raw/<ID>.txt (sortie exacte + en-tête), captures/<ID>.png (rendu
navigateur sans tête) et met à jour captures/inventaire.json + INVENTAIRE.md.
Aucune sortie n'est modifiée ; un code de retour non nul est conservé et signalé.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import html
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAP = ROOT / "captures"
RAW = CAP / "raw"
INV_JSON = CAP / "inventaire.json"


def machine_ia() -> str:
    cpu = platform.processor() or "CPU"
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    mem = 0.0
    if Path("/proc/meminfo").exists():
        mem = int(Path("/proc/meminfo").read_text().split()[1]) / 1024**2
    return f"IA — cloud Linux CPU ({cpu}, {os.cpu_count()} vCPU, {mem:.1f} Gio RAM)"


def update_inventory(entry: dict) -> None:
    inv = json.loads(INV_JSON.read_text(encoding="utf-8")) if INV_JSON.exists() else []
    inv = [e for e in inv if e["id"] != entry["id"]] + [entry]
    inv.sort(key=lambda e: e["id"])
    INV_JSON.write_text(json.dumps(inv, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Inventaire des captures",
        "",
        "Généré par `scripts/capture.py` depuis `inventaire.json`. Aucune capture fabriquée :",
        "chaque terminal est la sortie exacte d'une commande ; chaque interface est un rendu réel",
        "du navigateur sans tête. Les captures de l'élève vont dans `user/`.",
        "",
        "| ID | Fichier(s) | Date (UTC) | Machine | Commande | Statut de preuve | Origine |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in inv:
        files = " ".join(f"`{f}`" for f in e["fichiers"])
        lines.append(
            f"| {e['id']} | {files} | {e['date']} | {e['machine']} | `{e['commande']}` | {e['statut']} | {e['origine']} |"
        )
    (CAP / "INVENTAIRE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_png(cap_id: str, titre: str, header: str, body: str, rc: int) -> Path:
    page = RAW / f"{cap_id}.html"
    color = "#5eead4" if rc == 0 else "#fca5a5"
    page.write_text(
        f"""<!doctype html><meta charset="utf-8"><style>
body{{margin:0;background:#0b1120;font:13px/1.45 ui-monospace,Consolas,monospace;color:#e2e8f0}}
.w{{padding:14px 18px;display:inline-block;min-width:860px}}
.t{{color:#93c5fd;font-weight:700;margin-bottom:6px;font-family:system-ui,sans-serif}}
.h{{color:#94a3b8;white-space:pre-wrap}} pre{{margin:8px 0 0;white-space:pre-wrap}}
.rc{{color:{color};margin-top:6px}}</style><div class="w"><div class="t">{html.escape(cap_id)} — {html.escape(titre)}</div>
<div class="h">{html.escape(header)}</div><pre>{html.escape(body)}</pre><div class="rc">code de retour : {rc}</div></div>""",
        encoding="utf-8",
    )
    png = CAP / f"{cap_id}.png"
    subprocess.run(
        ["node", str(ROOT / "scripts" / "shot.mjs"), str(page), str(png), ".w"], check=True
    )
    page.unlink()
    return png


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("id")
    ap.add_argument("commande")
    ap.add_argument("--titre", default="")
    ap.add_argument(
        "--statut", default=None, help="statut de preuve (défaut : selon le code de retour)"
    )
    args = ap.parse_args()
    env = dict(os.environ, PORTE_MASQUER="1", UV_SYSTEM_CERTS=os.environ.get("UV_NATIVE_TLS", "1"))
    env.pop("UV_NATIVE_TLS", None)
    proc = subprocess.run(
        args.commande, shell=True, cwd=ROOT, capture_output=True, text=True, env=env, check=False
    )
    body = proc.stdout + (("\n[stderr]\n" + proc.stderr) if proc.stderr.strip() else "")
    date = _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%d %H:%M")
    machine = machine_ia()
    header = f"$ {args.commande}\n# date {date} UTC | {machine}"
    RAW.mkdir(parents=True, exist_ok=True)
    txt = RAW / f"{args.id}.txt"
    txt.write_text(
        header + "\n" + body + f"\n# code de retour : {proc.returncode}\n", encoding="utf-8"
    )
    png = render_png(args.id, args.titre, header, body, proc.returncode)
    statut = args.statut or (
        "EXÉCUTÉ ET VÉRIFIÉ" if proc.returncode == 0 else "EXÉCUTÉ AVEC ANOMALIE"
    )
    update_inventory(
        {
            "id": args.id,
            "fichiers": [str(txt.relative_to(CAP)), str(png.relative_to(CAP))],
            "date": date,
            "machine": machine,
            "commande": args.commande,
            "statut": statut,
            "origine": "IA",
        }
    )
    print(f"{args.id}: rc={proc.returncode} -> {txt.relative_to(ROOT)}, {png.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
