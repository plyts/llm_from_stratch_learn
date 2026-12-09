"""Courbes train/val d'un historique CSV -> fragment HTML autonome (SVG + infobulle + tableau).

    uv run python scripts/courbe_svg.py benchmarks/results/s2_1_pretrain_cpu_cpu.csv sortie.html \
        --titre "..." --ref 10.8249 --ref-label "ln V"

Hors ligne, sans dépendance. Deux séries (slots 1 et 2 de la palette de référence, validée en clair
et en sombre) ; libellés directs en fin de courbe + légende + tableau (relief du contraste).
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path

W, H = 720, 360
ML, MR, MT, MB = 56, 120, 20, 44  # marges : gauche (axe y), droite (libellés), haut, bas (axe x)


def fr(x: float, nd: int = 2) -> str:
    return f"{x:,.{nd}f}".replace(",", " ").replace(".", ",")


def nice_step(span: float, n: int = 5) -> float:
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def build(rows: list[dict], titre: str, ref: float | None, ref_label: str, uid: str) -> str:
    xs = [int(r["tokens_seen"]) for r in rows]
    tr = [float(r["train_loss"]) for r in rows]
    va = [float(r["val_loss"]) for r in rows]
    xmax = max(xs)
    ytop = max(tr + va + ([ref] if ref else []))
    ystep = nice_step(ytop)
    ymax = math.ceil(ytop / ystep) * ystep
    xstep = nice_step(xmax)
    pw, ph = W - ML - MR, H - MT - MB

    def px(x):
        return ML + pw * x / xmax

    def py(y):
        return MT + ph * (1 - y / ymax)

    parts = []
    # grille et axe y
    y = 0.0
    while y <= ymax + 1e-9:
        parts.append(
            f'<line class="grid" x1="{ML}" x2="{ML + pw}" y1="{py(y):.1f}" y2="{py(y):.1f}"/>'
        )
        parts.append(
            f'<text class="tick" x="{ML - 8}" y="{py(y) + 4:.1f}" text-anchor="end">{fr(y, 0)}</text>'
        )
        y += ystep
    x = 0.0
    while x <= xmax + 1e-9:
        parts.append(
            f'<text class="tick" x="{px(x):.1f}" y="{MT + ph + 18}" text-anchor="middle">'
            f"{fr(x / 1000, 0)} k</text>"
        )
        x += xstep
    parts.append(f'<line class="axis" x1="{ML}" x2="{ML + pw}" y1="{py(0):.1f}" y2="{py(0):.1f}"/>')
    parts.append(
        f'<text class="axis-title" x="{ML + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">'
        "tokens d'entraînement vus</text>"
    )
    parts.append(
        f'<text class="axis-title" x="14" y="{MT + ph / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 14 {MT + ph / 2:.1f})">perte (entropie croisée)</text>'
    )
    if ref:
        parts.append(
            f'<line class="ref" x1="{ML}" x2="{ML + pw}" y1="{py(ref):.1f}" y2="{py(ref):.1f}"/>'
        )
        parts.append(
            f'<text class="tick" x="{ML + pw - 4}" y="{py(ref) - 6:.1f}" text-anchor="end">'
            f"{html.escape(ref_label)} = {fr(ref)}</text>"
        )
    for cls, ys in (("s1", tr), ("s2", va)):
        pts = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(xs, ys, strict=True))
        parts.append(f'<polyline class="line {cls}" points="{pts}"/>')
    # libellés directs en fin de courbe, écartés avec un trait de rappel s'ils se touchent
    ends = [("train", tr[-1], "s1"), ("val", va[-1], "s2")]
    ys_lab = [py(v) for _, v, _ in ends]
    if abs(ys_lab[0] - ys_lab[1]) < 18:
        mid = (ys_lab[0] + ys_lab[1]) / 2
        up = 0 if ys_lab[0] < ys_lab[1] else 1
        ys_lab[up], ys_lab[1 - up] = mid - 10, mid + 10
    for (name, v, cls), yl in zip(ends, ys_lab, strict=True):
        x0, y0 = px(xmax), py(v)
        parts.append(
            f'<line class="leader" x1="{x0 + 3:.1f}" y1="{y0:.1f}" x2="{x0 + 12:.1f}" y2="{yl:.1f}"/>'
        )
        parts.append(
            f'<line class="line {cls}" x1="{x0 + 14:.1f}" x2="{x0 + 26:.1f}" y1="{yl:.1f}" y2="{yl:.1f}"/>'
        )
        parts.append(
            f'<text class="label" x="{x0 + 30:.1f}" y="{yl + 4:.1f}">{name} {fr(v)}</text>'
        )
    parts.append(
        f'<line class="cross" id="{uid}-cross" x1="0" x2="0" y1="{MT}" y2="{MT + ph}" visibility="hidden"/>'
    )
    parts.append(f'<circle class="dot s1" id="{uid}-d1" r="4" visibility="hidden"/>')
    parts.append(f'<circle class="dot s2" id="{uid}-d2" r="4" visibility="hidden"/>')
    parts.append(
        f'<rect class="hit" id="{uid}-hit" x="{ML}" y="{MT}" width="{pw}" height="{ph}" fill="transparent"/>'
    )
    data = [
        {"step": int(r["step"]), "tok": a, "tr": b, "va": c, "x": round(px(a), 1)}
        for r, a, b, c in zip(rows, xs, tr, va, strict=True)
    ]
    data_y = {"y1": [round(py(b), 1) for b in tr], "y2": [round(py(c), 1) for c in va]}
    table = "".join(
        f"<tr><td>{d['step']}</td><td>{fr(d['tok'], 0)}</td><td>{fr(d['tr'], 3)}</td>"
        f"<td>{fr(d['va'], 3)}</td></tr>"
        for d in data
    )
    desc = (
        f"Perte d'entraînement et de validation selon les tokens vus. Fin : train {fr(tr[-1])}, "
        f"val {fr(va[-1])} ; minimum de val {fr(min(va))} après {fr(xs[va.index(min(va))], 0)} tokens."
    )
    return f"""<figure class="viz-root" id="{uid}">
<style>
#{uid} {{ --surface-1:#ffffff; --text-primary:#0f172a; --text-secondary:#475569; --grid:#e2e8f0;
  --series-1:#257de0; --series-2:#f47230; margin:1rem 0; position:relative; }}
:root[data-theme="dark"] #{uid} {{ --surface-1:#0b1120; --text-primary:#e5e7eb; --text-secondary:#94a3b8;
  --grid:#1e293b; --series-1:#338ced; --series-2:#e76624; }}
#{uid} svg {{ width:100%; height:auto; display:block; background:var(--surface-1); border-radius:10px; }}
#{uid} svg:focus-visible {{ outline:3px solid var(--sc-500, #eab308); outline-offset:2px; }}
#{uid} .grid {{ stroke:var(--grid); stroke-width:1; }}
#{uid} .axis {{ stroke:var(--text-secondary); stroke-width:1; }}
#{uid} .ref {{ stroke:var(--text-secondary); stroke-width:1; opacity:.6; }}
#{uid} .tick, #{uid} .axis-title {{ fill:var(--text-secondary); font-size:12px; }}
#{uid} .label {{ fill:var(--text-primary); font-size:13px; font-weight:600; }}
#{uid} .line {{ fill:none; stroke-width:2; stroke-linejoin:round; stroke-linecap:round; }}
#{uid} .s1 {{ stroke:var(--series-1); }} #{uid} .s2 {{ stroke:var(--series-2); }}
#{uid} .dot.s1 {{ fill:var(--series-1); }} #{uid} .dot.s2 {{ fill:var(--series-2); }}
#{uid} .dot {{ stroke:var(--surface-1); stroke-width:2; }}
#{uid} .leader {{ stroke:var(--text-secondary); stroke-width:1; }}
#{uid} .cross {{ stroke:var(--text-secondary); stroke-width:1; }}
#{uid} .legend {{ display:flex; gap:1rem; font-size:.85rem; color:var(--text-primary); margin:.3rem 0; }}
#{uid} .key {{ display:inline-block; width:14px; height:0; border-top:2px solid; vertical-align:middle; margin-right:.3rem; }}
#{uid} .tip {{ position:absolute; pointer-events:none; background:var(--surface-1); color:var(--text-primary);
  border:1px solid var(--grid); border-radius:8px; padding:.35rem .55rem; font-size:.8rem; line-height:1.35;
  box-shadow:0 2px 8px rgba(0,0,0,.15); white-space:nowrap; }}
#{uid} .tip strong {{ font-variant-numeric:tabular-nums; }}
#{uid} .tip .k {{ color:var(--text-secondary); }}
</style>
<div class="legend" aria-hidden="true"><span><span class="key" style="border-color:var(--series-1)"></span>train</span>
<span><span class="key" style="border-color:var(--series-2)"></span>validation</span></div>
<svg viewBox="0 0 {W} {H}" role="img" tabindex="0" aria-labelledby="{uid}-t {uid}-d">
<title id="{uid}-t">{html.escape(titre)}</title><desc id="{uid}-d">{html.escape(desc)}</desc>
{"".join(parts)}
</svg>
<div class="tip" id="{uid}-tip" hidden></div>
<figcaption>{html.escape(titre)} — survole ou utilise les flèches du clavier ; valeurs exactes dans le tableau.</figcaption>
<details class="fold"><summary>Tableau des valeurs</summary><div class="fold-body">
<table><thead><tr><th>pas</th><th>tokens vus</th><th>perte train</th><th>perte val</th></tr></thead>
<tbody>{table}</tbody></table></div></details>
<script>
(function () {{
  var D = {json.dumps(data)}, Y = {json.dumps(data_y)};
  var root = document.getElementById("{uid}"), svg = root.querySelector("svg");
  var hit = document.getElementById("{uid}-hit"), tip = document.getElementById("{uid}-tip");
  var cross = document.getElementById("{uid}-cross"), d1 = document.getElementById("{uid}-d1"), d2 = document.getElementById("{uid}-d2");
  var cur = -1;
  function f(x, n) {{ return x.toFixed(n).replace(".", ","); }}
  function row(key, val, name) {{
    var div = document.createElement("div");
    if (key) {{ var k = document.createElement("span"); k.className = "key"; k.style.borderColor = key; div.appendChild(k); }}
    var s = document.createElement("strong"); s.textContent = val; div.appendChild(s);
    var n = document.createElement("span"); n.className = "k"; n.textContent = " " + name; div.appendChild(n);
    return div;
  }}
  function show(i) {{
    cur = i; var d = D[i];
    cross.setAttribute("x1", d.x); cross.setAttribute("x2", d.x); cross.setAttribute("visibility", "visible");
    d1.setAttribute("cx", d.x); d1.setAttribute("cy", Y.y1[i]); d1.setAttribute("visibility", "visible");
    d2.setAttribute("cx", d.x); d2.setAttribute("cy", Y.y2[i]); d2.setAttribute("visibility", "visible");
    var cs = getComputedStyle(root);
    tip.replaceChildren(row(null, "pas " + d.step, "· " + d.tok.toLocaleString("fr-FR") + " tokens"),
      row(cs.getPropertyValue("--series-1"), f(d.tr, 3), "train"),
      row(cs.getPropertyValue("--series-2"), f(d.va, 3), "validation"));
    tip.hidden = false;
    var r = svg.getBoundingClientRect(), s = r.width / {W};
    var left = d.x * s + 12; if (left + tip.offsetWidth > r.width) left = d.x * s - tip.offsetWidth - 12;
    tip.style.left = left + "px"; tip.style.top = ({MT} * s + 30) + "px";
  }}
  function hide() {{ tip.hidden = true; [cross, d1, d2].forEach(function (e) {{ e.setAttribute("visibility", "hidden"); }}); }}
  function nearest(clientX) {{
    var r = svg.getBoundingClientRect(), x = (clientX - r.left) * {W} / r.width, best = 0;
    for (var i = 1; i < D.length; i++) if (Math.abs(D[i].x - x) < Math.abs(D[best].x - x)) best = i;
    return best;
  }}
  hit.addEventListener("pointermove", function (e) {{ show(nearest(e.clientX)); }});
  hit.addEventListener("pointerleave", hide);
  svg.addEventListener("focus", function () {{ show(cur < 0 ? D.length - 1 : cur); }});
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", function (e) {{
    if (e.key === "ArrowLeft") {{ show(Math.max(0, cur - 1)); e.preventDefault(); }}
    if (e.key === "ArrowRight") {{ show(Math.min(D.length - 1, cur + 1)); e.preventDefault(); }}
    if (e.key === "Escape") hide();
  }});
}})();
</script>
</figure>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("out")
    ap.add_argument("--titre", required=True)
    ap.add_argument("--ref", type=float)
    ap.add_argument("--ref-label", default="référence")
    ap.add_argument("--id", default="courbe")
    a = ap.parse_args()
    with open(a.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    Path(a.out).write_text(build(rows, a.titre, a.ref, a.ref_label, a.id), encoding="utf-8")
    print(f"écrit {a.out} ({len(rows)} points)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
