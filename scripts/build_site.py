"""Construit le site GitHub Pages dans build/site/ (ignoré par git), sans dépendance externe.

    python scripts/build_site.py            # écrit build/site/
    python scripts/build_site.py --check    # construit dans un dossier temporaire et vérifie

Contenu publié, rien de plus :
  - index.html : la présentation du projet (générée ici depuis python/portelib/parcours.py) ;
  - guides/index.html (tableau de bord, saisie des clés), guides/I-1.html (seul guide public) ;
  - guides/assets/ : style, scripts, et les blocs CHIFFRÉS (assets/locked/<bloc>.js), déjà publics
    dans le dépôt. Un bloc s'ouvre dans le navigateur avec la clé de la porte précédente.
Aucun guide scellé en clair, aucune clé, aucune solution : le script refuse de publier un fichier
guides/<bloc>.html autre que les deux pages publiques (un guide ouvert localement par l'élève).
"""

from __future__ import annotations

import html
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from portelib import parcours  # noqa: E402
from portelib.pagebuild import inline_assets  # noqa: E402

GUIDES = ROOT / "guides"
PUBLIC_PAGES = ("index.html", "I-1.html")
REPO = "https://github.com/plyts/llm_from_stratch_learn"
SCENARIO_VAR = {"install": "i", "s1": "s1", "s2": "s2", "s3": "s3", "s4": "s4", "s5": "s5"}


def sealed_blocks() -> set[str]:
    return {p.name.removesuffix(".enc.json") for p in (ROOT / "locked").glob("*.enc.json")}


def module_line(mod: dict, sealed: set[str]) -> str:
    title = html.escape(mod["titre"])
    mid = html.escape(mod["id"])
    if mod["ouvert_par"] is None:
        state, label = "public", "public"
        link = f'<a href="guides/{html.escape(mod["fichier"])}">{mid} {title}</a>'
    elif mod["id"] in sealed:
        state, label = "scelle", f"scellé · clé de {html.escape(mod['ouvert_par'])}"
        link = f'<a href="guides/index.html#parcours">{mid} {title}</a>'
    else:
        state, label = "a-venir", "à venir"
        link = f"<span>{mid} {title}</span>"
    return f'<li data-state="{state}">{link} <span class="etat">{label}</span></li>'


def landing() -> str:
    data = parcours.as_js_data()
    sealed = sealed_blocks()
    mods = [m for sc in data for m in sc["modules"]]
    n_open = sum(1 for m in mods if m["ouvert_par"] is None or m["id"] in sealed)
    cards = []
    for sc in data:
        var = SCENARIO_VAR.get(sc["id"], "i")
        items = "\n".join(module_line(m, sealed) for m in sc["modules"])
        cards.append(
            f'<section class="sc" style="--c:var(--{var}-700);--c-bg:var(--{var}-50)">'
            f"<h3>{html.escape(sc['titre'])}</h3>\n<ul>\n{items}\n</ul></section>"
        )
    return PAGE.format(
        cards="\n".join(cards),
        n_open=n_open,
        n_total=len(mods),
        repo=REPO,
    )


PAGE = """<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM from scratch — parcours guidé</title>
<meta name="description" content="Construire un LLM à partir de zéro : GPT-2 en PyTorch, \
architectures récentes, réécriture en Rust, post-entraînement. Tests d'abord, sorties réelles.">
<link rel="stylesheet" href="assets/style.css">
<style>
  .hero {{ max-width: 980px; margin: 0 auto; padding: 2.2rem 1.25rem 1rem; }}
  .hero h1 {{ font-size: 2.1rem; margin: 0 0 .6rem; line-height: 1.2; }}
  .hero p.lead {{ font-size: 1.12rem; color: var(--fg-soft); max-width: 46rem; }}
  .cta {{ display: flex; flex-wrap: wrap; gap: .6rem; margin: 1.2rem 0 .4rem; }}
  .cta a {{ padding: .55rem .95rem; border-radius: 8px; border: 1px solid var(--border);
    text-decoration: none; font-weight: 600; color: var(--fg); background: var(--bg-soft); }}
  .cta a.primary {{ background: var(--s3-700); border-color: var(--s3-700); color: #fff; }}
  main.wrap {{ max-width: 980px; margin: 0 auto; padding: 0 1.25rem 3rem; }}
  .steps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: .8rem;
    padding: 0; list-style: none; counter-reset: s; }}
  .steps li {{ border: 1px solid var(--border); border-radius: var(--radius); padding: .7rem .9rem;
    background: var(--bg-soft); counter-increment: s; }}
  .steps li::before {{ content: counter(s); font-weight: 700; margin-right: .45rem; color: var(--s3-700); }}
  :root[data-theme="dark"] .steps li::before {{ color: var(--s3-300); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 1rem; }}
  .sc {{ border: 1px solid var(--border); border-top: 6px solid var(--c); border-radius: var(--radius);
    padding: .3rem 1rem .8rem; background: var(--bg); }}
  .sc h3 {{ margin: .6rem 0 .4rem; }}
  .sc ul {{ list-style: none; padding: 0; margin: 0; }}
  .sc li {{ display: flex; justify-content: space-between; gap: .6rem; padding: .28rem 0;
    border-bottom: 1px dashed var(--border); font-size: .95rem; }}
  .sc li:last-child {{ border-bottom: 0; }}
  .etat {{ font-size: .78rem; color: var(--fg-soft); white-space: nowrap; }}
  li[data-state="a-venir"] > span:first-child {{ color: var(--fg-soft); }}
  .note {{ font-size: .92rem; color: var(--fg-soft); }}
  pre.clone {{ background: var(--code-bg); color: var(--code-fg); padding: .8rem 1rem;
    border-radius: var(--radius); overflow-x: auto; border: 1px solid var(--border); }}
  footer.site {{ border-top: 1px solid var(--border); padding: 1.2rem; text-align: center;
    color: var(--fg-soft); font-size: .9rem; }}
</style>
</head>
<body data-scenario="s3">
<script>try{{var t=localStorage.getItem("llmfs-theme");if(t)document.documentElement.setAttribute("data-theme",t);}}catch(e){{}}</script>
<header class="top">
  <a class="brand" href="./">LLM from scratch</a>
  <span class="chip">parcours guidé</span>
  <span style="flex:1"></span>
  <a href="{repo}">Code sur GitHub</a>
  <button id="theme-toggle" type="button" aria-pressed="false">☾ Thème sombre</button>
</header>
<div class="hero">
  <h1>Construire un LLM à partir de zéro</h1>
  <p class="lead">Un parcours en français, module par module : GPT-2 écrit à la main en PyTorch,
  puis la galerie des architectures récentes (Llama 3, Qwen3, DeepSeek-V3, Gemma 3, GPT-OSS…),
  une réécriture en Rust et le post-entraînement. Chaque module part des tests, puis du code
  exécuté, avec des sorties réelles capturées. Aucun résultat n'est inventé.</p>
  <p class="note" lang="en">A French, test-first course to build an LLM from scratch: GPT-2 in
  PyTorch, recent open-weight architectures checked against Hugging Face, then Rust and
  post-training.</p>
  <div class="cta">
    <a class="primary" href="guides/I-1.html">Commencer : guide I-1</a>
    <a href="guides/index.html">Tableau de bord et clés</a>
    <a href="{repo}">Dépôt GitHub</a>
  </div>
  <p class="note">{n_open} modules sur {n_total} sont produits : le premier est public, les
  autres sont scellés et s'ouvrent l'un après l'autre.</p>
</div>
<main class="wrap">
  <h2>Comment ça marche</h2>
  <ol class="steps">
    <li><strong>Besoin et résultat attendu</strong> : ce que le module construit, et comment on
    saura que c'est juste.</li>
    <li><strong>Tests d'abord</strong> : ils échouent avant le code, on le voit sur une capture.</li>
    <li><strong>Implémentation</strong> pas à pas, comparée à des références indépendantes
    (calcul à la main, tenseurs dorés, Hugging Face).</li>
    <li><strong>Exécution et vérification</strong> : sorties réelles, mutants tués, bancs
    d'essai.</li>
    <li><strong>La porte</strong> : des exercices qui rendent chacun un fragment ; les fragments
    forment la clé du module suivant.</li>
    <li><strong>Page blanche</strong> : refaire le module sans le guide, jusqu'à 100 % des
    tests.</li>
  </ol>
  <p class="note">Les modules scellés sont chiffrés (AES-GCM) dans le dépôt et dans ce site. C'est
  un verrou pédagogique, pas une sécurité forte : il sert à avancer dans l'ordre.</p>

  <h2>Le parcours</h2>
  <div class="grid">
{cards}
  </div>

  <h2>Travailler en local</h2>
  <p>Le parcours se suit sur sa machine : les guides s'ouvrent hors ligne, les portes se passent
  dans le terminal.</p>
<pre class="clone">git clone {repo}.git
cd llm_from_stratch_learn
uv python install 3.12
uv sync
uv run python scripts/check_env.py --strict</pre>
  <p class="note">Puis ouvrir <code>guides/index.html</code> dans le navigateur : le guide I-1
  explique la suite.</p>
</main>
<footer class="site">Licence MIT — voir <a href="{repo}/blob/HEAD/LICENSE">LICENSE</a> et
<a href="{repo}/blob/HEAD/CREDITS.md">CREDITS.md</a>.</footer>
<script src="assets/app.js"></script>
</body>
</html>
"""


def build(out: Path) -> list[str]:
    shutil.rmtree(out, ignore_errors=True)
    (out / "guides").mkdir(parents=True)
    extra = sorted(p.name for p in GUIDES.glob("*.html") if p.name not in PUBLIC_PAGES)
    if extra:
        print("ignorés (guides ouverts localement, jamais publiés) :", ", ".join(extra))
    for name in PUBLIC_PAGES:
        shutil.copy(GUIDES / name, out / "guides" / name)
    shutil.copytree(GUIDES / "assets", out / "guides" / "assets")
    page = inline_assets(landing(), GUIDES / "assets")
    (out / "index.html").write_text(page, encoding="utf-8")
    return sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())


def check(out: Path) -> list[str]:
    """Ce qui serait publié : seulement la présentation, deux pages, des assets."""
    errors = []
    for p in out.rglob("*.html"):
        rel = str(p.relative_to(out))
        if rel not in ("index.html", *(f"guides/{n}" for n in PUBLIC_PAGES)):
            errors.append(f"page non publique : {rel}")
        text = p.read_text(encoding="utf-8")
        if 'src="../captures/' in text or 'href="assets/style.css"' in text:
            errors.append(f"page non autonome : {rel}")
    allowed = {".html", ".js", ".css"}
    errors += [
        f"type de fichier inattendu : {p.relative_to(out)}"
        for p in out.rglob("*")
        if p.is_file() and p.suffix not in allowed
    ]
    return errors


def main() -> int:
    if "--check" in sys.argv:
        with tempfile.TemporaryDirectory() as tmp:
            files = build(Path(tmp) / "site")
            errors = check(Path(tmp) / "site")
    else:
        out = ROOT / "build" / "site"
        files = build(out)
        errors = check(out)
    for e in errors:
        print("ERREUR", e)
    print(f"site : {len(files)} fichier(s)" + ("" if errors else ", vérifié"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
