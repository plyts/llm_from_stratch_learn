# LLM from scratch — GPT-2, Rust, post-training

[![ci-python](https://github.com/plyts/llm_from_stratch_learn/actions/workflows/ci-python.yml/badge.svg)](https://github.com/plyts/llm_from_stratch_learn/actions/workflows/ci-python.yml)
[![ci-rust](https://github.com/plyts/llm_from_stratch_learn/actions/workflows/ci-rust.yml/badge.svg)](https://github.com/plyts/llm_from_stratch_learn/actions/workflows/ci-rust.yml)

Parcours d'apprentissage : construire un LLM de zéro (GPT-2 comme fil conducteur, puis Llama 3, Qwen3,
MoE…), le réécrire en Rust, puis maîtriser le post-training (SFT, LoRA/QLoRA, DPO, GRPO, merging).
Chaque bloc se termine par une **porte** dont la clé ouvre le bloc suivant.

Site : <https://plyts.github.io/llm_from_stratch_learn/> (présentation, tableau de bord, guide I-1 ;
publié par `.github/workflows/pages.yml` une fois GitHub Pages activé avec la source « GitHub Actions »).

## Démarrage (Linux ou Windows)

Prérequis : Git, [uv](https://docs.astral.sh/uv/), [rustup](https://rustup.rs) (Rust à partir de S4).

```bash
git clone https://github.com/plyts/llm_from_stratch_learn.git
cd llm_from_stratch_learn
uv python install 3.12
uv sync
uv run python scripts/check_env.py --strict
uv run pytest -q
```

Tests Rust :

```bash
cd rust && cargo test
```

Tout reproduire (résultats CPU) depuis un clone neuf : `bash scripts/reproduce.sh`.
Guide : ouvrir `guides/index.html` dans un navigateur (fonctionne hors ligne).

## Versions figées

| Élément | Version | Fichier |
|---|---|---|
| Python | 3.12 | `pyproject.toml`, `uv.lock` |
| PyTorch | 2.15.0 (CPU sous Linux, cu132 sous Windows) | `pyproject.toml`, `uv.lock` |
| Rust | 1.97.0 | `rust-toolchain.toml`, `rust/Cargo.lock` |
| Playwright (tests UI) | 1.63.0 | `tests/ui/package-lock.json` |
| React · Vite · TypeScript (portail, Node 22 pour le modifier seulement) | 19.3.1 · 8.4.5 · 7.1.2 | `portal/package-lock.json` |

## Portes et clés

```bash
uv run python porte.py enonce I-1     # énoncés
uv run python porte.py init I-1       # squelettes page blanche
uv run python porte.py test I-2       # page blanche : même suite de tests que la référence
uv run python porte.py test I-3       # idem pour micrograd
uv run python porte.py secours-ecrire install   # copie de secours de la clé d'examen (saisies masquées)
uv run python porte.py check I-1      # fragments gagnés
uv run python porte.py open I-2 <clé> # ouvre le bloc suivant
```

À partir de S4, l'ouverture existe aussi en Rust (crate `rust/porte-rs`, même format, mêmes
messages ; clé « - » : lue sur l'entrée standard) :

```bash
cd rust && cargo run -p porte-rs --release -- open S4a-2 -
```

C'est un verrou pédagogique, pas une sécurité forte : les solutions de référence sont dans le dépôt
(la CI prouve avec elles que chaque porte s'ouvre). Aucune clé ni syllabe n'est stockée en clair.

## Organisation

`python/` référence · `exercises/` pages blanches · `rust/` portage · `golden/` tenseurs dorés ·
`guides/` HTML · `portal/` portail React (source de `guides/index.html`) · `companions/` Anki, NotebookLM, glossaire · `captures/` preuves (`INVENTAIRE.md`) ·
`journal/ERREURS.md` · `rapport/RAPPORT_VALIDATION.md` · `locked/` portes et blocs scellés.

Licence MIT — crédits dans `CREDITS.md`.
