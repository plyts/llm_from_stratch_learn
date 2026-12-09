# I-1 Environnement — notes de cours (source originale pour NotebookLM)

## Le problème
Un projet d'apprentissage profond tourne à trois endroits : le PC Windows de l'élève (GPU RTX 3050
Laptop 6 Go), Colab/Kaggle (GPU gratuit, sessions coupées), et une machine cloud Linux sans GPU
(l'IA tutrice). Si les versions diffèrent, un même test peut passer ici et échouer là, et l'on ne
sait plus si l'écart vient du code ou de l'environnement.

## La réponse : tout figer
- `pyproject.toml` déclare Python `>=3.12,<3.13` et `torch==2.15.0`.
- `uv.lock` fige toutes les dépendances transitives, avec leurs hachages, pour Linux x86_64 et
  Windows AMD64. `uv sync --locked` installe exactement ce contenu.
- Deux index PyTorch : CPU sous Linux (léger, pas de bibliothèques CUDA inutiles), cu132 sous
  Windows (roues compilées pour CUDA 13.2). Le pilote NVIDIA doit annoncer « CUDA Version ≥ 13.2 »
  dans `nvidia-smi`.
- `rust-toolchain.toml` fige Rust 1.97.0 ; `Cargo.lock` fige les crates.

## Vérifier, pas supposer
`scripts/check_env.py` affiche OS, CPU, RAM totale et disponible, disque, versions (Python, torch,
git, uv, rustc, cargo) et les GPU CUDA. Sur GPU il exécute un vrai produit matriciel : la case
[0, 0] de ones(1024,1024) @ ones(1024,1024) doit valoir 1024. `--strict` renvoie le code 1 si un
minimum manque. Le script n'affiche ni nom d'utilisateur, ni nom de machine, ni chemin privé.

## Budget mémoire, à la main
- Taille d'un tenseur = nombre d'éléments × octets par élément (float32 : 4, bfloat16 : 2, int8 : 1).
- Entraîner en float32 avec AdamW coûte 16 octets par paramètre (poids, gradient, deux moments),
  avant les activations. 124 M paramètres → environ 1,85 Gio ; 400 M → environ 5,96 Gio : la limite
  des 6 Go de VRAM est déjà atteinte sans activations.
- La RAM de l'élève est presque pleine au repos : on compte au plus 8 Gio utilisables.
- Mio (2^20 octets) ≠ Mo (10^6 octets) : une erreur classique de 4,9 %.

## Ordre d'installation
Git → cloner le dépôt → uv → Python 3.12 (uv) → uv sync → check_env --strict → rustup → cargo test.
Repli : WSL2 si l'installation native bloque (surtout candle + CUDA en S4b).
