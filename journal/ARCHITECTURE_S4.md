# Architecture du scénario S4 (Rust) — décisions de l'architecte

Statut : PROPOSÉ (2026-12-23), avant le premier module S4a-1. Chaque point sera marqué EXÉCUTÉ ET
VÉRIFIÉ quand une capture le prouvera.

## 1. Crates

Un espace de travail cargo unique, `rust/`. Toolchain figée à 1.97.0 par `rust-toolchain.toml`, à la
racine du dépôt : il vaut pour tout dossier du dépôt, et `portelib.rust` le recopie dans les crates
assemblées hors du dépôt.

| Module | Crate | Contenu |
|---|---|---|
| S4a-1 | `rust/s4a-1-debutant` (bibliothèque `s4a1`) | petits exercices numériques : propriété, emprunts, traits, erreurs, tests |
| S4a-2, S4a-3 | `rust/tensor-autograd` | tenseur fait main (stockage, formes, strides, diffusion, matmul), puis autograd |
| S4a-4 | `rust/gpt2-cpu` | GPT-2 CPU : safetensors, forward, génération |
| S4b-1, S4b-2 | `rust/candle-models` | candle, CPU puis CUDA (étapes CUDA : EXÉCUTÉ PAR L'UTILISATEUR) |

Code de référence dans `src/`, suite de référence dans `tests/` (tests d'intégration : ils ne voient
que l'API publique, donc ils peuvent tourner sur le code de l'élève). S4a-1 n'a aucune dépendance :
la bibliothèque standard suffit, et tout se compile hors ligne.

## 2. Page blanche en Rust

- `exercises/S4a-1/` (dans le bloc scellé) : une crate squelette au même nom de paquet (`s4a1`),
  chaque fonction écrite `todo!()`.
- `porte.py test S4a-1` assemble une crate temporaire `build/page_blanche/S4a-1/` : le `src/` de
  l'élève, les `tests/` de référence, puis lance `cargo test`. `CARGO_TARGET_DIR=build/cargo-target`
  évite de tout recompiler à chaque essai.
- Même règle qu'en Python : le squelette doit compiler, et chaque test doit échouer un par un
  (panique `not yet implemented`), jamais toute la suite d'un coup.

## 3. Tenseurs dorés pour Rust

Valeurs calculées en Python, en float64 (PyTorch ou à la main), écrites dans `golden/S4a-*/` en texte
simple (une ligne : un nom, puis des nombres), sous `SHA256SUMS` comme les autres. Les tests Rust les
lisent avec la bibliothèque standard. Tolérance 1e-5 en float32. Marge suivie par un équivalent Rust
de `scripts/marges_dores.py` (ERR-0035).

## 4. Portes

La génération des exercices reste en Python (`python/portelib/gates/s4a_*.py`), pour garder un seul
format de porte, de chiffrement et de CI. Nouveau type d'exercice « rust » : l'élève écrit ses
fonctions dans `exercises/S4a-1/porte/src/lib.rs` ; `porte.py check S4a-1` compile un petit
programme d'essai autour de ce fichier, lui passe les données tirées (texte sur l'entrée standard),
relit ses sorties et les compare à la référence Python. Règle inchangée : un tirage n'est gardé que si
chaque bug connu change la réponse.

## 5. Outils de porte en Rust

Le cahier des charges demande les mêmes fonctions en Rust à partir de S4. Crate `rust/porte-rs`
(binaire `porte`) :
- `porte open <bloc> <clé>` et `porte verifier <bloc> <clé>` en Rust natif : PBKDF2-HMAC-SHA256 puis
  AES-256-GCM, même format de fichier que `python/portelib/crypto.py`, vérifié dans les deux sens par
  des tests (chiffré en Python, ouvert en Rust, et l'inverse) ;
- `porte test <bloc>` : la page blanche de la section 2 ;
- `porte check <bloc>` : délègue à `porte.py check` (la génération des exercices reste en Python).
Dépendances prévues (crates.io, MIT ou Apache-2.0, à inscrire dans CREDITS au premier usage) :
`aes-gcm`, `pbkdf2`, `sha2`, `base64`, `serde_json`.

## 6. Ce qui reste à confirmer avec l'élève

- S3-Jev (option) : fermé tant que l'élève ne l'a pas confirmé.
- S4b-1 : les étapes CUDA tournent sur la RTX 3050 de l'élève ; l'IA n'a pas de GPU et n'en
  présentera jamais un résultat comme le sien.
