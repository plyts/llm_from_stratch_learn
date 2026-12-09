# Journal des modifications

## [0.1.0] — 2026-12-09
### Ajouté
- Structure du dépôt (section 8), licence MIT, README, CREDITS.
- Python 3.12 + PyTorch 2.15.0 figés par `uv.lock` (index CPU sous Linux, cu132 sous Windows) ; Rust 1.97.0 figé par `rust-toolchain.toml`.
- CI GitHub Actions : `ci-python.yml` (ruff, pytest, portes, sommes de contrôle) et `ci-rust.yml` (rustfmt, clippy, cargo test).
- `scripts/check_env.py` (I-1), crate Rust `check-env`.
- Système de portes : `porte.py` + `python/portelib` (PBKDF2-SHA256 + AES-256-GCM, compatible WebCrypto) ; porte I-1 générée et scellée.
