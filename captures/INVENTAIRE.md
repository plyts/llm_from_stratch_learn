# Inventaire des captures

Généré par `scripts/capture.py` depuis `inventaire.json`. Aucune capture fabriquée :
chaque terminal est la sortie exacte d'une commande ; chaque interface est un rendu réel
du navigateur sans tête. Les captures de l'élève vont dans `user/`.

| ID | Fichier(s) | Date (UTC) | Machine | Commande | Statut de preuve | Origine |
|---|---|---|---|---|---|---|
| CAP-000 | `raw/CAP-000.txt` `CAP-000.png` | 2026-12-09 01:04 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `uv run python scripts/check_env.py --strict` | EXÉCUTÉ ET VÉRIFIÉ | IA |
| CAP-000-RUST | `raw/CAP-000-RUST.txt` `CAP-000-RUST.png` | 2026-12-09 01:04 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `cd rust && cargo run -q -p check-env` | EXÉCUTÉ ET VÉRIFIÉ | IA |
| CAP-LOCK-I-1 | `raw/CAP-LOCK-I-1.txt` `CAP-LOCK-I-1.png` | 2026-12-09 01:09 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `uv run python scripts/demo_porte_reference.py I-1` | EXÉCUTÉ ET VÉRIFIÉ | IA |
| CAP-TEST-I1 | `raw/CAP-TEST-I1.txt` `CAP-TEST-I1.png` | 2026-12-09 01:08 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `uv run pytest -q && IMPL=python/portelib/solutions/i1.py uv run pytest exercises/I-1 -q && cd rust && cargo test -q 2>&1 | grep -E 'test result|running'` | EXÉCUTÉ ET VÉRIFIÉ | IA |
| CAP-TEST-UI | `raw/CAP-TEST-UI.txt` `CAP-TEST-UI.png` | 2026-12-09 01:10 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `cd tests/ui && node run-ui-tests.mjs --captures` | EXÉCUTÉ ET VÉRIFIÉ | IA |
| CAP-TEST-UI-CONTRAST | `raw/CAP-TEST-UI-CONTRAST.txt` | 2026-12-09 01:10 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `cd tests/ui && node run-ui-tests.mjs --captures` | EXÉCUTÉ ET VÉRIFIÉ | IA |
| CAP-UI-I-1-clair-bureau | `CAP-UI-I-1-clair-bureau.png` | 2026-12-09 01:10 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `cd tests/ui && node run-ui-tests.mjs --captures` | EXÉCUTÉ ET VÉRIFIÉ | IA (Chromium sans tête) |
| CAP-UI-I-1-clair-mobile | `CAP-UI-I-1-clair-mobile.png` | 2026-12-09 01:10 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `cd tests/ui && node run-ui-tests.mjs --captures` | EXÉCUTÉ ET VÉRIFIÉ | IA (Chromium sans tête) |
| CAP-UI-I-1-sombre-bureau | `CAP-UI-I-1-sombre-bureau.png` | 2026-12-09 01:10 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `cd tests/ui && node run-ui-tests.mjs --captures` | EXÉCUTÉ ET VÉRIFIÉ | IA (Chromium sans tête) |
| CAP-UI-I-1-sombre-mobile | `CAP-UI-I-1-sombre-mobile.png` | 2026-12-09 01:10 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `cd tests/ui && node run-ui-tests.mjs --captures` | EXÉCUTÉ ET VÉRIFIÉ | IA (Chromium sans tête) |
| CAP-UI-index-clair-bureau | `CAP-UI-index-clair-bureau.png` | 2026-12-09 01:10 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `cd tests/ui && node run-ui-tests.mjs --captures` | EXÉCUTÉ ET VÉRIFIÉ | IA (Chromium sans tête) |
| CAP-UI-index-clair-mobile | `CAP-UI-index-clair-mobile.png` | 2026-12-09 01:10 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `cd tests/ui && node run-ui-tests.mjs --captures` | EXÉCUTÉ ET VÉRIFIÉ | IA (Chromium sans tête) |
| CAP-UI-index-sombre-bureau | `CAP-UI-index-sombre-bureau.png` | 2026-12-09 01:10 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `cd tests/ui && node run-ui-tests.mjs --captures` | EXÉCUTÉ ET VÉRIFIÉ | IA (Chromium sans tête) |
| CAP-UI-index-sombre-mobile | `CAP-UI-index-sombre-mobile.png` | 2026-12-09 01:10 | IA — cloud Linux CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 vCPU, 15.7 Gio RAM) | `cd tests/ui && node run-ui-tests.mjs --captures` | EXÉCUTÉ ET VÉRIFIÉ | IA (Chromium sans tête) |
