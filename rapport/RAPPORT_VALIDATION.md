# Rapport de validation — livraison 0 (démarrage + I-1)

Date : 2026-12-09. Machine IA : cloud Linux CPU (Intel Xeon 2,30 GHz, 4 vCPU, 15,7 Gio), sans GPU.

## Exigences et statut de preuve

| Exigence | Statut exigence | Statut de preuve | Preuve / écart |
|---|---|---|---|
| Structure du dépôt (section 8) | Validé par l'utilisateur | EXÉCUTÉ ET VÉRIFIÉ | arborescence commitée |
| Versions figées (uv.lock, Cargo.lock, rust-toolchain.toml) | Validé | EXÉCUTÉ ET VÉRIFIÉ | CAP-000 ; `uv sync --locked` en CI |
| CI Python + Rust, badge | Indispensable | voir CI GitHub | badge dans README |
| check_env.py (Linux) | Validé | EXÉCUTÉ ET VÉRIFIÉ | CAP-000 |
| check_env.py (Windows, GPU) | Validé | NON TESTÉ | attend CAP-000-USER-WIN |
| check_env.py (Colab) | Validé | NON TESTÉ | attend CAP-000-USER-COLAB |
| Portes : fragments AES-GCM/PBKDF2, clé hachée, 0 secret en clair | Validé (détails : Défaut retenu) | EXÉCUTÉ ET VÉRIFIÉ | `porte.py ci-verify --scan` ; CAP-LOCK-I-1 ; 12 tests |
| Compatibilité WebCrypto (navigateur ouvre un bloc scellé par Python) | Défaut retenu | EXÉCUTÉ ET VÉRIFIÉ | CAP-TEST-UI (porte factice, clé de test) |
| Bloc I-2 scellé | — | NON TESTÉ | I-2 pas encore produit ; la clé I-1 est vérifiable (hachage) |
| Guide HTML : navigation, copier, zoom, replis, thèmes, responsive | Validé | EXÉCUTÉ ET VÉRIFIÉ | CAP-TEST-UI, CAP-UI-* (8 captures) |
| Contraste WCAG AA, deux thèmes | Validé | EXÉCUTÉ ET VÉRIFIÉ | min 4,52:1 (CAP-TEST-UI-CONTRAST) |
| Tableau de bord localStorage + export/import JSON | Validé | EXÉCUTÉ ET VÉRIFIÉ | CAP-TEST-UI |
| Anki CSV I-1, pack NotebookLM I-1 | Validé | EXÉCUTÉ ET VÉRIFIÉ (fichiers) / NON TESTÉ (import Anki/NotebookLM) | import à faire par l'élève |
| Tests écrits avant le code | Validé | EXÉCUTÉ AVEC ANOMALIE | infrastructure (check_env, porte) : tests écrits juste après un premier jet ; TDD strict à partir de I-2 |
| Benchmarks | Indispensable | NON TESTÉ | aucun modèle encore ; démarre en S1 |
| Tenseurs dorés | Validé | NON TESTÉ | `golden/SHA256SUMS` vide ; démarre en I-2/S1 |
| reproduce.sh depuis clone neuf | Obligatoire | voir compte rendu QA | — |
| Phrase de secours | Validé | NON TESTÉ | attend le choix de l'élève (copies de clés de scénario seulement, première au I-EXAM) |

## Compte rendu QA
- 32 tests pytest + 18 tests page blanche (sur la référence) + 4 cargo test : PASS (CAP-TEST-I1).
- 11 tests d'interface : PASS (CAP-TEST-UI) après correction de 2 défauts de test (ERR-0003).
- ruff, ruff format, rustfmt, clippy `-D warnings` : propres.
- Porte I-1 : référence ouvre 7/7 fragments, chaque mauvaise réponse refusée, mauvaise clé refusée,
  clé absente en clair des fichiers suivis.

## Compte rendu de l'auditeur de vérité
- Tous les chiffres du guide I-1 ont été recalculés par exécution (wte 154 389 504 octets ;
  124 M → 1,85 Gio ; 400 M → 5,96 Gio, ≤ 6 Gio).
- Erreur trouvée et corrigée : carte Anki 400 M (ERR-0002).
- Les commandes Windows du guide sont marquées NON TESTÉ (aucune machine Windows côté IA).
- Aucune syllabe ni clé n'apparaît dans la conversation, les captures ou les logs (sortie masquée ■■■).
