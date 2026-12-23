# Rapport de validation — livraisons 0 (démarrage + I-1), 1 (I-2) 2 (I-3) et 3 (examen Installation)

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

---

## Livraison 1 — I-2 Remise à niveau PyTorch (2026-12-09)

Rôles : architecte (découpage en 7 sections = ordre de la clé) ; développeur (i2_pytorch.py,
expériences, tenseurs dorés, porte I-2) ; QA (tests d'abord, CI, rejeu) ; rédacteur (guide, Anki 15
cartes, pack NotebookLM) ; concepteur HTML (guide scellé, tests UI étendus aux pages scellées) ;
auditeur de vérité (ci-dessous).

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests commités avant le code | EXÉCUTÉ ET VÉRIFIÉ | commit « I-2 : tests d'abord » précède l'implémentation ; état rouge CAP-I-001 |
| Shape + valeur pour chaque fonction | EXÉCUTÉ ET VÉRIFIÉ | 19 tests (tests/test_i2_pytorch.py) |
| Tenseurs dorés I-2 + SHA256SUMS + régénération identique | EXÉCUTÉ ET VÉRIFIÉ | golden/I-2/*.safetensors ; CAP-I-003 |
| Écart ≤ 1e-5 float32 | EXÉCUTÉ ET VÉRIFIÉ | écart mesuré 0,00e+00 (dx, dW, db) CAP-I-002 ; golden PASS |
| Pièges vérifiés (reproduits) | EXÉCUTÉ ET VÉRIFIÉ | MSE 1,333 au lieu de 0 ; softmax naïf nan ; grad 3/6/9 (CAP-I-002) |
| Page blanche : même suite que la référence | EXÉCUTÉ ET VÉRIFIÉ | `porte.py test I-2` : référence 21 PASS ; squelette 21 FAILED (NotImplementedError), attendu |
| Porte I-2 : 8 exercices, réponses discrètes non devinables | EXÉCUTÉ ET VÉRIFIÉ | booléen + argmax + floor(1000·x) loin des bords ; CAP-LOCK-I-2 ; tests/test_portes.py |
| Bloc I-2 scellé par la clé I-1, ouvert en CI | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : I-1 bloc_suivant=OK ; CAP-LOCK-I-1 (liste des fichiers déchiffrés) |
| Guide I-2 : contraste, images, copier, mobile | EXÉCUTÉ ET VÉRIFIÉ | 11 tests UI sur 3 pages ; ratio min 4,86:1 (clair) / 6,41:1 (sombre) |
| Captures CAP-UI I-2 | EXÉCUTÉ ET VÉRIFIÉ | scellées avec le bloc (captures/ui/ après ouverture) pour ne pas exposer la page |
| Benchmarks | NON TESTÉ (non applicable) | pas de modèle de langage en I-2 ; début en S1 |

Compte rendu QA : 58 tests pytest PASS, 11 tests UI PASS, ruff/rustfmt/clippy propres,
`ci-verify --scan` OK (0 secret en clair). Défauts trouvés et corrigés : ERR-0004, ERR-0005.

Compte rendu de l'auditeur : chiffres du guide recontrôlés sur les sorties réelles (0,6532 → 0,0028 ;
64/64 ; 82 paramètres ; 0,63 s ; MLP GPT-2 4 722 432 = 2·768·3072 + 3072 + 768 ; floor(1000 ln 8) = 2079).
Statement « ln 50257 ≈ 10,82 » vérifié par le test `test_cross_entropy_uniform_is_log_vocab`.
Les captures d'expériences (CAP-I-00x) restent publiques : elles montrent des sorties, pas des solutions.

## Livraison 2 — I-3 micrograd (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests commités avant le code | EXÉCUTÉ ET VÉRIFIÉ | commit « I-3 : tests d'abord » (196686d) avant 83b47f6 ; état rouge CAP-I-004 |
| Comparaison à PyTorch float64 (≤ 1e-9) | EXÉCUTÉ ET VÉRIFIÉ | 17 tests PASS (CAP-I-006) ; le test MLP compare la sortie, les gradients des poids de la 1re couche et des biais de la dernière (pas tous les gradients) |
| Pièges reproduits | EXÉCUTÉ ET VÉRIFIÉ | c = a + a : 1,0 avec « = » ; 6 et non 9 (ERR-0006) ; 27 458 nœuds (CAP-I-005) |
| Tenseurs dorés | NON APPLICABLE | référence = PyTorch recalculé à chaque test |
| Page blanche : même suite | EXÉCUTÉ ET VÉRIFIÉ | `porte.py test I-3` : référence 17 PASS ; squelette 17 FAILED (attendu) |
| Porte I-3 : 7 exercices, réponses discrètes | EXÉCUTÉ ET VÉRIFIÉ | floor(1000·x) loin des bords ; 60 générations vérifiées contre PyTorch ; CAP-LOCK-I-3 ; ci-verify OK |
| Bloc I-3 scellé par la clé I-2 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : I-2 bloc_suivant=OK ; CAP-LOCK-I-2 (liste des 11 fichiers déchiffrés) |
| Guide I-3 : UI, contraste | EXÉCUTÉ ET VÉRIFIÉ | 11 tests UI sur 4 pages ; I-3 ratio min 4,86:1 (clair) / 6,41:1 (sombre) |
| Mesures de vitesse | EXÉCUTÉ AVEC ANOMALIE | temps variables d'une exécution à l'autre (forward micrograd 250 puis 265 ms) : le guide cite la capture et le signale |

Compte rendu QA : 77 tests pytest PASS, 11 tests UI PASS, ruff propre. Défauts : ERR-0006, ERR-0008
corrigés ; ERR-0007 (CI) corrigé, écarts réels relevés dans le log (max 4,768e-07 ≤ 1e-6).
Sommaire des guides : numéro « 10. » rogné, corrigé (CSS) et revérifié sur capture.

Compte rendu de l'auditeur : chiffres du guide recontrôlés sur CAP-I-005/006 (1,7e-11 ; 2,0/1,0 ;
6,0/6,0 ; 337 = 16·3 + 16·17 + 17 ; 27 458 ; 265,4/17,6 ms contre 0,62/0,58 ms ; 0,3696 → 0,0527 ;
0,975 ; 7,1 s). Une formulation trop forte (« tous les gradients ») corrigée avant scellement.
Cartes Anki de la porte : réponse exacte en tête du dos de carte, pour éviter toute ambiguïté.

## Livraison 3 — Examen Installation (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Examen de fin de scénario, clé ouvrant le scénario suivant | EXÉCUTÉ ET VÉRIFIÉ | porte I-EXAM (8 exercices), `bloc_suivant` = S1-1 (N/A tant que S1-1 n'est pas produit) ; CAP-LOCK-I-EXAM |
| Réponses discrètes, références justes, bug détecté | EXÉCUTÉ ET VÉRIFIÉ | 25 générations : références E2/E3 à ≤ 1e-5 d'autograd, bug toujours détecté |
| Bloc I-EXAM scellé par la clé I-3 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : I-3 bloc_suivant=OK |
| 4 épreuves (page blanche, Anki J+1/J+7/J+30, explication ≥ 16/20, récitation) | PROPOSÉ | décrites dans le guide d'examen ; validées par l'élève (Phase B) |
| Copie de secours chiffrée par la phrase de l'élève | EXÉCUTÉ ET VÉRIFIÉ | 2 tests (aller-retour masqué, refus) ; CAP-SECOURS-I avec phrase factice ; la vraie phrase n'a jamais été demandée dans le chat |
| Code final (1re syllabe de chaque clé de scénario) | PROPOSÉ | annoncé dans le guide ; vérification à l'examen S5 |
| Rejeu sur clone neuf | EXÉCUTÉ ET VÉRIFIÉ | CAP-TEST-INSTALL : clone neuf du commit 9befc0a, `reproduce.sh` complet (81 tests, pages blanches I-1/I-2/I-3 sur la référence 18/21/17, tenseurs dorés, portes, Rust, 12 tests UI) : REPRODUCTION OK |
| Archive ZIP du scénario | EXÉCUTÉ ET VÉRIFIÉ | `scripts/archive_scenario.py install` : fichiers suivis par git uniquement + MANIFEST SHA-256 ; aucun fichier local (état des portes, réponses, journal de secours) |
| Publications FR/EN (fil X + article) | PROPOSÉ | `publications/fr|en/01_*` ; chiffres tirés des captures ; longueur des messages vérifiée (`check_publications.py`, test pytest) ; publication par l'élève uniquement |
| Captures sans secret ni chemin privé | EXÉCUTÉ AVEC ANOMALIE | aucun secret ; CAP-I-001 montre le chemin du conteneur de l'IA (`/home/user/...`), sans donnée de l'élève : gardée telle quelle (capture d'un état rouge non rejouable à l'identique) |

Compte rendu QA : 81 tests pytest PASS, 12 tests UI PASS (5 pages), ruff propre, ci-verify OK
(0 secret en clair). Défaut : ERR-0010 corrigé sans toucher au test.

Compte rendu de l'auditeur : valeurs de la fiche recontrôlées (MLP(3, [4, 4, 1]) = 16 + 20 + 5 = 41 ;
dc/da = 2a + 1 = 7 en a = 3 ; 8d² + 7d = 33 216 pour d = 64 ; 16 octets/paramètre). Les seuils « 13/15 »
de la récitation et « J+7 » sont des choix pédagogiques proposés, modifiables.

## Livraison 4 — S1-1 Tokenisation (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord, état rouge capturé | EXÉCUTÉ ET VÉRIFIÉ | commit « S1-1 : tests d'abord » ; CAP-S1-001 |
| BPE fait main, GPT-2 identique à tiktoken | EXÉCUTÉ ET VÉRIFIÉ | 18 tests (CAP-S1-003) ; identifiants identiques sur 7 843 et 160 636 octets (CAP-S1-002) |
| Tenseur doré | EXÉCUTÉ ET VÉRIFIÉ | `golden/S1-1/gpt2_ids.safetensors`, identifiants produits par tiktoken, comparaison exacte |
| Banc d'essai tokens/s et mémoire en CSV | EXÉCUTÉ ET VÉRIFIÉ | 33 720 contre 2 395 626 tokens/s sur la machine de l'IA (CPU) ; mémoire Rust non vue par tracemalloc (borne basse, signalée) |
| Porte S1-1, bloc scellé par la clé I-EXAM | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : I-EXAM bloc_suivant=OK ; CAP-LOCK-S1-1 |
| Guide HTML (WCAG AA, deux thèmes, mobile) | EXÉCUTÉ ET VÉRIFIÉ | 12 tests UI PASS, contraste minimal 4,86:1 (clair) ; CAP-UI-S1-1-* dans le bloc |
| Page blanche, explication, Anki, récitation | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 102 tests pytest PASS, 12 tests UI PASS (6 pages), ruff propre, ci-verify OK.

Compte rendu de l'auditeur : chiffres du guide recontrôlés sur CAP-S1-002. Une valeur venant d'une
exécution antérieure (0,23 s pour retrouver les fusions) a été remplacée par celle de la capture (0,30 s)
avant scellement. Le rapport 1 411 / 984 ≈ 1,43 justifie « environ 43 % de tokens de plus ».

## Livraison 5 — S1-2 Données : fenêtre glissante (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord, état rouge capturé | EXÉCUTÉ ET VÉRIFIÉ | commit 25bb7df ; CAP-S1-004 |
| Fenêtres, Dataset, DataLoader, split | EXÉCUTÉ ET VÉRIFIÉ | 61 tests contre une boucle naïve et le tenseur doré (CAP-S1-006) |
| Test modifié après le commit « tests d'abord » | EXÉCUTÉ AVEC ANOMALIE | ERR-0011 : erreur du test (drop_last), corrigée sans affaiblir l'assertion ; visible dans git |
| Expériences (vue/copie, fuite, graine) | EXÉCUTÉ ET VÉRIFIÉ | CAP-S1-005 : 184,3 Mio copiés contre 0,7 Mio ; 100,0 % de fuite (fenêtres au hasard) contre 0 (position) |
| Banc d'essai en CSV | EXÉCUTÉ ET VÉRIFIÉ | 52 à 146 millions de tokens/s, CPU de l'IA, au moins 1 s par mesure ; machine de l'élève non mesurée |
| Porte S1-2, bloc scellé par la clé S1-1 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S1-1 bloc_suivant=OK ; CAP-LOCK-S1-2 ; 40 générations : références = boucle explicite |
| Squelette de page blanche | EXÉCUTÉ ET VÉRIFIÉ | squelette : 61 échecs propres ; référence par le même chemin `IMPL` : 61 succès |
| Guide HTML | EXÉCUTÉ ET VÉRIFIÉ | 12 tests UI PASS (7 pages), contraste min 4,86:1 ; CAP-UI-S1-2-* dans le bloc |
| Page blanche, explication, Anki, récitation | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 165 tests pytest PASS, 12 tests UI PASS, ruff propre, ci-verify OK.

Compte rendu de l'auditeur : deux corrections avant scellement. (1) L'expérience 4 cherchait les
départs par contenu, ce qui est faux sur un texte répété (même départ 4104 pour deux graines) : elle
travaille désormais sur les positions. (2) Le guide disait « le quart de ta RAM » pour 1 462,6 Mio sur
8 Gio : c'est environ 18 %, corrigé. Banc d'essai : les mesures de 1 à 2 ms ont été remplacées par des
mesures d'au moins 1 s.

## Livraison 6 — S1-3 Embeddings (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord, état rouge capturé | EXÉCUTÉ ET VÉRIFIÉ | commit aa682aa ; CAP-S1-007 |
| Lookup, module, gradient creux, sinusoïdes | EXÉCUTÉ ET VÉRIFIÉ | 12 tests (CAP-S1-009), tenseur doré calculé par double boucle |
| Expériences | EXÉCUTÉ ET VÉRIFIÉ | CAP-S1-008 : écart lookup/one-hot 0 ; 0,27 ms contre 335,78 ms ; 509/50 257 lignes avec gradient |
| Compte total de GPT-2 124M (124 439 808) | PROPOSÉ | calculé par formule ; vérification sur le vrai module prévue en S1-6 |
| Banc d'essai en CSV | EXÉCUTÉ ET VÉRIFIÉ | 0,76 à 3,6 millions de tokens/s (CPU de l'IA) ; baisse pour B=8, T=1024 non expliquée (signalé) |
| Porte S1-3, bloc scellé par la clé S1-2 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S1-2 bloc_suivant=OK ; CAP-LOCK-S1-3 ; 40 générations : sorties et gradients = calcul à la main |
| Guide HTML | EXÉCUTÉ ET VÉRIFIÉ | 12 tests UI PASS (8 pages) ; CAP-UI-S1-3-* dans le bloc |
| Page blanche, explication, Anki, récitation | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 179 tests pytest PASS, 12 tests UI PASS, ruff propre, ci-verify OK. Squelette : échecs
propres (NotImplementedError).

Compte rendu de l'auditeur : l'expérience 3 comparait d'abord deux phrases qui ne se tokenisent pas
avec les mêmes tokens (« le » et « le » précédé d'une espace) ; elle ne prouvait rien. Refaite en
inversant les mêmes identifiants. Le guide précise que 8537 est le token « chat » précédé d'une espace.

## Livraison 7 — S1-4 Attention (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord, état rouge capturé | EXÉCUTÉ ET VÉRIFIÉ | commit 69c3d67 ; CAP-S1-010 |
| Attention causale et multi-têtes | EXÉCUTÉ ET VÉRIFIÉ | 13 tests (CAP-S1-012) : = F.sdpa (1e-5), = têtes par boucles, causalité, tenseur doré float64 |
| Expériences | EXÉCUTÉ ET VÉRIFIÉ | CAP-S1-011 : saturation sans sqrt(hd) (0,921 contre 0,246) ; masque : écart 0 sur le passé ; écart 5,96e-07 avec F.sdpa |
| Banc d'essai en CSV | EXÉCUTÉ ET VÉRIFIÉ | 44 186 à 11 087 tokens/s de T = 128 à 1024 (CPU de l'IA, B = 1) |
| Porte S1-4, bloc scellé par la clé S1-3 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S1-3 bloc_suivant=OK ; CAP-LOCK-S1-4 ; 30 générations : E3 = boucles float64 |
| Guide HTML | EXÉCUTÉ ET VÉRIFIÉ | 12 tests UI PASS (9 pages) ; CAP-UI-S1-4-* dans le bloc |
| Page blanche, explication, Anki, récitation | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 194 tests pytest PASS, 12 tests UI PASS, ruff propre, ci-verify OK. Défaut : ERR-0012
(génération infinie), trouvé et corrigé avant commit.

Compte rendu de l'auditeur : le titre de l'expérience 1 annonçait T = 5 pour une phrase de 6 tokens ;
corrigé avant capture. Le guide signale que les poids de l'expérience 1 viennent de matrices non
entraînées et n'ont pas de sens linguistique.

## Livraison 8 — S1-5 Bloc Transformer (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord, état rouge capturé | EXÉCUTÉ ET VÉRIFIÉ | commit b40ec7e ; CAP-S1-013 |
| LayerNorm, GELU, MLP, bloc pré-normalisé | EXÉCUTÉ ET VÉRIFIÉ | 13 tests (CAP-S1-015) : = nn.LayerNorm (1e-5), = F.gelu tanh (1e-6), composition pré-norm, identité si sorties nulles, causalité, tenseur doré float64 |
| Expériences | EXÉCUTÉ ET VÉRIFIÉ | CAP-S1-014 : 7 087 872 paramètres par bloc (= module réel) ; sans résidus, gradient d'entrée 17 à 41 fois plus petit ; pré-norm et post-norm égaux à l'initialisation |
| Banc d'essai en CSV | EXÉCUTÉ ET VÉRIFIÉ | 12 072 à 8 534 tokens/s de T = 128 à 1024 (CPU de l'IA, B = 1, forward) |
| Porte S1-5, bloc scellé par la clé S1-4 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S1-4 bloc_suivant=OK ; CAP-LOCK-S1-5 ; 30 générations : références déterministes, pire durée 0,05 s |
| Guide HTML | EXÉCUTÉ ET VÉRIFIÉ | 12 tests UI PASS (10 pages) ; CAP-UI-S1-5-* dans le bloc |
| Page blanche, explication, Anki, récitation | PROPOSÉ | à réaliser par l'élève (Phase B) ; squelette : 13 tests rouges (NotImplementedError), aucun échec d'import |

Compte rendu QA : 209 tests pytest PASS, 12 tests UI PASS, ruff propre, ci-verify OK.

Compte rendu de l'auditeur : la première version de l'expérience 4 (perte `out²`) produisait un gradient
post-norm d'environ 1e-8, artefact de la perte et non propriété du bloc ; corrigée avant capture. Le guide
dit explicitement que l'avantage de la pré-normalisation en entraînement profond n'est pas mesuré ici.
La phrase sur la lenteur du bloc par rapport à l'attention seule est marquée comme explication non
mesurée séparément.

## Livraison 9 — S1-6 GPT-2 124M (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord, état rouge capturé | EXÉCUTÉ ET VÉRIFIÉ | commit 72442b1 ; CAP-S1-016 |
| GPT complet, tête liée, init GPT-2, génération | EXÉCUTÉ ET VÉRIFIÉ | 17 tests (CAP-S1-018) : 124 439 808 sur `meta`, 163 037 184 sans liaison, causalité, positions, recadrage, tenseur doré float64 (1e-5) |
| Test GPU `test_gpu_egale_cpu` | NON TESTÉ | marqué `gpu`, exclu de la CI, jamais exécuté par l'IA (pas de GPU) ; commande donnée à l'élève |
| Expériences | EXÉCUTÉ ET VÉRIFIÉ | CAP-S1-017 : flux résiduel après 12 blocs 0,294 (init GPT-2) contre 1,576 ; perte initiale 10,93 pour ln V = 10,82 ; génération non entraînée : 15926 répété |
| Banc d'essai en CSV | EXÉCUTÉ ET VÉRIFIÉ | forward 804 à 1 058 tokens/s ; génération 17,71 tokens/s après 16 tokens, 0,75 après 1000 (CPU de l'IA, B = 1, sans cache KV) |
| Porte S1-6, bloc scellé par la clé S1-5 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S1-5 bloc_suivant=OK ; CAP-LOCK-S1-6 ; 30 générations déterministes (pire 0,16 s) ; chacun des 5 bugs de GPTBogue change les logits |
| Guide HTML | EXÉCUTÉ ET VÉRIFIÉ | 12 tests UI PASS (11 pages) ; CAP-UI-S1-6-* dans le bloc |
| Page blanche, explication, Anki, récitation | PROPOSÉ | à réaliser par l'élève (Phase B) ; squelette : 17 tests rouges, aucune erreur de collection ; copie de la référence via IMPL : 17 PASS |

Compte rendu QA : 230 tests pytest PASS (1 test GPU désélectionné), 12 tests UI PASS, ruff propre,
ci-verify OK, tenseurs dorés régénérés à l'identique. Défaut : ERR-0013 (chargeur de modules de
l'élève), trouvé par le contrôle du squelette avant le commit de la porte, avec test de non-régression
vérifié en échec sans le correctif.

Compte rendu de l'auditeur : (1) première explication de la répétition du token 15926 (« prédiction
quasi constante ») réfutée par la mesure (719 argmax distincts sur 2 048 positions) : le guide ne
garde que les faits mesurés et dit que la cause n'a pas été étudiée. (2) Commentaire de code « GPT-2
entraînait avec un dropout de 0,1 » retiré : non vérifié. (3) L'init 1/sqrt(2L) est présentée comme
lecture du papier (N = nombre de couches résiduelles, pris égal à 2L). (4) Mémoire d'entraînement
avec Adam : calculée, pas mesurée, et dite comme telle.

## Livraison 10 — Examen S1 et fin du scénario S1 (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Porte d'examen S1, bloc scellé par la clé S1-6 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S1-6 bloc_suivant=OK ; CAP-LOCK-S1-EXAM ; 30 générations déterministes (pire 0,08 s) ; `gpt_forward` fonctionnel de référence = classe de S1-6 sur 30 tirages sur 30 |
| Copie de secours du scénario S1 | EXÉCUTÉ ET VÉRIFIÉ | CAP-SECOURS-S1 : dossier temporaire, phrase factice ; mauvaise clé et phrases différentes refusées, clé absente du fichier chiffré, lecture masquée, journal sans secret |
| Rejeu sur clone neuf | EXÉCUTÉ ET VÉRIFIÉ | CAP-TEST-S1 (commit 65d3bd8) : 232 tests PASS, page blanche I-1 à S1-6 sur la référence, tenseurs dorés identiques, portes OK, Rust OK, 12 tests UI PASS, REPRODUCTION OK |
| Archive ZIP du scénario | EXÉCUTÉ ET VÉRIFIÉ | `scripts/archive_scenario.py s1` : fichiers suivis par git uniquement + MANIFEST SHA-256 ; contrôlé : aucun fichier de `build/`, `progress/`, réponses ou copie de secours ; 7 blocs S1 présents, chiffrés |
| Publications FR/EN | PROPOSÉ | `publications/*/02_s1_*` : chiffres tirés de CAP-S1-002, 005, 008, 011, 014, 017 ; fils ≤ 280 caractères (check_publications OK) ; publication par l'élève seulement |
| Épreuves de l'élève (pages blanches, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 232 tests pytest PASS (1 test GPU désélectionné), 12 tests UI PASS (12 pages),
ruff propre, ci-verify OK. Chacun des 5 bugs de `fenetres` change la sortie sur au moins un tirage ;
la génération retire les cas jusqu'à ce que le bug tiré soit visible (le bug `<=` n'apparaît que si
n − L est un multiple du stride).

Compte rendu de l'auditeur : publications relues chiffre par chiffre contre les captures ; deux
précisions apportées avant commit (phrase exacte de l'expérience et « à l'ordre près » dans le message 4
des fils). Les vitesses citées sont celles du CPU de l'IA et le disent. L'archive ne contenait pas les
publications : corrigé dans le script.

## Livraison 11 — S2-1 Perte, perplexité, pré-entraînement (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord, état rouge capturé | EXÉCUTÉ ET VÉRIFIÉ | commit 3fbd956 ; CAP-S2-001 |
| Perte, évaluation, planning, boucle, points de contrôle | EXÉCUTÉ ET VÉRIFIÉ | 15 tests + 3 tests du script (CAP-S2-002) : CE = PyTorch (1e-6), logits de 1e4, gradient softmax − one-hot (1e-12, float64), tenseur doré (1e-5), suite cyclique apprise (perte finale ≤ 0,014 sur 4 graines × 2 réglages de rognage, seuil 0,05), reprise exacte depuis un point de contrôle |
| Corpus figé | EXÉCUTÉ ET VÉRIFIÉ | `data/corpus/` : 13 fichiers texte + 19 fichiers code du dépôt, 72 096 tokens GPT-2 ; SHA-256 vérifiées ; un corpus modifié est refusé (test) |
| Expériences | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-003 : perte naïve nan dès exp(89) en float32 ; perte initiale 10,6683 < ln V ; expérience 4b : sous ln V avec la tête liée (3 graines), au-dessus avec une tête séparée (3 graines), 16,18 % de positions répétées ; un batch surappris : 10,8095 -> 0,0063 en 200 pas |
| Pré-entraînement CPU | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-004 : 11 453 760 paramètres, 630 pas, 645 120 tokens en 492,9 s (1 309 tokens/s, évaluations comprises ; quelques commandes légères tournaient en parallèle) ; train 10,595 -> 2,360, val 10,532 -> 3,732 ; écart 1,37 au dernier pas, la val baisse encore de 0,07 sur les 230 derniers pas |
| Pré-entraînement GPU (`--device cuda`, preset gpu) et `test_un_pas_sur_gpu` | NON TESTÉ | pas de GPU chez l'IA ; commandes données à l'élève, capture attendue CAP-S2-USER-GPU |
| Banc d'essai en CSV | EXÉCUTÉ ET VÉRIFIÉ | entropie croisée avant + arrière : 223,2 / 823,3 ms (main) contre 146,9 / 669,0 ms (PyTorch) à N = 1 024 / 4 096 ; variabilité notée (190,0 ms pour PyTorch à N = 1 024 à la première exécution) |
| Porte S2-1, bloc scellé par la clé S1-EXAM | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S1-EXAM bloc_suivant=OK ; CAP-LOCK-S2-1 ; 30 tirages : références déterministes, chacun des 5 bugs d'`evaluate`, 2 fausses CE et 4 faux `train_step` détectés, 3 variantes correctes acceptées ; pire génération 1,05 s |
| Guide HTML | EXÉCUTÉ ET VÉRIFIÉ | 12 tests UI PASS (13 pages) ; graphique vérifié à l'œil en clair et en sombre, infobulle au survol ; CAP-UI-S2-1-* dans le bloc |
| Page blanche, explication, Anki, récitation | PROPOSÉ | à réaliser par l'élève (Phase B) ; squelette : 15 tests rouges sans erreur de collection ; copie de la référence via IMPL : 15 PASS |

Compte rendu QA : 252 tests pytest PASS (2 tests GPU désélectionnés), 12 tests UI PASS, ruff propre,
ci-verify OK, tenseurs dorés et corpus vérifiés. Défauts trouvés avant publication : ERR-0014 (un bug
d'`evaluate` invisible sur 1 tirage sur 30 : la génération exige désormais que chaque bug connu soit
visible) et ERR-0015 (graduations arrondies du graphique).

Compte rendu de l'auditeur : (1) perte initiale sous ln V : hypothèse de la tête liée testée avant
toute explication (expérience 4b, 3 graines par réglage) ; le guide parle d'une « lecture compatible
avec ces mesures », pas d'une preuve du mécanisme. (2) La courbe de validation ne remonte pas : le
guide décrit un écart qui se creuse, sans inventer de minimum. (3) Pistes pour réduire l'écart (plus
de données, modèle plus petit, dropout, arrêt précoce) dites non testées. (4) Rôle de l'échauffement :
présenté comme la raison usuelle, aucun planning comparé. (5) Débit de 1 309 tokens/s : évaluations
comprises, commandes légères en parallèle, mentionné.

## Livraison 12 — S2-2 Décodage (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord, état rouge capturé | EXÉCUTÉ ET VÉRIFIÉ | commit 54b0f47 ; CAP-S2-005 |
| Température, top-k, top-p, tirage, génération | EXÉCUTÉ ET VÉRIFIÉ | 21 tests (CAP-S2-007, refaite après ERR-0016) : égalités au seuil du top-k, noyau minimal, tenseur doré (1e-5), fréquences = softmax(z / T) à 0,01 sur 40 000 tirages, glouton = S1-6, eos par ligne ; tests de mutation : arrêt au 1er eos du batch, absence de remplissage et absence d'arrêt quand tout est fini sont tous trois rouges |
| Expériences sur le modèle de S2-1 | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-006 : entropie 0,012 / 0,417 / 3,001 / 7,198 nats à T = 0,5 / 1 / 1,5 / 2 ; noyau p = 0,9 de 1 à 31 800 tokens (médiane 227) ; répétition des 4-grammes 0,464 en glouton (1 suite pour 5 graines) contre 0,082 / 0,037 / 0,000 ; graine 42 reproductible |
| Vocabulaire du corpus | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-008 : 3 409 tokens distincts sur 50 257 ; « bipartisan » et « Sanskrit » absents, « derivative » présent |
| Banc d'essai en CSV | EXÉCUTÉ ET VÉRIFIÉ | B = 1 : glouton 0,074 ms, top-k 1,643 ms, top-p 5,331 ms, forward 20,682 ms ; B = 8 : 0,251 / 12,249 / 19,318 / 112,425 ms (CPU de l'IA) |
| Décodage sur GPU | NON TESTÉ | pas de GPU chez l'IA ; le code suit le device du modèle ; aucun chiffre GPU donné |
| Porte S2-2, bloc scellé par la clé S2-1 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S2-1 bloc_suivant=OK, S2-2 fragments=OK ; CAP-LOCK-S2-2 ; 30 tirages : références déterministes, 2 faux top-p, les 5 bugs de `sample_next` et un `generate` qui ignore eos détectés ; variantes correctes en boucles Python acceptées ; pire génération 0,57 s |
| Guide HTML | EXÉCUTÉ ET VÉRIFIÉ | 12 tests UI PASS (14 pages) ; contraste min 4,86:1 (clair) et 6,41:1 (sombre) sur S2-2 ; CAP-UI-S2-2-* dans le bloc |
| Page blanche, explication, Anki, récitation | PROPOSÉ | à réaliser par l'élève (Phase B) ; squelette : 21 tests rouges sans erreur de collection ; copie de la référence via IMPL : 21 PASS |

Compte rendu QA : 275 tests pytest PASS (2 tests GPU désélectionnés), 12 tests UI PASS, ruff propre,
ci-verify OK, tenseurs dorés vérifiés. Défauts trouvés avant publication : ERR-0016 (test eos par
ligne trop faible, trouvé par mutation) et ERR-0017 (capture refaite non recopiée dans le bloc scellé).

Compte rendu de l'auditeur : (1) les extraits de texte du guide (4.7) ont été comparés caractère par
caractère à CAP-S2-006 (59 espaces comptés après `def forward(self, x):\n`). (2) « Tokens étrangers au
corpus » : affirmation d'abord non mesurée, remplacée par une mesure (CAP-S2-008) avant publication.
(3) Les fragments communs aux deux débuts à T = 1,5 sont présentés comme une lecture, pas une mesure.
(4) Coût de top-p : « environ le quart d'un forward » ne valait qu'à B = 1 ; le guide donne les deux
rapports (B = 1 et B = 8). (5) Piège du top-k : formulation corrigée (« au plus k − 1 tokens »). (6) Aucun
réglage n'est présenté comme donnant un bon texte : le modèle de S2-1 a vu 72 096 tokens.

## Livraison 13 — S2-3 Poids publiés de GPT-2 (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord, état rouge capturé | EXÉCUTÉ ET VÉRIFIÉ | commit de1191d ; CAP-S2-009 (module absent : erreur de collection) |
| Lecture, conversion, chargement tout-ou-rien | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-011 : 15 tests PASS (dont 3 sur les poids publiés), 1 test GPU désélectionné ; tenseur doré au format OpenAI (1e-5) ; égalité avec transformers sur un GPT minuscule ; échec sans modification du modèle |
| Poids publiés intacts et égaux à la référence | EXÉCUTÉ ET VÉRIFIÉ | SHA-256 et taille vérifiés (548 105 171 octets, révision figée) ; CAP-S2-010 : 160 tenseurs, en-tête de 14 283 octets, 12 masques ; écart relatif aux logits de transformers 3,8e-7 (phrase du test) et 1,4e-5 (1 024 tokens), argmax identique à 100 % ; 124 439 808 paramètres |
| Tests de mutation du chargeur | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-013 : 5 mutants sur 5 tués (c_proj non transposé, c_attn.bias perdu, alias au lieu de copie, tête non liée, formes non vérifiées) |
| Expériences | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-010 : c_proj non transposé ne lève aucune erreur, la perte passe de 4,834 à 8,586 ; sur notre corpus, à T = 128, GPT-2 fait moins bien que le modèle de S2-1 sur le texte (4,834 contre 4,596) et à peu près pareil sur le code (3,215 contre 3,233) ; à T = 1 024 : 3,719 et 2,332 ; répétition des 4-grammes 0,835 en glouton |
| Budget mémoire | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-012 : calcul, pas une mesure GPU ; AdamW fp32 hors activations : 1,85 Gio (124M) à 23,21 Gio (xl) |
| Banc d'essai en CSV | EXÉCUTÉ ET VÉRIFIÉ | chargement 1,67 s ; forward 82,3 / 921,4 / 637,4 ms ; 24,6 tokens/s (CPU de l'IA) ; le guide signale l'écart avec le passage précédent (116,7 ms) |
| Poids sur GPU | NON TESTÉ | pas de GPU chez l'IA ; `test_poids_sur_gpu` est marqué `gpu`, à lancer par l'élève ; aucun chiffre GPU donné |
| Porte S2-3, bloc scellé par la clé S2-2 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S2-2 bloc_suivant=OK, S2-3 fragments=OK, aucun secret en clair ; CAP-LOCK-S2-3 ; 30 tirages sur 30 sans problème, pire génération 0,10 s ; les 6 bugs de conversion et les 4 bugs de chargement sont détectés |
| Guide HTML | EXÉCUTÉ ET VÉRIFIÉ | 12 tests UI PASS (15 pages) ; contraste min 4,86:1 (clair) et 6,41:1 (sombre) sur S2-3 ; CAP-UI-S2-3-* dans le bloc |
| Page blanche, explication, Anki, récitation | PROPOSÉ | à réaliser par l'élève (Phase B) ; squelette : 13 échecs et 2 erreurs de fixture, sans erreur de collection |

Compte rendu QA : 292 tests pytest PASS (3 tests GPU désélectionnés), 12 tests UI PASS, ruff propre,
ci-verify OK, tenseurs dorés vérifiés, captures du bloc identiques à `captures/`. Défaut trouvé avant
publication : ERR-0018 (génération de la porte sans fin). Les tests sur les poids échouent si le fichier
manque : la CI les télécharge (avec cache) au lieu de les sauter. `transformers` est importé directement :
son absence fait échouer le test au lieu de le sauter.

Compte rendu de l'auditeur : (1) deux écarts relatifs (3,5e-7 et 1,4e-6) venaient de scripts jetables ;
ils ont été retirés et remplacés par des mesures capturées (expérience 4 de CAP-S2-010). (2) La marge du
test (1e-5 contre 3,8e-7 mesuré) est écrite dans le test avec sa capture. (3) La licence des poids est
celle de la fiche du modèle à la révision figée (« license: mit »), citée dans CREDITS. (4) Le budget
mémoire est présenté comme un calcul, pas comme une mesure sur RTX 3050. (5) « GPT-2 fait moins bien sur
notre texte » ne vaut qu'à T = 128 ; le guide donne aussi T = 1 024. (6) Les temps du banc sont présentés
comme variables d'une exécution à l'autre, avec les deux passages.

## Livraison 14 — S2-4 Fine-tuning de classification (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord, état rouge capturé | EXÉCUTÉ ET VÉRIFIÉ | commit fdbfa41 ; CAP-S2-014 (module absent : erreur de collection) |
| Données, lots, tête, gel, lecture, mesures, entraînement | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-017 : 17 tests PASS, 1 test GPU désélectionné ; tenseur doré (1e-5) ; lot complété = chaque message seul (1e-6) ; entraînement = boucle AdamW écrite à la main (1e-5) ; gelés intacts bit à bit |
| Jeu de données figé | EXÉCUTÉ ET VÉRIFIÉ | SHA-256 du fichier vérifié (477 907 octets) ; 5 574 SMS, 747 spam ; 5 171 distincts, 0 texte à deux étiquettes (CAP-S2-019) ; aucun texte commun entre train et test |
| Tests de mutation | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-016 : 9 mutants sur 9 tués, chacun par le test visé (après ERR-0019 : premier passage réel 6/9) |
| Fine-tuning de GPT-2 124M | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-015 : test de 1 035 SMS, exactitude 0,9845, précision 0,9137, rappel 0,9695, F1 0,9407 (12 FP, 4 FN) ; « toujours ham » 0,8734 ; seuil 0,7 choisi sur la validation -> F1 test 0,958 ; tête seule F1 0,7516 ; lecture en −1 F1 0,4425 ; 156 s pour 4 époques sur le CPU de l'IA |
| Banc d'essai en CSV | EXÉCUTÉ ET VÉRIFIÉ | pas de 8 SMS : 273,1 / 317,6 / 1 095,2 ms (0, 1, 12 blocs entraînés) ; inférence 66,3 SMS/s (CPU de l'IA) |
| Classification sur GPU, `--blocs 12` | NON TESTÉ | pas de GPU chez l'IA ; `test_classification_sur_gpu` marqué `gpu` ; commandes données à l'élève ; mémoire GPU présentée comme une estimation |
| Porte S2-4, bloc scellé par la clé S2-3 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S2-3 bloc_suivant=OK, S2-4 fragments=OK, aucun secret en clair ; CAP-LOCK-S2-4 ; 30 tirages sur 30 : réponses recalculées par le module, les 4 bugs de lecture et les 4 bugs d'entraînement détectés, variantes correctes (gather, boucle, perte de S2-1) acceptées ; pire génération 1,54 s |
| Guide HTML | EXÉCUTÉ ET VÉRIFIÉ | 12 tests UI PASS (16 pages) ; contraste min 4,86:1 (clair) et 6,41:1 (sombre) sur S2-4 ; CAP-UI-S2-4-* dans le bloc |
| Page blanche, explication, Anki, récitation | PROPOSÉ | à réaliser par l'élève (Phase B) ; squelette : 17 échecs sans erreur de collection ; référence via la commande de la page blanche : 17 PASS |

Compte rendu QA : 311 tests pytest PASS (4 désélectionnés : tests GPU), 12 tests UI PASS, ruff propre,
ci-verify OK, tenseurs dorés vérifiés, captures du bloc identiques à `captures/`. Défaut trouvé avant
publication : ERR-0019. La commande de la page blanche lancée sur la référence a révélé un test qui
chargeait S2-3 par `load()`. Ce faux échec rendait le premier passage de mutation trompeur. Les trois tests
faibles qu'il cachait ont été renforcés.

Compte rendu de l'auditeur : (1) les ids de tokens de l'exemple de remplissage étaient écrits de mémoire ;
ils ont été vérifiés et capturés (CAP-S2-018). (2) « aucun texte à deux étiquettes » venait d'un script
jetable ; capturé (CAP-S2-019). (3) Explication des doublons (« publicités en masse ») retirée : non
mesurée. (4) Estimation mémoire GPU corrigée : 0,08 Gio (gradients et moments, 12 octets par paramètre)
au lieu de 0,11 Gio, qui comptait deux fois les poids ; présentée comme une estimation non mesurée.
(5) L'effondrement de la lecture en −1 est mesuré ; son explication (lots mélangés à l'entraînement, triés
à l'évaluation) est présentée comme probable, non vérifiée. (6) Aucun SMS du jeu n'est reproduit : les
messages d'exemple sont écrits pour l'occasion. (7) Un lien (article GPT-1) retiré du pack : hôte
inaccessible depuis l'environnement de l'IA, donc non vérifié ; le DOI de l'article du jeu est relevé sur
la page UCI.

## Livraison 15 — S2-5 Fine-tuning d'instructions (2026-12-09)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord, état rouge capturé | EXÉCUTÉ ET VÉRIFIÉ | commit d72d735 ; CAP-S2-020 (module absent : erreur de collection) |
| Format, lots masqués, ignore_index, évaluation, entraînement, génération, mesure | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-021 : 14 tests PASS, 1 test GPU désélectionné ; tenseur doré (1e-5) avec gradient exactement nul aux positions ignorées ; égalité avec `F.cross_entropy(ignore_index)` de PyTorch (1e-6) ; lots construits à la main ; tokens GPT-2 réels du format |
| Tests de mutation | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-023 : 15 mutants sur 15 tués ; le script affiche les tests qui tuent chaque mutant (contrôle demandé par ERR-0019) : aucun test n'échoue pour tous |
| Fine-tuning d'instructions de GPT-2 124M | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-022 : base 0,000 ; masqué 0,425 (68/160) ; sans masque 0,344 (55/160) ; perte val (réponse seule) 4,2372 → 0,7230 (masqué) et 0,9047 (sans masque) ; « first » 0,00 ; reformulations 0,00 et 0,15 ; 271 s pour 3 époques sur le CPU de l'IA. Taux et nombre d'époques choisis sur la validation lors d'un essai préalable non capturé ; le test n'a servi qu'une fois. Une seule graine par variante : l'écart masqué / sans masque n'est pas présenté comme établi |
| Banc d'essai en CSV | EXÉCUTÉ ET VÉRIFIÉ | pas complet de 8 exemples 836,8 ms (345 tokens/s) ; génération gloutonne sans cache 20,0 tokens/s (CPU de l'IA) |
| Fine-tuning sur GPU | NON TESTÉ | pas de GPU chez l'IA ; `test_instructions_sur_gpu` marqué `gpu` ; commande `--device cuda` donnée à l'élève ; mémoire présentée comme une estimation non mesurée (environ 1,85 Gio sans les activations) |
| Porte S2-5, bloc scellé par la clé S2-4 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S2-4 bloc_suivant=OK, S2-5 fragments=OK, aucun secret en clair ; CAP-LOCK-S2-5 ; 30 tirages sur 30 : réponses recalculées par le module, 5 bugs de perte, 4 d'évaluation et 5 de génération détectés, variantes correctes (PyTorch, poids 0/1, tenseurs et softmax) acceptées ; pire génération 22,9 s (mesurée pendant un entraînement concurrent) |
| Guide HTML | EXÉCUTÉ ET VÉRIFIÉ | 12 tests UI PASS (17 pages) ; contraste min 4,86:1 (clair) et 6,41:1 (sombre) sur S2-5 ; CAP-UI-S2-5-* dans le bloc |
| Page blanche, explication, Anki, récitation | PROPOSÉ | à réaliser par l'élève (Phase B) ; squelette : 13 échecs sans erreur de collection (le test du jeu donné passe) ; référence via la commande de la page blanche : 14 PASS |

Compte rendu QA : 327 tests pytest PASS (5 désélectionnés : tests GPU), 12 tests UI PASS, ruff propre,
ci-verify OK, tenseurs dorés vérifiés et régénérés à l'identique, captures du bloc identiques à
`captures/`. Avant le commit « tests d'abord », deux attentes fausses de mon brouillon de tests ont été
corrigées (recadrage au contexte : [8, 8] et non [0, 0] ; prompt de 6 mots et non 4) : aucune n'a été
commitée.

Compte rendu de l'auditeur : (1) trois liens (documentation PyTorch, deux articles arXiv) n'ont pas pu être
ouverts depuis l'environnement de l'IA : non cités ; la valeur par défaut d'`ignore_index` est lue dans le
PyTorch installé (CAP-S2-025). (2) « Le cache viendra plus tard » retiré : non prévu au programme.
(3) « C'est la variété des consignes qui apprend à généraliser » remplacé par ce que montrent nos mesures
(consigne « first », reformulations). (4) L'explication des échecs sur spell et add est présentée comme une
hypothèse non vérifiée. (5) parity à 0,60 sur 20 exemples est présenté comme à peine au-dessus du hasard.
(6) ERR-0020 : capture des expériences refaite pour remettre les sections dans l'ordre ; seuls les temps
changent, le guide cite la seconde exécution.

## Livraison 16 — S2-6 Option Colab ou Kaggle : reproduction GPT-2 sur GPU distant (2026-12-10)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord, état rouge capturé | EXÉCUTÉ ET VÉRIFIÉ | partie 1 : commit 75f702d, CAP-S2-026 (module absent) ; partie 2 : commit a837e52, CAP-S2-030 (15 tests rouges) |
| Budget mémoire, point de contrôle atomique, reprise, fin de session, carnet, scan | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-032 : 31 tests PASS, 2 tests GPU désélectionnés ; tenseur doré `golden/S2-6` (1e-5) ; écriture atomique vérifiée par un `torch.save` qui échoue ; reprise bit à bit avec dropout |
| Reproduction réduite façon build-nanogpt | EXÉCUTÉ ET VÉRIFIÉ (CPU) | accumulation égale à un grand lot (perte et norme à 1e-5) ; espion sur l'attention fusionnée ; lr du planning appliqué ; rognage ; lots par (pas, micro-lot) ; boucle coupée puis reprise identique ; ligne de commande et journal sans doublon ; recette relue dans `train_gpt2.py` et `fineweb.py` (dépôt build-nanogpt) |
| Tests de mutation | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-029 : 38 mutants sur 38 tués, avec les tests qui tuent chacun. Exécution faite avant l'ajout de docstrings à 8 fonctions (aucun changement de comportement ; aucun motif de mutant ne touche ces lignes) |
| Données FineWeb-Edu | EXÉCUTÉ ET VÉRIFIÉ (constantes) / EXÉCUTÉ PAR L'UTILISATEUR (téléchargement) | CAP-S2-031 : révision, taille (2 152 819 114 octets), SHA-256 et licence (odc-by) relus auprès de Hugging Face ; les 2,15 Go ne sont téléchargés que dans le carnet de l'élève ; `data/fineweb_edu/` ignoré par git (ERR-0023) |
| Expériences et banc en CSV | EXÉCUTÉ ET VÉRIFIÉ | CAP-S2-028, 11 sections ; miniature : perte 10,833 → val 8,481 en 120 pas (102 ms par pas), coupure avant le pas 76 et reprise au pas 60 identiques bit à bit ; attention fusionnée : écart 6,56e-07, 329,9 ms contre 337,5 ms sur CPU (pas de différence nette) |
| Reproduction sur GPU (Colab, Kaggle, RTX 3050) | EXÉCUTÉ PAR L'UTILISATEUR (à venir) / NON TESTÉ par l'IA | pas de GPU chez l'IA ; carnet prêt à lancer, avec points de contrôle sur Drive ou /kaggle/working et reprise automatique ; aucune vitesse, durée, pic mémoire ni perte finale n'est annoncé ; sections 3 et 11 des expériences et 2 tests marqués `gpu` à lancer par l'élève |
| Budget cloud | EXÉCUTÉ ET VÉRIFIÉ | 0 € : Colab et Kaggle gratuits ; aucun service payant proposé |
| Porte S2-6, bloc scellé par la clé S2-5 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S2-5 bloc_suivant=OK, S2-6 fragments=OK, aucun secret en clair ; CAP-LOCK-S2-6 (0/8 puis 8/8, fragments masqués) ; 30 tirages sur 30 : réponses recalculées par le module, tous les bugs connus détectés (5 + 5 + 6 + 4 + 7 + 5), variantes correctes acceptées (module, `mkstemp`, indices explicites, plan réécrit indépendamment), élève de référence complet ; pire génération 13,9 s |
| Guide HTML | EXÉCUTÉ ET VÉRIFIÉ | 12 tests UI PASS (18 pages) ; contraste min 6,41:1 (sombre) sur S2-6 ; CAP-UI-S2-6-* dans le bloc |
| Page blanche, explication, Anki, récitation | PROPOSÉ | à réaliser par l'élève (Phase B) ; squelette généré depuis la référence (28 fonctions vidées, carnet et ligne de commande donnés) : 30 échecs sans erreur de collection, le test du carnet passe ; référence via la commande de la page blanche : 31 PASS ; 23 cartes Anki, dont les 11 de la porte |

Compte rendu QA : 360 tests pytest PASS (7 désélectionnés : tests GPU), 12 tests UI PASS, ruff propre, ci-verify OK, tenseurs dorés vérifiés et
régénérés à l'identique, carnet à jour. Les premières mesures de temps des expériences ont été prises
pendant deux autres calculs (mutation et robustesse) : jetées, CAP-S2-028 refaite sur une machine libre.

Compte rendu de l'auditeur : (1) aucune donnée GPU n'est présentée : statut « EXÉCUTÉ PAR L'UTILISATEUR »
dans le guide, sans chiffre. (2) La licence de build-nanogpt vient de la section « License » de son README :
le dépôt n'a pas de fichier LICENSE, c'est écrit tel quel dans CREDITS. (3) FineWeb-Edu : licence et
citation lues dans la fiche du jeu à la révision figée ; les conditions de CommonCrawl sont mentionnées.
(4) Les liens vers Colab et Kaggle n'ont pas été ouverts depuis l'environnement de l'IA : non donnés dans
le pack NotebookLM. (5) « Aucune perte finale n'est promise » : le guide ne compare au modèle de Karpathy
que par le nombre de tokens. (6) L'écart de 68 189 octets du point de contrôle est décrit sans être
détaillé. (7) Le scan trouve un chemin du conteneur de l'IA dans CAP-I-001 : anomalie déjà notée en
Livraison 3, citée dans le guide comme exemple.

## Livraison 17 — Examen S2 et fin du scénario S2 (2026-12-10)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Porte d'examen S2, bloc scellé par la clé S2-6 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S2-6 bloc_suivant=OK, S2-EXAM fragments=OK, aucun secret en clair ; CAP-LOCK-S2-EXAM (0/8 puis 8/8, fragments masqués) ; 30 tirages sur 30 : références déterministes, E1, E2 et E4 recalculés par les modules S2-1, S2-2 et S2-4, les 6 bugs de conversion, les 5 bugs de perte et les 6 bugs d'accumulation détectés, variantes correctes acceptées (`convert_hf` et `cross_entropy` des modules, accumulation par une seule rétropropagation sur la moyenne, perte de S2-5 divisée à la fin), rognage actif au premier pas, élève de référence complet ; pire génération 1,72 s |
| Copie de secours du scénario S2 | EXÉCUTÉ ET VÉRIFIÉ | CAP-SECOURS-S2 : dossier temporaire, phrase factice ; mauvaise clé et phrases différentes refusées, clé absente du fichier chiffré, lecture masquée, journal sans secret |
| Guide de l'examen | EXÉCUTÉ ET VÉRIFIÉ | 13 tests UI PASS (19 pages) ; contraste min 5,47:1 (clair) et 8,38:1 (sombre) sur S2-EXAM ; CAP-UI-S2-EXAM-* dans le bloc ; chiffres cités relus contre CAP-S2-003, 010, 015, 022 et 028 |
| Blocs chiffrés : un fichier par bloc (ERR-0024) | EXÉCUTÉ ET VÉRIFIÉ | avertissement GitHub au push d'ab1a5f5 (`locked-data.js` 56,76 Mo) ; 17 fichiers de 2,2 à 6,9 Mo dans `guides/assets/locked/` ; test UI « blocs chiffrés chargés à la demande » : rien chargé à l'ouverture de l'accueil, seul le bloc demandé ensuite (`file://`) ; `build_guides_data.py --check` OK |
| Rejeu sur clone neuf | EXÉCUTÉ ET VÉRIFIÉ | CAP-TEST-S2 (commit 37a9d80) : 362 tests PASS (7 tests GPU désélectionnés), page blanche I-1 à S2-6 sur la référence, mutants 5/5, 9/9, 15/15, 38/38 tués, tenseurs dorés identiques, VERDICT OK, Rust OK, 13 tests UI PASS, REPRODUCTION OK ; poids GPT-2 et jeu SMS retéléchargés et vérifiés par SHA-256 |
| Archive ZIP du scénario | EXÉCUTÉ ET VÉRIFIÉ | `scripts/archive_scenario.py s2` (commit f87d787) : 386 fichiers suivis par git + MANIFEST SHA-256, 74,3 Mio ; contrôlé : sommes du MANIFEST justes, aucun fichier de `build/`, `progress/`, `data/`, réponses ni copie de secours ; les 7 blocs S2 (dans `locked/` et `guides/assets/locked/`) et leurs 7 portes, aucun bloc d'un autre scénario |
| Publications FR/EN | PROPOSÉ | `publications/*/03_s2_*` : chiffres tirés de CAP-S2-003, 004, 006, 010, 015, 022, 028 ; fils ≤ 280 caractères (check_publications OK) ; aucun chiffre GPU ; publication par l'élève seulement |
| Épreuves de l'élève (pages blanches S2-1 à S2-6, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) ; la reproduction GPU de S2-6 reste facultative et n'entre pas dans l'examen |

Compte rendu QA : 362 tests pytest PASS (7 désélectionnés : tests GPU), 13 tests UI PASS, ruff propre,
ci-verify OK, tenseurs dorés vérifiés et régénérés à l'identique. Pour que le bug « rognage dans la boucle »
soit visible, le seuil de rognage vaut la moitié de la norme du premier gradient moyen (vérifié à chaque
tirage) ; pour que « pas de division par n » le soit aussi quand le rognage normalise le gradient, la porte
rejoue l'entraînement sans rognage (clip = None).

Compte rendu de l'auditeur : (1) les chiffres de l'indice 2 de l'oral (10,6683 et 0,9407) et ceux du
guide viennent des captures citées, relus dans ce rapport. (2) La mémoire du tableau d'en-tête est une
estimation, écrite comme telle. (3) Le guide rappelle qu'aucune mesure GPU n'est donnée par l'IA et que
0,425 contre 0,344 (une seule graine) n'est pas un écart établi.
(4) Publications relues chiffre par chiffre contre les captures avant commit ; deux phrases corrigées :
« le petit modèle l'a appris par cœur » était faux (4,596 est mesuré sur des tokens de validation,
CAP-S2-010), remplacé par ce qui est mesuré ; « le dernier bloc entraîné » omettait ln_f et la tête
(CAP-S2-015). L'écart train / val est décrit sans parler de surapprentissage établi (la validation
baisse encore, CAP-S2-004). (5) Pour S3-1, les poids de Llama 3.2 sont soumis à l'accord de licence de
Meta (accès refusé sans compte : HTTP 401) : l'IA n'utilise pas les copies non verrouillées republiées
par des tiers ; les poids réels viendront d'un petit checkpoint d'architecture Llama sous Apache 2.0,
et Llama 3.2 1B sera une étape facultative de l'élève, avec son propre compte.

## Livraison 18 — S3-1 De GPT-2 à Llama 3 (2026-12-15)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord (RMSNorm, RoPE et llama3, SwiGLU, GQA, cache KV, modèle, chargement) | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-001 : rouge (module absent) ; CAP-S3-002 : 32 tests PASS, 1 test GPU désélectionné |
| Logits comparés à Hugging Face, configuration miniature | EXÉCUTÉ ET VÉRIFIÉ | `LlamaForCausalLM` de transformers instanciée avec la même config, poids perturbés : 5 variantes (GQA, tête liée, MQA, MHA, rope llama3), atol 1e-5 en float32 |
| Poids réels d'un petit checkpoint | EXÉCUTÉ ET VÉRIFIÉ | SmolLM2-135M (Apache-2.0), révision épinglée 93efa2f, 3 fichiers vérifiés par SHA-256 ; écart de logits avec transformers : 0 sur 3 invites (CAP-S3-003) ; génération gloutonne avec cache identique à `generate` de transformers sur 12 jetons |
| Tenseur doré S3-1 | EXÉCUTÉ ET VÉRIFIÉ | `golden/S3-1/llama_mini.safetensors` calculé en float64 par boucles écrites à la main ; écart 4,29e-06 ; `verify.py` 15 fichiers OK, régénération identique |
| Cache KV : vitesse et mémoire | EXÉCUTÉ ET VÉRIFIÉ (CPU) | CAP-S3-003 : préfixe 8 → 28,4 contre 11,9 jetons/s, préfixe 200 → 26,6 contre 3,6 ; sorties identiques ; 9 216 000 octets mesurés = formule ; `benchmarks/results/s3_1_llama_cpu.csv` (les temps varient d'une machine à l'autre) |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-004 : 24/24 tués (après correction d'ERR-0025) |
| Porte S3-1, bloc scellé par la clé S2-EXAM | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S2-EXAM bloc_suivant=OK, S3-1 fragments=OK, aucun secret en clair ; CAP-LOCK-S3-1 (0/8 puis 8/8, fragments masqués) ; 30 tirages sur 30 : E1, E2, E3, E6 recalculés par le module, E4 accepté en SDPA (`enable_gqa`) et en boucle, 5 bugs GQA et 5 bugs de cache détectés, élève de référence complet ; pire génération 0,29 s |
| Guide, compagnons, page blanche | EXÉCUTÉ ET VÉRIFIÉ | 13 tests UI PASS ; contraste S3-1 4,86:1 (clair) et 6,41:1 (sombre) ; CAP-UI-S3-1-* dans le bloc ; Anki 16 cartes ; NotebookLM 6 sources ; squelette de page blanche : 30 échecs et 2 erreurs avant implémentation |
| Exécution GPU de S3-1 | EXÉCUTÉ PAR L'UTILISATEUR (à venir) / NON TESTÉ par l'IA | test marqué `gpu`, jamais supprimé ; l'IA n'a pas de GPU NVIDIA |
| Llama 3.2 1B (poids de Meta) | PROPOSÉ | étape facultative de l'élève avec son propre compte Hugging Face ; aucun miroir tiers |
| Épreuves de l'élève (page blanche, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 396 tests pytest PASS (8 désélectionnés : tests GPU), 13 tests UI PASS, ruff propre,
ci-verify OK, tenseurs dorés vérifiés. Deux tests renforcés pendant la livraison : la zone haute
fréquence de llama3 n'existait pas avec un contexte d'origine de 16 (passé à 64, le test n'est pas
affaibli) ; le test « génération avec et sans cache identiques » ne tuait pas le mutant « renvoie toute
la suite » sans les vrais poids (poids perturbés et contrôle de variété ajoutés).

Compte rendu de l'auditeur : (1) le premier passage des mutants lançait les tests de S2-5 (ERR-0025) :
ce faux « 24/24 » n'a jamais été commité, la capture a été refaite. (2) Les constantes llama3
(8, 1, 4, 8192) sont citées depuis le code de transformers ; appliquées aux fréquences de SmolLM2, elles
servent d'illustration, ce modèle ne les utilise pas. (3) La licence de SmolLM2 a été relue sur la fiche
à la révision épinglée ; CREDITS cite l'article arXiv 2502.02737 tel que la fiche le cite, sans liste
d'auteurs non vérifiée. (4) La mémoire du tableau d'en-tête est une estimation, écrite comme telle.
(5) Les vitesses du cache sont des mesures CPU de cette machine, un seul passage : le guide précise
qu'elles « varient d'une exécution à l'autre et ne disent rien de ta machine ».

## Livraison 19 — S3-2 Qwen3 : QK-norm (2026-12-15)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord (QK-norm, scores bornés, head_dim, config, cache KV, modèle, chargement, gabarit) | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-005 : rouge (module absent) ; CAP-S3-006 : 30 tests PASS, 1 test GPU désélectionné ; deux tests ajoutés après l'implémentation (ERR-0026), aucun affaibli |
| Logits comparés à Hugging Face, configuration miniature | EXÉCUTÉ ET VÉRIFIÉ | `Qwen3ForCausalLM` de transformers instanciée avec la même config, poids perturbés : 5 variantes (GQA, tête liée, MQA, MHA, head_dim 8), atol 1e-5 en float32 |
| Poids réels d'un petit checkpoint | EXÉCUTÉ ET VÉRIFIÉ | Qwen3-0.6B (Apache-2.0), révision épinglée c1899de, 4 fichiers vérifiés par SHA-256 ; écart de logits avec transformers 1,43e-05, 1,29e-05 et 4,91e-05 pour des logits de 19 à 22 (tolérance relative 1e-5) ; cause vérifiée : division par √128 contre multiplication par 128^-0,5, écart 0 avec la multiplication (CAP-S3-007) ; conversation gloutonne et arrêt à `<\|im_end\|>` identiques à transformers |
| Gabarit de conversation | EXÉCUTÉ ET VÉRIFIÉ | égal au gabarit publié (`apply_chat_template`) sur 12 cas : 3 conversations × réflexion coupée ou permise × invite de génération ; cas hors périmètre refusés |
| Tenseur doré S3-2 | EXÉCUTÉ ET VÉRIFIÉ | `golden/S3-2/qwen3_mini.safetensors` calculé en float64 par boucles écrites à la main ; écart 5,60e-06 ; `verify.py` 16 fichiers OK, régénération identique |
| QK-norm sur les vrais poids | EXÉCUTÉ ET VÉRIFIÉ (CPU) | CAP-S3-007 : texte de 112 jetons, \|score\| max par bloc de 12,36 à 46,83, les 28 blocs sous leur borne ; projections brutes de 0,63 à 1 580,26 (poids entraînés avec la norme : comparaison écrite comme telle) ; W_q × 10 et W_k × 7 : écart 8,70e-06 |
| Cache KV et mémoire | EXÉCUTÉ ET VÉRIFIÉ (CPU) | 100 jetons : 22 937 600 octets mesurés = formule ; 896 Mio à 8 192 jetons en bfloat16 (calcul) ; pic de mémoire des expériences 6,8 Gio (`resource.getrusage`) ; `benchmarks/results/s3_2_qwen3_cpu.csv` (un passage, les temps varient) |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-008 : 27/27 tués, avec le nom des tests qui tuent chacun |
| Porte S3-2, bloc scellé par la clé S3-1 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S3-2 fragments=OK, mauvaises réponses et mauvaise clé refusées, aucun secret en clair ; CAP-LOCK-S3-2 (0/8 puis 8/8, fragments masqués) ; 30 tirages sur 30 : E1 accepte le module et une variante indépendante (SDPA, rotation complexe), 5 bugs détectés, E2 à E5 recalculés par le module, E6 : les 6 bugs du gabarit détectés et tous tirés au moins une fois ; pire génération 0,33 s |
| Guide, compagnons, page blanche | EXÉCUTÉ ET VÉRIFIÉ | 13 tests UI PASS ; contraste S3-2 4,86:1 (clair) et 6,41:1 (sombre) ; CAP-UI-S3-2-* dans le bloc ; Anki 17 cartes (les 10 cartes de la porte vérifiées) ; NotebookLM 6 sources ; squelette de page blanche : 26 échecs et 4 erreurs avant implémentation |
| Exécution GPU de S3-2 | EXÉCUTÉ PAR L'UTILISATEUR (à venir) / NON TESTÉ par l'IA | test marqué `gpu`, jamais supprimé ; l'IA n'a pas de GPU NVIDIA |
| Épreuves de l'élève (page blanche, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 428 tests pytest PASS (9 désélectionnés : tests GPU), 13 tests UI PASS, ruff propre, ci-verify OK, tenseurs dorés vérifiés.
Deux trous comblés pendant la livraison (ERR-0026) : l'eps de QK-norm n'était pas vérifié (assertion
en « ou ») et `chat` n'était appelé par aucun test ; les mutants correspondants sont tués.

Compte rendu de l'auditeur : (1) l'écart de 1e-5 avec transformers n'a pas été accepté tel quel : sa
cause est montrée dans la capture (écart 0 en multipliant par 128^-0,5), et le commentaire du test la
cite. (2) La colonne « sans QK-norm » de l'expérience 3 n'est pas un modèle sans QK-norm : les poids ont
été entraînés avec la norme ; le guide le dit. (3) Les raisons du choix de QK-norm par Qwen3 ne sont pas
attribuées au rapport technique (non vérifiées) ; seule l'idée de Henry et al. (2020) est citée, d'après
son résumé. (4) « environ 3 Gio de RAM » dans le README de l'exercice n'était pas mesuré : remplacé par
le pic mesuré (6,8 Gio). (5) La mesure du cache portait sur 56 jetons et non 100 : corrigée avant la
capture. (6) Les vitesses du banc sont des mesures CPU de cette machine, un seul passage.

## Livraison 20 — S3-3 MoE type DeepSeek-V3 (2026-12-16)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord (RoPE par paires, MLA, absorption, cache, routeur, MoE, équilibrage, modèle, chargement) | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-009 : rouge (module absent) ; CAP-S3-010 : 41 tests PASS, 1 test GPU désélectionné ; un test complété après l'implémentation (ERR-0027), aucun affaibli |
| Logits comparés à Hugging Face, configuration miniature (le modèle complet ne tient pas en mémoire) | EXÉCUTÉ ET VÉRIFIÉ | `DeepseekV3ForCausalLM` de transformers instanciée avec la même config, poids aléatoires : 6 variantes (base, q sans compression, RoPE par moitiés, sans renormalisation, un groupe, deux experts partagés) × mode naïf et absorbé, tolérance 1e-5 × max(1, \|logit\| max) ; écarts mesurés 9,54e-07 à 4,20e-06 (CAP-S3-011) |
| Ce qui vient du vrai DeepSeek-V3 | EXÉCUTÉ ET VÉRIFIÉ | config.json (SHA-256 cbf0b95d…) et les 58 × 256 biais de routage (SHA-256 36bab59b…), révision épinglée e815299, lus par morceaux (61 Ko) ; 671 026 404 352 paramètres et 36 625 603 584 activés recalculés, conformes aux 671 et 36,6 milliards de la fiche ; aucun poids de modèle téléchargé |
| Tenseur doré S3-3 | EXÉCUTÉ ET VÉRIFIÉ | `golden/S3-3/deepseek_mini.safetensors` calculé en float64 par boucles écrites à la main, graine 3302 (première dont chaque choix d'expert gagne d'au moins 1e-3) ; écarts 2,26e-06 (naïf) et 3,64e-06 (absorbé) ; `verify.py` 17 fichiers OK, régénération identique |
| Équilibrage de la charge | EXÉCUTÉ ET VÉRIFIÉ (CPU) | formules vérifiées dans le code de Megatron-Core 0.20.1 (biais par le signe, perte par séquence) ; CAP-S3-011 : petit MoE entraîné 600 pas, une graine par mode : charge max/moyenne du bloc 1 de 3,35 (aucun), 1,04 (perte), 1,22 (biais 1e-3), 1,01 (biais 1e-2) ; pertes de validation déclarées non comparables |
| Sources | EXÉCUTÉ AVEC ANOMALIE | arxiv.org injoignable depuis la machine de l'IA : le rapport technique de DeepSeek-V3 et l'article 2408.15664 ne sont cités que d'après leurs résumés (pages Hugging Face) ; aucun détail n'est attribué à leur texte complet ; métadonnées de licence de Megatron-Core incohérentes, écrites telles quelles dans CREDITS (aucun code repris) |
| Absorption, cache et mémoire | EXÉCUTÉ ET VÉRIFIÉ (CPU) | absorbée = naïve (1e-5) sans appel à `kv_b_proj` ; cache de DeepSeek-V3 : 70 272 octets par jeton en bfloat16 (rapport 71,11) ; un pas de décodage à 16 384 jetons : 96,65 ms naïf, 3,93 ms absorbé, écart 3,2e-08 ; pic de mémoire 0,91 Gio (`resource.getrusage`) ; `benchmarks/results/s3_3_deepseek_cpu.csv` (un passage, les temps varient) |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-012 : 35/35 tués, avec le nom des tests qui tuent chacun ; 34/35 au premier passage (ERR-0027) |
| Porte S3-3, bloc scellé par la clé S3-2 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S3-3 fragments=OK, mauvaises réponses et mauvaise clé refusées, aucun secret en clair ; CAP-LOCK-S3-3 (0/8 puis 8/8, fragments masqués) ; 30 tirages sur 30 : E2 accepte le module (naïf et absorbé) et une variante indépendante (nombres complexes, SDPA), refuse 6 bugs ; E4 accepte `route` du module et le routeur de transformers, refuse 8 bugs ; E1, E3, E5, E6 recalculés par le module ; élève de référence complet |
| Guide, compagnons, page blanche | EXÉCUTÉ ET VÉRIFIÉ | 13 tests UI PASS ; contraste S3-3 4,86:1 (clair) et 6,41:1 (sombre) ; CAP-UI-S3-3-* dans le bloc ; Anki 17 cartes (les 10 cartes de la porte vérifiées) ; NotebookLM 6 sources ; squelette de page blanche : 41 échecs, tous sur une fonction à écrire, aucune erreur d'import |
| Exécution GPU de S3-3 | EXÉCUTÉ PAR L'UTILISATEUR (à venir) / NON TESTÉ par l'IA | test marqué `gpu`, jamais supprimé ; l'IA n'a pas de GPU NVIDIA |
| Épreuves de l'élève (page blanche, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 471 tests pytest PASS (10 désélectionnés : tests GPU), 13 tests UI PASS, ruff propre, ci-verify OK, tenseurs dorés vérifiés.
Un trou comblé pendant la livraison (ERR-0027) : le test de `config_from_hf` ne distinguait pas une
lecture du fichier d'un retour aux valeurs par défaut ; le mutant correspondant est tué.

Compte rendu de l'auditeur : (1) le rapport technique de DeepSeek-V3 n'a pas été lu (arxiv
injoignable) : le guide le dit, n'attribue au rapport que ce que dit son résumé, et ne reprend pas ses
valeurs de gamma et de α. (2) Les formules d'équilibrage viennent du code de Megatron-Core, qui les
décrit comme celles de DeepSeek-V2 et V3 : c'est écrit comme une affirmation de Megatron-Core. (3) La
licence de Megatron-Core est notée avec son incohérence (Apache 2.0 et BSD dans les mêmes
métadonnées) au lieu d'en choisir une ; le guide et le pack NotebookLM, qui disaient « Apache-2.0 »,
ont été corrigés avant le scellement final. (4) Une carte Anki donnait une raison de conception de la
limite de groupes (machines contactées) que je n'ai pas pu vérifier : remplacée par une mesure. (5)
L'expérience d'équilibrage utilise une seule graine : le guide refuse d'en tirer un classement des
méthodes. (6) La mise à l'échelle yarn, le module MTP et le FP8 ne sont pas implémentés : dit dans le
guide, et `config_from_hf` refuse yarn par défaut. (7) Les vitesses du banc sont des mesures CPU de
cette machine, un seul passage.

## Livraison 21 — S3-4 OLMo 2 → OLMo 3 (2026-12-16)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord (normes à la sortie, QK-norm sur la largeur, ordre gain / arrondi, modèle, chargement, masque glissant, motif de couches, champ réceptif, cache à fenêtre) | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-013 : rouge (module absent) ; CAP-S3-014 : 41 tests PASS dont 4 sur les vrais poids, 1 test GPU désélectionné ; un énoncé de test faux près de eps corrigé après l'implémentation, avec la limite calculée exactement (ERR-0028), aucune tolérance relâchée |
| Logits comparés à Hugging Face sur de vrais poids | EXÉCUTÉ ET VÉRIFIÉ | OLMo-2-0425-1B (Apache-2.0, révision a1847df, 5 SHA-256 vérifiés) contre `Olmo2ForCausalLM`, float32 : écart max 0,00e+00 sur trois textes (CAP-S3-015), tolérance des tests 1e-5 × \|logit\| max et argmax égaux ; suite gloutonne de 10 jetons identique |
| OLMo 3 (fenêtre glissante) comparé à Hugging Face | EXÉCUTÉ ET VÉRIFIÉ (configuration miniature) | `Olmo3ForCausalLM` instanciée avec la même config et les mêmes poids aléatoires : 4 variantes (MHA, GQA, fenêtre 1, theta local), tolérance 1e-5 ; génération avec cache égale à celle de transformers ; masque glissant égal à `sliding_window_causal_mask_function` case par case ; OLMo 3 7B : config.json lu (révision a81bae4), 7 298 011 136 paramètres, poids non téléchargés ; YaRN lu puis refusé (vu en S3-6) |
| Tenseur doré S3-4 | EXÉCUTÉ ET VÉRIFIÉ | `golden/S3-4/olmo3_mini.safetensors` calculé en float64 à la main, graine 3401 ; écart 4,41e-06 ; `verify.py` 18 fichiers OK, régénération identique |
| Sources | EXÉCUTÉ AVEC ANOMALIE | les articles d'OLMo 2 (arXiv 2501.00656) et d'OLMo 3 (page d'Ai2) sont cités par les fiches des modèles mais n'ont pas été lus (arxiv.org injoignable) ; aucun chiffre ni aucune motivation de conception ne leur est attribué ; les conventions viennent du code de transformers 5.27.0, lu, non copié |
| Mémoire et banc | EXÉCUTÉ ET VÉRIFIÉ (CPU) | cache mesuré = formule (167 575 552 octets, 62,4 % du cache sans fenêtre) ; OLMo 3 7B en bfloat16 : 29,7 % du cache tout global à 65 536 jetons (calcul) ; pic de mémoire des expériences 7,6 Gio (`resource.getrusage`) ; `benchmarks/results/s3_4_olmo_cpu.csv` (un passage, les temps varient) |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-016 : 28/28 tués, avec le nom des tests qui tuent chacun ; le mutant « tête liée non rétablie » a demandé un test de chargement en plus pendant la conception (ERR-0028) |
| Porte S3-4, bloc scellé par la clé S3-3 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S3-4 fragments=OK, mauvaises réponses et mauvaise clé refusées, aucun secret en clair ; CAP-LOCK-S3-4 (0/8 puis 8/8, fragments masqués) ; 30 tirages sur 30 : E2 accepte le module, une variante en morceaux de transformers et une variante en nombres complexes, refuse 6 bogues ; E4 accepte le module et le masque de transformers, refuse 4 bogues ; E3, E5, E6 recalculés par le module ; élève de référence complet |
| Guide, compagnons, page blanche | EXÉCUTÉ ET VÉRIFIÉ | 13 tests UI PASS ; contraste S3-4 4,86:1 (clair) et 6,41:1 (sombre) ; CAP-UI-S3-4-* dans le bloc ; Anki 18 cartes (les 10 cartes de la porte vérifiées) ; NotebookLM 6 sources ; squelette de page blanche : 39 échecs et 2 erreurs de fixture, tous sur une fonction à écrire, aucune erreur d'import |
| CI | EXÉCUTÉ AVEC ANOMALIE (à confirmer par la CI) | OLMo 2 1B (5,9 Go) téléchargé à chaque exécution, sans cache, pour ne pas dépasser le quota de cache de 10 Go ; téléchargeur avec reprise (Range, 4 essais), reprise testée sur la machine de l'IA (réponse 206) ; place disque affichée avant et après ; cache GPT-2 restreint à son dossier |
| Exécution GPU de S3-4 | EXÉCUTÉ PAR L'UTILISATEUR (à venir) / NON TESTÉ par l'IA | test marqué `gpu`, jamais supprimé ; seuil d'accord 0,8 calibré en bfloat16 sur CPU ; l'IA n'a pas de GPU NVIDIA |
| Épreuves de l'élève (page blanche, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 514 tests pytest PASS (11 désélectionnés : tests GPU), 13 tests UI PASS, ruff propre, ci-verify OK, tenseurs dorés vérifiés.
Erreurs de la livraison (ERR-0028) : un énoncé de test faux près de eps, un appel de transformers mal
typé, un titre de capture écrit avant la sortie, un pic de mémoire dû à des tenseurs projetés en
mémoire, un bogue de porte qui ne pouvait jamais différer, un test GPU qui rechargeait le modèle.

Compte rendu de l'auditeur : (1) Les articles d'OLMo 2 et d'OLMo 3 n'ont pas été lus : le guide ne
dit pas pourquoi Ai2 a déplacé les normes ; il décrit seulement la propriété testée et mesurée (une
mise à jour de la taille de ses gains). (2) L'écart nul avec transformers est un constat sur trois
textes, présenté comme tel ; les tests gardent une tolérance. (3) La perplexité avec fenêtre est
mesurée sur OLMo 2, entraîné sans fenêtre : le guide dit qu'elle ne mesure pas OLMo 3. (4) Les deux
ordres gain / arrondi donnent des accords voisins en bfloat16 : aucun avantage de qualité n'est
annoncé. (5) Le décodage n'est pas plus rapide avec la fenêtre sur CPU à 1 024 jetons (6,60 contre
6,48 jetons/s, un passage) : le guide annonce un gain de mémoire, pas de temps. (6) Le pic de 12,4
Gio de la mise au point n'a pas été capturé : il n'apparaît que dans ERR-0028, signalé comme tel ; le
guide en parle sans chiffre. (7) Le guide scellé de S3-3 annonce encore « S3-4 Gemma 3, OLMo,
Mistral… » dans son lien suivant : l'architecte a placé OLMo seul en S3-4 et Mistral et Gemma 3 en
S3-5 ; le parcours du tableau de bord donne l'ordre à jour, le bloc S3-3 n'a pas été rescellé.


## Livraison 22 — S3-5 Mistral et Gemma 3 (2026-12-16)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord (Mistral, anneau, RMSNorm 1 + w, normes sandwich, √d, GeGLU, attention de Gemma 3, motif 5:1, RoPE par type de couche, configurations, chargement) | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-017 : rouge (module absent, commit 1f717fe) ; CAP-S3-018 : 48 tests PASS, 1 test GPU désélectionné ; après le commit des tests : une tolérance trop serrée (1e-6 → 1e-5, l'écart vient du Llama de S3-1), un test fondé sur une hypothèse fausse (plafond des scores) réécrit, une graine de génération dégénérée changée, un test ajouté pour un mutant survivant (ERR-0029) |
| Logits comparés à Hugging Face | EXÉCUTÉ ET VÉRIFIÉ (configurations miniatures) | aucun poids réel : Mistral-7B-v0.1 lu par son config.json (révision 27d67f1) ; Gemma 3 protégé chez Google, aucun fichier lu. `MistralForCausalLM` (5 variantes) et `Gemma3ForCausalLM` (7 variantes) instanciées avec la même config et les mêmes poids aléatoires, tolérance 1e-5 ; écart 0,00e+00 sur les six mini-modèles de CAP-S3-019 ; génération avec l'anneau égale à celle de transformers |
| Tenseur doré S3-5 | EXÉCUTÉ ET VÉRIFIÉ | `golden/S3-5/gemma3_mini.safetensors` calculé en float64 à la main, graine 3501 ; écart 2,86e-06 ; `verify.py` 19 fichiers OK, régénération identique |
| Comptes de paramètres | EXÉCUTÉ ET VÉRIFIÉ | Mistral 7B : 7 241 732 096 = total_size / 2 de l'index = compte de transformers sur « meta » ; `Gemma3TextConfig()` : 2 628 658 432 = compte de transformers |
| Sources | EXÉCUTÉ AVEC ANOMALIE | résumés des articles de Mistral 7B et de Gemma 3 lus sur Hugging Face Papers ; articles non lus ; aucun chiffre ne leur est attribué ; les valeurs de Gemma 3 sont les défauts de `Gemma3TextConfig` (transformers 5.27), pas celles d'un modèle publié vérifié ; le facteur RoPE des Gemma 3 publiés n'a pas été lu et n'est plus affirmé |
| Mémoire et banc | EXÉCUTÉ ET VÉRIFIÉ (CPU) | anneau : 1 adresse de tampon contre 71 pour le cache de S3-4, mêmes jetons, même taille (129 024 octets = formule) ; tailles de cache de Mistral 7B et de `Gemma3TextConfig()` calculées (2,34 Gio au motif 5:1 contre 13,00 Gio tout global à 131 072 jetons) ; pic de mémoire des expériences 0,46 Gio ; `benchmarks/results/s3_5_mistral_gemma3_cpu.csv` (un passage, CPU au repos) |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-020 : 32/32 tués, avec le nom des tests qui tuent chacun ; le mutant `kv_cache_bytes` « min(T, W − 1) » survivait au premier passage, tué par un test sur un texte de 2 jetons (ERR-0029) |
| Porte S3-5, bloc scellé par la clé S3-4 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S3-5 fragments=OK, mauvaises réponses et mauvaise clé refusées, aucun secret en clair ; CAP-LOCK-S3-5 (0/8 puis 8/8, fragments masqués) ; 30 tirages sur 30 : E1 et E6 recalculés par le module ; E2 accepte l'anneau du module et refuse 4 bogues ; E3 recalculé par le bloc du module, refuse 4 bogues ; E4 accepte le module et une version écrite avec l'activation `gelu_pytorch_tanh` de transformers, refuse 3 bogues ; E5 accepte le module et une version faite de pièces de transformers, refuse 6 bogues ; élève de référence complet ; un bogue de la référence de E2 trouvé par ce contrôle avant le scellement (ERR-0029) |
| Guide, compagnons, page blanche | EXÉCUTÉ ET VÉRIFIÉ | 13 tests UI PASS ; contraste S3-5 4,86:1 (clair) et 6,41:1 (sombre) ; CAP-UI-S3-5-* dans le bloc ; Anki 18 cartes (les 10 cartes de la porte vérifiées) ; NotebookLM 6 sources ; squelette de page blanche : 48 échecs, tous sur une fonction à écrire, aucune erreur d'import |
| Exécution GPU de S3-5 | EXÉCUTÉ PAR L'UTILISATEUR (à venir) / NON TESTÉ par l'IA | test marqué `gpu` (mini-Gemma 3, GPU contre CPU, 1e-4), jamais supprimé ; l'IA n'a pas de GPU NVIDIA |
| Épreuves de l'élève (page blanche, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 564 tests pytest PASS (12 désélectionnés : tests GPU), 13 tests UI PASS, ruff propre, ci-verify OK, tenseurs dorés vérifiés.
Erreurs de la livraison (ERR-0029) : une hypothèse fausse sur transformers, une tolérance trop serrée,
une graine dégénérée, un mutant survivant, un bogue de la référence de la porte, une mémoire annoncée
avant la mesure, un banc mesuré sur un CPU chargé, une affirmation non vérifiée sur les Gemma 3
publiés.

Compte rendu de l'auditeur : (1) Aucun poids réel dans ce module : la comparaison à Hugging Face se
fait sur des configurations miniatures, comme le cahier des charges le permet ; le guide le dit en
tête. (2) Les valeurs de Gemma 3 sont celles de `Gemma3TextConfig()` ; le guide ne les attribue à aucun
modèle publié. (3) L'anneau n'a pas été plus rapide que le cache de S3-4 (210,4 contre 270,5 jetons/s
dans le banc, 538 contre 554 dans l'expérience 4) : le guide annonce une mémoire fixe, pas un gain de
temps. (4) Les tailles de cache de la section 5 sont calculées, pas mesurées ; la seule taille mesurée
(129 024 octets) est égale à la formule. (5) Le plafond des scores d'attention n'est pas appliqué par
transformers 5.27 : le module le refuse ; le guide le dit sans prétendre savoir ce que fait Google
dans ses propres implémentations. (6) L'écart de 2,8e-6 avec le Llama de S3-1 est une mesure de mise
au point, non capturée : il n'apparaît que dans ERR-0029. (7) Le guide scellé de S3-4 annonce encore
« S3-5 Mistral, Gemma 3… » dans son lien suivant : il reste juste.

## Livraison 23 — S3-6 GPT-OSS (2026-12-16)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord (puits, alternance, YaRN, routeur et perte d'équilibrage, SwiGLU borné, MXFP4, configuration, chargement, vrais poids) | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-021 : rouge (module absent, commit d19586f) ; CAP-S3-022 : 55 tests PASS, 1 test GPU désélectionné ; après le commit des tests : implémentation « eager » des experts de transformers pour les petits experts, une tolérance absolue remplacée par la tolérance relative du dépôt avec deux contrôles de plus, une copie de configuration contre une modification en place par transformers, deux tests ajoutés et deux renforcés après trois mutants survivants ; captures vertes refaites (ERR-0030) |
| Logits comparés à Hugging Face | EXÉCUTÉ ET VÉRIFIÉ (vrais poids, blocs 0 et 1 ; miniatures) | gpt-oss-20b (Apache-2.0, révision 6cee5e8) : 0,99 Go lus par requêtes Range, SHA-256 vérifiés ; vrais blocs 0 (glissant) et 1 (global), experts décodés depuis MXFP4, contre `GptOssModel` de transformers : écart 0,00e+00 sur un texte de 200 jetons (\|h\| max 362,4) ; `GptOssForCausalLM` sur 9 variantes miniatures, tolérance 1e-5 relative ; génération avec notre cache égale à celle de transformers ; le modèle complet (77,91 Gio en float32) n'a pas été exécuté |
| Tenseur doré S3-6 | EXÉCUTÉ ET VÉRIFIÉ | `golden/S3-6/gptoss_mini.safetensors` calculé en float64 à la main, graine 3601 ; écart 5,72e-06 ; `verify.py` 20 fichiers OK, régénération identique |
| Comptes de paramètres et octets | EXÉCUTÉ ET VÉRIFIÉ | 20 914 757 184 paramètres (= compte de transformers), 4 187 440 704 actifs ; octets du fichier 13 761 264 768 = total_size de l'index (experts en MXFP4, reste en bfloat16) |
| MXFP4 | EXÉCUTÉ ET VÉRIFIÉ | décodage égal bit à bit à `convert_moe_packed_tensors` de transformers sur un vrai tenseur ; les 64 matrices d'experts du bloc 0 ré-encodées à l'octet près (398 131 200 octets, 24 883 200 exposants) après correction du signe de « −0 » (ERR-0030) |
| Sources | EXÉCUTÉ ET VÉRIFIÉ (résumés seulement) | résumés de la fiche de modèle de gpt-oss (2508.10925), de YaRN (2309.00071), des puits d'attention (2309.17453) et de Switch Transformers (2101.03961) lus sur Hugging Face Papers ; documents non lus ; aucun chiffre ne leur est attribué ; les formules sont lues dans transformers et vérifiées contre lui |
| Mémoire et banc | EXÉCUTÉ ET VÉRIFIÉ (CPU) | pic de mémoire 7,76 Gio (tests sur vrais poids, après les contrôles ajoutés ; 7,69 Gio avant) et 7,56 Gio (expériences) ; tailles de cache calculées (3,00 Gio en alternance contre 6,00 Gio tout global à 131 072 jetons) ; `benchmarks/results/s3_6_gpt_oss_cpu.csv` (un passage, CPU au repos) |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-024 : 38/38 tués, avec le nom des tests qui tuent chacun ; au premier passage, 35/38 (encodage arrondi vers zéro, exposant trop grand d'un cran, experts chargés sans transposer) : trois contrôles ajoutés, aucun retiré (ERR-0030) |
| Porte S3-6, bloc scellé par la clé S3-5 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S3-6 fragments=OK, mauvaises réponses et mauvaise clé refusées, aucun secret en clair ; CAP-LOCK-S3-6 (0/8 puis 8/8, fragments masqués) ; 30 tirages sur 30 : E1 accepte le module et `eager_attention_forward` de transformers, refuse 4 bogues ; E2 et E6 recalculés par le module ; E3 accepte une version numpy, refuse 4 bogues (24 configurations distinctes tirées) ; E4 accepte le module et le routeur et la perte de transformers, refuse 4 bogues ; E5 accepte le module et `GptOssExperts` de transformers, refuse 5 bogues ; élève de référence complet ; génération la plus lente 0,30 s |
| Guide, compagnons, page blanche | EXÉCUTÉ ET VÉRIFIÉ | 13 tests UI PASS ; contraste S3-6 4,86:1 (clair) et 6,41:1 (sombre) ; CAP-UI-S3-6-* dans le bloc ; Anki 19 cartes (les 12 cartes de la porte vérifiées) ; NotebookLM 6 sources ; squelette de page blanche : 53 échecs et 2 réussites (les deux tests des fichiers téléchargés, qui n'appellent aucune fonction à écrire), aucune erreur d'import |
| Exécution GPU de S3-6 | EXÉCUTÉ PAR L'UTILISATEUR (à venir) / NON TESTÉ par l'IA | test marqué `gpu` (mini-GPT-OSS, GPU contre CPU, 1e-4), jamais supprimé ; l'IA n'a pas de GPU NVIDIA |
| Épreuves de l'élève (page blanche, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 621 tests pytest PASS (13 désélectionnés : tests GPU), 13 tests UI PASS, ruff propre, ci-verify OK, tenseurs dorés vérifiés.
Erreurs de la livraison (ERR-0030) : une erreur de `grouped_mm` de transformers sur de petits
experts, une tolérance absolue trop serrée dans un test écrit avant le code, un dictionnaire de
configuration modifié en place par transformers (capture refaite), un encodeur MXFP4 qui perdait le
signe de « −0 », trois mutants survivants au premier passage (tests ajoutés, aucun retiré).

Compte rendu de l'auditeur : (1) Seuls les blocs 0 et 1 de gpt-oss-20b sont exécutés avec leurs vrais
poids ; le guide le dit en tête et ne présente aucun résultat du modèle complet. (2) Les tailles de
cache et les octets du MXFP4 pour le modèle entier sont calculés ; les octets du fichier sont
comparés à total_size, la seule valeur publiée. (3) La part d'attention absorbée par les puits
(0,643 et 0,323) est mesurée sur un seul texte de 200 jetons. (4) La tolérance du test « cache par
morceaux » est devenue relative après le commit des tests ; ERR-0030 donne l'écart mesuré (1,31e-5) et
les deux contrôles ajoutés. (5) Le test des vrais blocs partage nos tenseurs avec transformers : il
vérifie le calcul, pas le chargement ; le chargement est vérifié à part depuis ERR-0030. (6) Les vitesses du banc varient d'une exécution à l'autre ; le guide ne
les présente pas comme celles de la machine de l'élève.

## Livraison 24 — S3-7 GLM-4.5 et Kimi K2 (2026-12-22)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord (diffs de configuration, comptes et nombres du fichier, RoPE partiel, attention GLM, routeur à un groupe, YaRN de MLA, FP8 par blocs, modèles, chargement, vrais poids) | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-025 : rouge (module absent, commit 7be6057) ; CAP-S3-026 : 71 tests PASS, 1 test GPU désélectionné ; après le commit des tests, cinq erreurs de préparation corrigées sans changer d'assertion, et un test ajouté après le premier passage des mutants (ERR-0032) |
| Logits comparés à Hugging Face | EXÉCUTÉ ET VÉRIFIÉ (vrais poids, bloc 0 de chaque modèle ; miniatures) | GLM-4.5-Air (MIT, révision a24ceef) et Kimi-K2-Base (MIT modifiée, révision ce72df0) : 1,35 Go lus par requêtes Range, SHA-256 vérifiés ; vrais blocs 0 contre `Glm4MoeModel` et `DeepseekV3Model` de transformers, tolérance 1e-5 relative ; les experts FP8 de Kimi déquantifiés comme transformers ; `Glm4MoeForCausalLM` et `DeepseekV3ForCausalLM` sur des miniatures (écart max 7,87e-06), génération avec notre cache égale à celle de transformers ; les modèles complets (106,9 et 1 026,4 milliards de paramètres) n'ont pas été exécutés |
| Tenseur doré S3-7 | EXÉCUTÉ ET VÉRIFIÉ | `golden/S3-7/glm_kimi_mini.safetensors` calculé en float64 à la main, graine 3701 ; `verify.py` 21 fichiers OK, régénération identique (écart 0) |
| Comptes de paramètres et octets | EXÉCUTÉ ET VÉRIFIÉ | GLM-4.5-Air : 106 852 245 504 paramètres (= compte de transformers), 12 803 366 912 actifs, 110 468 824 832 nombres dans le fichier (couche MTP et biais de correction compris) = total_size de l'index ; GLM-4.5 : 358 337 791 296 = total_size ; Kimi K2 : 1 026 408 209 408 paramètres, 31 687 072 768 actifs, octets du fichier FP8 1 029 173 256 720 = total_size |
| FP8 e4m3 par blocs | EXÉCUTÉ ET VÉRIFIÉ | 256 codes décodés bit à bit comme `torch.float8_e4m3fn` ; déquantification égale à `_dequantize_fp8_weight` de transformers sur 4 vrais tenseurs de Kimi K2, ré-encodés à l'octet près |
| Sources | EXÉCUTÉ ET VÉRIFIÉ (titres seulement) | titres des rapports de GLM-4.5 (2508.06471), de Kimi K2 (2507.20534), de DeepSeek-V3 (2412.19437), de YaRN (2309.00071) et de « FP8 Formats for Deep Learning » (2209.05433) vérifiés sur Hugging Face Papers ; articles non lus ; aucun chiffre ne leur est attribué ; les conventions sont lues dans transformers et dans les config.json, et vérifiées contre eux |
| Mémoire et banc | EXÉCUTÉ ET VÉRIFIÉ (CPU) | pic de mémoire 5,35 Gio (tests) et 6,29 Gio (expériences) ; `benchmarks/results/s3_7_glm_kimi_cpu.csv` (un seul passage) |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-028 : 49/49 tués, avec le nom des tests qui tuent chacun ; au premier passage, 48/49 (couche MTP gardée au chargement) : un test ajouté, aucun retiré (ERR-0032) |
| Porte S3-7, bloc scellé par la clé S3-6 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S3-7 fragments=OK, mauvaises réponses et mauvaise clé refusées, aucun secret en clair ; CAP-LOCK-S3-7 (0/8 puis 8/8, fragments masqués) ; 30 tirages sur 30 : E1 recalculé par le module ; E2 accepte le module et le RoPE partiel de transformers, refuse 4 bogues ; E3 accepte le module et `eager_attention_forward` de transformers, refuse 4 bogues ; E4 accepte le module et `Glm4MoeTopkRouter` de transformers, refuse 4 bogues ; E5 accepte une version numpy, et le module en float32 est à 1e-6 près, refuse 4 bogues (17 configurations YaRN distinctes tirées) ; E6 accepte le module, refuse 4 bogues ; élève de référence complet ; génération la plus lente 0,09 s |
| Guide, compagnons, page blanche | EXÉCUTÉ ET VÉRIFIÉ | 13 tests UI PASS ; contraste S3-7 4,86:1 (clair) et 6,41:1 (sombre) ; CAP-UI-S3-7-* dans le bloc (25 fichiers, aucun fichier compilé) ; Anki 21 cartes (les 13 cartes de la porte vérifiées) ; NotebookLM 6 sources ; squelette de page blanche : 67 échecs (66 `NotImplementedError`, 1 constante `E4M3_MAX` à remplir) et 4 réussites (les tests des fichiers téléchargés, qui n'appellent aucune fonction à écrire), aucune erreur d'import |
| Exécution GPU de S3-7 | EXÉCUTÉ PAR L'UTILISATEUR (à venir) / NON TESTÉ par l'IA | test marqué `gpu` (mini-GLM, GPU contre CPU, 1e-4), jamais supprimé ; l'IA n'a pas de GPU NVIDIA |
| Épreuves de l'élève (page blanche, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 696 tests pytest PASS (14 désélectionnés : tests GPU), 13 tests UI PASS, ruff propre, ci-verify OK, tenseurs dorés vérifiés, site et données des guides vérifiés, publications OK.
Erreurs de la livraison (ERR-0032) : cinq erreurs dans la préparation des tests écrits avant le code
(noms du MoE, `rope_scaling` absent, masque de `generate`, module non inscrit dans `sys.modules`,
`pad_token_id` hors du vocabulaire réduit), aucune assertion changée ; un mutant survivant au premier
passage (couche MTP gardée au chargement), tué par un test ajouté.

Compte rendu de l'auditeur : (1) Seul le bloc 0 de chaque modèle est exécuté avec ses vrais poids,
plus l'attention et le routeur du bloc 1 ; le guide le dit en tête et ne présente aucun résultat des
modèles complets. (2) Les comptes des modèles entiers sont calculés depuis config.json et comparés à
total_size de l'index, la seule valeur publiée ; le compte de paramètres de GLM-4.5-Air est aussi
comparé à celui de transformers sur un modèle construit sans poids. (3) Les usages des experts et les
contrefactuels du routeur sont mesurés sur un seul texte de 200 jetons, au bloc 1 seulement. (4) La
couche MTP est décrite d'après les noms de tenseurs du fichier et la configuration ; son usage à
l'entraînement n'est pas vérifié (article non lu), et le guide le formule avec prudence. (5) Les
vitesses du banc viennent d'un seul passage et varient d'une exécution à l'autre ; le guide ne les
présente pas comme celles de la machine de l'élève.

## Livraison 25 — Portail en React (2026-12-22)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Choix de l'élève : portail et tableau de bord en React, guides en HTML statique | EXÉCUTÉ ET VÉRIFIÉ | réponse « Portail en React » ; `portal/` est la source de `guides/index.html` ; les guides des modules restent en HTML généré (leurs blocs scellés doivent se déchiffrer hors ligne) |
| Tests d'abord | EXÉCUTÉ ET VÉRIFIÉ | CAP-TEST-PORTAIL-01 : 31 tests unitaires rouges (modules absents) ; CAP-TEST-PORTAIL-02 : nouveau test de l'interface rouge sur l'ancien portail (bogue ERR-0033 reproduit), les 13 autres verts |
| Comportement inchangé | EXÉCUTÉ ET VÉRIFIÉ | CAP-TEST-PORTAIL-04 : 14 tests de l'interface PASS sur les guides publics et les 24 guides scellés déchiffrés en mémoire (chargement sans erreur JS, page ouverte seule et en aperçu blob, cartes et états, thème mémorisé, mauvaise clé et essais comptés, blocs chiffrés chargés à la demande, WebCrypto sur le bloc factice, saisie / export / import JSON, mobile sans débordement, contraste WCAG AA) ; contraste du portail inchangé : 272 éléments de texte, ratio minimal 4,52:1 dans les deux thèmes |
| Tests unitaires et types | EXÉCUTÉ ET VÉRIFIÉ | CAP-TEST-PORTAIL-03 : `tsc --noEmit` sans erreur, 31 tests Vitest PASS |
| Hors ligne, sans Node pour l'élève | EXÉCUTÉ ET VÉRIFIÉ | script IIFE (aucun module ES), intégré à la page par `build_guides_data.py` ; test « page autonome » PASS sur la page copiée seule hors du dépôt |
| Script compilé reproductible | EXÉCUTÉ ET VÉRIFIÉ | deux compilations successives et une réinstallation depuis le lockfile : même SHA-256 ; en CI (commit 4235ecf), l'étape « Portail React » recompile et trouve le fichier identique au fichier commité |
| Licences | EXÉCUTÉ ET VÉRIFIÉ | 5 avis MIT de React gardés dans le script ; texte complet dans `portal/LICENCES-TIERS.md` ; CREDITS complété |
| Site GitHub Pages | EXÉCUTÉ ET VÉRIFIÉ (en ligne) | Pages activé par l'élève ; workflow « pages » vert (construction et déploiement) ; vérifié dans Chromium sur https://plyts.github.io/llm_from_stratch_learn/ : page d'accueil (27 liens vers les guides), portail React (6 cartes, I-1 en cours, mauvaise clé refusée, bloc chiffré S3-7 chargé à la demande depuis le site), I-1 avec 4 images sur 4, aucune erreur JS |

Compte rendu QA : 696 tests pytest PASS (14 désélectionnés : tests GPU), 31 tests Vitest PASS, `tsc --noEmit` sans erreur, 14 tests UI PASS, ruff propre, ci-verify OK, données des guides et site vérifiés, publications OK ; réinstallation depuis le lockfile (`npm ci`) puis recompilation : script identique (SHA-256).

Compte rendu de l'auditeur : (1) Le texte affiché par le portail est identique à celui de l'ancienne
page : comparaison du texte rendu par Chromium, 5 894 caractères de part et d'autre ; même feuille de
style et mêmes classes (captures CAP-UI-index-*). (2) Le bogue ERR-0033 a été trouvé en lisant l'ancien code, puis reproduit par un
test avant toute correction. (3) La reproductibilité du script compilé est vérifiée sur la machine
de l'IA et en CI (Linux, Node 22) ; elle n'est pas vérifiée sous Windows, où l'élève n'a pas à
recompiler. (4) Le portail ajoute 238 Ko à `guides/index.html`
(262 Ko au total) ; la page reste un fichier unique.

## Livraison 26 — S3-8 Qwen3-Next et Qwen3.5 (2026-12-23)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord (types de couches, configurations, comptes, cache, normes, attention à porte, convolution, règle delta jeton par jeton et par blocs, Gated DeltaNet, disposition groupée, routeur et MoE, modèles, cache hybride, chargement, vrais fichiers) | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-029 : rouge (module absent, commit a7b281d) ; CAP-S3-030 : 80 tests PASS, 1 test GPU désélectionné ; après le commit des tests, aucune assertion changée (configurations de deux `parametrize` construites dans les tests, ERR-0034) |
| Logits comparés à Hugging Face | EXÉCUTÉ ET VÉRIFIÉ (vrai Qwen3.5-0.8B ; miniatures) | Qwen3.5-0.8B (Apache-2.0, révision 2fc0636, 1,76 Go, SHA-256 vérifiés) : logits contre `Qwen3_5ForCausalLM` de transformers sur trois textes, écart relatif max 6,19e-07, génération gloutonne de 20 jetons identique ; `Qwen3_5ForCausalLM` et `Qwen3NextForCausalLM` sur des miniatures (écart max 2,99e-06), génération avec notre cache hybride égale à celle de transformers ; Qwen3-Next-80B (79,7 milliards de paramètres) n'a pas été exécuté : ses comptes, noms et formes sont vérifiés contre les en-têtes de ses 41 fichiers |
| Tenseur doré S3-8 | EXÉCUTÉ ET VÉRIFIÉ | `golden/S3-8/hybride_mini.safetensors` calculé en float64 à la main, graine 3811 ; `verify.py` OK, régénération identique |
| Comptes de paramètres et octets | EXÉCUTÉ ET VÉRIFIÉ | Qwen3.5-0.8B : 752 393 024 paramètres de texte (= compte du fichier, encodeur d'images et couche MTP à part) ; Qwen3-Next-80B : 79 674 391 296 paramètres, 3 874 929 408 actifs, 75 944 tenseurs dont la couche MTP (1 650 471 424) ; octets du cache : formule égale aux octets mesurés dans le cache d'une miniature après deux appels (KV qui grandit, état fixe) |
| Règle delta par blocs | EXÉCUTÉ ET VÉRIFIÉ | égale à la forme jeton par jeton (blocs de 1, 3, 4 et 64 jetons, longueurs 1, 7 et 16), aux noyaux de référence de transformers ; T = 1 024, 16 têtes : écarts 5,96e-08 (sorties) et 6,85e-07 (état) |
| Sources | EXÉCUTÉ ET VÉRIFIÉ (titres seulement) | titres, auteurs et années de « Gated Delta Networks » (2412.06464), « Parallelizing Linear Transformers with the Delta Rule over Sequence Length » (2406.06484) et « Gated Attention for Large Language Models » (2505.06708) vérifiés sur Hugging Face Papers ; articles non lus ; aucun chiffre ne leur est attribué ; les conventions sont lues dans transformers et dans les config.json, et vérifiées contre eux |
| Mémoire et banc | EXÉCUTÉ ET VÉRIFIÉ (CPU) | pic de mémoire 6,92 Gio (tests) et 7,50 Gio (expériences) ; `benchmarks/results/s3_8_hybride_cpu.csv` (un seul passage, sans autre charge) |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | CAP-S3-032 : 40/40 tués, avec le nom des tests qui tuent chacun ; au premier passage, 39/40 : le mutant « diagonale gardée dans L » était équivalent (`unitriangular=True` ne lit pas la diagonale), remplacé par un mutant qui la fait lire, tué ; aucun test retiré ni affaibli (ERR-0034) |
| Porte S3-8, bloc scellé par la clé S3-7 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S3-8 fragments=OK, mauvaises réponses et mauvaise clé refusées, aucun secret en clair ; CAP-LOCK-S3-8 (0/8 puis 8/8, fragments masqués) ; 30 tirages sur 30 : E1 recalculé par le module ; E2 accepte le module et l'attention de transformers, refuse 4 bogues ; E3 accepte le module et `causal_conv1d_update` de transformers, refuse 4 bogues ; E4 accepte le module (jeton par jeton et par blocs) et le noyau de transformers, refuse 4 bogues ; E5 accepte le module et `fix_query_key_value_ordering` de transformers, refuse 4 bogues ; E6 accepte le module et `Qwen3NextSparseMoeBlock` de transformers, refuse 4 bogues ; élève de référence complet ; génération la plus lente 0,99 s |
| Guide, compagnons, page blanche | EXÉCUTÉ ET VÉRIFIÉ | 14 tests UI PASS ; contraste S3-8 4,86:1 (clair) et 6,41:1 (sombre) ; CAP-UI-S3-8-* dans le bloc (24 fichiers, aucun fichier compilé) ; Anki 21 cartes (les 13 cartes de la porte vérifiées) ; NotebookLM 6 sources ; squelette de page blanche : 74 échecs et 3 erreurs (la fixture des vrais poids appelle `from_pretrained`, à écrire), tous par `NotImplementedError`, et 3 réussites (le SHA-256 des fichiers et les deux tests de la RMSNorm (1 + w), donnée par S3-5), aucune erreur d'import |
| Exécution GPU de S3-8 | EXÉCUTÉ PAR L'UTILISATEUR (à venir) / NON TESTÉ par l'IA | test marqué `gpu` (mini-Qwen3.5, GPU contre CPU, 1e-4), jamais supprimé ; l'IA n'a pas de GPU NVIDIA |
| Épreuves de l'élève (page blanche, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 779 tests pytest PASS (15 désélectionnés : tests GPU), 14 tests UI PASS, ruff propre, ci-verify OK, tenseurs dorés vérifiés (22 fichiers) et régénération identique, site et données des guides vérifiés, publications OK.
Erreurs de la livraison (ERR-0034) : suite arrêtée à la collecte sur une page blanche (corrigée sans
changer d'assertion) ; une carte Anki fausse avant scellement (1 609 au lieu de 1 608) ; un mutant
équivalent remplacé par un vrai ; une capture lancée sous charge, arrêtée et reprise ; S3-8 oublié
dans la liste des modules produits du portail, trouvé après le premier push et couvert par un test.

Compte rendu de l'auditeur : (1) Seul Qwen3.5-0.8B est exécuté avec ses vrais poids ; Qwen3-Next-80B
n'est vérifié que par ses comptes, ses noms et ses formes, et le guide le dit en tête. (2) La porte de
l'attention et les vitesses d'oubli sont mesurées sur un seul texte de 200 jetons ; le guide les
décrit, sans en tirer de loi. (3) L'expérience de mémoire associative utilise des clés aléatoires,
β = 1 et aucun oubli : elle illustre la règle, pas le comportement du modèle entraîné ; le guide
montre aussi le cas où la règle delta perd contre l'attention linéaire. (4) L'idée « sans puits
d'attention » est attribuée au titre de l'article, non lu. (5) Les vitesses du banc viennent d'un
seul passage et varient d'une exécution à l'autre ; le guide ne les présente pas comme celles de la
machine de l'élève.

## Livraison 27 — Examen S3 (2026-12-23)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Porte S3-EXAM, bloc scellé par la clé S3-8 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S3-EXAM fragments=OK, mauvaises réponses et mauvaise clé refusées, aucun secret en clair ; CAP-LOCK-S3-EXAM (0/8 puis 8/8, fragments masqués) ; 30 tirages sur 30 : E1 égal aux fonctions de cache de S3-3, S3-5 et au `cache_bytes` du module S3-8 ; E2 à E5 refusent tous les bugs des modules (5, 8, 4 et 4) ; E6 : chaque bug du code donne le même résultat que le bug de même nom de S3-5 et est refusé (30 anneaux distincts) ; élève de référence 8/8 ; génération la plus lente 0,16 s |
| Copie de secours du scénario S3 | EXÉCUTÉ ET VÉRIFIÉ | CAP-SECOURS-S3 : dossier temporaire, phrase factice ; mauvaise clé et phrases différentes refusées ; clé absente du fichier chiffré ; lecture masquée ; journal sans secret ; rien écrit dans le dépôt |
| Guide, compagnons | EXÉCUTÉ ET VÉRIFIÉ | 14 tests UI PASS ; contraste S3-EXAM 5,47:1 (clair) et 8,70:1 (sombre) ; CAP-UI-S3-EXAM-* dans le bloc ; fiche de synthèse : chaque chiffre relu dans sa capture (CAP-S3-003 à CAP-S3-031) ; 273 mutants écrits et tous tués sur les huit modules (dernière ligne de chaque capture CAP-S3-004 à CAP-S3-032) ; pic de mémoire cité dans le guide : 7,76 Gio (tests de S3-6), le plus haut mesuré pendant des tests |
| Reproduction depuis un clone neuf | voir livraison 28 | `scripts/reproduce.sh` complété (page blanche et mutants de S3-8) avant le rejeu |
| Épreuves de l'élève (pages blanches, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA : 69 tests des portes PASS (dont S3-EXAM : génération, élève de référence, mauvaises réponses), 14 tests UI PASS, ruff propre, ci-verify OK, données des guides et site vérifiés, publications OK.

Compte rendu de l'auditeur : (1) Le premier jet du guide disait que la page blanche la plus gourmande était celle de S3-8 (6,92 Gio) ; le rapport de S3-6 donne 7,76 Gio pour ses tests : corrigé avant le scellement. (2) Les pics de mémoire des tests de S3-1, S3-2 et S3-4 n'ont pas été mesurés séparément ; le guide parle du « plus haut pic mesuré ». (3) La médiane des puits citée en partie 4 (0,99 à 4,09) porte sur les dix premières couches affichées par CAP-S3-023, et le guide le dit.

## Livraison 28 — Tenseurs dorés reconditionnés, fin du scénario S3 (2026-12-23)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| CI verte sans affaiblir les tests | EXÉCUTÉ ET VÉRIFIÉ | La CI de a3de984 échouait sur le tenseur doré de S3-7 (ERR-0035). Tolérance 1e-5 inchangée ; graines changées : S3-7 3701 → 3712, S3-2 3201 → 3203, S3-6 3601 → 3621, choisies parmi 20 à 21 graines par module sous cinq jeux d'instructions forcés. CAP-TEST-DORES : les huit tenseurs dorés S3 passent sous les cinq jeux ; part de tolérance au pire 0,45 sauf S3-1 (0,67, gardé : aucune graine sous 0,53) |
| Guide de S3-2 exact | EXÉCUTÉ ET VÉRIFIÉ | il citait l'écart de l'ancien tenseur (5,60e-06, CAP-S3-007) : note datée ajoutée (nouvel écart 3,34e-06, CAP-TEST-DORES), fiche NotebookLM mise à jour, bloc S3-2 rescellé avec la clé de S3-1 ; 14 tests UI PASS |
| Publications de fin de S3 (FR/EN) | EXÉCUTÉ ET VÉRIFIÉ | `publications/{fr,en}/04_s3_*` : chaque chiffre relu dans sa capture (CAP-S3-003, 007, 011, 015, 019, 023, 027, 031) ; fils X ≤ 280 caractères (`check_publications.py`) ; à publier par l'élève, pas par l'IA |
| Reproduction depuis un clone neuf | voir la ligne « Rejeu sur clone neuf » | premier essai interrompu (mémoire saturée par des mesures lancées en parallèle, ERR-0035) : capture supprimée, rejeu refait seul |
| Téléchargeurs robustes à la limite de Hugging Face | EXÉCUTÉ ET VÉRIFIÉ | un essai de rejeu s'est arrêté sur HTTP 429 (limite de 3 000 requêtes par fenêtre de 300 s, quota partagé : 1 718 restants alors qu'aucun téléchargement de l'IA ne tournait) ; `scripts/reseau.py` attend la durée annoncée et réessaie (429, 5xx, coupure), jamais sur 403 ou 404 ; 8 tests `tests/test_reseau.py` (vus rouges d'abord) ; 789 tests pytest PASS ; capture de cet essai gardée sous le statut « EXÉCUTÉ AVEC ANOMALIE » jusqu'au rejeu suivant |
| Rejeu sur clone neuf | EXÉCUTÉ ET VÉRIFIÉ | CAP-TEST-S3 (commit f290f03 ; clone à 04:28, fin à 06:54 UTC, soit 2 h 25 min) : ruff propre ; poids publiés retéléchargés et vérifiés par SHA-256, deux attentes HTTP 429 franchies par `scripts/reseau.py` (115 s puis 18 s) ; 789 tests pytest PASS (15 tests GPU désélectionnés) ; page blanche de I-1 à S3-8 sur la référence (23 suites) ; mutants 5/5, 9/9, 15/15, 38/38, 24/24, 27/27, 35/35, 28/28, 32/32, 38/38, 49/49, 40/40 tués ; tenseurs dorés régénérés identiques bit à bit, 22 sommes vérifiées ; VERDICT OK ; Rust OK ; 14 tests UI PASS ; REPRODUCTION OK, code 0. Remplace la capture de l'essai arrêté sur HTTP 429 (statut EXÉCUTÉ AVEC ANOMALIE, gardée dans l'historique git, commit f290f03). Écart : pendant ses deux dernières minutes, les captures CAP-S4A-010 à 012 (cargo) et une suite pytest lancée par erreur (ERR-0042, arrêtée) ont tourné en parallèle ; les réussites n'en dépendent pas, les durées affichées des dernières étapes ne servent pas de référence |
| Archive ZIP du scénario | EXÉCUTÉ ET VÉRIFIÉ | `scripts/archive_scenario.py s3` (commit 5151175) : 611 fichiers suivis par git + MANIFEST SHA-256, 167,0 Mio ; contrôlé : sommes du MANIFEST justes, aucun fichier de `build/`, `progress/`, `data/`, réponses ni copie de secours ; les 9 blocs S3 (dans `locked/` et `guides/assets/locked/`) et leurs 9 portes, aucun bloc d'un autre scénario ; publications 04 FR/EN et CAP-TEST-S3 présentes ; les compagnons des modules sont dans les blocs chiffrés. Instantané du dépôt : le code et les tests de S4a déjà commités y figurent (`scripts/`, `python/`, `tests/`) |

Compte rendu QA : 781 tests pytest PASS (15 désélectionnés : tests GPU), 14 tests UI PASS, ruff propre, ci-verify OK, tenseurs dorés vérifiés (22 fichiers) et régénération identique, site et données des guides vérifiés, publications OK.

Compte rendu QA de fin de S3 (commit 5151175, machine sans autre charge) : 1 474 tests pytest PASS en 288,5 s (15 désélectionnés : tests GPU), 99 tests Rust PASS, clippy et rustfmt propres, ruff propre, ci-verify OK (0 secret en clair), 25 fichiers dorés vérifiés et régénération identique, site (34 fichiers) et données des guides vérifiés, publications OK.

Compte rendu de l'auditeur : (1) Les cinq jeux d'instructions imitent d'autres CPU sans en être : rien ne garantit la marge sur tous les processeurs ; la CI reste le juge. (2) Les parts de tolérance varient d'un passage à l'autre (S3-1 avec `default/AVX2` : 0,57 dans un passage, 0,67 dans un autre) ; seules les valeurs de CAP-TEST-DORES sont citées. (3) CAP-S3-007 reste une sortie réelle datée du 15/12 : elle n'est pas réécrite, le guide dit pourquoi tes chiffres différeront.

## Livraison 29 — S4a-1 Rust pour débutant, porte-rs (2026-12-23)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord | EXÉCUTÉ ET VÉRIFIÉ | 22 tests de référence (emprunts, propriété, traits, erreurs) commités avant le code ; sur le squelette `todo!()`, 0 réussi et 22 échoués un par un (CAP-S4A-001) ; valeurs attendues calculées par PyTorch en float64, rangées en texte (`golden/S4a-1/valeurs.txt`) pour être lues sans dépendance |
| Référence `s4a1` | EXÉCUTÉ ET VÉRIFIÉ | 22/22, clippy `-D warnings` et rustfmt sans remarque (CAP-S4A-003) ; `cross_entropy` écrite sans la forme max + ln Σ, trop imprécise en f32 sur des logits de 1 000 (ERR-0036) |
| Page blanche Rust | EXÉCUTÉ ET VÉRIFIÉ | `porte.py test S4a-1` assemble le `src/` de l'élève et les tests de référence dans une crate neuve (`portelib.rust`) ; fichiers datés du moment de la copie, sans quoi cargo a réutilisé un binaire périmé (ERR-0036, reproduit exprès) ; en CI et dans `scripts/reproduce.sh` |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | 34/34 tués (`scripts/mutants_s4a_1.py`, CAP-S4A-004) |
| Lire comme le compilateur | EXÉCUTÉ ET VÉRIFIÉ | CAP-S4A-002 : rustc 1.97.0 refuse une valeur déplacée (E0382) et accepte la version qui emprunte ; les 18 extraits de l'exercice E1 sont jugés par rustc dans les tests de la porte |
| Expériences et banc | EXÉCUTÉ ET VÉRIFIÉ | CAP-S4A-005 (machine sans autre charge) : softmax naïf [NaN, NaN, NaN] contre stable [0,0900, 0,2447, 0,6652] ; entropie croisée : naïve inf, max + ln Σ − x_c à 2,93e-5 du calcul en f64, forme de la référence à 5,94e-8 ; somme de 4 M de f32 par emprunt 3,017 ms, avec copie 5,734 ms ; GELU générique 46,373 ms, `Box<dyn>` 43,369 ms ; `benchmarks/results/s4a_1_rust_cpu.csv` |
| Bruit du banc | EXÉCUTÉ ET VÉRIFIÉ | trois passages de plus hors capture (`cargo run --release -p s4a1 --example experiences`, même machine) : emprunt 2,5 à 2,7 ms, copie 5,5 à 7,1 ms, générique 45,4 à 56,1 ms, dynamique 47,4 à 73,7 ms. Le guide dit que l'écart entre générique et dynamique change de signe et ne permet pas de conclure ici |
| Pics de mémoire | EXÉCUTÉ ET VÉRIFIÉ | `scripts/pic_memoire.py`, dossier de compilation neuf : `cargo test -p s4a1` 144,1 Mio ; `cargo run --release -p s4a1 --example experiences` 135,1 Mio (plus gros processus). Mêmes mesures pour S4a-2 (139,5 et 137,3 Mio) et S4a-3 (160,2 et 321,8 Mio) |
| Porte S4a-1 | EXÉCUTÉ ET VÉRIFIÉ | 7 exercices (verdicts du compilateur, `log_softmax`, trait `Schedule`, `top_k` avec `Result`, `layer_norm_rows` à corriger : E0499 puis un bug caché, oral, Anki) ; la référence Rust donne les réponses de la référence Python ; chaque bug connu, écrit en Rust, ferme la porte ; CAP-LOCK-S4a-1 : 0/7 sans réponse, 7/7 avec la référence, fragments masqués |
| porte-rs (ouverture en Rust) | EXÉCUTÉ ET VÉRIFIÉ | `rust/porte-rs` : clé vérifiée (PBKDF2-HMAC-SHA256), AES-256-GCM, archive lue et contrôlée avant toute écriture ; 24 tests cargo, dont 20 contre des blocs scellés par Python ; chaque bloc scellé du dépôt s'ouvre octet pour octet comme avec `porte.py` (`tests/test_porte_rs.py`) ; 25/25 mutants tués ; licences des crates vérifiées en CI. Le scellement de S4a-1 a révélé ERR-0044 (`-Infinity` et `NaN` écrits par Python dans une porte, refusés par serde_json) : corrigé, testé, 4 mutants de plus |
| Bloc S4a-1 scellé | EXÉCUTÉ ET VÉRIFIÉ | scellé avec la clé de S3-EXAM (reconstituée en mémoire, jamais affichée) ; ci-verify : VERDICT OK ; 15 tests UI PASS dont « sommaire des guides », ajouté après ERR-0043 (vu rouge sur le premier scellement) ; captures CAP-UI-S4a-1 (clair et sombre, bureau et mobile) dans le bloc |
| Plan B en ligne | PROPOSÉ | le guide cite le terrain de jeu Rust en ligne pour les extraits ; adresse non vérifiée par l'IA |

Compte rendu QA (après scellement de S4a-1 et correctif ERR-0044) : 1 475 tests pytest PASS (15 désélectionnés : tests GPU), 103 tests Rust PASS, clippy et rustfmt propres, ruff check propre mais un fichier non formaté (`scripts/mutants_porte_rs.py`), que la liste locale n'a pas signalé et que la CI a refusé après le push (ERR-0045, corrigé dans le commit suivant), ci-verify : VERDICT OK, 0 secret en clair, 25 fichiers dorés vérifiés et régénération identique, site (35 fichiers) et données des guides vérifiés, publications OK, 15 tests UI PASS ; mutants porte-rs 25/25.

Compte rendu de l'auditeur : (1) Les durées du banc viennent d'une machine cloud partagée ; elles varient jusqu'à 70 % d'un passage à l'autre (appel dynamique : 43,4 à 73,7 ms), et le guide le dit. (2) Le défaut de sommaire (ERR-0043) a été vu sur une capture, pas par un test : le test existe maintenant. (3) Aucune clé ni aucun fragment n'apparaît en clair dans les captures, les journaux ou le dépôt (ci-verify : 0 secret en clair).

## Livraison 30 — S4a-2 Tenseur fait main (2026-12-23)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord | EXÉCUTÉ ET VÉRIFIÉ | 29 tests de référence (stockage, strides, vues, contigu, diffusion, réductions, produit par lots) ; valeurs attendues calculées par PyTorch en float64 (`golden/S4a-2/valeurs.txt`) ; sur le squelette de l'élève, 0 réussi et 29 échoués (CAP-S4A-006) |
| Référence `s4a2` | EXÉCUTÉ ET VÉRIFIÉ | `porte.py test S4a-2` sur la référence : 29 réussis, 0 échoué, rustfmt sans écart (CAP-S4A-007) ; clippy `-D warnings` propre en CI |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | 36/36 tués (`scripts/mutants_s4a_2.py`, CAP-S4A-008) |
| Banc | EXÉCUTÉ ET VÉRIFIÉ | CAP-S4A-009, machine sans autre charge : transposée en vue 0,0001 ms contre copie contiguë 5,08 ms ; produit sur tranches n = 256 : i-j-k 13,64 ms, i-k-j 1,58 ms (8,6 fois) ; n = 512 : 99,63 ms et 12,74 ms (7,8 fois), écart max 0 ; `Tensor::matmul` n = 256 : B contigu 34,27 ms, B en vue transposée 33,96 ms. `benchmarks/results/s4a_2_rust_cpu.csv` (8 lignes). La cause de la lenteur de `Tensor::matmul` (calcul d'indice à chaque élément) est écrite « probable, non mesurée séparément » dans le guide |
| Pics de mémoire | EXÉCUTÉ ET VÉRIFIÉ | `scripts/pic_memoire.py`, dossier de compilation neuf : `cargo test -p s4a2` 139,5 Mio ; expériences optimisées, compilation comprise, 137,3 Mio |
| Porte S4a-2 | EXÉCUTÉ ET VÉRIFIÉ | 8 exercices (trois vues, une position ; cinq paires de formes ; `gather` ; `softmax_dim` ; `matmul_broadcast` ; `sum_dim` à corriger ; oral ; Anki) ; CAP-LOCK-S4a-2 : 0/8 sans réponse, 8/8 avec la référence, fragments masqués, mauvaise clé refusée |
| Bloc S4a-2 scellé | EXÉCUTÉ ET VÉRIFIÉ | scellé avec la clé de S4a-1 (reconstituée en mémoire, jamais affichée) ; guide aux sept étapes, sommaire des sous-sections 4.1 à 4.7 seulement ; 15 tests UI PASS, contraste minimal 4,86:1 (clair) et 6,41:1 (sombre) ; captures CAP-UI-S4a-2 dans le bloc |

## Livraison 31 — S4a-3 Autograd fait main (2026-12-23)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord | EXÉCUTÉ ET VÉRIFIÉ | 24 tests de référence (moteur scalaire `Value`, moteur tensoriel `Var`, MLP, profondeur) ; valeurs et gradients attendus calculés par PyTorch en float64 (`golden/S4a-3/valeurs.txt`) ; sur le squelette de l'élève, 0 réussi et 24 échoués (CAP-S4A-010) |
| Référence `s4a3` | EXÉCUTÉ ET VÉRIFIÉ | 24 réussis, 0 échoué, rustfmt sans écart (CAP-S4A-011) ; `Drop` itératif après ERR-0041 (débordement de pile en libérant une chaîne d'un million de nœuds) |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | 44/44 tués (`scripts/mutants_s4a_3.py`, CAP-S4A-012, refaite après le renommage d'un mutant, voir l'auditeur) |
| Gradients contre PyTorch | EXÉCUTÉ ET VÉRIFIÉ | CAP-S4A-013 : écart relatif max 5,96e-8 sur les poids du MLP, 0 sur le cas de diffusion, 1,19e-7 sur le produit par lots, 2,98e-8 sur log_softmax ; différences finies en f32 au mieux 8,02e-6 (h = 1e-2), ce qui justifie la comparaison à des gradients exportés |
| Banc | EXÉCUTÉ ET VÉRIFIÉ | CAP-S4A-013 : même MLP, `Value` (67 feuilles, 799 opérations) 0,150 ms, `Var` (4 feuilles, 6 opérations) 0,010 ms, médianes de 21, même perte 1,7526623 ; chaîne d'un million d'opérations : backward 802,2 ms, libération de 2 millions de nœuds 75,0 ms, un seul essai chacun. `benchmarks/results/s4a_3_rust_cpu.csv` (4 lignes) |
| Pics de mémoire | EXÉCUTÉ ET VÉRIFIÉ | `cargo test -p s4a3` 160,2 Mio ; expériences optimisées, compilation comprise, 321,8 Mio (dont la chaîne de 2 millions de nœuds) |
| Porte S4a-3 | EXÉCUTÉ ET VÉRIFIÉ | 8 exercices (une expression, deux points ; `unbroadcast` à la main ; `grad_tape` ; `matmul_backward` ; `cross_entropy` ; `train_linear` à corriger ; oral ; Anki) ; CAP-LOCK-S4a-3 : 0/8 puis 8/8, fragments masqués, mauvaise clé refusée |
| Bloc S4a-3 scellé | EXÉCUTÉ ET VÉRIFIÉ | scellé avec la clé de S4a-2 ; 15 tests UI PASS, contraste minimal 4,86:1 (clair) et 6,41:1 (sombre) ; captures CAP-UI-S4a-3 dans le bloc ; ci-verify : 30 portes, `bloc_suivant` N/A pour S4a-3 (S4a-4 pas encore produit) |

Compte rendu QA (après scellement de S4a-2 et S4a-3, liste de vérifications stricte d'ERR-0045, BILAN « TOUT OK ») : ruff check et format propres ; ci-verify VERDICT OK sur 30 portes, 0 secret en clair ; données des guides et site vérifiés ; fichiers dorés vérifiés et régénération identique ; publications OK ; cargo fmt et clippy `-D warnings` propres ; 103 tests Rust PASS ; 1 477 tests pytest PASS (15 désélectionnés : tests GPU), dont l'ouverture octet pour octet par porte-rs de chaque bloc scellé ; 15 tests UI PASS.

Compte rendu de l'auditeur : (1) Le guide S4a-3 disait « un-chaud », calque que l'élève n'aurait pas reconnu ; S2-1 dit « one-hot ». Le terme est remplacé dans le guide, les compagnons, le commentaire de la référence et le nom du mutant ; CAP-S4A-012 a été refaite avec la commande d'origine, pas retouchée. (2) Les deux mesures de la chaîne d'un million de nœuds viennent d'un seul essai : le guide les donne comme un ordre de grandeur. (3) CAP-LOCK-S4a-2 dit que S4a-3 n'est pas encore scellé : c'était vrai au moment de la capture, prise avant le scellement de S4a-3. (4) cargo avertit que les exemples `experiences` de s4a1, s4a2 et s4a3 donnent le même nom de fichier, et que cela pourrait devenir une erreur dans une version future. Vérifié : après une compilation de l'exemple de s4a2, `cargo run -p s4a1 --example experiences` lance bien celui de s4a1 ; la chaîne d'outils est figée en 1.97.0. Les guides scellés gardent leurs commandes ; PROPOSÉ : un nom d'exemple propre à chaque crate à partir de S4a-4. (5) Aucune clé ni aucun fragment n'apparaît en clair dans les captures, les journaux ou le dépôt.

## Livraison 32 — S4a-4 Petit GPT-2 CPU en Rust (2026-12-23)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Tests d'abord | EXÉCUTÉ ET VÉRIFIÉ | 37 tests de référence (JSON 5, safetensors 7, modèle 10, cache 3, génération 8, décodage 4) sur un mini GPT-2 doré au format exact d'OpenAI, calculé à la main en float64 (`golden/S4a-4/`, graine 4404, marge minimale des tirages 0,0030) ; sur le squelette de l'élève, 0 réussi et 37 échoués (CAP-S4A-014) |
| Référence `s4a4` | EXÉCUTÉ ET VÉRIFIÉ | 37 réussis, 0 échoué, clippy `-D warnings` et rustfmt sans remarque (CAP-S4A-015) ; aucune dépendance, aucun `unsafe` |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | 58/58 tués (`scripts/mutants_s4a_4.py`, CAP-S4A-016) ; deux survivants du premier passage ont montré deux trous des tests (taille d'un tenseur vérifiée dans un seul sens, ex aequo du tirage), comblés ; deux mutants équivalents exclus et expliqués dans le script |
| Logits contre tenseurs dorés et contre PyTorch | EXÉCUTÉ ET VÉRIFIÉ | mini GPT-2 : chaque étape du calcul avant à 1e-5 (relatif au-delà de 1). Vrai GPT-2 124M contre le GPTModel PyTorch de S2-3 (CAP-S4A-018) : écart absolu max 2,594e-4 / 1,755e-4 / 1,984e-4, relatif 2,137e-6 / 2,513e-6 / 2,535e-6 sur trois invites ; mêmes 12 tokens gloutons, marge minimale 0,0071 entre les deux meilleurs logits (27 fois l'écart absolu le plus grand) ; `tests/test_s4a_4_poids.py` (marqueur `poids`, en CI) |
| Décodage contre tiktoken | EXÉCUTÉ ET VÉRIFIÉ | octets identiques pour les 50 257 tokens ; texte décodé identique, accents, idéogrammes et emoji coupé compris (CAP-S4A-018) |
| Banc | EXÉCUTÉ ET VÉRIFIÉ | CAP-S4A-017 : en-tête 0,19 ms, chargement 439,7 ms, 12 tokens gloutons 1369 ms avec cache (16 positions, 8,8 tokens/s) contre 9536 ms sans (126 positions, 7,0 fois plus), un essai chacun ; même suite avec et sans cache. `benchmarks/results/s4a_4_rust_cpu.csv` (5 lignes) |
| Pics de mémoire | EXÉCUTÉ ET VÉRIFIÉ | `cargo test -p s4a4` dans un dossier de compilation neuf 164,1 Mio (CAP-S4A-019) ; expériences sur le vrai modèle 499,7 Mio, dont 474,7 Mio de poids (CAP-S4A-017) |
| Porte S4a-4 | EXÉCUTÉ ET VÉRIFIÉ | 8 exercices (en-tête safetensors à la main ; comptes d'un GPT-2 ; `conv1d` ; `causal_attention` ; `sample` ; `layer_norm` à corriger ; oral ; Anki) ; oracles des tests de la porte : bibliothèque safetensors, transformers (paramètres et cache), PyTorch (addmm, scaled_dot_product_attention, layer_norm), en float64 et float32 ; 238 tests PASS ; CAP-LOCK-S4a-4 : 0/8 puis 8/8, fragments masqués, mauvaise clé refusée |
| Bloc S4a-4 scellé | EXÉCUTÉ ET VÉRIFIÉ | scellé avec la clé de S4a-3 ; 15 tests UI PASS, contraste minimal 4,86:1 (clair) et 6,41:1 (sombre) ; captures CAP-UI-S4a-4 dans le bloc ; ci-verify : 31 portes, `bloc_suivant` OK pour S4a-3 (sa clé ouvre S4a-4), N/A pour S4a-4 (examen S4a pas encore produit) |

Compte rendu QA (après scellement de S4a-4, liste de vérifications stricte d'ERR-0045, BILAN « TOUT OK ») : ruff check et format propres ; ci-verify VERDICT OK sur 31 portes, 0 secret en clair ; données des guides et site vérifiés ; fichiers dorés vérifiés et régénération identique ; publications OK ; cargo fmt et clippy `-D warnings` propres ; 140 tests Rust PASS ; 1 723 tests pytest PASS (15 désélectionnés : tests GPU), dont les 238 de la porte S4a-4 et les tests « poids » sur le vrai GPT-2 ; 15 tests UI PASS.

Compte rendu de l'auditeur : (1) Complément à la Livraison 31, point (1) : l'indice de E5 de la porte S4a-3 disait encore « un-chaud ». Il dit « one-hot » ; seuls les indices ont changé dans `locked/gates/S4a-3.json` (un script a vérifié que tous les autres champs et l'empreinte de clé sont identiques ; les fragments chiffrés ne dépendent que de la porte et de l'exercice). (2) Le PROPOSÉ (4) de la Livraison 31 est appliqué : les exemples de S4a-4 s'appellent `generer`, `decoder` et `experiences_s4a4`. Ceux de S4a-1 à S4a-3 gardent le nom `experiences` : leurs guides scellés le citent. (3) ERR-0046 : l'oracle doré était faux, et c'est la référence qui l'a montré. Le nombre de paramètres est maintenant recalculé à la main dans le journal et, pour GPT-2 124M, comparé à transformers dans les tests de la porte. (4) L'égalité des suites gloutonnes n'est présentée comme une preuve qu'avec sa marge mesurée (0,0071, contre un écart absolu de 2,6e-4 au plus). (5) Les temps du banc viennent d'un seul essai sur une machine partagée : le guide les donne comme un ordre de grandeur. (6) CAP-LOCK-S4a-4 dit que l'examen S4a n'est pas encore scellé : c'était vrai au moment de la capture. (7) Aucune clé ni aucun fragment n'apparaît en clair ; aucun chemin privé dans les captures CAP-S4A-014 à 019, CAP-LOCK-S4a-4 et les lignes ajoutées (ERR-0047).

## Livraison 33 — Examen S4a (2026-12-23)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Porte S4a-EXAM, bloc scellé par la clé S4a-4 | EXÉCUTÉ ET VÉRIFIÉ | ci-verify : S4a-EXAM fragments=OK, mauvaises réponses et mauvaise clé refusées, aucun secret en clair ; CAP-LOCK-S4a-EXAM (0/8 puis 8/8, fragments masqués) ; 20 tirages sur 20 : réponses de E1 à E6 égales à celles des portes des modules, sur les mêmes données ; chaque bug connu des modules refusé (4, 6, 5, 4, 5 et 3) ; E4 refuse en plus les 8 écrasements à un seul endroit d'une opération binaire (ERR-0050) ; génération la plus lente 0,17 s sur 30 tirages |
| Rust de l'examen | EXÉCUTÉ ET VÉRIFIÉ | référence découpée dans celles des modules, identique mot pour mot (test) ; compilée avec le harnais de l'examen, mêmes réponses que Python sur 3 tirages ; un bug par fonction ferme la porte (2 tirages) ; le squelette compile et ne répond rien ; un code qui ne compile pas ne donne aucune réponse ; le `sum_dim` de l'énoncé ne donne qu'une erreur de compilation, E0596 |
| Copie de secours du scénario S4a | EXÉCUTÉ ET VÉRIFIÉ | CAP-SECOURS-S4a : dossier temporaire, phrase factice ; mauvaise clé et phrases différentes refusées ; clé absente du fichier chiffré ; lecture masquée ; journal sans secret ; rien écrit dans le dépôt |
| Guide, compagnons | EXÉCUTÉ ET VÉRIFIÉ | 15 tests UI PASS ; contraste S4a-EXAM 5,47:1 (clair) et 8,83:1 (sombre) ; CAP-UI-S4a-EXAM-* dans le bloc ; fiche de synthèse et guide : chaque chiffre relu dans sa capture (CAP-S4A-002 à CAP-S4A-019) ; 172 mutants écrits et tous tués sur les quatre modules (34, 36, 44, 58 : dernière ligne de CAP-S4A-004, 008, 012, 016) ; pic de mémoire cité : 164,1 Mio (`cargo test` de S4a-4, CAP-S4A-019) |
| Épreuves de l'élève (pages blanches, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA (après scellement de l'examen, liste de vérifications stricte d'ERR-0045, BILAN « TOUT OK ») : ruff check et format propres ; ci-verify VERDICT OK, 0 secret en clair, `bloc_suivant` OK pour S4a-4 (sa clé ouvre l'examen), N/A pour S4a-EXAM (S4b-1 pas encore produit) ; données des guides et site (39 fichiers) vérifiés ; fichiers dorés vérifiés et régénération identique ; publications OK ; cargo fmt et clippy `-D warnings` propres ; 140 tests Rust PASS ; 1 806 tests pytest PASS (15 désélectionnés : tests GPU), dont les 80 de la porte d'examen ; 15 tests UI PASS. ERR-0049 confirmé corrigé : CI verte à ebbb059.

Compte rendu de l'auditeur : (1) ERR-0050 : la porte S4a-3 déjà scellée ne refuse que 7 des 11 écrasements à un seul endroit (`=` au lieu de `+=`) ; les 4 autres sont dans `div` (les deux opérandes), `tanh` et le second opérande de `add`. Elle n'est pas régénérée : sa clé changerait et tous les blocs scellés depuis S4a-4 seraient à refaire. L'examen comble le trou pour les opérations binaires ; les opérations unaires restent non exigées (aucun tirage sur 200 ne les couvre). (2) Le premier jet du guide citait `expand` parmi les vues de E1 (le générateur tire transpose, narrow et permute), parlait de « PyTorch » pour l'oracle de CAP-S4A-018 (c'est le GPTModel PyTorch de S2-3) et proposait Colab avec rustup comme plan B (non vérifié) : corrigé avant le scellement. (3) La fiche de récitation disait que le tirage garantit « les mêmes tokens que PyTorch » ; la comparaison porte sur des pas gloutons : corrigé. (4) Le lien « suivant » du guide scellé de S4a-4 dit encore « Examen S4a (pas encore produit) » : vrai au moment du scellement, il mène au parcours, où l'examen apparaît. (5) Aucune clé ni aucun fragment en clair ; aucun chemin privé dans CAP-LOCK-S4a-EXAM, CAP-SECOURS-S4a et les lignes ajoutées.

## Livraison 34 — S4b-1 candle : CPU, puis CUDA (2026-12-23)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Version figée vérifiée | EXÉCUTÉ ET VÉRIFIÉ | `candle-core` et `candle-nn` `=0.11.1`, dernière version stable sur crates.io le 2026-12-23 (publiée le 2026-10-31), MIT OR Apache-2.0 ; 159 crates ajoutées à `rust/Cargo.lock`, aucune crate existante changée de version ; ligne CREDITS.md, licences des 190 crates de crates.io vérifiées par `tests/test_licences_rust.py` |
| Tests d'abord | EXÉCUTÉ ET VÉRIFIÉ | 34 tests de référence (appareil 6, tenseurs 7, opérations 7, autograd 7, GPT-2 7) qui relisent les valeurs dorées de S4a-1 à S4a-4 ; seules valeurs nouvelles : 32 arrondis bf16 et f16 de PyTorch (`golden/S4b-1/`, graine 4401), comparés bit à bit ; sur le squelette, 0 réussi et 34 échoués (CAP-S4B-001) |
| Référence `s4b1` (CPU) | EXÉCUTÉ ET VÉRIFIÉ | 34 réussis, clippy `-D warnings` et rustfmt sans remarque (CAP-S4B-002) |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | 54/54 tués (`scripts/mutants_s4b_1.py`, CAP-S4B-003) ; cinq mutants équivalents exclus et expliqués dans le script |
| Banc CPU | EXÉCUTÉ ET VÉRIFIÉ | CAP-S4B-004 (4 fils) et CAP-S4B-006 (1 fil) : produit f32 1024 × 1024 6,49 ms et 22,43 ms, contre 201,24 ms pour la boucle i-k-j et 9905,1 ms pour `s4a2::Tensor` ; résultat identique bit à bit à i-k-j ; formats à n = 512 : écarts 0, 0, 3,89e-3, 4,88e-4 ; GPT-2 124M chargé en 692,2 ms (un essai). `benchmarks/results/s4b_1_rust_cpu.csv` (24 lignes) |
| Pics de mémoire, compilation | EXÉCUTÉ ET VÉRIFIÉ | compilation à froid de candle et des 34 tests : 30 s, 926,7 Mio, 1,7 Go de disque (CAP-S4B-005) ; expériences à 1 fil 1143,8 Mio (CAP-S4B-006) ; `appareil_s4b1` sur CPU 1631,4 Mio (CAP-S4B-007) |
| CUDA sur la RTX 3050 | EXÉCUTÉ PAR L'UTILISATEUR (à faire) | rien de CUDA n'a été compilé ni lancé par l'IA, ni en CI. Fournis : `examples/appareil_s4b1.rs` (lancé par l'IA sur CPU seulement, CAP-S4B-007), `scripts/s4b1_cuda_windows.ps1` (Windows natif, d'abord) et `scripts/s4b1_cuda_wsl2.sh` (repli), vérifiés à la syntaxe seulement (PowerShell 7.7.1 : 0 erreur ; `bash -n`). Mémoire du GPU : estimation, pas une mesure ; durée de compilation avec `cuda` : non mesurée |
| Porte S4b-1 | EXÉCUTÉ ET VÉRIFIÉ | 8 exercices (disposition de vues candle ; budget mémoire d'un GPT-2 ; `arrondis` ; `entropie_croisee` ; `gradient` ; `attention` à corriger ; oral ; Anki) ; 258 tests (`tests/test_s4b_1_porte.py`) : oracles candle lui-même (E1), GPTModel de S1-6 (E2), bits bf16 calculés à la main et `struct` 'e' (E3), PyTorch (E4 à E6) ; chaque bug connu ferme la porte, en Python et en Rust ; référence Rust égale à Python sur 3 tirages ; génération la plus lente 0,002 s sur 30 tirages ; CAP-LOCK-S4b-1 : 0/8 puis 8/8, fragments masqués, mauvaise clé refusée |
| Bloc S4b-1 scellé | EXÉCUTÉ ET VÉRIFIÉ | scellé avec la clé de l'examen S4a ; guide aux sept étapes plus page blanche, porte et compagnons (24 cartes Anki, récitation de 12 questions, pack NotebookLM) ; 15 tests UI PASS, contraste minimal 4,86:1 (clair) et 6,41:1 (sombre) ; CAP-UI-S4b-1-* dans le bloc, prises après la dernière correction du guide ; ci-verify : `bloc_suivant` OK pour S4a-EXAM (sa clé ouvre S4b-1), N/A pour S4b-1 (S4b-2 pas encore produit) |
| Épreuves de l'élève (page blanche, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA (après scellement de S4b-1, liste de vérifications stricte d'ERR-0045, BILAN « TOUT OK ») : ruff check et format propres ; ci-verify VERDICT OK, 0 secret en clair, S4b-1 fragments=OK, mauvaises réponses et mauvaise clé refusées ; données des guides et site vérifiés ; fichiers dorés vérifiés et régénération identique ; publications OK ; cargo fmt et clippy `-D warnings` propres (exemple `appareil_s4b1` compris) ; 174 tests Rust PASS (sans la fonctionnalité `cuda`) ; 2 067 tests pytest PASS (15 désélectionnés : tests GPU), dont les 258 de la porte S4b-1 et le test des licences des crates ; 15 tests UI PASS. Après le changement de `portelib.rust`, les six scripts de mutants Rust relancés : 34, 36, 44, 58, 25 et 54 tués.

Compte rendu de l'auditeur : (1) Le premier jet du guide citait `softmax_dim` et `matmul_broadcast` comme des fonctions de la crate de S4a-2 ; ce sont des noms d'exercices de la porte S4a-2. Le tableau cite maintenant l'API réelle de la crate (`add`, `max_dim`, `matmul`, à diffusion implicite) et le couple `Value` / `Var` de S4a-3 ; corrigé avant le scellement final, captures UI reprises. (2) Les scripts de l'élève annonçaient 34 tests sur le GPU ; avec `--features cuda`, la suite en compte 33 (deux tests « sans CUDA » ne sont pas compilés, `cuda_compile_et_present` s'ajoute) : corrigé. (3) CAP-S4B-007 compare le bloc 0 « sur l'appareil » au CPU, sur CPU : l'écart nul ne prouve rien sur un GPU, et le guide le dit. (4) Le produit f32 à n = 512 a pris 1,59 ms dans une mesure et 0,94 ms dans une autre de la même exécution (machine partagée) : le guide montre les deux et les donne comme un ordre de grandeur. (5) L'erreur visible de E6 produit deux codes du compilateur (E0599 et E0308) pour une seule cause, un `?` manquant ; la porte accepte les deux. (6) Les versions de CUDA reconnues (11.4 à 13.4) ont été lues dans le Cargo.toml de cudarc 0.19.10 le 2026-12-23 ; les pages de NVIDIA et de Microsoft n'ont pas été vérifiées par l'IA (hors de son réseau), et `02_liens.md` le dit. (7) CAP-LOCK-S4b-1 dit que S4b-2 n'est pas encore scellé : vrai au moment de la capture. Le lien « suivant » du guide scellé de S4a-EXAM (« S4b-1 candle (verrouillé) ») mène au parcours, où S4b-1 apparaît maintenant. (8) Aucune clé ni aucun fragment en clair ; aucun chemin privé dans CAP-S4B-007, CAP-LOCK-S4b-1 et les lignes ajoutées.

## Livraison 35 — S4b-2 GPT-2, Llama 3, Qwen3 et un MoE en candle (2026-12-23)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Version figée | EXÉCUTÉ ET VÉRIFIÉ | `candle-core` et `candle-nn` `=0.11.1`, comme S4b-1 ; `rust/Cargo.lock` n'ajoute que le paquet `s4b2` ; poids aux révisions fixées par les scripts de S2-3, S3-1 et S3-2, SHA-256 vérifiés |
| Tests d'abord | EXÉCUTÉ ET VÉRIFIÉ | 27 tests (commun 8, GPT-2 5, Llama 6, Qwen3 4, DeepSeek 4) sur les fichiers dorés de S4a-4, S3-1, S3-2, S3-3 et `golden/S4b-2/valeurs.txt` (43 lignes, float64) ; sur le squelette, 0 réussi et 27 échoués (CAP-S4B-008) |
| Référence `s4b2` (CPU) | EXÉCUTÉ ET VÉRIFIÉ | 27 réussis, clippy `-D warnings` code 0, rustfmt sans écart, code de retour combiné (CAP-S4B-009, règle d'ERR-0055) ; part de la tolérance 1e-5 utilisée : 0,13 à 0,39 selon le modèle |
| Mutants | EXÉCUTÉ ET VÉRIFIÉ | 57/57 tués (`scripts/mutants_s4b_2.py`, CAP-S4B-012) ; mutants équivalents exclus et listés dans le script ; « groupe noté par la somme de tous » tué par le cinquième cas doré du routeur seulement (ERR-0054) |
| Vrais poids contre PyTorch et transformers | EXÉCUTÉ ET VÉRIFIÉ | CAP-S4B-010 : GPT-2 124M écart 3,05e-4 pour max 142,1 ; SmolLM2-135M 4,19e-4 pour 25,9 ; Qwen3-0.6B 6,96e-5 pour 20,5 ; mêmes argmax, marges 0,053 à 0,687, mêmes 12 tokens. Tolérance 1e-4 relative au plus grand logit (pas 1e-5) : écart expliqué contre float64 par le produit float32 de candle sur CPU (ERR-0053). Les trois tests tournent aussi en CI (poids téléchargés, SHA-256 vérifiés) |
| Banc CPU | EXÉCUTÉ ET VÉRIFIÉ | CAP-S4B-011 (un essai, 4 vCPU) : GPT-2 124M, invite de 32 tokens, S4a-4 1965,7 ms contre candle 161,1 ms ; invite + 16 tokens 3361 ms contre 823 ms, mêmes tokens ; SmolLM2 16,18 contre 6,58 tokens/s avec et sans cache, Qwen3 3,94 contre 2,32 ; cache KV 46 080 et 229 376 octets par token en f32 ; pic 3361,5 Mio. `benchmarks/results/s4b_2_rust_cpu.csv` (12 lignes) |
| CUDA sur la RTX 3050 | EXÉCUTÉ PAR L'UTILISATEUR (à faire) | rien de CUDA compilé ni lancé par l'IA, ni en CI ; commandes dans la section 4.7 du guide (`S4B_APPAREIL=cuda`, `--features cuda`, `generer_s4b2` sur Qwen3-0.6B, ids vérifiés avec le tokeniseur) ; VRAM d'environ 2,4 Go : estimation, pas une mesure |
| Porte S4b-2 | EXÉCUTÉ ET VÉRIFIÉ | 8 exercices (comptes d'un Llama ou d'un Qwen3 et de son cache KV ; comptes d'un bloc de type DeepSeek-V3 et de la MLA ; `rope_llama3` ; `attention_gqa` ; `router` ; `bloc_mlp` à corriger ; oral ; Anki) ; 264 tests (`tests/test_s4b_2_porte.py`) : oracles `count_params` de S3-1, S3-2 et S3-3 et formes du fichier doré de S3-3 (E1, E2), RoPE llama3 de S3-1 (E3), `scaled_dot_product_attention` avec têtes répétées (E4), `route` de S3-3 (E5), `LlamaMLP` de transformers (E6) ; chaque bug connu ferme la porte, en Python et en Rust ; référence Rust égale à Python sur 3 tirages ; génération la plus lente 0,003 s sur 30 tirages ; CAP-LOCK-S4b-2 : 0/8 puis 8/8, fragments masqués |
| Bloc S4b-2 scellé | EXÉCUTÉ ET VÉRIFIÉ | scellé avec la clé de S4b-1 ; guide aux sept étapes plus page blanche, porte et compagnons (24 cartes Anki, récitation de 12 questions, pack NotebookLM, README de la page blanche) ; 15 tests UI PASS, contraste minimal 4,86:1 (clair) et 6,41:1 (sombre) ; CAP-UI-S4b-2-* dans le bloc ; ci-verify : `bloc_suivant` OK pour S4b-1 (sa clé ouvre S4b-2), N/A pour S4b-2 (examen S4 pas encore produit) |
| Épreuves de l'élève (page blanche, Anki J+1/J+7/J+30, oral, récitation) | PROPOSÉ | à réaliser par l'élève (Phase B) |

Compte rendu QA (après scellement de S4b-2, liste de vérifications stricte d'ERR-0045, BILAN « TOUT OK ») : ruff check et format propres ; ci-verify VERDICT OK, 0 secret en clair, S4b-2 fragments=OK, mauvaises réponses et mauvaise clé refusées ; données des guides et site vérifiés ; fichiers dorés vérifiés et régénération identique ; publications OK ; cargo fmt et clippy `-D warnings` propres ; 201 tests Rust PASS (sans la fonctionnalité `cuda`) ; 2 337 tests pytest PASS (15 désélectionnés : tests GPU), dont les 264 de la porte S4b-2 et les 3 tests de vrais poids ; 15 tests UI PASS. CI de l'étape intermédiaire (crate, tests, mutants) : ci-python, ci-rust et pages en succès.

Compte rendu de l'auditeur : (1) Le premier jet du générateur de la porte mesurait la marge du routeur contre les experts restants de leurs propres groupes seulement ; il compare maintenant le k-ième et le (k + 1)-ième expert de tous les groupes gardés. Corrigé avant la construction de la porte. (2) `LlamaRMSNorm` de transformers passe en float32 même sur une entrée float64 (écart de 1,2e-7 mesuré) : le test de E6 écrit sa RMSNorm en float64 et garde `LlamaMLP` de transformers ; `LlamaConfig` reçoit une tête, car sa valeur par défaut de 32 têtes refuse d = 4. (3) Le premier jet du guide disait que le test de Qwen3 se mettait de côté sans ses poids ; il échoue en nommant le script à lancer (`pytest.fail`) : corrigé avant le scellement. (4) Le gain de candle sur GPT-2 n'a pas été mesuré opération par opération : le guide l'attribue « sans doute » aux produits matriciels et le dit. (5) Le cache de la MLA de la crate garde k et v décompressés : le guide le dit, et l'économie du latent est chiffrée dans E2 au lieu d'être présentée comme codée. (6) CAP-S4B-008 rend 0 quand l'état rouge attendu est observé (code de porte.py non nul et ligne « 0 réussi(s), 27 échoué(s) ») : son code de retour encode l'attente, conforme à ERR-0055. (7) Les ids de l'invite dans la commande CUDA du guide ont été vérifiés avec le tokeniseur de Qwen3-0.6B. (8) Aucune clé ni aucun fragment en clair ; aucun chemin privé dans CAP-S4B-012, CAP-LOCK-S4b-2 et les lignes ajoutées.

## Livraison 36 — Examen S4 (2026-12-23)

| Exigence | Statut de preuve | Preuve / écart |
|---|---|---|
| Porte S4-EXAM | EXÉCUTÉ ET VÉRIFIÉ | 8 exercices sans notion nouvelle : vues candle à la main (E1 de S4b-1), comptes d'un Llama ou d'un Qwen3 et de son cache KV (E1 de S4b-2), `sample` sans bibliothèque (E5 de S4a-4), `gradient` avec candle (E5 de S4b-1), `router` (E5 de S4b-2), `attention` en candle à corriger (E6 de S4b-1), oral, Anki J+7 sur les six paquets S4 (86 cartes) ; une seule crate qui déclare candle 0.11.1 ; 62 tests (`tests/test_s4exam_porte.py`) : réponses et tirages égaux à ceux des modules, chaque bug connu change la réponse, énoncés renumérotés pour l'examen, référence Rust compilée égale à Python sur 3 tirages, chaque bug Rust ferme la porte, squelette compilé sans réponse ; génération la plus lente 0,009 s sur 30 tirages ; CAP-LOCK-S4-EXAM : 0/8 puis 8/8, fragments masqués |
| Bloc S4-EXAM scellé | EXÉCUTÉ ET VÉRIFIÉ | scellé avec la clé de S4b-2 ; guide (règles, quatre épreuves, porte, copie de secours, bilan, NotebookLM) ; compagnons : fiche de synthèse et examen blanc NotebookLM, carte mentale, audio, récitation de 15 questions, README ; pas de nouveau paquet Anki ; 15 tests UI PASS, contraste minimal 5,47:1 (clair) et 8,83:1 (sombre) ; CAP-UI-S4-EXAM-* dans le bloc ; ci-verify : `bloc_suivant` OK pour S4b-2 (sa clé ouvre l'examen), N/A pour S4-EXAM (S5-1 pas encore produit) |
| Copie de secours s4 | EXÉCUTÉ ET VÉRIFIÉ | CAP-SECOURS-S4, dans un dossier temporaire avec une phrase factice : mauvaise clé et phrases différentes refusées, copie chiffrée sans la clé en clair, lecture masquée, journal sans secret |
| Épreuves de l'élève (pages blanches S4b-1 et S4b-2, Anki J+1/J+7/J+30, oral, récitation 13/15) | PROPOSÉ | à réaliser par l'élève (Phase B) |
| Étapes CUDA de S4b-1 et S4b-2 | EXÉCUTÉ PAR L'UTILISATEUR (à faire) | rappelées dans le bilan de l'examen ; l'examen lui-même tourne sur CPU |

Compte rendu QA (après scellement de S4-EXAM, liste de vérifications stricte d'ERR-0045, BILAN « TOUT OK ») : ruff check et format propres ; ci-verify VERDICT OK, 0 secret en clair, S4-EXAM fragments=OK, mauvaises réponses et mauvaise clé refusées, `bloc_suivant` OK pour S4b-2 ; données des guides et site vérifiés ; fichiers dorés vérifiés et régénération identique ; publications OK ; cargo fmt et clippy `-D warnings` propres ; 201 tests Rust PASS (sans la fonctionnalité `cuda`) ; 2 402 tests pytest PASS (15 désélectionnés : tests GPU), dont les 62 de la porte de l'examen. Après la liste : guide corrigé (captures de S3 citées, mesure mémoire de S4b-2), bloc rescellé, 15 tests UI PASS, ci-verify de nouveau VERDICT OK. ERR-0056 : `scripts/reproduce.sh` complété (pages blanches et mutants de S4a-4, S4b-1, S4b-2) et gardé par `tests/test_reproduce_complet.py` (4 tests, vus rouges sur l'ancien script).

Compte rendu de l'auditeur : (1) Le premier jet du guide disait que la porte tirait un top-k de 1 ; le générateur de S4a-4 tire k entre 2 et n − 2 : la phrase a été corrigée avant le scellement, et le top-k = 1 est proposé comme test à écrire soi-même. (2) Les chiffres de vérification de la partie 2 viennent des captures : 134 515 008 (CAP-S3-003), 596 049 920 (CAP-S3-007), 46 080 octets par token en f32 (CAP-S4B-011). (3) Le premier jet de la fiche de synthèse donnait l'écart de la première invite seulement de CAP-S4A-018 ; elle donne maintenant le maximum sur les trois invites (2,54e-6 relatif). (4) Les 283 mutants du bilan sont la somme des captures des six modules (34, 36, 44, 58, 54, 57). (5) Le premier jet du guide donnait 926,7 Mio (CAP-S4B-005, tests de S4b-1) comme plafond des deux pages blanches sans mesure pour S4b-2 ; mesure ajoutée dans un dossier de compilation neuf : 921,6 Mio, 32 s, 1,8 Gio de dossier target (CAP-S4B-013). La porte elle-même n'a pas été mesurée à part : le guide dit qu'elle compile une crate du même genre. (6) Aucune clé ni aucun fragment en clair ; aucun chemin privé dans CAP-LOCK-S4-EXAM et CAP-SECOURS-S4.
