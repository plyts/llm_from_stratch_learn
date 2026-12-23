# Journal des modifications

## [0.34.0] — 2026-12-23
### Ajouté
- Examen S4 (S4-EXAM) : porte de 8 exercices sans notion nouvelle, qui relie les deux moitiés du scénario. Vues candle à la main (S4b-1) et comptes d'un Llama ou d'un Qwen3 avec son cache KV (S4b-2) ; `sample` sans bibliothèque (S4a-4), `gradient` avec l'autograd de candle (S4b-1) et `router` de DeepSeek-V3 (S4b-2) à écrire dans une seule crate qui déclare candle 0.11.1 ; `attention` en candle à corriger (S4b-1) ; oral de synthèse ; Anki J+7 sur les six paquets S4 (86 cartes). 62 tests (`tests/test_s4exam_porte.py`) : réponses égales à celles des modules, chaque bug connu refusé, énoncés renumérotés pour l'examen, référence Rust compilée avec candle égale à Python, chaque bug Rust ferme la porte. Bloc S4-EXAM scellé avec la clé de S4b-2 ; CAP-LOCK-S4-EXAM. Sa clé ouvrira S5-1.
- Compagnons de l'examen : fiche de synthèse NotebookLM (chiffres des captures de S4a et S4b), examen blanc, carte mentale, dialogue audio, fiche de récitation de 15 questions.
- Copie de secours du scénario S4 (`porte.py secours-ecrire s4`), démontrée dans CAP-SECOURS-S4.
- Publications 05 FR/EN (article et fil X) sur le scénario S4, rédigées par l'IA à partir des captures, à publier par l'élève.
- CAP-S4B-013 : pic mémoire de `cargo test` de S4b-2 dans un dossier de compilation neuf (921,6 Mio), cité par le guide de l'examen.
### Modifié
- `scripts/reproduce.sh` : pages blanches de S4a-4, S4b-1 et S4b-2 sur la référence et leurs mutants (oubliés aux livraisons de ces modules ; la CI les avait déjà).
- `scripts/archive_scenario.py` : l'archive d'un scénario contient aussi `rust/` et `benchmarks/` (le code du scénario S4 est en Rust).

## [0.33.0] — 2026-12-23
### Ajouté
- S4b-2 GPT-2, Llama 3, Qwen3 et un MoE en candle : crate `rust/s4b-2-modeles` (bibliothèque `s4b2`, candle `=0.11.1`). Un module `commun` écrit une fois (chargement avec conversion bf16 vers f32, erreurs qui nomment le poids, RMSNorm, LayerNorm, SwiGLU, fréquences simples et llama3, RoPE par moitiés et par paires, attention à têtes groupées avec requêtes en fin de suite, cache KV, trait `Modele`, génération gloutonne), puis `gpt2`, `llama` (Llama 3 et Qwen3 : QK-norm, `head_dim` découplé) et `deepseek` (MLA, routeur par groupes avec biais, MoE envoyé par expert avec `index_select` et `index_add`, expert partagé). 27 tests d'abord sur les fichiers dorés de S4a-4, S3-1, S3-2, S3-3 et `golden/S4b-2/` (CAP-S4B-008 rouge, CAP-S4B-009 vert) ; 57 mutants tués (CAP-S4B-012).
- Vrais poids : GPT-2 124M contre le GPT-2 de S2-3, SmolLM2-135M et Qwen3-0.6B contre transformers, mêmes argmax et mêmes 12 tokens (`tests/test_s4b_2_poids.py`, marqueur `poids`, CAP-S4B-010). Exemples `generer_s4b2` (S4B_APPAREIL=cuda possible chez l'élève) et `experiences_s4b2` ; mesures CAP-S4B-011 et `benchmarks/results/s4b_2_rust_cpu.csv`.
- Page blanche Rust `porte.py test S4b-2`, exécutée en CI sur la référence avec les mutants.
- Porte S4b-2 (8 exercices : comptes d'un Llama ou d'un Qwen3 et de son cache KV, comptes d'un bloc de type DeepSeek-V3 et de la MLA, `rope_llama3`, `attention_gqa`, `router`, `bloc_mlp` à corriger, oral, Anki), vérifiée contre S3-1, S3-2, S3-3, PyTorch et transformers (264 tests) ; bloc S4b-2 scellé avec la clé de S4b-1 ; CAP-LOCK-S4b-2. Sa clé ouvrira l'examen S4.
### Corrigé
- ERR-0053 à ERR-0055 (journal) : écart de SmolLM2 expliqué par l'accumulation float32 du produit de candle sur CPU (tolérance des vrais poids 1e-4, dorés à 1e-5) ; routeur doré qui ne séparait pas « deux meilleurs » de « tous » (cinquième cas) ; capture verte qui cachait un échec de clippy (code de retour combiné).

## [0.32.0] — 2026-12-23
### Ajouté
- S4b-1 candle : crate `rust/s4b-1-candle` (bibliothèque `s4b1`), `candle-core` et `candle-nn` figés à `=0.11.1` (vérifié sur crates.io le 2026-12-23). Appareil choisi à l'exécution (`S4B_APPAREIL`), formats f32, bf16 et f16, vues et disposition, diffusion explicite, softmax, entropie croisée et normes avec les opérations de base, autograd de candle (`Var`, `backward`, SGD), bloc 0 du mini GPT-2 depuis un safetensors. 34 tests d'abord qui relisent les valeurs dorées de S4a-1 à S4a-4, plus les arrondis bf16 et f16 de PyTorch (CAP-S4B-001 rouge, CAP-S4B-002 vert) ; 54 mutants tués (CAP-S4B-003).
- Mesures sur CPU (CAP-S4B-004 à 007, `benchmarks/results/s4b_1_rust_cpu.csv`) : candle contre la boucle i-k-j et le tenseur de S4a-2, un fil contre quatre, quatre formats, compilation à froid (30 s, 926,7 Mio) ; exemple `appareil_s4b1` lancé sur CPU.
- CUDA, EXÉCUTÉ PAR L'UTILISATEUR : `scripts/s4b1_cuda_windows.ps1` (Windows natif, d'abord) et `scripts/s4b1_cuda_wsl2.sh` (repli), vérifiés à la syntaxe seulement ; la fonctionnalité `cuda` n'est jamais compilée par l'IA ni en CI.
- Page blanche Rust `porte.py test S4b-1`, exécutée en CI sur la référence avec les mutants. Les portes Rust peuvent déclarer des dépendances (`portelib.rust`, versions de `rust/Cargo.lock`).
- Porte S4b-1 (8 exercices : disposition de vues candle, budget mémoire d'un GPT-2, `arrondis`, `entropie_croisee`, `gradient`, `attention` à corriger, oral, Anki), vérifiée contre candle, PyTorch et le GPTModel de S1-6 ; bloc S4b-1 scellé avec la clé de l'examen S4a ; CAP-LOCK-S4b-1. Sa clé ouvrira S4b-2.
### Corrigé
- ERR-0051 et ERR-0052 (journal) : cache de crates incomplet pour `cargo metadata --offline` (et ligne candle manquante dans CREDITS.md), générateur de la porte qui ne se terminait pas.

## [0.31.0] — 2026-12-23
### Ajouté
- Examen S4a (S4a-EXAM) : porte de 8 exercices sans notion nouvelle. Les strides d'une vue (S4a-2) et les comptes d'un GPT-2 (S4a-4) à la main ; `top_k` (S4a-1), `grad_tape` (S4a-3) et `causal_attention` (S4a-4) à écrire en Rust dans une seule crate, avec les données des générateurs de ces modules ; `sum_dim` (S4a-2) à corriger ; oral de synthèse ; Anki J+7 sur les quatre paquets (56 cartes). 80 tests (`tests/test_s4aexam_porte.py`) : réponses égales à celles des modules, chaque bug connu refusé, référence Rust compilée avec le harnais de l'examen égale à Python. Bloc S4a-EXAM scellé avec la clé de S4a-4 ; CAP-LOCK-S4a-EXAM. Sa clé ouvrira S4b-1.
- Compagnons de l'examen : fiche de synthèse NotebookLM (chiffres de CAP-S4A-002 à CAP-S4A-019), examen blanc, carte mentale, dialogue audio, fiche de récitation de 15 questions.
- Copie de secours du scénario S4a (`porte.py secours-ecrire s4a`), démontrée dans CAP-SECOURS-S4a.
### Corrigé
- ERR-0049 (journal) : un runner gardait une toolchain 1.97.0 incomplète et l'ajout de clippy échouait ; les deux workflows la désinstallent puis la réinstallent dans ce cas.
- ERR-0050 (journal) : un `grad_tape` avec `=` au lieu de `+=` à un seul endroit pouvait passer ; l'examen ne garde que des tirages qui le refusent. Limite connue et non corrigée pour la porte S4a-3 déjà scellée (7 écrasements à un endroit sur 11 refusés).

## [0.30.0] — 2026-12-23
### Ajouté
- S4a-4 Petit GPT-2 CPU en Rust : crate `rust/s4a-4-gpt2` (bibliothèque `s4a4`, aucune dépendance) : lecteur JSON écrit à la main, lecteur safetensors vérifié, GPT-2 au format d'OpenAI (formes vérifiées, masques ignorés, tête liée), calcul avant, cache KV, argmax et tirage reproductible (SplitMix64, température, top-k), décodage des ids en texte. 37 tests d'abord sur un mini GPT-2 doré calculé à la main en float64 (CAP-S4A-014 rouge, CAP-S4A-015 vert) ; 58 mutants tués (CAP-S4A-016).
- Sur le vrai GPT-2 124M : logits à 2,5e-6 près (relatif) du GPTModel PyTorch de S2-3, mêmes suites gloutonnes, mêmes octets que tiktoken pour les 50 257 tokens (`tests/test_s4a_4_poids.py`, marqueur `poids`, en CI ; `scripts/s4a_4_comparer.py`, CAP-S4A-018). Expériences et banc (CAP-S4A-017, `benchmarks/results/s4a_4_rust_cpu.csv`) ; pic de `cargo test` (CAP-S4A-019).
- `scripts/telecharger_gpt2.py` télécharge aussi `vocab.json` (SHA-256 vérifié) ; page blanche Rust `porte.py test S4a-4`, exécutée en CI sur la référence avec les mutants.
- Porte S4a-4 (8 exercices : en-tête safetensors à la main, comptes d'un GPT-2, `conv1d`, `causal_attention`, `sample`, `layer_norm` à corriger, oral, Anki), vérifiée contre safetensors, transformers et PyTorch (238 tests) ; bloc S4a-4 scellé avec la clé de S4a-3 ; CAP-LOCK-S4a-4. Sa clé ouvrira l'examen S4a.
### Modifié
- Porte S4a-3 : l'indice de E5 dit « one-hot » au lieu de « un-chaud » (seuls les indices changent ; énoncés, données et empreinte de clé identiques, vérifié) ; le nom du bug correspondant suit.
### Corrigé
- ERR-0046 à ERR-0048 (journal) : nombre de paramètres doré faux (filtre des masques trop large), chemins privés dans les premières captures de la page blanche, générateur de la porte qui ne se terminait pas.

## [0.29.0] — 2026-12-23
### Ajouté
- S4 Rust commence. S4a-1 Rust pour débutant : crate `rust/s4a-1-debutant` (bibliothèque `s4a1`), 22 tests d'abord (emprunts, propriété, traits, erreurs) contre des valeurs de PyTorch en float64 rangées en texte ; référence 22/22, clippy et rustfmt propres ; 34 mutants tués ; expériences (softmax naïf et stable, trois entropies croisées en f32, coût d'une copie et d'un appel `dyn`) et banc `benchmarks/results/s4a_1_rust_cpu.csv`.
- Page blanche Rust : `porte.py test S4a-1` (puis S4a-2, S4a-3) assemble le `src/` de l'élève et les tests de référence dans une crate neuve (`portelib.rust`) ; un binaire de test arrêté (débordement de pile) compte comme un échec nommé.
- Portes à exercices Rust : la porte compile un programme autour des fonctions de l'élève et relit ce qu'il affiche. Porte S4a-1 (7 exercices) ; bloc S4a-1 scellé avec la clé de S3-EXAM ; sa clé ouvrira S4a-2.
- porte-rs : `cargo run -p porte-rs --release -- open <bloc> -` ouvre un bloc comme `porte.py open` (PBKDF2, AES-256-GCM, archive contrôlée avant toute écriture) ; chaque bloc du dépôt s'ouvre octet pour octet comme en Python ; 25 mutants tués ; lit les portes dont Python a écrit `NaN` ou `-Infinity` (ERR-0044).
- Blocs S4a-2 Tenseur fait main (`s4a2` : stockage, strides, vues, diffusion, réductions, produit par lots ; 29 tests, 36 mutants, porte de 8 exercices, banc CAP-S4A-009) et S4a-3 Autograd fait main (`s4a3` : moteurs scalaire et tensoriel, gradients comparés à PyTorch, 24 tests, 44 mutants, porte de 8 exercices, banc CAP-S4A-013), scellés en chaîne avec les clés de S4a-1 puis de S4a-2 ; CAP-LOCK-S4a-2 et CAP-LOCK-S4a-3.
- Test d'interface « sommaire des guides » : chaque lien du sommaire une seule fois et vers un élément de la page (15 tests UI).
- `scripts/pic_memoire.py` : pic de mémoire du plus gros processus d'une commande.
### Corrigé
- ERR-0036 à ERR-0045 (journal) : entropie croisée imprécise en f32, binaire périmé réutilisé par cargo, données du guide oubliées, valeur attendue écrite de mémoire, crates du dépôt prises pour des tiers, chemins des cibles réécrits à tort, `Drop` récursif sur un long graphe, suite pytest lancée par un motif vide pendant le rejeu, sommaire en double dans un guide, JSON de Python refusé par porte-rs, échec de format masqué par la liste de vérifications locale.

## [0.28.0] — 2026-12-23
### Ajouté
- Examen S3 (S3-EXAM) : porte de 8 exercices sans notion nouvelle. Le cache de cinq dispositions (MHA, GQA, MLA, motif 5:1, hybride 3:1) à la main ; `qk_attention` (S3-2), `route` (S3-3), `sink_attention` (S3-6) et `gated_delta` (S3-8) à écrire, avec les données des générateurs de ces modules ; `ring_update` (S3-5) à corriger, les quatre bugs possibles égaux à ceux de S3-5 ; oral de synthèse ; Anki J+7 sur les huit paquets. Bloc S3-EXAM scellé avec la clé de S3-8 ; sa clé ouvrira S4a-1.
- Compagnons de l'examen : fiche de synthèse NotebookLM (chiffres des captures CAP-S3-003 à CAP-S3-031), examen blanc, carte mentale, dialogue audio, fiche de récitation de 15 questions.
- Copie de secours du scénario S3 (`porte.py secours-ecrire s3`), démontrée dans CAP-SECOURS-S3.
- Fin du scénario S3 : rejeu complet sur un clone neuf (CAP-TEST-S3, REPRODUCTION OK) ; archive du scénario ; publications FR/EN (article et fil X), rédigées par l'IA, à publier par l'élève.
### Modifié
- `scripts/reproduce.sh` : page blanche de S3-8 sur la référence, mutants de S3-8 et téléchargement de Qwen3.5-0.8B mentionné (oubliés à la livraison de S3-8).
### Corrigé
- Tenseurs dorés S3 trop près de leur tolérance (ERR-0035) : la CI échouait sur celui de S3-7 (écart 8,88e-06 en local pour une tolérance de 1e-5). Graines changées pour des mini-modèles mieux conditionnés, tolérance inchangée : S3-7 3701 → 3712, S3-2 3201 → 3203, S3-6 3601 → 3621. Guide de S3-2 annoté (écart de l'ancien tenseur cité), bloc S3-2 rescellé.
### Ajouté (outillage)
- `scripts/reseau.py` : les neuf téléchargeurs réessaient au lieu de s'arrêter sur HTTP 429 (limite de Hugging Face), 5xx ou coupure réseau, en attendant la durée annoncée par le serveur ; tests dans `tests/test_reseau.py`.
- `scripts/marges_dores.py` : part de sa tolérance utilisée par chaque test de tenseur doré ; CAP-TEST-DORES la mesure sous cinq jeux d'instructions.

## [0.27.0] — 2026-12-23
### Ajouté
- S3-8 Qwen3-Next et Qwen3.5 : `python/s3/s3_8_hybride.py` (tests d'abord : 80 tests sur CPU dont 7 sur de vrais fichiers ; 1 test GPU marqué, exclu de la CI), qui réutilise RoPE, SwiGLU et `repeat_kv` de S3-1, la RMSNorm (1 + w) de S3-5 et le RoPE partiel de S3-7 : `hybrid_layer_types` (un bloc d'attention sur quatre), `HybridConfig` et `config_from_hf` (configurations composite et plate ; RoPE mise à l'échelle, blocs denses dans un MoE et attention sans porte refusés), comptes de paramètres, d'actifs et d'octets du cache, normes (1 + w) et à porte, attention à porte (q et porte tête par tête, QK-norm avant un RoPE sur 25 % de la tête), convolution causale par canal, règle delta à porte jeton par jeton et par blocs (système triangulaire), couche Gated DeltaNet, conversion de la disposition groupée de Qwen3-Next, routeur softmax puis top-k, MoE à expert partagé à porte, `HybridCache` (KV des blocs d'attention, état de la conv et mémoire S des blocs DeltaNet), `HybridModel`, chargement tout ou rien (encodeur d'images et couche MTP écartés), génération avec cache.
- `scripts/telecharger_qwen35.py` : `Qwen/Qwen3.5-0.8B` (Apache-2.0, révision 2fc0636 ; 1,76 Go) et la description sans poids de `Qwen/Qwen3-Next-80B-A3B-Instruct` (Apache-2.0, 9c7f2fb ; config.json, index et en-têtes des 41 fichiers lus par requêtes Range) ; SHA-256 vérifiés, dans `data/weights/` (ignoré par git) ; cache en CI.
- Tenseur doré `golden/S3-8/hybride_mini.safetensors` : règle delta, convolution et mini-Qwen3.5 calculés à la main en float64 (graine 3811).
- Expériences sur CPU (CAP-S3-031) : diff Qwen3.5-0.8B → Qwen3-Next-80B (12 clés) ; comptes (752 393 024 et 79 674 391 296 paramètres, 3 874 929 408 actifs) vérifiés contre les fichiers ; cache hybride contre attention dans chaque bloc (à 262 144 jetons : 3 081,6 contre 12 288 Mio pour Qwen3.5-0.8B, en bfloat16) ; mémoire associative de la règle delta contre l'attention linéaire ; calcul par blocs à 6,85e-07 au plus de la forme jeton par jeton ; miniatures à 3,0e-06 au plus de transformers ; vrai Qwen3.5-0.8B à 6,2e-07 relatif de transformers, génération gloutonne identique ; portes et oubli appris ; banc `benchmarks/results/s3_8_hybride_cpu.csv` ; pic de mémoire 7,50 Gio.
- `scripts/mutants_s3_8.py` : 40 mutants, tous tués (CAP-S3-032), avec le nom des tests qui tuent chacun ; au premier passage 39/40 (mutant équivalent remplacé).
- Porte S3-8 (8 exercices : paramètres, actifs, octets du cache et longueur où le KV atteint l'état fixe d'un hybride de type Qwen3-Next ; `gated_attention`, `causal_conv`, `gated_delta`, `ungroup_qkvz` et `moe_next` à écrire ; oral ; Anki J+1) ; bloc S3-8 scellé avec la clé de S3-7 ; sa clé ouvrira S3-EXAM.
- CREDITS : Qwen3.5-0.8B et Qwen3-Next-80B-A3B-Instruct (Apache-2.0) ; titres de « Gated Delta Networks », « Parallelizing Linear Transformers with the Delta Rule over Sequence Length » et « Gated Attention for Large Language Models » vérifiés (articles non lus) ; usage de transformers étendu à S3-8.
### Modifié
- CI : cache de Qwen3.5-0.8B et de la description de Qwen3-Next-80B, téléchargement avant les tests ; `scripts/reproduce.sh` et le marqueur `poids` mis à jour.
### Corrigé
- ERR-0034 : suite de tests arrêtée à la collecte sur une page blanche (configurations construites au chargement), aucune assertion changée ; carte Anki fausse (1 609 au lieu de 1 608) ; un mutant équivalent remplacé par un vrai ; capture des expériences reprise sur une machine sans autre charge ; S3-8 ajouté à la liste des modules produits du portail, et un test vérifie désormais que chaque bloc scellé y figure.

## [0.26.0] — 2026-12-22
### Ajouté
- Portail en React (choix de l'élève) : `portal/` (React 19.3.1, Vite 8.4.5, TypeScript 7.1.2, Vitest 5.1.2, versions figées dans `portal/package-lock.json`). Il est la source de `guides/index.html` (parcours, saisie des clés, tableau de bord). Le script compilé `guides/assets/portal.js` (IIFE, 238 Ko, s'exécute depuis `file://`) est commité et intégré à la page : l'élève n'a pas besoin de Node, et la page s'ouvre seule, hors ligne, comme avant.
- `portal/src/lib/` sans DOM, testé sous Node : 31 tests unitaires écrits avant le code (CAP-TEST-PORTAIL-01 rouge, CAP-TEST-PORTAIL-03 vert) : clés et blocs (PBKDF2 puis AES-GCM sur le bloc factice scellé par Python), lecteur tar (champ prefix, noms longs pax), dates de révision, état des modules et règles de validation, import JSON, stockage refusé toléré.
- Test de l'interface « clé correcte saisie dans le tableau de bord : le lien d'aperçu reste affiché » (14 tests au total).
- `portal/README.md`, `portal/LICENCES-TIERS.md` (licence MIT de React, avis gardés dans le script) ; CREDITS et versions figées du README.
### Modifié
- `guides/assets/app.js` garde les comportements des guides (thème, copier, zoom, indices) ; le tableau de bord, les clés et WebCrypto sont dans le portail. Les guides déjà scellés gardent leur copie intégrée de l'ancien app.js.
- CI : types, tests unitaires et recompilation du portail, avec un script identique au fichier commité.
### Corrigé
- ERR-0033 : après une clé correcte saisie dans le tableau de bord, le message et le lien « Ouvrir guides/<bloc>.html » disparaissaient aussitôt affichés (reconstruction de toutes les cartes). Le résultat reste maintenant affiché sous le module ouvert.

## [0.25.0] — 2026-12-22
### Ajouté
- S3-7 GLM-4.5 et Kimi K2 : `python/s3/s3_7_glm_kimi.py` (tests d'abord : 71 tests sur CPU dont 10 sur de vrais poids ; 1 test GPU marqué, exclu de la CI), qui réutilise RMSNorm, SwiGLU, RoPE, `repeat_kv` et `KVCache` de S3-1, le MoE, le routeur par groupes, MLA et le chargement de S3-3 : `config_diff` (lecture d'une architecture par les clés qui changent), `GlmConfig` et `glm_config_from_hf` (tête liée, autre activation et autre RoPE refusés), comptes de paramètres, d'actifs et des nombres du fichier (biais de correction et couche MTP compris), `KimiConfig` et `kimi_config_from_hf` (YaRN lu), octets du fichier FP8, RoPE partiel (fréquences sur les coordonnées qui tournent), attention GLM (biais q k v, QK-norm par tête avant RoPE, têtes plus larges que le flux), routeur à un seul groupe (le biais choisit, les sigmoïdes sans biais pèsent), YaRN de MLA (bornes arrondies, facteur de cos et sin, échelle du softmax × mscale² ; égal à transformers), décodage e4m3fn bit à bit, déquantification et quantification FP8 par blocs de 128 × 128, conversion d'un fichier FP8, `GlmModel` et `KimiModel`, chargement tout ou rien (couche MTP écartée), génération avec cache.
- `scripts/telecharger_glm_kimi.py` : 1,35 Go lus par requêtes Range dans `zai-org/GLM-4.5-Air` (MIT, révision a24ceef), `zai-org/GLM-4.5` (MIT, cbb2c7c : config.json et index) et `moonshotai/Kimi-K2-Base` (MIT modifiée, ce72df0) : bloc 0, normes, attention et routeur du bloc 1, biais de correction de chaque bloc MoE, norme finale, lignes d'embedding des textes de test ; SHA-256 vérifiés, dans `data/weights/` (ignoré par git) ; cache en CI.
- Tenseur doré `golden/S3-7/glm_kimi_mini.safetensors` : mini-GLM, tables YaRN de Kimi K2 et produit FP8 calculés à la main en float64 (graine 3701).
- Expériences sur CPU (CAP-S3-027) : diffs GLM-4.5-Air → GLM-4.5 (8 clés) et DeepSeek-V3 → Kimi K2 (20 clés) ; comptes de GLM-4.5-Air (106 852 245 504 paramètres, 12 803 366 912 actifs), GLM-4.5 et Kimi K2 (1 026 408 209 408 paramètres, 31 687 072 768 actifs), contenu des trois fichiers = total_size de leur index ; RoPE partiel ; marche YaRN de Kimi K2 et échelle du softmax 0,130861 ; miniatures à 7,87e-06 au plus de transformers ; vrais routeurs du bloc 1 sur 200 jetons (1 et 83 experts jamais choisis) ; biais de correction de tous les blocs ; vrais tenseurs FP8 ré-encodés à l'octet près ; vrais blocs 0 égaux à transformers à 1e-5 près ; banc `benchmarks/results/s3_7_glm_kimi_cpu.csv` ; pic de mémoire 6,29 Gio.
- `scripts/mutants_s3_7.py` : 49 mutants, tous tués (CAP-S3-028), avec le nom des tests qui tuent chacun ; au premier passage 48/49.
- Porte S3-7 (8 exercices : paramètres, actifs et nombres du fichier d'un modèle de type GLM-4.5 ; `partial_rope`, `glm_attention`, `route_glm`, `mla_yarn` et `fp8_block_quant` à écrire ; oral ; Anki J+1) ; bloc S3-7 scellé avec la clé de S3-6 ; sa clé ouvrira S3-8.
- CREDITS : GLM-4.5-Air et GLM-4.5 (MIT), Kimi K2 Base (MIT modifiée) ; titres des rapports de GLM-4.5 et de Kimi K2 et de « FP8 Formats for Deep Learning » vérifiés (articles non lus) ; usage de transformers étendu à S3-7.
### Modifié
- CI : cache des extraits de GLM-4.5-Air, GLM-4.5 et Kimi K2 et téléchargement avant les tests ; `scripts/reproduce.sh` et le marqueur `poids` mis à jour.
### Corrigé
- ERR-0032 : cinq erreurs dans la préparation des tests écrits avant le code (noms du MoE, `rope_scaling` absent, masque de `generate`, module non inscrit dans `sys.modules`, `pad_token_id` hors du vocabulaire réduit), aucune assertion changée ; un mutant survivant au premier passage (couche MTP gardée au chargement) : un test ajouté, aucun retiré.

## [0.24.1] — 2026-12-22
### Ajouté
- Site GitHub Pages : `scripts/build_site.py` construit `build/site/` (bibliothèque standard seulement) avec une page de présentation générée depuis le parcours, le tableau de bord, le guide public I-1 et les blocs CHIFFRÉS ; il refuse de publier un guide scellé en clair ou une page non autonome (`--check` en CI). Workflow `.github/workflows/pages.yml` (publication à chaque push, après activation unique de Pages).
- Tests : 2 tests Python (ouverture d'un bloc avec captures, `inline_captures` idempotent et sans chemin sortant) ; les 23 vrais blocs vérifiés à l'ouverture (chaque capture intégrée, octets identiques au fichier) ; tests d'interface « page seule » et « aperçu déchiffré » qui exigent que chaque image s'affiche.
### Corrigé
- ERR-0031 : images cassées dans les guides ouverts seuls (téléchargés, visualiseur) et dans l'aperçu d'un bloc déchiffré depuis le tableau de bord. Les captures sont désormais intégrées dans la page (URL `data:`, octets inchangés) : par `porte.py open` et `scripts/ui_prepare.py` (via `core.open_block`), par `scripts/build_guides_data.py` pour I-1, et par app.js dans l'aperçu. Audit Chromium : 0 image cassée sur 73 pages en file:// (dépôt, page seule, aperçu) et 48 en HTTP, contre 47 et 23 pages cassées avant.

## [0.24.0] — 2026-12-16
### Ajouté
- S3-6 GPT-OSS : `python/s3/s3_6_gpt_oss.py` (tests d'abord : 55 tests sur CPU dont 4 sur de vrais poids ; 1 test GPU marqué, exclu de la CI), qui réutilise RoPE et `repeat_kv` de S3-1, `OlmoRMSNorm` et `window_mask` de S3-4, `RingKVCache`, `kv_cache_bytes` et `generate` de S3-5 : attention avec biais et un puits appris par tête (une colonne de plus dans le softmax, jetée ensuite), alternance glissante (128 jetons) / globale, YaRN (fréquences gardées, divisées ou sur la rampe, facteur d'attention 0,1 ln(facteur) + 1 sur cos et sin ; égal bit à bit à transformers), routeur linéaire avec biais (top-k sur les logits, softmax sur les k), perte d'équilibrage de Switch toutes couches mises en commun, experts SwiGLU bornés avec biais (colonnes porte / up entrelacées), décodage et encodage MXFP4 (FP4 E2M1, un exposant pour 32 nombres, « −0 » gardé), `count_params`, `active_params`, `checkpoint_bytes`, `config_from_hf` (anciens et nouveaux formats de RoPE ; tête liée, facteur d'attention imposé et autres RoPE refusés), `convert_hf` et chargement tout ou rien avec décodage expert par expert.
- `scripts/telecharger_gptoss.py` : 0,99 Go de gpt-oss-20b (Apache-2.0, révision figée 6cee5e8) lus par requêtes Range (blocs 0 et 1 au format du fichier, puits et routeurs des 24 couches, norme finale, lignes d'embedding des textes de test), SHA-256 vérifiés, dans `data/weights/` (ignoré par git) ; cache en CI.
- Tenseur doré `golden/S3-6/gptoss_mini.safetensors` : mini-GPT-OSS (glissante / globale / glissante, YaRN, bornes actives) calculé à la main en float64 (graine 3601).
- Expériences sur CPU (CAP-S3-023) : 20 914 757 184 paramètres dont 4 187 440 704 actifs, octets du fichier = total_size de l'index ; YaRN de gpt-oss-20b paire par paire ; mini-modèles à 0 d'écart de transformers ; puits réels des 24 couches ; MXFP4 des vrais experts (ré-encodage à l'octet près) ; vrais blocs 0 et 1 à 0 d'écart de transformers sur 200 jetons, part de l'attention absorbée par les puits, routage ; banc `benchmarks/results/s3_6_gpt_oss_cpu.csv` ; pic de mémoire 7,56 Gio.
- `scripts/mutants_s3_6.py` : 38 mutants, tous tués, avec le nom des tests qui les tuent ; 3 survivaient au premier passage (CAP-S3-024).
- Porte S3-6 (8 exercices : `sink_attention` à écrire ; mémoire du cache en alternance ; `yarn` à écrire ; `route` à écrire ; `swiglu_expert` à écrire ; paramètres, actifs et octets du fichier ; oral ; Anki J+1) ; bloc S3-6 scellé avec la clé de S3-5 ; sa clé ouvrira S3-7.
- CREDITS : gpt-oss-20b (Apache-2.0) ; résumés de la fiche de modèle de gpt-oss, de YaRN, des puits d'attention et de Switch Transformers ; usage de transformers étendu à S3-6.
### Modifié
- CI : cache des extraits de gpt-oss-20b (`data/weights/gptoss-20b`) et téléchargement avant les tests.
### Corrigé
- ERR-0030 : une erreur de `grouped_mm` de transformers sur de petits experts, une tolérance absolue trop serrée dans un test écrit avant le code, un dictionnaire de configuration modifié en place par transformers (capture refaite), un encodeur MXFP4 qui perdait le signe de « −0 », trois mutants survivants au premier passage (trois contrôles ajoutés, dont deux oracles indépendants de l'encodeur).

## [0.23.0] — 2026-12-16
### Ajouté
- S3-5 Mistral et Gemma 3 : `python/s3/s3_5_mistral_gemma3.py` (tests d'abord : 48 tests sur CPU ; 1 test GPU marqué, exclu de la CI), qui réutilise RMSNorm, SwiGLU, RoPE et `repeat_kv` de S3-1, `convert_hf` de S3-2 et `window_mask` de S3-4 : Mistral (fenêtre glissante sur toutes les couches, champ réceptif L × (W − 1)), cache circulaire `RingKVCache` (W − 1 cases allouées une fois, position p dans la case p mod (W − 1), lecture avant écriture, cases vides jamais rendues), `kv_cache_bytes`, RMSNorm de gain 1 + w en float32, bloc Gemma 3 à quatre normes (sandwich), embedding × √d arrondi au type des poids et tête liée brute, GeGLU (GELU tanh), attention de Gemma 3 (QK-norm par tête avant RoPE, échelle `query_pre_attn_scalar`), motif cinq locales pour une globale, RoPE par type de couche et mise à l'échelle linéaire sur les globales, plafond des logits finaux, `count_params`, `config_from_hf` (Mistral ; Gemma 3 aux formats ancien et nouveau, et dans `text_config` ; biais d'attention, attention bidirectionnelle, YaRN et `attn_logit_softcapping` refusés), chargement tout ou rien, génération gloutonne avec l'anneau.
- Tenseur doré `golden/S3-5/gemma3_mini.safetensors` : mini-Gemma 3 calculé à la main en float64 (graine 3501).
- Expériences sur CPU (CAP-S3-019) : 7 241 732 096 paramètres pour Mistral 7B (= total_size de l'index / 2) et 2 628 658 432 pour `Gemma3TextConfig()` ; six mini-modèles à 0 d'écart de transformers ; champ réceptif mesuré (0 exactement au-delà du champ calculé) ; anneau contre cache de S3-4 (1 adresse contre 71, mêmes jetons, pas plus rapide) ; tailles de cache calculées (Gemma3TextConfig() à 131 072 jetons : 2,34 Gio au motif 5:1 contre 13,00 Gio tout global) ; normes sandwich (mise à jour de 1,006 quels que soient les poids, contre 120,535 avec une pré-norme seule à × 100) ; gains en bfloat16 et sous AdamW ; banc `benchmarks/results/s3_5_mistral_gemma3_cpu.csv` ; pic de mémoire 0,46 Gio.
- `scripts/mutants_s3_5.py` : 32 mutants, tous tués, avec le nom des tests qui les tuent (CAP-S3-020).
- Porte S3-5 (8 exercices : un modèle de type Mistral à la main ; `ring_update` à écrire ; un bloc Gemma 3 à la main ; `geglu` à écrire ; `gemma_scores` à écrire ; mémoire du cache au motif 5:1 ; oral ; Anki J+1) ; bloc S3-5 scellé avec la clé de S3-4 ; sa clé ouvrira S3-6.
- Parcours S3 détaillé : S3-6 GPT-OSS, S3-7 GLM-4.5 et Kimi K2, S3-8 Qwen3-Next et hybrides, puis S3-EXAM.
- CREDITS : config.json de Mistral-7B-v0.1 (Apache-2.0) ; Gemma 3 (aucun fichier de Google lu) ; résumés des articles de Mistral 7B et de Gemma 3 ; usage de transformers étendu à S3-5.
### Corrigé
- ERR-0029 : une hypothèse fausse sur transformers (plafond des scores d'attention de Gemma 3, jamais appliqué), une tolérance trop serrée, une graine de génération dégénérée, un mutant survivant, un bogue de la porte trouvé par les 30 tirages, une affirmation de mémoire écrite avant la mesure, un banc mesuré pendant que les mutants tournaient, une affirmation non vérifiée sur les modèles Gemma 3 publiés.

## [0.22.0] — 2026-12-16
### Ajouté
- S3-4 OLMo 2 → OLMo 3 : `python/s3/s3_4_olmo.py` (tests d'abord : 41 tests sur CPU dont 4 sur les vrais poids ; 1 test GPU marqué, exclu de la CI), qui réutilise SwiGLU, RoPE et `repeat_kv` de S3-1 et `convert_hf` de S3-2 : RMSNorm à la sortie des branches (aucune norme d'entrée, flux résiduel jamais normé), QK-norm sur toute la largeur de q et de k (avant le découpage en têtes et avant RoPE), RMSNorm qui applique le gain en float32 avant l'unique arrondi, fenêtre glissante en positions absolues (règle de transformers), motif d'OLMo 3 (trois couches glissantes pour une globale) et RoPE par type de couche, cache à fenêtre (W − 1 jetons par couche glissante), `kv_cache_bytes`, `receptive_field`, `count_params`, `config_from_hf` (Olmo2 et Olmo3, anciens et nouveaux formats de RoPE ; YaRN lu puis refusé à la construction, vu en S3-6), chargement tout ou rien, `from_pretrained` depuis plusieurs fichiers de poids sur un modèle « meta », génération gloutonne avec cache.
- `scripts/telecharger_olmo2.py` : OLMo-2-0425-1B (Apache-2.0), révision figée a1847df, cinq SHA-256 vérifiés (5,9 Go), reprise après coupure (en-tête Range, 4 essais), dans `data/weights/` (ignoré par git) ; téléchargé à chaque exécution de la CI, sans cache (le quota de cache du dépôt est de 10 Go).
- Tenseur doré `golden/S3-4/olmo3_mini.safetensors` : mini-OLMo 3 (motif glissante / globale / glissante, W = 3, un theta par type de couche) calculé à la main en float64.
- Expériences sur CPU (CAP-S3-015) : 1 484 916 736 paramètres (= total_size de l'index / 4) et 7 298 011 136 pour OLMo 3 7B ; logits égaux au bit près à `Olmo2ForCausalLM` sur trois textes ; flux résiduel de RMS 0,145 à 1,226 bloc par bloc ; une tête de W_q × 10 fait rétrécir les 15 autres (× 0,397) ; ordre gain / arrondi en bfloat16 ; perplexité d'OLMo 2 avec une fenêtre qu'il n'a pas apprise (31,55 sans, 93,58 au motif 3:1 avec W = 64) ; cache mesuré = formule (167 575 552 octets) et cache d'OLMo 3 7B (29,7 % du cache tout global à 65 536 jetons) ; banc `benchmarks/results/s3_4_olmo_cpu.csv` ; pic de mémoire 7,6 Gio.
- `scripts/mutants_s3_4.py` : 28 mutants, tous tués, avec le nom des tests qui les tuent (CAP-S3-016).
- Porte S3-4 (8 exercices : un bloc OLMo 2 à la main ; `olmo_scores` à écrire ; paramètres d'un modèle de type OLMo 2 ; `window_mask` à écrire ; champ réceptif ; cache avec et sans fenêtre ; oral ; Anki J+1) ; bloc S3-4 scellé avec la clé de S3-3 ; sa clé ouvrira S3-5.
- CREDITS : OLMo-2-0425-1B et le config.json d'Olmo-3-1025-7B (Apache-2.0) ; usage de transformers étendu à S3-4.
### Modifié
- CI : le cache des poids de GPT-2 ne couvre plus que `data/weights/gpt2-124M` (il couvrait tout `data/weights`, et une éviction l'aurait fait sauvegarder tous les poids) ; place disque affichée avant et après OLMo.
### Corrigé
- ERR-0028 : un test de S3-4 qui affirmait une propriété fausse près de eps (énoncé corrigé avec la limite calculée exactement, aucune tolérance relâchée), un appel de la fonction de masque de transformers, un titre de capture écrit avant la sortie, un pic de mémoire dû à des tenseurs projetés en mémoire (mmap) retenus, un bogue de porte qui ne pouvait jamais différer de la bonne réponse, un test GPU qui rechargeait le modèle.

## [0.21.0] — 2026-12-16
### Ajouté
- S3-3 MoE type DeepSeek-V3 : `python/s3/s3_3_deepseek.py` (tests d'abord : 41 tests ; 1 test GPU marqué, exclu de la CI), qui réutilise RMSNorm, SwiGLU et RoPE de S3-1 : RoPE par paires voisines, attention MLA (latent normé de rang r, clé RoPE partagée par les têtes, compression de q), mode absorbé (W_UK dans q, W_UV après l'attention, `kv_b_proj` jamais appelée) et cache latent, routeur sigmoïde (biais de correction qui choisit sans peser, groupes, −inf, poids renormalisés × facteur), experts routés et expert partagé, blocs denses, mise à jour du biais par le signe et perte complémentaire par séquence, `count_params` et `active_params`, `config_from_hf` (yarn, routeurs autres que sigmoïde refusés), `convert_hf` (experts fusionnés de transformers découpés), chargement tout ou rien tampons compris.
- `scripts/telecharger_deepseek_biais.py` : config.json et les 58 × 256 biais de routage de DeepSeek-V3 (révision figée e815299, 61 Ko lus par morceaux, SHA-256 vérifiés), dans `data/weights/` (ignoré par git) ; cache en CI. Aucun poids de modèle téléchargé.
- Tenseur doré `golden/S3-3/deepseek_mini.safetensors` : mini-DeepSeek-V3 calculé à la main en float64, graine choisie pour que chaque choix d'expert gagne d'au moins 1e-3.
- Expériences sur CPU (CAP-S3-011) : 671 026 404 352 paramètres et 36 625 603 584 activés comptés depuis config.json ; cache MLA 576 valeurs par jeton et par bloc contre 40 960 (rapport 71,11) ; logits contre transformers sur six variantes (écart 9,5e-07 à 4,2e-06) ; un pas de décodage naïf contre absorbé (96,65 ms contre 3,93 ms à 16 384 jetons, écart 3,2e-08) ; routeur (limite de groupes, décalage commun sans effet, masque à 0 faux) ; équilibrage d'un petit MoE entraîné 600 pas (charge max/moyenne 3,35 sans rien, 1,01 avec le biais) ; statistiques des vrais biais ; banc `benchmarks/results/s3_3_deepseek_cpu.csv` ; pic de mémoire 0,91 Gio.
- `scripts/mutants_s3_3.py` : 35 mutants, tous tués (CAP-S3-012).
- Porte S3-3 (8 exercices : RoPE par paires à la main ; `mla` à écrire ; cache MLA ; `route` à écrire ; biais et perte par séquence à la main ; paramètres totaux et activés ; oral ; Anki J+1) ; bloc S3-3 scellé avec la clé de S3-2 ; sa clé ouvrira S3-4.
- CREDITS : DeepSeek-V3 (code MIT, modèle sous licence DeepSeek ; config.json et biais seulement), rapport technique de DeepSeek-V3 et article 2408.15664 (résumés seuls), Megatron-Core 0.20.1 ; usage de transformers étendu à S3-3.
### Corrigé
- ERR-0027 : un test de configuration qui ne pouvait pas voir un `config_from_hf` rendant les valeurs par défaut (le seul fichier testé avait justement ces valeurs) ; une expérience qui demandait 16 Gio de mémoire ; corrigés sans relâcher de tolérance.

## [0.20.0] — 2026-12-15
### Ajouté
- S3-2 Qwen3 : `python/s3/s3_2_qwen3.py` (tests d'abord : 30 tests ; 1 test GPU marqué, exclu de la CI), qui réutilise RMSNorm, RoPE, SwiGLU, `repeat_kv` et le cache KV de S3-1 : QK-norm (une RMSNorm par tête, gains partagés entre les têtes, eps de la config, avant RoPE), scores bornés par max|g_q| · max|g_k| · √head_dim et invariants à l'échelle de W_q et W_k, `head_dim` découplé de `d_model / n_heads` (128 pour Qwen3-0.6B), attention sans biais, compte des paramètres (596 049 920), `config_from_hf` (theta lu dans `rope_theta` ou `rope_parameters`, biais et mise à l'échelle de RoPE refusés), tête liée vérifiée égale dans le fichier, chargement tout ou rien, gabarit de conversation ChatML avec réflexion coupée ou permise (périmètre sans outils, cas hors périmètre refusés), `chat` glouton arrêté à `<|im_end|>` ; tenseur doré `golden/S3-2` (mini-Qwen3 tête liée, head_dim découplé, logits à la main en float64).
- `scripts/telecharger_qwen3.py` : Qwen3-0.6B (Apache-2.0), révision figée, quatre SHA-256 vérifiés (1,5 Go), dans `data/weights/` (ignoré par git) ; cache en CI.
- Expériences sur CPU (CAP-S3-007) : logits contre transformers sur les vrais poids (écart 1,29e-05 à 4,91e-05, et 0 en multipliant par 128^-0,5 comme transformers), QK-norm sur les vrais poids (scores de 12,36 à 46,83, tous sous leur borne), invariance W_q × 10 et W_k × 7 (8,70e-06), head_dim 128 contre 64, cache KV mesuré = formule, gabarit et réponse gloutonne ; pic de mémoire 6,8 Gio ; banc `benchmarks/results/s3_2_qwen3_cpu.csv`. `scripts/mutants_s3_2.py` : 27 mutants, tous tués, avec le nom des tests qui les tuent (CAP-S3-008).
- Porte S3-2 (8 exercices : `qk_attention` à écrire ; borne des scores, paramètres, longueurs d'onde, cache à la main ; gabarit bogué à corriger ; oral ; Anki J+1) ; bloc S3-2 scellé avec la clé de S3-1 ; sa clé ouvrira S3-3.
- CREDITS : Qwen3-0.6B (Apache-2.0), article de Henry et al. sur la normalisation query-key ; usage de transformers étendu à S3-2.
### Corrigé
- ERR-0026 : deux trous dans les tests de S3-2 (eps de QK-norm non vérifié, `chat` non testé), une mesure du cache faite sur 56 jetons au lieu de 100, une estimation de mémoire non mesurée dans le README de l'exercice ; corrigés avant le commit du code, aucun test affaibli.

## [0.19.0] — 2026-12-15
### Ajouté
- S3-1 De GPT-2 à Llama 3 (premier module du scénario S3, vert) : `python/s3/s3_1_llama.py` (tests d'abord : 32 tests ; 1 test GPU marqué, exclu de la CI) : RMSNorm (calcul en float32), RoPE en convention rotate_half avec la mise à l'échelle llama3 de Llama 3.1, SwiGLU, attention à requêtes groupées (`repeat_kv`, MHA et MQA comme cas limites), cache KV (positions et masque décalés), modèle aux noms de paramètres de transformers, chargement tout ou rien avec tête liée reconstruite, `from_pretrained`, génération gloutonne avec ou sans cache ; tenseur doré `golden/S3-1` (mini-Llama GQA, RoPE llama3, tête liée, logits calculés à la main en float64).
- `scripts/telecharger_smollm2.py` : SmolLM2-135M (Apache-2.0, architecture Llama), révision figée, trois SHA-256 vérifiés, dans `data/weights/` (ignoré par git) ; cache en CI. Les poids de Meta (Llama 3.2 1B) restent une étape optionnelle de l'élève, sans miroir tiers.
- Expériences sur CPU (CAP-S3-003) : logits égaux à transformers sur les vrais poids (écart 0 sur trois textes), tenseur doré à 4,29e-06, génération avec cache, cache KV × 7,3 avec 200 jetons de préfixe (sorties identiques), mémoire du cache mesurée et calculée (MHA, GQA, MQA), RoPE et distance sur les vrais poids, zones de la mise à l'échelle llama3 ; banc `benchmarks/results/s3_1_llama_cpu.csv`. `scripts/mutants_s3_1.py` : 24 mutants, tous tués, avec le nom des tests qui les tuent (CAP-S3-004).
- Porte S3-1 (8 exercices : RMSNorm, RoPE et llama3, SwiGLU à la main ; `gqa_attention` ; `KVCache` bogué branché dans un mini-Llama caché ; budget d'un Llama ; oral ; Anki J+1) ; bloc S3-1 scellé avec la clé de S2-EXAM ; sa clé ouvrira S3-2.
- CREDITS : SmolLM2-135M (Apache-2.0) ; usage de transformers étendu à S3-1.
### Corrigé
- ERR-0025 : deux tests de S3-1 faux (zones llama3 impossibles, configuration de transformers invalide), un script de mutation qui lançait la suite de S2-5, un mutant tué seulement par les vrais poids ; corrigés sans relâcher de tolérance.

## [0.18.0] — 2026-12-10
### Ajouté
- Examen S2 (S2-EXAM) : porte de 8 exercices de synthèse (perte, perplexité et planning à la main ; température, top-k et top-p à la main ; `convert_hf` ; mesures d'un classifieur et position lue dans des lignes complétées ; `cross_entropy` avec `ignore_index` ; `train_step_accum` bogué : accumulation de micro-lots, rognage, un seul pas ; oral ; révision J+7 sur les six paquets S2) ; bloc scellé avec la clé de S2-6 ; sa clé ouvrira S3-1. Aucun exercice ne demande les vrais poids ni un GPU.
- Copie de secours du scénario S2 (`porte.py secours-ecrire s2`), démontrée dans CAP-SECOURS-S2.
- Fin du scénario S2 : rejeu complet sur un clone neuf (CAP-TEST-S2) ; archive du scénario ; publications FR/EN (article et fil X), rédigées par l'IA, à publier par l'élève.
### Modifié
- ERR-0024 : les blocs chiffrés ne sont plus réunis dans `guides/assets/locked-data.js` (56,76 Mo, réécrit à chaque scellement) mais rangés un fichier par bloc dans `guides/assets/locked/` ; `app.js` charge le bloc demandé après une clé correcte ; nouveau test UI (13 tests).
- `scripts/archive_scenario.py` : dans `guides/assets/locked/`, seulement les blocs du scénario archivé.

## [0.17.0] — 2026-12-10
### Ajouté
- S2-6 Option Colab ou Kaggle : `python/s2/s2_6_distant.py`, en deux parties, chacune avec ses tests d'abord (31 tests ; 2 tests GPU marqués, exclus de la CI). Partie 1, ne rien perdre : rapport d'environnement, `pick_device` sans repli muet (RuntimeError), budget mémoire en Gio (gelés et entraînables), point de contrôle complet (poids, optimiseur, pas, générateurs, historique) écrit de façon atomique (temporaire puis `os.replace`) et relu avec `weights_only=True`, reprise bit à bit, arrêt avant la fin de session ; tenseur doré `golden/S2-6`. Partie 2, reproduction réduite de GPT-2 124M façon build-nanogpt : un fichier FineWeb-Edu figé (révision, taille, SHA-256), documents précédés de 50256, tokens uint16, lots calculés à partir de (pas, micro-lot), accumulation, échauffement puis cosinus, AdamW (0,9 ; 0,95), weight decay sur les matrices, rognage à 1,0, bf16 ou fp16, attention fusionnée ; préréglage `gpt2-reduit` (1 500 pas de 2¹⁷ tokens) ; ligne de commande `preparer`, `entrainer` (reprise automatique, journal sans doublon), `openai`, `echantillons`.
- Carnet `notebooks/S2_gpu_distant.ipynb` (18 cellules, vérifié à jour en CI) : partie A (tests GPU et expériences de S2-4 à S2-6), partie B (reproduction sur Drive ou /kaggle/working, sessions de 150 minutes au plus), scan des secrets avant le zip. Exécuté par l'élève : aucun chiffre GPU n'est donné.
- Expériences sur CPU (CAP-S2-028) : budget mémoire pour 6 Gio, vrai point de contrôle (137 513 309 octets pour 11 453 760 paramètres), coupure au pas 28 et variantes (21 sans les générateurs, 22 sans l'optimiseur), budget de temps, surcoût des sauvegardes, carnet et scan, plan comparé à build-nanogpt (50,9 fois moins de tokens), reproduction en miniature coupée et reprise bit à bit, attention fusionnée (écart 6,56e-07) ; banc `benchmarks/results/s2_6_distant_cpu.csv`. `scripts/mutants_s2_6.py` : 38 mutants, tous tués (CAP-S2-029). Constantes FineWeb-Edu relues auprès de Hugging Face (CAP-S2-031).
- Porte S2-6 (8 exercices, dont un `batch_at` bogué et le plan d'une reproduction) ; bloc S2-6 scellé avec la clé de S2-5 ; sa clé ouvrira S2-EXAM.
- CREDITS : build-nanogpt (Karpathy, MIT d'après son README) et FineWeb-Edu (ODC-By v1.0, conditions de CommonCrawl). Dépendance de développement : pyarrow.
### Corrigé
- ERR-0021 : un mutant « Go au lieu de Gio » survivait ; cas limite ajouté au test du budget.
- ERR-0022 : trois faiblesses des tests de la reproduction (tokens sans rien à apprendre, comparaison de poids aveugle à l'échelle du gradient, trois mutants survivants) ; oracles ajoutés, aucun test affaibli.
- ERR-0023 : `data/fineweb_edu/` ajouté à `.gitignore`.

## [0.16.0] — 2026-12-09
### Ajouté
- S2-5 Fine-tuning d'instructions : `python/s2/s2_5_instructions.py` (tests d'abord : 14 tests dont 1 sur GPT-2 124M ; 1 test GPU marqué, exclu de la CI) : format « Instruction / Input / Response » (ligne Input absente sans entrée), encodage avec frontière `n_prompt` et fin de texte 50256, lots décalés d'un token avec prompt et remplissage masqués à -100 (première fin de texte gardée), entropie croisée avec `ignore_index` (moyenne sur les cibles gardées, gradient nul ailleurs, erreur si tout est ignoré), perte d'évaluation pondérée par token, entraînement AdamW, génération gloutonne arrêtée à la fin de texte et bornée au contexte, correspondance exacte ; tenseur doré `golden/S2-5` (perte et gradient calculés avec `math`).
- `python/s2/s2_5_taches.py` : jeu d'instructions synthétique (8 consignes à réponse calculable, 720 / 80 / 160 exemples, 1 consigne tenue à l'écart), écrit pour le dépôt.
- Expériences sur CPU (CAP-S2-022) : GPT-2 de base 0,000 de correspondance exacte ; affiné 3 époques avec masque 0,425 ; sans masque 0,344 ; consigne jamais vue 0,00 (le modèle répond le dernier mot) ; consignes reformulées 0,00 et 0,15 ; banc `benchmarks/results/s2_5_instructions_cpu.csv`. `scripts/mutants_s2_5.py` : 15 mutants, tous tués, avec le nom des tests qui les tuent (CAP-S2-023). Tokens réels d'un exemple et lot masqué (CAP-S2-024) ; défaut d'`ignore_index` lu dans le PyTorch installé (CAP-S2-025).
- Porte S2-5 (8 exercices, dont `ignore_index` à ajouter à `cross_entropy`) ; bloc S2-5 scellé avec la clé de S2-4 ; sa clé ouvrira S2-6.
### Corrigé
- ERR-0020 : sections des expériences S2-5 imprimées hors ordre dans la première exécution de CAP-S2-022 ; renumérotées, capture refaite (mêmes mesures).

## [0.15.0] — 2026-12-09
### Ajouté
- S2-4 Fine-tuning de classification : `python/s2/s2_4_classify.py` (tests d'abord : 16 tests, puis un 17e après ERR-0019 ; 1 test GPU marqué, exclu de la CI) : lecture du jeu SMS, dédoublonnage avant découpe (conflits retirés), découpe stratifiée, équilibrage, lots complétés à droite, tête de classification (K, C) + biais, gel des premiers blocs, logits au dernier token réel, matrice de confusion, précision, rappel, F1, entraînement AdamW, prédiction ; tenseur doré `golden/S2-4` (logits de classe calculés à la main, séquence par séquence, sans remplissage).
- `scripts/telecharger_sms.py` : jeu SMS Spam Collection (UCI, CC BY 4.0), SHA-256 du fichier de données vérifié, dans `data/sms/` (ignoré par git) ; cache en CI ; marqueur pytest `donnees`.
- Expériences sur CPU (CAP-S2-015) : GPT-2 124M affiné (dernier bloc, ln_f et tête) atteint F1 0,9407 sur un test de 1 035 SMS ; lignes de base, lecture au dernier token réel contre position −1, seuil choisi sur la validation, messages écrits pour l'occasion, deux variantes ; banc `benchmarks/results/s2_4_classify_cpu.csv`. `scripts/mutants_s2_4.py` : 9 mutants, tous tués (CAP-S2-016).
- Porte S2-4 (8 exercices) ; bloc S2-4 scellé avec la clé de S2-3 ; sa clé ouvrira S2-5.
- CREDITS : SMS Spam Collection (Almeida et Gómez Hidalgo, CC BY 4.0).
### Corrigé
- ERR-0019 : un test de S2-4 chargeait S2-3 par `load()`, détourné par `IMPL` sous la page blanche ; ce faux échec gonflait le premier passage de mutation. Trois tests renforcés (découpe sur 20 graines, entraînement comparé à une boucle AdamW écrite à la main, matrice asymétrique).

## [0.14.0] — 2026-12-09
### Ajouté
- S2-3 Poids publiés de GPT-2 : `python/s2/s2_3_weights.py` (tests d'abord, 15 tests dont 3 marqués `poids` + 1 test GPU marqué, exclu de la CI) : lecture de l'en-tête safetensors à la main, configuration déduite des formes, conversion des noms OpenAI (Conv1D transposés, masques `attn.bias` ignorés, `c_attn.bias` gardé, tête liée à `wte`), chargement tout-ou-rien (aucune copie si une clé manque, est en trop ou a une forme fausse), `from_pretrained` ; tenseur doré `golden/S2-3` au format OpenAI (logits calculés à la main en float64).
- `scripts/telecharger_gpt2.py` : poids GPT-2 124M à révision figée, vérifiés par SHA-256 et taille (548 105 171 octets), téléchargés dans `data/weights/` (ignoré par git) ; cache des poids en CI ; `transformers` en dépendance de développement (oracle des tests).
- Expériences (anatomie du fichier, mémoire, piège c_proj non transposé, écart avec transformers, perte par genre contre le modèle de S2-1, génération, répétition) : CAP-S2-010 ; banc `benchmarks/results/s2_3_gpt2_cpu.csv`.
- `python/s2/s2_3_memoire.py` (budget mémoire des quatre tailles de GPT-2 sur 6 Gio, CAP-S2-012) et `scripts/mutants_s2_3.py` (5 mutants du chargeur, tous tués, CAP-S2-013).
- Porte S2-3 (8 exercices) ; bloc S2-3 scellé avec la clé de S2-2 ; sa clé ouvrira S2-4.
- CREDITS : poids publiés de GPT-2 124M (licence MIT de la fiche du modèle, révision figée) et transformers (Apache-2.0).
### Corrigé
- ERR-0018 : génération de la porte S2-3 sans fin (un « bug » indétectable dans la liste, écarts de E5 multiples de 0,01) ; trouvé avant la construction de la porte.

## [0.13.0] — 2026-12-09
### Ajouté
- S2-2 Décodage : `python/s2/s2_2_decoding.py` (tests d'abord, 21 tests) : température, entropie, top-k (égalités au seuil gardées), top-p (noyau minimal, premier token toujours gardé), `sample_next` reproductible avec un `torch.Generator` (T = 0 : glouton), `generate` avec recadrage et arrêt par ligne sur `eos_id` ; tenseur doré `golden/S2-2` (calculé avec `sorted()` et `math`).
- Expériences sur le modèle pré-entraîné en S2-1 (distribution et entropie selon T, taille du noyau sur 1 024 positions, quatre réglages sur deux débuts, répétition des 4-grammes, reproductibilité) et banc du choix du token contre un forward (`benchmarks/results/s2_2_decoding.csv`).
- `python/s2/s2_2_vocab_corpus.py` : tokens distincts du corpus figé (CAP-S2-008 : 3 409 sur 50 257).
- Porte S2-2 (8 exercices) ; bloc S2-2 scellé avec la clé de S2-1 ; sa clé ouvrira S2-3.
### Corrigé
- ERR-0016 : `test_generate_eos_par_ligne` ne distinguait pas l'arrêt au premier eos du batch ni l'oubli du remplissage par eos ; cas discriminant et préconditions dans le test.
- ERR-0017 : `scripts/seal_block.py` recopie dans le bloc une capture refaite depuis le scellement précédent.

## [0.12.0] — 2026-12-09
### Ajouté
- S2-1 Perte, perplexité, pré-entraînement : `python/s2/s2_1_pretrain.py` (tests d'abord, 15 tests + 1 test GPU marqué, exclu de la CI) : entropie croisée stable écrite à la main (= PyTorch), perplexité, `evaluate`, planning échauffement + cosinus, `train_step` avec rognage, `train` avec historique, points de contrôle ; tenseur doré `golden/S2-1` (perte et gradient calculés avec `math`).
- Corpus figé `data/corpus/` (72 096 tokens GPT-2 tirés du dépôt, SHA-256 ; `scripts/freeze_corpus.py --check`).
- `python/s2/s2_1_train.py` : même script sur CPU et GPU ; pré-entraînement CPU réel d'un GPT de 11 453 760 paramètres (CAP-S2-004, `benchmarks/results/s2_1_pretrain_cpu_cpu.csv`) ; preset GPU donné à l'élève, non exécuté par l'IA. 3 tests du script.
- Expériences (CE à la main, stabilité, perplexité, perte initiale et tête liée, planning, surapprentissage d'un batch) et banc de l'entropie croisée (`benchmarks/results/s2_1_ce.csv`).
- `scripts/courbe_svg.py` : courbes train/val hors ligne (infobulle souris et clavier, tableau des valeurs, palette validée en clair et en sombre).
- Porte S2-1 (8 exercices) ; bloc S2-1 scellé avec la clé de S1-EXAM ; sa clé ouvrira S2-2. Premier guide du scénario S2 (jaune).
### Corrigé
- ERR-0014 (porte S2-1 : un bug d'`evaluate` invisible sur un tirage) et ERR-0015 (graduations du graphique), trouvés avant publication.

## [0.11.0] — 2026-12-09
### Ajouté
- Examen S1 (S1-EXAM) : porte de 8 exercices de synthèse (BPE à la main, fenêtres boguées, attention à la main, `gpt_forward` écrit en fonctions, paramètres et mémoire sur RTX 3050, chaîne texte -> token suivant, oral, révision J+7 sur les six paquets) ; bloc scellé avec la clé de S1-6 ; sa clé ouvrira S2-1.
- Copie de secours du scénario S1 (`porte.py secours-ecrire s1`) ; `scripts/demo_secours.py` prend le scénario en argument.
- Fin du scénario S1 : rejeu complet sur un clone neuf (CAP-TEST-S1), `scripts/reproduce.sh` rejoue aussi la page blanche S1-1 à S1-6 sur la référence ; publications FR/EN (article et fil X), rédigées par l'IA, à publier par l'élève.
- CREDITS : papier GPT-2 et noms des poids (OpenAI) ; lecture « N = 2L » de l'init (nanoGPT).
### Modifié
- `scripts/archive_scenario.py` : l'archive d'un scénario contient aussi `publications/` et le glossaire.

## [0.10.0] — 2026-12-09
### Ajouté
- S1-6 GPT-2 124M : `python/s1/s1_6_gpt.py` (tests d'abord, 17 tests + 1 test GPU marqué, exclu de la CI) : `GPTConfig`, `GPTModel` aux noms de GPT-2, tête liée à `wte` (124 439 808 paramètres, compté sur `meta`), init GPT-2 avec c_proj à 0,02/sqrt(2L), `generate_greedy` avec recadrage ; tenseur doré `golden/S1-6` (GPT de 2 blocs en float64).
- Expériences (inventaire, init, génération non entraînée, perte initiale) et banc d'essai forward et génération (`benchmarks/results/s1_6_gpt.csv`).
- Porte S1-6 (8 exercices) ; bloc S1-6 scellé avec la clé de S1-5 ; sa clé ouvrira l'examen S1-EXAM.
- `tests/test_impl_loader.py` (non-régression d'ERR-0013).
### Corrigé
- ERR-0013 : le code de l'élève chargé depuis un fichier n'était pas inscrit dans `sys.modules` ; `@dataclass` avec annotations différées plantait (chargeur de la page blanche, des portes et du contrôle de squelette au scellement).

## [0.9.0] — 2026-12-09
### Ajouté
- S1-5 Bloc Transformer : `python/s1/s1_5_block.py` (tests d'abord, 13 tests) : LayerNorm et GELU tanh écrites à la main (= PyTorch), MLP C → 4C → C, bloc pré-normalisé aux noms de GPT-2 (12C² + 13C paramètres) ; tenseur doré `golden/S1-5` (float64, formules à la main).
- Expériences (résidus, pré-norm et post-norm empilés jusqu'à 48 blocs) et banc d'essai (`benchmarks/results/s1_5_block.csv`).
- Porte S1-5 (8 exercices) ; bloc S1-5 scellé avec la clé de S1-4 : guide, squelette, Anki (15 cartes), pack NotebookLM.
### Corrigé
- Expérience 4 : la perte `out²` rendait le gradient post-norm quasi nul par construction ; remplacée par une projection fixe avant toute capture.

## [0.8.0] — 2026-12-09
### Ajouté
- S1-4 Attention : `python/s1/s1_4_attention.py` (tests d'abord, 13 tests) : attention écrite à la main (= `F.scaled_dot_product_attention`), masque causal, `CausalSelfAttention` multi-têtes aux noms de GPT-2 ; tenseur doré `golden/S1-4` (float64, boucles).
- Expériences et banc d'essai (`benchmarks/results/s1_4_attention.csv`).
- Porte S1-4 (8 exercices) ; bloc S1-4 scellé avec la clé de S1-3.
### Corrigé
- ERR-0012 : génération de la porte S1-4 infinie (sorties sur un bord de floor), données à 4 décimales.

## [0.7.0] — 2026-12-09
### Ajouté
- S1-3 Embeddings : `python/s1/s1_3_embeddings.py` (tests d'abord, 12 tests) : lookup = one-hot @ W, module tokens + positions (init GPT-2 N(0, 0,02)), gradient creux, positions sinusoïdales ; tenseur doré `golden/S1-3`.
- Expériences et banc d'essai (`benchmarks/results/s1_3_embeddings.csv`).
- Porte S1-3 (8 exercices, tables entières : jugement exact) ; bloc S1-3 scellé avec la clé de S1-2.

## [0.6.0] — 2026-12-09
### Ajouté
- S1-2 Données : `python/s1/s1_2_data.py` (tests d'abord, 61 tests) : fenêtre glissante par `unfold` sans copie, Dataset paresseux, DataLoader reproductible (graine), split train/val par position ; tenseur doré `golden/S1-2`.
- Expériences et banc d'essai du DataLoader (`benchmarks/results/s1_2_dataloader.csv`).
- Porte S1-2 (8 exercices) ; bloc S1-2 scellé avec la clé de S1-1 : guide, squelette, Anki (15 cartes), pack NotebookLM.
### Corrigé
- ERR-0011 : test de mélange faux avec `drop_last=True` (le test, pas le code) ; assertion conservée.

## [0.5.0] — 2026-12-09
### Ajouté
- S1-1 Tokenisation : `python/s1/s1_1_bpe.py` (tests d'abord, 18 tests), BPE fait main, découpage GPT-2, GPT-2 reconstruit depuis les rangs et identique à tiktoken, tenseur doré `golden/S1-1`.
- Expériences et banc d'essai tokens/s et mémoire (`benchmarks/results/s1_1_tokenizer.csv`).
- Porte S1-1 (8 exercices) ; bloc S1-1 scellé avec la clé de l'examen Installation : guide, squelette de page blanche, Anki (15 cartes), pack NotebookLM.

## [0.4.1] — 2026-12-09
### Ajouté
- Fin du scénario Installation : rejeu complet sur clone neuf (CAP-TEST-INSTALL), `scripts/archive_scenario.py`, publications FR/EN (fil X + article) et leur contrôle (`scripts/check_publications.py`).
- CI et `reproduce.sh` : pages blanches I-2 et I-3 exécutées sur la référence.

## [0.4.0] — 2026-12-09
### Ajouté
- Examen Installation (I-EXAM) : porte de 8 exercices (mémoire, shapes, pas de SGD à la main, backward à réparer, méthode de débogage, paramètres d'un MLP de bloc, oral, Anki J+7) ; sa clé ouvre S1-1.
- Bloc I-EXAM scellé avec la clé de I-3 : guide d'examen (4 épreuves, code final, bilan), fiche de récitation, pack NotebookLM.
- Copie de secours : `porte.py secours-ecrire|secours-lire <scénario>` (saisies masquées, clé chiffrée par la phrase de l'élève, usage consigné sans secret) ; tests et démonstration (CAP-SECOURS-I).

## [0.3.1] — 2026-12-09
### Corrigé
- Guides HTML autonomes : CSS et JS intégrés dans chaque page ; styles et scripts actifs même ouverts hors de `guides/` ou en aperçu de bloc déchiffré (ERR-0009). Nouveau test UI « page autonome ».

## [0.3.0] — 2026-12-09
### Ajouté
- I-3 micrograd : `python/install/i3_micrograd.py` (tests d'abord, 17 tests contre PyTorch float64), `numerical_grad`, cinq expériences.
- Porte I-3 (7 exercices) ; bloc I-3 scellé avec la clé de I-2 (`locked/I-3.enc.json`) ; `porte.py test I-3`.
### Corrigé
- `backward()` de micrograd : seules les feuilles accumulent (ERR-0006).
- Vérification des tenseurs dorés tolérante aux ULP du CPU de la CI (ERR-0007).
- Sommaire des guides : numéros à deux chiffres rognés.

## [0.2.0] — 2026-12-09
### Ajouté
- I-2 Remise à niveau PyTorch : `python/install/i2_pytorch.py` (tests d'abord), expériences, tenseurs dorés `golden/I-2/`.
- Porte I-2 (8 exercices) ; bloc I-2 scellé avec la clé de I-1 (`locked/I-2.enc.json`).
- `porte.py test <bloc>` : la page blanche passe la même suite que la référence (`IMPL=`).
- Tests UI étendus aux guides scellés (déchiffrés en mémoire en CI) ; `scripts/seal_block.py`, `scripts/ui_prepare.py`.

## [0.1.0] — 2026-12-09
### Ajouté
- Structure du dépôt (section 8), licence MIT, README, CREDITS.
- Python 3.12 + PyTorch 2.15.0 figés par `uv.lock` (index CPU sous Linux, cu132 sous Windows) ; Rust 1.97.0 figé par `rust-toolchain.toml`.
- CI GitHub Actions : `ci-python.yml` (ruff, pytest, portes, sommes de contrôle) et `ci-rust.yml` (rustfmt, clippy, cargo test).
- `scripts/check_env.py` (I-1), crate Rust `check-env`.
- Système de portes : `porte.py` + `python/portelib` (PBKDF2-SHA256 + AES-256-GCM, compatible WebCrypto) ; porte I-1 générée et scellée.
