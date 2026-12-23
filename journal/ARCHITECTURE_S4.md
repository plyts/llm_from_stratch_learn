# Architecture du scénario S4 (Rust) — décisions de l'architecte

Statut : PROPOSÉ (2026-12-23), avant le premier module S4a-1. Chaque point sera marqué EXÉCUTÉ ET
VÉRIFIÉ quand une capture le prouvera. État au 2026-12-23 : crates S4a-1 à S4a-4 et porte-rs
EXÉCUTÉES ET VÉRIFIÉES (CAP-S4A-001 à 019, CAP-LOCK-S4a-1 à S4a-4, CI) ; blocs scellés en chaîne :
S4a-1 avec la clé de S3-EXAM, S4a-2 avec celle de S4a-1, S4a-3 avec celle de S4a-2, S4a-4 avec celle de
S4a-3, examen S4a avec celle de S4a-4 (CAP-LOCK-S4a-EXAM, CAP-SECOURS-S4a). La clé de l'examen ouvrira
S4b-1, pas encore produit.

## 1. Crates

Un espace de travail cargo unique, `rust/`. Toolchain figée à 1.97.0 par `rust-toolchain.toml`, à la
racine du dépôt : il vaut pour tout dossier du dépôt, et `portelib.rust` le recopie dans les crates
assemblées hors du dépôt.

| Module | Crate | Contenu |
|---|---|---|
| S4a-1 | `rust/s4a-1-debutant` (bibliothèque `s4a1`) | petits exercices numériques : propriété, emprunts, traits, erreurs, tests |
| S4a-2 | `rust/s4a-2-tenseur` (bibliothèque `s4a2`) | tenseur fait main : stockage `Rc<Vec<f32>>`, forme, strides, décalage, vues, diffusion, réductions, matmul par lots |
| S4a-3 | `rust/s4a-3-autograd` (dépend de `s4a2`) | autograd sur ce tenseur, testé contre les gradients PyTorch exportés |
| S4a-4 | `rust/s4a-4-gpt2` (bibliothèque `s4a4`, aucune dépendance) | GPT-2 CPU : JSON, safetensors, calcul avant, cache KV, tirage, décodage |
| S4b-1, S4b-2 | `rust/candle-models` | candle, CPU puis CUDA (étapes CUDA : EXÉCUTÉ PAR L'UTILISATEUR) |

Décision prise en S4a-2 : deux crates au lieu d'une `rust/tensor-autograd`. Chaque module a sa page
blanche et sa propre suite ; une crate commune aurait mêlé les tests de S4a-3 à ceux de S4a-2, et
l'élève n'aurait pas pu faire passer l'une sans l'autre.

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

Examen S4a (`gates/s4aexam.py`) : six exercices repris des modules sans changement, données tirées par
le générateur du module avec une sous-graine. Une seule crate (`exercises/S4a-EXAM/porte/`) réunit
les quatre fonctions Rust venues de trois modules ; la référence Rust de l'examen est découpée dans
celles des modules (un test vérifie qu'elle est identique mot pour mot). Seule exigence ajoutée :
pour `grad_tape`, l'examen tire de nouveau tant qu'un `=` au lieu de `+=` à un seul endroit d'une
opération binaire laisse la réponse inchangée (ERR-0050).

## 5. Outils de porte en Rust

Le cahier des charges demande les mêmes fonctions en Rust à partir de S4. Crate `rust/porte-rs`
(bibliothèque `porte`, binaire `porte`), livrée avec S4a-1 :
- `porte open <bloc> <clé>` (clé « - » : lue sur l'entrée standard) fait ce que fait
  `python porte.py open` : vérifie la clé (PBKDF2-HMAC-SHA256), déchiffre (AES-256-GCM, données
  associées `bloc/<id>`), refuse toute entrée qui n'est pas un fichier ou qui sortirait du dossier
  **avant** d'écrire quoi que ce soit, intègre les captures aux guides extraits, note la date dans
  `progress/porte_state.json`. Pour un bloc pas encore scellé, dit seulement si la clé est la bonne.
  Mêmes messages, mêmes codes de retour ;
- vérifié dans un sens, le seul qui sert : scellé par Python, ouvert par Rust. Les blocs scellés (27 après S4a-1)
  du dépôt s'ouvrent à l'identique, octet pour octet (`tests/test_porte_rs.py`) ; des blocs d'essai
  scellés par Python (`scripts/porte_rs_fixtures.py`, clés d'essai) servent d'oracle à `cargo test`
  (20 tests, plus 4 sur le JSON écrit par Python : `NaN`, `-Infinity`, ERR-0044) ; 25 mutants sur 25 tués
  (`scripts/mutants_porte_rs.py`) ;
- écart connu : porte.py note la date locale, porte-rs la date en temps universel (au plus un jour
  d'écart ; la date n'est lue par aucun outil) ;
- restent en Python : `check` et `enonce` (les exercices sont tirés par le générateur Python, et
  les portes Rust compilent le code de l'élève via `portelib.rust`), `test` (la page blanche Rust
  passe par `porte.py test`). Décidé en S4a-2 : pas de `porte test` natif pour l'instant ;
  `porte.py test S4a-1` et `porte.py test S4a-2` assemblent chacun leur crate (table
  `PAGE_BLANCHE_RUST`), et un second outil ferait deux fois le même travail. À revoir si l'élève
  travaille sans Python.

Dépendances (crates.io, inscrites dans CREDITS.md) : `aes-gcm`, `pbkdf2`, `sha2`, `base64`, `flate2`,
`tar`, `serde_json` ; 44 crates indirectes. Chaque CI vérifie que toutes ont une licence permise
(`tests/test_licences_rust.py`). Le seul cas d'une crate sans dépendance reste la crate de l'élève
(S4a-1) : elle compile hors ligne dès l'installation.

## 5b. Décisions prises en S4a-3 (autograd)

- Deux moteurs dans la même crate : `Value` (un nombre par nœud, dérivées locales calculées au calcul
  avant) puis `Var` (un tenseur `s4a2::Tensor` par nœud, une `enum Op` et un produit
  vecteur-jacobienne par opération, calculé au backward). Le premier rend la règle de la chaîne
  visible ; le second est celui qu'un GPT-2 entraînable demanderait.
- Pas de récursion, ni pour l'ordre topologique (pile explicite) ni pour la libération : `Drop` est
  écrit pour les deux types de nœuds (pile et `Rc::try_unwrap`), parce que le `Drop` automatique a
  fait déborder la pile sur une chaîne d'un million d'opérations (ERR-0041). `tests/profondeur.rs`
  le garde, dans un fil de test de 2 Mio de pile.
- Oracle : gradients de PyTorch en float64 (`golden/S4a-3/valeurs.txt`, texte lisible), entrées en
  multiples de 1/8, pré-activations de ReLU à plus de 1e-3 de zéro ; tolérance 1e-5 relative au-delà
  de 1.
- Exercice de la page blanche : `exercises/S4a-3/Cargo.toml` dépend de `../../rust/s4a-2-tenseur`
  (la référence) ; l'élève peut viser son propre `exercises/S4a-2`. `porte.py test S4a-3` assemble
  la crate avec la même dépendance réécrite en chemin absolu (`portelib.rust`, sections
  `*dependencies` seulement, ERR-0040).
- `portelib.rust.cargo_test` compte un binaire de test arrêté (débordement de pile, abandon) comme un
  échec nommé : sans cela, la page blanche affichait « 0 échoué » sur un code qui déborde.

## 5c. Décisions prises en S4a-4 (GPT-2 CPU)

- Crate `rust/s4a-4-gpt2` au lieu de `rust/gpt2-cpu` (nom prévu ci-dessus) : même schéma de noms que
  les trois premières. Aucune dépendance, pas même le tenseur de S4a-2 : un GPT-2 en inférence n'a
  besoin que de tableaux à plat, et la page blanche reste autonome. Le lecteur JSON et le lecteur
  safetensors sont écrits à la main (pas de `serde_json`, pas de `safetensors`) : c'est le sujet du
  module.
- Lecture à la demande (`Seek`) plutôt que `mmap` : la bibliothèque standard n'a pas de `mmap`, et
  `unsafe` est exclu des crates de l'élève. Le pic mesuré (499,7 Mio pour un fichier de 548 Mo,
  CAP-S4A-017) montre que le fichier n'est jamais tenu en entier en plus des poids.
- Oracle à deux niveaux : un mini GPT-2 doré au format exact d'OpenAI, calculé à la main en float64
  (37 tests, toujours en CI) ; le vrai GPT-2 124M contre le GPTModel PyTorch de S2-3 et contre
  tiktoken (`tests/test_s4a_4_poids.py`, marqueur `poids`, en CI avec le cache des poids). La marge
  des argmax est mesurée pour que l'égalité des suites prouve quelque chose (ERR-0035).
- Le sens texte → ids n'est pas refait : le BPE est l'objet de S1-1, et le module se concentre sur
  le fichier, le calcul et la génération. Les invites arrivent en ids donnés par tiktoken.
- Tirage reproductible : SplitMix64, écrit aussi en Python dans `golden/generate.py`, pour que le
  tirage doré soit le même des deux côtés. Mutants équivalents exclus et expliqués dans
  `scripts/mutants_s4a_4.py`.

## 5d. S4b-1 (candle) — plan suivi, bloc scellé le 2026-12-23

- Crate `rust/s4b-1-candle` (bibliothèque `s4b1`) ; `candle-core` et `candle-nn` figés à `=0.11.1`
  (dernière version stable sur crates.io au 2026-12-23, publiée le 2026-10-31, licence MIT ou
  Apache-2.0). `tokenizers` arrive avec `candle-core` sans ses options par défaut (Rust pur). Une
  sonde a compilé et tourné sur le CPU de l'IA : vues à strides, `broadcast_matmul`, `Var` et
  `backward`, `log_softmax`, `Linear` aux poids (sortie, entrée), SGD, bf16.
- Fonctionnalité `cuda` facultative (`candle-core/cuda`, `candle-nn/cuda`). Jamais compilée par l'IA
  ni en CI (pas de GPU, pas de nvcc) : toute étape CUDA est marquée EXÉCUTÉ PAR L'UTILISATEUR.
  L'appareil des tests vient de `S4B_APPAREIL` (`cpu` par défaut, `cuda`). Sous Windows : d'abord
  l'installation native (CUDA Toolkit, outils MSVC), WSL2 en repli.
- Mêmes tests d'équivalence : la suite relit les valeurs dorées de S4a-1 à S4a-4 (softmax, entropie
  croisée, vues, diffusion, produits, gradients et SGD du MLP, bloc 0 du mini GPT-2). Seules valeurs
  nouvelles, `golden/S4b-1/` : arrondis en bf16 et f16 calculés par PyTorch.
- Ce que l'élève écrit : choix de l'appareil, disposition d'un tenseur candle, softmax, entropie
  croisée et LayerNorm avec les opérations de base, les calculs de S4a-3 construits avec candle
  (gradients rendus par candle), le bloc 0 du mini GPT-2 lu avec `candle_core::safetensors` (Conv1D
  rangées (entrée, sortie), contre `Linear` (sortie, entrée)). Le GPT-2 complet, Llama 3, Qwen3 et
  le MoE restent pour S4b-2.
- Page blanche et porte : même mécanisme qu'en S4a ; `portelib.rust` recopie déjà `Cargo.lock`.
  Le harnais de la porte doit apprendre à déclarer des dépendances (aujourd'hui : aucune). Hors
  ligne, il faut avoir lancé `cargo fetch --locked` dans `rust/` après la mise à jour.

Ce qui a été fait, et les décisions prises en route :

- Référence : 34 tests sur CPU, 54 mutants tués, clippy et rustfmt propres. Avec `--features cuda`,
  la suite compte 33 tests (les deux tests « sans CUDA » ne sont pas compilés, un test CUDA
  s'ajoute) : chiffre donné dans les scripts de l'élève.
- `portelib.rust.executer_harnais` prend un paramètre `dependances` : la crate de la porte déclare
  candle 0.11.1 et reçoit une copie de `rust/Cargo.lock`, donc les mêmes versions que la référence.
  Tous les scripts de mutants Rust ont été relancés après ce changement (34, 36, 44, 58, 25 et 54
  tués).
- Porte S4b-1 : E1 disposition d'une chaîne de vues (vérifiée contre candle lui-même), E2 budget
  mémoire (contre le GPTModel de S1-6), E3 arrondis bf16 et f16 (réponses en motifs de bits f32 :
  `crypto.canon` refuse les flottants), E4 entropie croisée (logits décalés de ±1000), E5 gradient
  avec `Var`, E6 attention à corriger. L'erreur visible de E6 donne E0599 et E0308 (même cause : un
  `?` manquant) ; les deux codes sont acceptés.
- CUDA : `examples/appareil_s4b1.rs` (produits 1024 à 4096 en trois formats, écart au produit exact,
  bloc 0 de GPT-2 124M comparé au CPU), lancé par l'IA sur CPU seulement (CAP-S4B-007) ;
  `scripts/s4b1_cuda_windows.ps1` (Windows natif, d'abord) et `scripts/s4b1_cuda_wsl2.sh` (repli),
  vérifiés à la syntaxe (PowerShell 7.7.1, bash), jamais lancés. Chaîne relue dans les sources le
  2026-12-23 : candle-kernels 0.11.1 compile ses noyaux avec cudaforge 0.1.8 (lit
  `CUDA_COMPUTE_CAP`, sinon `nvidia-smi` ; `NVCC`, `NVCC_CCBIN` ; cl de MSVC sous Windows) ; cudarc
  0.19.10 reconnaît CUDA 11.4 à 13.4 et trouve le Toolkit par `CUDA_HOME`, `CUDA_PATH` ou
  `CUDA_ROOT`.

## 5e. S4b-2 (modèles en candle) — bloc scellé le 2026-12-23

- Crate `rust/s4b-2-modeles` (bibliothèque `s4b2`), mêmes versions de candle que S4b-1 ; dépendance
  de développement `s4a4` (lecteur JSON des config.json dans les exemples). Fonctionnalité `cuda`
  facultative, jamais compilée par l'IA ni en CI.
- Un module `commun` plutôt qu'un fichier par modèle : RoPE, attention groupée, cache et génération
  sont écrits une fois ; le trait `Modele` (`n_blocs`, `logits(ids, cache)`) suffit à `glouton`.
  Llama 3 et Qwen3 partagent `llama::Config` (options `qk_norm`, `head_dim`, `llama3`).
- Angles de RoPE en f64, tables en f32. Rotation par moitiés (Llama, Qwen3) et par paires voisines
  (le DeepSeek de S3-3, qui suit ce choix).
- Le cache de la MLA garde k et v décompressés : exact et simple ; l'économie du latent est
  chiffrée dans l'exercice E2 de la porte, pas codée.
- Mêmes tests d'équivalence : fichiers dorés de S4a-4, S3-1, S3-2, S3-3 à 1e-5. Vrais poids : 1e-4
  relatif au plus grand logit, plus même argmax, marge dix fois l'écart et mêmes tokens ; décision
  prise après l'enquête d'ERR-0053 (produit float32 de candle sur CPU, mesuré contre float64).
- Porte S4b-2 : E1 et E2 vérifiés contre les `count_params` de S3-1, S3-2, S3-3 (et les formes du
  fichier doré de S3-3), E3 contre la RoPE llama3 de S3-1, E4 contre `scaled_dot_product_attention`
  avec têtes répétées, E5 contre `route` de S3-3, E6 contre `LlamaMLP` de transformers avec une
  RMSNorm en float64 écrite dans le test (`LlamaRMSNorm` passe en float32 même sur une entrée
  float64 : écart de 1e-7 mesuré). L'erreur visible de E6 (un `?` manquant) donne E0599 seul.

## 5f. Examen S4 (S4-EXAM) — bloc scellé le 2026-12-23

- Même mécanisme que l'examen S4a : chaque exercice est tiré par le générateur de son module (sous-graine
  de l'examen), sa réponse de référence est celle du module, et le Rust de référence reprend mot pour
  mot les fonctions des solutions des modules.
- Choix des exercices : l'examen S4a a déjà repris S4a-1 à S4a-4 ; celui-ci prend surtout S4b (vues
  candle, comptes d'un Llama ou d'un Qwen3, `gradient`, `router`, `attention` à corriger) et garde
  `sample` (S4a-4), écrit sans bibliothèque, pour relier les deux moitiés. Une seule crate, qui déclare
  candle 0.11.1 comme les portes de S4b ; les quatre noms de fonctions ne se recouvrent pas.
- E2 vient de l'E1 de S4b-2 : l'énoncé est renuméroté (« `E2 = [...]` »), un test le vérifie.
- La clé ouvrira S5-1 (`NEXT_BLOCK`), pas encore produit.

## 6. Ce qui reste à confirmer avec l'élève

- S3-Jev (option) : fermé tant que l'élève ne l'a pas confirmé.
- S4b-1 et S4b-2 : les étapes CUDA tournent sur la RTX 3050 de l'élève ; l'IA n'a pas de GPU et
  n'en présentera jamais un résultat comme le sien.
