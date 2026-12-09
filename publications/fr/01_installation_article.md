<!-- Article de blog — fin du scénario Installation. Préparé par l'IA, publié par l'élève (ou non).
     Tous les chiffres viennent de sorties réelles (captures citées entre crochets). -->

# Construire un LLM de zéro, épisode 0 : des fondations qui tiennent

Je me suis lancé un projet long : construire un modèle de langage de zéro, avec GPT-2 comme fil
conducteur, le réécrire ensuite en Rust, puis apprendre le post-training (SFT, LoRA, DPO, GRPO). Avant
d'écrire la moindre ligne d'attention, j'ai passé un premier scénario sur trois choses : un
environnement qui ne bouge plus, PyTorch revu par ses pièges, et un moteur autograd réécrit à la main.

## 1. Un environnement figé, et une machine modeste

Ma machine : Windows 11, une RTX 3050 Laptop de 6 Go, 16 Go de RAM déjà bien occupés. Tout est figé :
Python 3.12 et PyTorch 2.15 par `uv.lock`, Rust 1.97 par `rust-toolchain.toml`, les outils de test de
l'interface par `package-lock.json`. Un script `check_env.py` dit ce qui manque, sans jamais afficher
de nom de machine ni de chemin personnel.

Le calcul qui cadre tout le reste : entraîner en float32 avec AdamW coûte **16 octets par paramètre**
(poids, gradient, deux moments), avant même les activations. Sur 6 Go, on fait vite le tour.

## 2. PyTorch, revu par ce qui casse

Plutôt que de relire la documentation, j'ai cherché les erreurs silencieuses :

- une prédiction de shape `(3,)` moins une cible `(3, 1)` donne une matrice `(3, 3)`, sans erreur :
  la MSE vaut **1,333 au lieu de 0** [CAP-I-002] ;
- un softmax naïf sur des logits autour de 1000 donne **nan** ; retirer le max règle le problème ;
- sans `zero_grad`, trois `backward()` donnent des gradients **3, puis 6, puis 9**.

J'ai aussi écrit à la main les gradients d'une couche linéaire (dx = dy @ W, dW = dy.T @ x,
db = dy.sum(0)) et vérifié qu'ils collent à autograd, avec un écart mesuré nul. Les shapes suffisent
presque à retrouver les formules.

## 3. Réécrire autograd en petit

Dernier module : un moteur autograd scalaire, sur l'idée de micrograd d'Andrej Karpathy (crédit et
licence dans le dépôt, code réécrit). Chaque nœud garde sa valeur, son gradient, ses parents et sa
dérivée locale. `backward()` trie le graphe, met le gradient de la sortie à 1, puis remonte.

Ce que les expériences ont montré [CAP-I-005] :

- la dérivée calculée et la dérivée numérique (différence centrée) diffèrent de **1,7e-11** ;
- avec `=` au lieu de `+=` dans la règle de l'addition, `c = a + a` donne **1 au lieu de 2**. Sur
  `a·b + a`, le même bug donne le bon résultat : l'ordre de parcours le masque. Un seul test ne suffit
  donc pas ;
- ma première version accumulait aussi les gradients des nœuds intermédiaires : deux `backward()`
  donnaient 9 là où PyTorch donne 6. Corrigé, et consigné dans le journal d'erreurs du projet ;
- 40 points et 337 paramètres produisent **27 458 nœuds Python**. C'est la vraie leçon : un nœud par
  scalaire ne passe pas à l'échelle, et c'est pour ça que GPT-2 manipule des tenseurs.

Sur deux demi-lunes, le petit réseau passe d'une perte de 0,3696 à 0,0527, avec une exactitude de
0,975.

## 4. La méthode

Trois règles m'ont servi tout le long :

1. **Les tests d'abord**, commités avant le code, avec l'état rouge capturé.
2. **Une référence pour tout** : PyTorch en float64 pour autograd, des tenseurs dorés à 1e-5 pour
   PyTorch, un rejeu complet sur un clone neuf à la fin [CAP-TEST-INSTALL].
3. **Des portes** : chaque module s'ouvre avec une clé gagnée aux exercices du précédent. C'est un
   verrou pédagogique, pas une sécurité, mais il oblige à faire au lieu de lire.

Prochain épisode : la tokenisation BPE, écrite à la main.
