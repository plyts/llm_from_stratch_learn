<!-- Article de blog — fin du scénario S1 Fondamentaux. Préparé par l'IA, publié par l'élève (ou non).
     Tous les chiffres viennent de sorties réelles (captures citées entre crochets), mesurées sur le
     CPU de la machine de l'IA ; ta machine n'a pas été mesurée. -->

# Construire un LLM de zéro, épisode 1 : GPT-2 écrit à la main

Après un premier scénario consacré aux fondations, je suis passé au cœur du sujet : réécrire GPT-2
124M, pièce par pièce, du texte brut jusqu'aux logits. Six modules, chacun commencé par ses tests.
À la fin, le modèle existe, il a le bon nombre de paramètres, et il ne sait rien dire. C'est le
résultat attendu.

## 1. Tokenisation : retrouver GPT-2 à partir de zéro

Un BPE sur octets part de 256 identifiants : aucun mot n'est inconnu. Sur « aaabdaaabac », trois
fusions suffisent à passer de 11 octets à 5 tokens [CAP-S1-002]. J'ai ensuite retrouvé les 50 000
fusions de GPT-2 à partir des rangs publiés dans tiktoken. Mon encodeur donne les mêmes identifiants
que tiktoken sur 160 636 octets de texte, mais il est environ 70 fois plus lent : 33 720 tokens/s en
Python pur contre 2 395 626 pour tiktoken, écrit en Rust.

Les pièges valent le détour : « hello » et « hello » précédé d'une espace sont deux tokens différents ;
« 12345678 » devient « 123 », « 45 », « 678 » ; le même article coûte 1 411 tokens en français contre
984 en anglais.

## 2. Données : la fenêtre glissante, et une fuite facile

L + 1 tokens donnent une paire : x est formé des L premiers, y des L derniers. Le pas entre deux
fenêtres fixe la taille d'une époque : sur 94 629 tokens avec L = 256, un pas de 1 fait voir chaque
token environ 255 fois, un pas de 256 une seule fois [CAP-S1-005].

L'erreur à ne pas faire : tirer les fenêtres de validation au hasard parmi toutes les fenêtres. Avec
un pas de 1, **100 %** des positions de validation étaient aussi vues à l'entraînement. Couper la
suite de tokens par position, avant de faire les fenêtres, ramène ce chiffre à 0.

## 3. Embeddings : une ligne de tableau

Un embedding équivaut à multiplier un vecteur one-hot par une matrice. Il vaut mieux lire
directement la ligne : même résultat, **0,27 ms contre 336 ms**, et 196 Mio de one-hot évités
[CAP-S1-008]. Les embeddings de GPT-2 (tokens et positions) font 39 383 808 paramètres, 31,6 % du
modèle. Sans embeddings de position, une phrase et sa version à l'envers donnent les mêmes vecteurs à
l'ordre près : l'ordre des mots disparaît.

## 4. Attention : la formule, et pourquoi chaque morceau

softmax(q·kᵀ / √hd + masque)·v. Le masque causal empêche un token de lire le futur : changer la fin
d'une phrase ne change rien au début (écart mesuré : 0). La division par √hd n'est pas décorative :
sans elle, pour hd = 256, le poids maximal moyen de la softmax monte à 0,921 ; avec, il reste à 0,246
[CAP-S1-011]. Mon attention écrite à la main colle à celle de PyTorch à 6e-07 près, mais elle est 6
fois plus lente.

## 5. Le bloc : communiquer, puis calculer

x = x + attn(ln_1(x)), puis x = x + mlp(ln_2(x)). LayerNorm et GELU écrites à la main, MLP de C à 4C
et retour, 12C² + 13C paramètres par bloc, dont 66,6 % dans le MLP [CAP-S1-014]. L'expérience qui m'a
le plus appris : sans les connexions résiduelles, le gradient à l'entrée est 17 à 41 fois plus petit
dès l'initialisation. Elle a aussi ses limites : à l'initialisation, normaliser avant ou après chaque
sous-couche donne le même gradient, donc elle ne dit rien de cette différence-là.

## 6. GPT-2 complet, et non entraîné

Embeddings, 12 blocs, une LayerNorm finale, une tête de sortie qui partage ses poids avec la table
des tokens : **124 439 808 paramètres**, comptés sur le module réel (163 037 184 sans ce partage), soit
474,7 Mio en float32 [CAP-S1-017]. Les projections qui écrivent dans le flux résiduel démarrent plus
petites, comme dans le papier GPT-2 : après 12 blocs, le flux a un écart-type de 0,294 au lieu de 1,576.

Et le modèle ne sait rien. Sa perte sur un vrai texte vaut 10,93, pour ln(50 257) = 10,82 : c'est la
perte d'un modèle qui répartit ses paris presque au hasard. Après « Hello, I am », la génération
gloutonne répète dix fois le même token. Sur CPU, sans cache, générer un token après 1 000 tokens de
contexte prend 1,3 s.

## La suite

Tout est rejoué sur un clone neuf, et chaque module s'ouvre avec la clé gagnée au précédent. Prochain
épisode : l'entraîner. Perte, perplexité, puis les poids publiés par OpenAI.
