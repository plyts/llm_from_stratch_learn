<!-- Article de blog — fin du scénario S4 Rust. Préparé par l'IA, publié par l'élève (ou non).
     Tous les chiffres viennent de sorties réelles (captures citées entre crochets), mesurées sur le
     CPU partagé de la machine de l'IA (4 vCPU) ; ta machine n'a pas été mesurée, et aucun chiffre GPU
     n'apparaît ici : les étapes CUDA restent à faire sur ta RTX 3050. Relis avant de publier : aucune
     clé, aucun chemin. -->

# Construire un LLM de zéro, épisode 4 : tout réécrire en Rust

Les trois premiers épisodes se passaient en Python, avec PyTorch pour faire le gros du travail. Ce
scénario refait le chemin en Rust, en deux temps. D'abord à la main, sans aucune dépendance : un
tenseur, un autograd, puis un GPT-2 qui lit son fichier de poids tout seul. Ensuite avec candle, la
bibliothèque de tenseurs de Hugging Face : GPT-2, Llama 3, Qwen3 et un mélange d'experts de type
DeepSeek-V3. Une règle ne change pas : chaque module passe les mêmes tests d'équivalence que sa
version Python, contre des valeurs dorées calculées en float64.

## 1. Le compilateur comme premier relecteur

Passer un `Vec<f32>` à une fonction le déplace : le relire ensuite est refusé (erreur E0382,
« borrow of moved value ») [CAP-S4A-002]. On apprend vite à emprunter (`&[f32]`) plutôt qu'à copier :
sommer 4 millions de f32 prend 3,0 ms par emprunt, 5,7 ms avec une copie [CAP-S4A-005]. Le f32 a ses
propres pièges : exp(89) déborde, donc le softmax naïf de [1000, 1001, 1002] rend [NaN, NaN, NaN] ;
en soustrayant le maximum, il rend [0,090 ; 0,245 ; 0,665].

## 2. Un tenseur fait main

Un tenseur, c'est un stockage plat, une forme, des strides et un décalage. Transposer, découper ou
permuter ne touche qu'à ces trois derniers : la transposée d'une matrice 1024 × 1024 prend 0,0001 ms
et partage le stockage, sa copie contiguë 5,1 ms [CAP-S4A-009]. L'ordre des boucles compte autant que
le code : pour un produit 512 × 512, i-j-k prend 99,6 ms et i-k-j 12,7 ms, pour le même résultat.

## 3. Un autograd fait main

Un graphe de calcul, un ordre topologique inverse, et des gradients qu'on accumule. Contre PyTorch en
float64, mon autograd en f32 reste à 1,19e-7 en relatif sur les gradients dorés [CAP-S4A-013]. Le bug
qui m'a le plus appris : écrire `=` au lieu de `+=` à un seul endroit. Il ne se voit que si le nœud a
déjà reçu un gradient, c'est-à-dire quand il sert deux fois ; les tests ont dû être tirés exprès pour
l'attraper.

## 4. Un GPT-2 en Rust, sans bibliothèque

L'en-tête du fichier safetensors suffit à tout savoir : 160 tenseurs, 124 439 808 paramètres
[CAP-S4A-017]. Le calcul avant suit, puis le cache KV : pour 12 tokens après une invite de 5, il
calcule 16 positions au lieu de 126, soit 8,8 tokens/s. Contre le GPT-2 PyTorch de l'épisode 2, les
logits restent à 2,54e-6 en relatif au plus, et les tokens choisis sont les mêmes sur trois invites
[CAP-S4A-018].

## 5. candle : le même modèle de tenseur, beaucoup plus vite

candle garde exactement le même modèle (stockage, forme, strides, décalage), mais presque toutes ses
opérations rendent un `Result`, et la diffusion est explicite. Sur un produit f32 1024 × 1024, candle
prend 6,5 ms, ma meilleure boucle 201 ms et mon tenseur fait main 9 905 ms, pour un résultat identique
bit à bit à ma boucle [CAP-S4B-004]. En bf16, le même produit s'écarte de 3,9e-3 en relatif du résultat
exact, en f16 de 4,9e-4.

## 6. Quatre architectures dans un même code

GPT-2, Llama 3, Qwen3 et un MoE de type DeepSeek-V3 partagent le chargement, les normes, la RoPE,
l'attention groupée et le cache. Ce qui change tient en quelques lignes : la QK-norm de Qwen3, la mise
à l'échelle de la RoPE de Llama 3, le routeur de DeepSeek-V3 (un biais pour choisir les experts,
jamais pour pondérer leur sortie). Sur les vrais poids de GPT-2 124M, SmolLM2-135M et Qwen3-0.6B,
candle donne les mêmes 12 tokens que PyTorch et transformers [CAP-S4B-010]. Sur une invite de 32
tokens, GPT-2 prend 1 965,7 ms avec mon code fait main et 161,1 ms avec candle [CAP-S4B-011].

Un écart m'a résisté : sur SmolLM2, les logits de candle s'écartaient de 4,2e-4 de ceux de
transformers, au-delà de ma tolérance habituelle. Pas un bug : comparé à un calcul en float64, le
produit matriciel en float32 de candle sur CPU s'écarte environ 7 fois plus que celui de PyTorch. La
tolérance des vrais poids est donc de 1e-4 du plus grand logit, celle des fichiers dorés reste à 1e-5,
et le test vérifie aussi que l'argmax ne change pas.

## Ce qui reste limité

Tout a tourné sur un CPU partagé, en float32, avec un seul essai par mesure de vitesse. Aucune mesure
GPU : les tests CUDA de candle restent à faire sur ma RTX 3050. Sur les six modules, 283 mutants (bugs
volontaires) ont été écrits, et les tests les ont tous détectés [CAP-S4A-004 à CAP-S4B-012].

## La suite

Tout est rejoué sur un clone neuf, et chaque module s'ouvre avec la clé gagnée au précédent. Prochain
épisode : le post-entraînement, avec SFT, LoRA, DPO et GRPO.
