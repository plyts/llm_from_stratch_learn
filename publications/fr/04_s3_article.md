<!-- Article de blog — fin du scénario S3 Approfondissement. Préparé par l'IA, publié par l'élève (ou non).
     Tous les chiffres viennent de sorties réelles (captures citées entre crochets), mesurées ou
     calculées sur le CPU de la machine de l'IA ; ta machine n'a pas été mesurée, et aucun chiffre GPU
     n'apparaît ici. Les modèles géants n'ont jamais été exécutés en entier : seulement leurs comptes,
     les en-têtes de leurs fichiers ou un bloc. Relis avant de publier : aucune clé, aucun chemin. -->

# Construire un LLM de zéro, épisode 3 : lire les architectures récentes comme des diffs

À la fin de l'épisode 2, mon GPT-2 apprenait, décodait et suivait des consignes. Ce scénario part de
ce GPT-2 et remonte jusqu'aux modèles de 2025 : Llama 3, Qwen3, DeepSeek-V3, OLMo, Mistral, Gemma 3,
GPT-OSS, GLM-4.5, Kimi K2, Qwen3-Next. Huit modules, une règle : chaque modèle est comparé aux logits
de la bibliothèque transformers, avec de vrais poids quand ils tiennent en mémoire, une miniature ou
un seul bloc sinon. L'ordre des modèles suit le fil de LLMs-from-scratch de Sebastian Raschka ; aucun
texte ni code n'en est repris.

## 1. De GPT-2 à Llama 3 : quatre changements

RMSNorm (ni moyenne ni biais), RoPE (une rotation par paires de coordonnées : le score ne dépend plus
que de la distance), SwiGLU (une porte apprise dans le MLP) et GQA (plusieurs têtes de requêtes lisent
la même tête de clés et de valeurs). Sur SmolLM2-135M, mes logits égalent ceux de transformers
[CAP-S3-003]. Le cache KV fait le reste : avec 200 jetons de préfixe, 26,6 jetons/s avec cache contre
3,6 sans, pour des sorties identiques. À 8 192 jetons en bfloat16, il pèse 540 Mio en attention
classique, 180 Mio en GQA, 60 Mio avec une seule tête de clés.

## 2. Qwen3 : normer avant de tourner

Qwen3 normalise chaque tête de q et de k avant RoPE. Sur les vrais poids de Qwen3-0.6B, le plus grand
score d'attention reste entre 12,36 et 46,83 selon le bloc [CAP-S3-007]. Une leçon d'arrondi au
passage : diviser par sqrt(128) au lieu de multiplier par 128 ** -0.5 laisse un écart de 4,91e-05
avec transformers. Le même nombre, écrit autrement, ne donne pas le même float32.

## 3. DeepSeek-V3 : un cache 71 fois plus petit, un routeur qui choisit sans peser

La MLA garde par jeton et par bloc un latent de 512 nombres et une clé RoPE partagée de 64, contre
40 960 pour les clés et valeurs de chaque tête : 71,11 fois moins [CAP-S3-011]. Le routeur passe par
des sigmoïdes ; un biais sert à choisir les groupes puis les experts, jamais à pondérer leur sortie.
Sur des scores aléatoires, garder seulement 4 groupes sur 8 change le choix de 85,9 % des jetons.
DeepSeek-V3 compte 671 026 404 352 paramètres, dont 5,46 % actifs par jeton.

## 4. OLMo, Mistral, Gemma 3 : où mettre la norme, et un cache qui tourne en rond

OLMo 2 met ses normes à la sortie des branches ; sur OLMo 2 1B, mes logits égalent ceux de
transformers [CAP-S3-015]. La fenêtre glissante limite chaque couche aux W dernières clés. Mistral 7B
utilise un anneau de W − 1 cases : on lit d'abord, on écrit ensuite, la position p va dans la case
p mod (W − 1). À 32 768 jetons, le cache passe de 4,00 Gio à 0,50 Gio [CAP-S3-019]. Mon anneau garde
une seule adresse mémoire ; ma fenêtre de S3-4 en a utilisé 71 sur 600 jetons. Gemma 3 alterne
5 couches locales pour une globale.

## 5. GPT-OSS : un puits pour ne regarder nulle part

Chaque tête a un « puits » appris : une colonne de plus dans le softmax, jetée ensuite, qui laisse la
tête ne regarder aucun jeton. gpt-oss-20b compte 20 914 757 184 paramètres, dont 20,0 % actifs ; ses
experts passent de 35,60 Gio en bfloat16 à 9,46 Gio en MXFP4 (4,25 bits par nombre) [CAP-S3-023].
YaRN multiplie cos et sin par 1,3466, donc chaque score par 1,8133.

## 6. GLM-4.5 et Kimi K2 : lire un config.json comme un diff

De DeepSeek-V3 à Kimi K2, 20 clés du config.json changent ; de GLM-4.5-Air à GLM-4.5, 8 [CAP-S3-027].
Kimi K2 dépasse le billion de paramètres (1 026 408 209 408), avec 3,1 % actifs. Stocké en FP8 par
blocs de 128 × 128, il garde 50,1 % des octets du bfloat16. Son cache par jeton : 70 272 octets,
contre 188 416 pour GLM-4.5-Air en GQA.

## 7. Qwen3-Next et Qwen3.5 : trois blocs sans cache pour un bloc d'attention

Trois blocs Gated DeltaNet pour un bloc d'attention à porte. La règle delta : décroître la mémoire,
prédire la valeur à partir de la clé, écrire l'écart, lire. Sur le vrai Qwen3.5-0.8B, mes logits
restent à 6,19e-07 en relatif de transformers et la génération gloutonne est identique [CAP-S3-031].
À 262 144 jetons, le cache pèse 3 081,6 Mio, contre 12 288 si chaque bloc avait l'attention.

## Ce qui reste limité

Les géants (DeepSeek-V3, Kimi K2, GLM-4.5, Qwen3-Next-80B) sont vérifiés par leurs comptes, les
en-têtes de leurs fichiers ou un seul bloc, jamais exécutés en entier. Aucune mesure GPU. Les
vitesses viennent d'un seul passage sur un CPU partagé. Sur les huit modules, 273 mutants (bugs
volontaires) ont été écrits, et les tests les ont tous détectés [CAP-S3-004 à CAP-S3-032].

## La suite

Tout est rejoué sur un clone neuf, et chaque module s'ouvre avec la clé gagnée au précédent. Prochain
épisode : réécrire un petit GPT-2 en Rust.
