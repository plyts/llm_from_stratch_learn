<!-- Article de blog — fin du scénario S2 Construction. Préparé par l'IA, publié par l'élève (ou non).
     Tous les chiffres viennent de sorties réelles (captures citées entre crochets), mesurées sur le
     CPU de la machine de l'IA ; ta machine n'a pas été mesurée. La reproduction sur GPU (S2-6) n'a
     pas de chiffre ici : ajoute les tiens (CAP-S2-USER-GPU) si tu la lances. -->

# Construire un LLM de zéro, épisode 2 : entraîner GPT-2, puis l'affiner

À la fin de l'épisode 1, mon GPT-2 avait 124 439 808 paramètres et ne savait rien dire. Ce scénario
l'a fait apprendre, parler, puis travailler : un pré-entraînement modeste, le décodage, les poids
publiés par OpenAI, deux fine-tunings, et un entraînement long qui survit aux coupures. Six modules,
chacun commencé par ses tests.

## 1. La perte, et un premier entraînement sur CPU

L'entropie croisée se calcule avec le maximum retiré avant l'exponentielle : écrite naïvement en
float32, elle donne nan dès exp(89) [CAP-S2-003]. La perplexité, c'est exp(perte). Avant tout
entraînement, la perte vaut 10,6683, un peu sous ln(50 257) = 10,82 ; avec une tête de sortie séparée
de la table des tokens, elle repasse au-dessus (3 graines par réglage).

Mon corpus est petit : 72 096 tokens, des textes et du code du dépôt. Un modèle de 11 453 760
paramètres, 630 pas, 492,9 s sur CPU : la perte d'entraînement descend de 10,595 à 2,360, celle de
validation de 10,532 à 3,732 [CAP-S2-004]. L'écart entre les deux se creuse (1,37 au dernier pas),
alors que la validation baisse encore un peu.

## 2. Décodage : ce qui fait parler, et ce qui fait radoter

La température règle la confiance : sur mon modèle, l'entropie de la distribution passe de 0,012 nat à
T = 0,5 à 7,198 nats à T = 2 [CAP-S2-006]. Le décodage glouton tourne en rond : 46,4 % de 4-grammes
répétés, une seule suite pour 5 graines. Avec top-p = 0,9, 3,7 %. Top-p garde les tokens tant que la
masse cumulée *avant* eux reste sous p : le plus probable est toujours gardé.

## 3. Les poids d'OpenAI, et une erreur qui ne lève aucune exception

Le fichier publié contient 160 tenseurs. Trois différences avec mon modèle : des couches Conv1D qui
stockent leurs poids transposés, des masques d'attention rangés comme des paramètres, une tête de
sortie partagée avec la table des tokens. Une fois convertis, mes logits collent à ceux de la
bibliothèque transformers à 3,8e-7 près [CAP-S2-010].

L'erreur la plus instructive : oublier de transposer `c_proj`. La matrice est carrée, donc rien ne
plante ; la perte passe juste de 4,834 à 8,586. Seule la valeur trahit l'oubli. Autre surprise : sur
mes tokens de validation, du texte en français, avec 128 tokens de contexte, GPT-2 fait moins bien que
mon petit modèle entraîné sur des textes du même dépôt (4,834 contre 4,596). Avec 1 024 tokens de
contexte, GPT-2 descend à 3,719.

## 4. Classer des SMS : lire le bon token

Une tête à deux classes sur GPT-2 ; seuls le dernier bloc, la LayerNorm finale et la tête sont
entraînés, le reste est gelé. Sur un test de 1 035 SMS :
exactitude 0,9845, F1 0,9407 pour le spam [CAP-S2-015]. La ligne de base qui répond toujours « pas
spam » fait déjà 0,8734 d'exactitude : l'exactitude seule ne dit pas grand-chose ici.

Le piège : les lots sont complétés à droite. Lire la dernière position du tenseur au lieu du dernier
token réel fait tomber le F1 à 0,4425. Avec l'attention causale, seule la dernière position réelle a
vu tout le message.

## 5. Suivre une consigne : -100 sur le prompt

Format « Instruction / Input / Response », cibles du prompt et du remplissage mises à -100 pour que la
perte les ignore. Sur 160 consignes de test, GPT-2 de base répond juste 0 fois ; affiné 3 époques,
0,425 (68 sur 160) [CAP-S2-022]. Sans masquer le prompt, 0,344. Avec une seule graine par variante,
je ne présente pas cet écart comme établi.

La limite est nette : sur une consigne jamais vue (« donne le premier mot »), 0 réponse juste. Le
modèle répond le dernier mot, une consigne vue à l'entraînement.

## 6. Entraîner longtemps sans rien perdre

Une session gratuite de Colab ou Kaggle peut s'arrêter à tout moment. Un point de contrôle complet
garde les poids, l'état d'AdamW, le pas et l'état des générateurs aléatoires, écrit dans un fichier
temporaire puis mis en place d'un coup. Coupure simulée au pas 28, reprise depuis le pas 20 : 7 pas
refaits, trajectoire identique bit à bit [CAP-S2-028]. Sans l'état des générateurs, elle diverge dès le
pas 21 ; sans celui de l'optimiseur, dès le pas 22.

J'ai aussi préparé une reproduction réduite de GPT-2 124M façon Karpathy : 131 072 tokens par pas,
1 500 pas, soit 50,9 fois moins de tokens que sa recette, sur un fichier de FineWeb-Edu. Le carnet est
prêt, avec reprise automatique. Je ne l'ai pas encore lancé : pas de chiffre GPU ici.

## La suite

Tout est rejoué sur un clone neuf, et chaque module s'ouvre avec la clé gagnée au précédent. Prochain
épisode : de GPT-2 aux architectures récentes, Llama 3, Qwen3 et les mélanges d'experts.
