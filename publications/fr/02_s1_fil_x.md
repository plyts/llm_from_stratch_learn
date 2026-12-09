<!-- Fil X — fin du scénario S1 Fondamentaux. Préparé par l'IA, publié par l'élève (ou non).
     Chaque message ≤ 280 caractères (vérifié par scripts/check_publications.py).
     Captures suggérées : CAP-S1-011 (attention), CAP-S1-017 (GPT-2 non entraîné).
     Relis-les avant de publier : aucune clé, aucun chemin personnel. -->

1/8
Deuxième étape de mon LLM de zéro : GPT-2 124M écrit à la main, du texte brut jusqu'aux logits. Six modules, chacun testé avant d'être codé. Il ne sait encore rien dire, et c'est mesuré. 🧵

2/8
Tokenisation : un BPE sur octets écrit à la main, puis les 50 000 fusions de GPT-2 retrouvées depuis les rangs de tiktoken. Mêmes identifiants que tiktoken sur 160 636 octets. Piège : 'hello' et ' hello' sont deux tokens différents.

3/8
Données : une fenêtre de L + 1 tokens donne une paire (x, y), y décalé d'un cran. Couper train/val au hasard par fenêtre : 100 % des positions de validation déjà vues à l'entraînement. Il faut couper par position.

4/8
Embeddings : un lookup, c'est one_hot @ W sans le one-hot. Même résultat, 0,27 ms contre 336 ms. Et sans positions, « Le chat mange la souris » et sa version à l'envers donnent les mêmes vecteurs, juste dans un autre ordre.

5/8
Attention : diviser les scores par sqrt(hd) n'est pas décoratif. Avec hd = 256 et sans division, le poids maximal moyen monte à 0,921 : la softmax sature. Avec, 0,246. Mon attention écrite à la main colle à PyTorch à 6e-07.

6/8
Bloc : LayerNorm, GELU et résidus à la main. Sans résidus, le gradient à l'entrée est 17 à 41 fois plus petit dès l'initialisation. Le MLP porte deux tiers des paramètres d'un bloc.

7/8
GPT-2 complet : 124 439 808 paramètres, comptés sur le module. Non entraîné, sa perte vaut 10,93 pour ln(50 257) = 10,82, et après « Hello, I am » il répète dix fois le même token. Normal : il n'a rien appris.

8/8
Tout est rejoué sur un clone neuf et chaque module s'ouvre avec la clé du précédent. Prochaine étape : l'entraîner. Perte, perplexité, puis les poids publiés par OpenAI.
