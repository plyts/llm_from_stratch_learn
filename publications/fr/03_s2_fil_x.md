<!-- Fil X — fin du scénario S2 Construction. Préparé par l'IA, publié par l'élève (ou non).
     Chaque message ≤ 280 caractères (vérifié par scripts/check_publications.py).
     Captures suggérées : CAP-S2-010 (poids publiés), CAP-S2-028 (reprise bit à bit).
     Relis-les avant de publier : aucune clé, aucun chemin personnel. -->

1/8
Troisième étape de mon LLM de zéro : mon GPT-2 écrit à la main apprend, parle, puis travaille. Pré-entraînement, décodage, poids d'OpenAI, deux fine-tunings, et un entraînement qui survit aux coupures. 🧵

2/8
La perte : écrite naïvement en float32, l'entropie croisée donne nan dès exp(89). Il faut retirer le max avant l'exponentielle. Sur 72 096 tokens et CPU : train 10,595 -> 2,360, val 10,532 -> 3,732.

3/8
Décodage : en glouton, 46,4 % de 4-grammes répétés et une seule suite pour 5 graines. Avec top-p = 0,9 : 3,7 %. Top-p regarde la masse cumulée AVANT chaque token : le plus probable est toujours gardé.

4/8
Poids d'OpenAI : Conv1D transposées, masques rangés comme des paramètres, tête liée. Mes logits collent à transformers à 3,8e-7. Oublier de transposer c_proj ne plante pas (matrice carrée) : la perte passe de 4,834 à 8,586.

5/8
Classer des SMS : F1 0,9407 sur 1 035 messages de test. Mais lire la dernière position du lot au lieu du dernier token réel fait tomber le F1 à 0,4425. Le remplissage à droite ne pardonne pas.

6/8
Suivre une consigne : prompt masqué à -100. Réponses justes : 0 sur 160 pour GPT-2 de base, 68 sur 160 après fine-tuning. Sur une consigne jamais vue : 0. Le modèle répond ce qu'il a appris, pas ce qu'on demande.

7/8
Entraîner sans rien perdre : coupure au pas 28, reprise au pas 20, trajectoire identique bit à bit. Sans l'état des générateurs aléatoires, elle diverge dès le pas 21. La reproduction GPU est prête, pas encore lancée.

8/8
Tout est rejoué sur un clone neuf et chaque module s'ouvre avec la clé du précédent. Prochaine étape : de GPT-2 à Llama 3, Qwen3 et les mélanges d'experts.
