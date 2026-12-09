<!-- Fil X — fin du scénario Installation. Préparé par l'IA, publié par l'élève (ou non).
     Chaque message ≤ 280 caractères (vérifié par scripts/check_publications.py).
     Captures suggérées : CAP-I-005 (expériences micrograd), CAP-TEST-INSTALL (rejeu complet).
     Relis-les avant de publier : aucune clé, aucun chemin personnel. -->

1/7
Je construis un LLM de zéro, avec GPT-2 comme fil conducteur, puis je le réécrirai en Rust. Premier scénario terminé : l'installation. Pas encore de Transformer, juste des fondations qui tiennent. 🧵

2/7
Étape 1 : un environnement figé. Python 3.12, PyTorch 2.15, Rust 1.97, tout verrouillé (uv.lock, rust-toolchain.toml). Un script vérifie la machine. Sur ma RTX 3050 de 6 Go, entraîner en float32 avec AdamW coûte 16 octets par paramètre.

3/7
Étape 2 : remise à niveau PyTorch par les pièges. Une prédiction (3,) moins une cible (3, 1) donne (3, 3) sans erreur : la MSE vaut 1,33 au lieu de 0. Un softmax naïf sur des logits de 1000 donne nan.

4/7
Étape 3 : réécrire un moteur autograd scalaire, sur l'idée de micrograd d'@karpathy. Un nœud connaît ses parents et sa dérivée locale ; backward parcourt le graphe à l'envers. Écart avec la dérivée numérique : 1,7e-11.

5/7
Le bug le plus instructif : écrire = au lieu de += dans la règle de l'addition. Pour c = a + a, on obtient dc/da = 1 au lieu de 2. Sur a·b + a, le même bug passe inaperçu. Un seul test ne suffit pas.

6/7
Et la limite : 40 points et 337 paramètres font 27 458 nœuds Python. D'où les tenseurs : un seul nœud pour une matrice entière.

7/7
Tout est testé avant d'être codé, rejoué sur un clone neuf, et chaque module s'ouvre avec la clé du précédent. Prochaine étape : la tokenisation BPE, faite main.
