<!-- Fil X — fin du scénario S3 Approfondissement. Préparé par l'IA, publié par l'élève (ou non).
     Chaque message ≤ 280 caractères (vérifié par scripts/check_publications.py).
     Captures suggérées : CAP-S3-011 (MLA et routeur), CAP-S3-031 (Qwen3.5 contre transformers).
     Relis-les avant de publier : aucune clé, aucun chemin personnel. -->

1/8
Quatrième étape de mon LLM de zéro : de GPT-2 aux modèles de 2025. Llama 3, Qwen3, DeepSeek-V3, OLMo, Mistral, Gemma 3, GPT-OSS, GLM-4.5, Kimi K2, Qwen3-Next. Chaque modèle comparé aux logits de transformers. 🧵

2/8
De GPT-2 à Llama 3 : RMSNorm, RoPE, SwiGLU, GQA. Sur SmolLM2-135M, écart max 0 avec transformers. Avec cache KV et 200 jetons de préfixe : 26,6 jetons/s contre 3,6 sans, sorties identiques.

3/8
DeepSeek-V3 : la MLA garde 576 nombres par jeton et par bloc au lieu de 40 960, soit 71 fois moins de cache. Le biais du routeur choisit les experts mais ne pèse jamais leur sortie.

4/8
Mistral 7B : un anneau de 4 095 cases par couche. À 32 768 jetons, le cache passe de 4,00 Gio à 0,50 Gio. Lire d'abord, écrire ensuite : sinon la position courante écrase la plus ancienne avant qu'on la lise.

5/8
GPT-OSS : un « puits » appris par tête, une colonne de plus dans le softmax, jetée ensuite. La tête peut ne regarder aucun jeton. Experts de gpt-oss-20b : 35,60 Gio en bfloat16, 9,46 Gio en MXFP4.

6/8
Kimi K2 lu comme un diff de DeepSeek-V3 : 20 clés du config.json changent. Plus d'un billion de paramètres, 3,1 % actifs par jeton. Je ne l'ai jamais exécuté : comptes et en-têtes de fichiers seulement.

7/8
Qwen3-Next : 3 blocs Gated DeltaNet pour 1 bloc d'attention. Sur le vrai Qwen3.5-0.8B, écart relatif 6,19e-07 avec transformers, génération identique. À 262 144 jetons : cache de 3 081,6 Mio au lieu de 12 288.

8/8
273 bugs volontaires écrits sur les huit modules, tous détectés par les tests. Tout est rejoué sur un clone neuf. Prochaine étape : réécrire un petit GPT-2 en Rust.
