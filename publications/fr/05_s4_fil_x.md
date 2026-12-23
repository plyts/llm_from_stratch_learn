<!-- Fil X — fin du scénario S4 Rust. Préparé par l'IA, publié par l'élève (ou non).
     Chaque message ≤ 280 caractères (vérifié par scripts/check_publications.py).
     Captures suggérées : CAP-S4A-018 (GPT-2 en Rust contre PyTorch), CAP-S4B-011 (S4a-4 contre candle).
     Relis-les avant de publier : aucune clé, aucun chemin personnel. -->

1/8
Cinquième étape de mon LLM de zéro : tout réécrire en Rust. D'abord à la main, sans aucune dépendance : un tenseur, un autograd, un GPT-2. Puis avec candle : GPT-2, Llama 3, Qwen3 et un MoE. Mêmes tests à chaque fois. 🧵

2/8
Premier refus du compilateur : passer un Vec à une fonction le déplace, le relire ensuite donne E0382. En f32, le softmax naïf de [1000, 1001, 1002] rend [NaN, NaN, NaN] ; en soustrayant le max, il rend les bonnes valeurs.

3/8
Un tenseur, c'est un stockage, une forme, des strides et un décalage. Transposer une matrice 1024 × 1024 : 0,0001 ms, rien n'est copié. La rendre contiguë : 5,1 ms.

4/8
Mon autograd fait main, en f32, contre PyTorch en float64 : écart relatif max de 1,19e-7 sur les gradients dorés. Le bug le plus sournois : un = au lieu d'un += quand un nœud sert deux fois.

5/8
Mon GPT-2 124M en Rust lit le fichier safetensors sans bibliothèque. Logits à 2,5e-6 près en relatif du modèle PyTorch, mêmes tokens sur trois invites. Avec cache KV : 8,8 tokens/s sur un CPU partagé.

6/8
Puis candle. Produit 1024 × 1024 en f32 : 6,5 ms, contre 201 ms pour ma meilleure boucle et 9 905 ms pour mon tenseur fait main. Même résultat bit à bit que ma boucle.

7/8
GPT-2 124M, SmolLM2-135M et Qwen3-0.6B en candle : mêmes 12 tokens que PyTorch et transformers. Invite de 32 tokens sur GPT-2 : 1 966 ms avec mon code fait main, 161 ms avec candle.

8/8
283 bugs volontaires écrits sur les six modules, tous détectés par les tests. Tout a tourné sur CPU : les tests sur GPU restent à faire sur ma RTX 3050. Prochaine étape : le post-entraînement (SFT, LoRA, DPO, GRPO).
