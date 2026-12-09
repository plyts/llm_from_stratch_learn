# Crédits

Chaque emprunt de code ou d'idée précise est listé ici : auteur, lien, licence, date de vérification.
Les explications et schémas du dépôt sont originaux ; aucun texte ni figure du livre
*Build a Large Language Model (From Scratch)* (Manning) n'est repris ou paraphrasé.

| Source | Auteur | Lien | Licence | Vérifiée le | Usage dans le dépôt |
|---|---|---|---|---|---|
| LLMs-from-scratch | Sebastian Raschka | https://github.com/rasbt/LLMs-from-scratch | Apache-2.0 (code) — d'après le cahier des charges, à revérifier au premier emprunt | 2026-12-09 (cahier des charges) | Fil conducteur S1–S3. Aucun code repris à ce jour. |
| nanoGPT, minbpe, micrograd, llm.c | Andrej Karpathy | https://github.com/karpathy | MIT — d'après le cahier des charges, à revérifier au premier emprunt | 2026-12-09 (cahier des charges) | I-3 : idée de micrograd (nœud scalaire + parcours topologique inverse), code réécrit (`python/install/i3_micrograd.py`). S1-1 : idée de minbpe (BPE sur octets, découpage regex, fusions GPT-2 retrouvées depuis les rangs tiktoken), code réécrit (`python/s1/s1_1_bpe.py`). Crédit en tête de chaque fichier ; aucun fichier copié. |
| candle | Hugging Face | https://github.com/huggingface/candle | MIT ou Apache-2.0 | à vérifier en S4b | S4b |
| tiktoken (encodage « gpt2 ») | OpenAI | https://github.com/openai/tiktoken | MIT | 2026-12-09 (paquet installé) | Référence de S1-1 : rangs GPT-2, tenseur doré `golden/S1-1` |
| PyTorch 2.15.0 | PyTorch Foundation | https://pytorch.org | BSD-3-Clause | 2026-12-09 (index de paquets) | Dépendance |

Règles : pour du code Apache-2.0 repris, conserver les avis de copyright et de licence et signaler
les modifications en tête de fichier. Pour du code MIT, conserver l'avis de copyright.
