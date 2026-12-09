# Crédits

Chaque emprunt de code ou d'idée précise est listé ici : auteur, lien, licence, date de vérification.
Les explications et schémas du dépôt sont originaux ; aucun texte ni figure du livre
*Build a Large Language Model (From Scratch)* (Manning) n'est repris ou paraphrasé.

| Source | Auteur | Lien | Licence | Vérifiée le | Usage dans le dépôt |
|---|---|---|---|---|---|
| LLMs-from-scratch | Sebastian Raschka | https://github.com/rasbt/LLMs-from-scratch | Apache-2.0 (code) — d'après le cahier des charges, à revérifier au premier emprunt | 2026-12-09 (cahier des charges) | Fil conducteur S1–S3. Aucun code repris à ce jour. |
| nanoGPT, minbpe, micrograd, llm.c | Andrej Karpathy | https://github.com/karpathy | MIT — d'après le cahier des charges, à revérifier au premier emprunt | 2026-12-09 (cahier des charges) | I-3 : idée de micrograd (nœud scalaire + parcours topologique inverse), code réécrit (`python/install/i3_micrograd.py`). S1-1 : idée de minbpe (BPE sur octets, découpage regex, fusions GPT-2 retrouvées depuis les rangs tiktoken), code réécrit (`python/s1/s1_1_bpe.py`). S1-6 : lecture « N = 2L » de l'init réduite des projections résiduelles, comme dans nanoGPT ; code réécrit (`python/s1/s1_6_gpt.py`). S2-1 : forme du planning du taux d'apprentissage (échauffement linéaire puis cosinus jusqu'à un plancher), comme dans nanoGPT ; code réécrit (`python/s2/s2_1_pretrain.py`). Crédit en tête de chaque fichier ; aucun fichier copié. |
| candle | Hugging Face | https://github.com/huggingface/candle | MIT ou Apache-2.0 | à vérifier en S4b | S4b |
| GPT-2 : papier et noms des poids | OpenAI (Radford et al., 2019) | https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf ; https://github.com/openai/gpt-2 | papier cité ; licence du code à vérifier avant tout emprunt | 2026-12-09 | S1-5, S1-6 : architecture (LayerNorm à l'entrée des sous-couches, LayerNorm finale, init réduite des couches résiduelles), noms des sous-modules (wte, wpe, h, ln_f…). Aucun code copié. |
| Poids publiés de GPT-2 124M (safetensors) | OpenAI (2019), conversion Hugging Face | https://huggingface.co/openai-community/gpt2 (révision 607a30d783dfa663caf39e06633721c8d4cfcd7e) | MIT d'après la fiche du modèle (en-tête « license: mit » lu le 2026-12-09) | 2026-12-09 | S2-3 : poids téléchargés par `scripts/telecharger_gpt2.py` (SHA-256 vérifié), jamais versionnés dans le dépôt (`data/weights/` ignoré). Conversion Conv1D -> nn.Linear écrite ici. |
| transformers | Hugging Face | https://github.com/huggingface/transformers | Apache-2.0 (métadonnées du paquet installé) | 2026-12-09 | S2-3 : dépendance de dev, oracle indépendant dans les tests et les expériences (comparaison des logits). Aucun code copié. |
| SMS Spam Collection v.1 | Tiago A. Almeida, José María Gómez Hidalgo (2011), UCI Machine Learning Repository | https://archive.ics.uci.edu/dataset/228/sms+spam+collection (DOI 10.24432/C5CC84) | CC BY 4.0 (page UCI lue le 2026-12-09) | 2026-12-09 | S2-4 : jeu téléchargé par `scripts/telecharger_sms.py` (SHA-256 du fichier de données vérifié), jamais versionné (`data/sms/` ignoré). Aucun SMS du jeu n'est reproduit dans les guides ; les messages d'exemple sont écrits pour l'occasion. |
| tiktoken (encodage « gpt2 ») | OpenAI | https://github.com/openai/tiktoken | MIT | 2026-12-09 (paquet installé) | Référence de S1-1 : rangs GPT-2, tenseur doré `golden/S1-1` |
| PyTorch 2.15.0 | PyTorch Foundation | https://pytorch.org | BSD-3-Clause | 2026-12-09 (index de paquets) | Dépendance |

Règles : pour du code Apache-2.0 repris, conserver les avis de copyright et de licence et signaler
les modifications en tête de fichier. Pour du code MIT, conserver l'avis de copyright.
