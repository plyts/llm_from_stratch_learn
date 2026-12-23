"""Plan du parcours (source unique pour le guide HTML et le tableau de bord).

Chaque module est ouvert par la clé de la porte du module précédent ; chaque
scénario se termine par un examen dont la clé ouvre le scénario suivant.
"""

from __future__ import annotations

SCENARIOS = [
    (
        "install",
        "Installation",
        "#64748B",
        [
            ("I-1", "Environnement"),
            ("I-2", "Remise à niveau PyTorch"),
            ("I-3", "micrograd"),
            ("I-EXAM", "Examen Installation"),
        ],
    ),
    (
        "s1",
        "S1 Fondamentaux",
        "#2563EB",
        [
            ("S1-1", "Tokenisation (BPE fait main)"),
            ("S1-2", "Données : fenêtre glissante"),
            ("S1-3", "Embeddings tokens + positions"),
            ("S1-4", "Attention"),
            ("S1-5", "Bloc Transformer"),
            ("S1-6", "GPT-2 124M complet"),
            ("S1-EXAM", "Examen S1"),
        ],
    ),
    (
        "s2",
        "S2 Construction",
        "#EAB308",
        [
            ("S2-1", "Perte, perplexité, pré-entraînement"),
            ("S2-2", "Décodage : température, top-k, top-p"),
            ("S2-3", "Poids OpenAI GPT-2"),
            ("S2-4", "Fine-tuning de classification"),
            ("S2-5", "Fine-tuning d'instructions"),
            ("S2-6", "Option : reproduction GPT-2 (Colab/Kaggle)"),
            ("S2-EXAM", "Examen S2"),
        ],
    ),
    (
        "s3",
        "S3 Approfondissement",
        "#16A34A",
        [
            ("S3-1", "GPT-2 → Llama 3"),
            ("S3-2", "Qwen3"),
            ("S3-3", "MoE type DeepSeek V3"),
            ("S3-4", "OLMo 2 → OLMo 3"),
            ("S3-5", "Mistral et Gemma 3"),
            ("S3-6", "GPT-OSS"),
            ("S3-7", "GLM-4.5 et Kimi K2"),
            ("S3-8", "Qwen3-Next et hybrides"),
            ("S3-EXAM", "Examen S3"),
        ],
    ),
    (
        "s4",
        "S4 Rust",
        "#EA580C",
        [
            ("S4a-1", "Rust pour débutant"),
            ("S4a-2", "Tenseur fait main"),
            ("S4a-3", "Autograd fait main"),
            ("S4a-4", "Petit GPT-2 CPU en Rust"),
            ("S4a-EXAM", "Examen S4a"),
            ("S4b-1", "candle : CPU puis CUDA"),
            ("S4b-2", "GPT-2, Llama 3, Qwen3, MoE en candle"),
            ("S4-EXAM", "Examen S4"),
        ],
    ),
    (
        "s5",
        "S5 Maîtrise",
        "#7C3AED",
        [
            ("S5-1", "SFT complet"),
            ("S5-2", "LoRA puis QLoRA"),
            ("S5-3", "DPO"),
            ("S5-4", "GRPO"),
            ("S5-5", "Model merging"),
            ("S5-6", "Évaluation"),
            ("S5-EXAM", "Examen final"),
        ],
    ),
]

# Modules dont le guide existe (mis à jour à chaque livraison).
PRODUITS = {
    "I-1": "I-1.html",
    "I-2": "I-2.html",
    "I-3": "I-3.html",
    "I-EXAM": "I-EXAM.html",
    "S1-1": "S1-1.html",
    "S1-2": "S1-2.html",
    "S1-3": "S1-3.html",
    "S1-4": "S1-4.html",
    "S1-5": "S1-5.html",
    "S1-6": "S1-6.html",
    "S1-EXAM": "S1-EXAM.html",
    "S2-1": "S2-1.html",
    "S2-2": "S2-2.html",
    "S2-3": "S2-3.html",
    "S2-4": "S2-4.html",
    "S2-5": "S2-5.html",
    "S2-6": "S2-6.html",
    "S2-EXAM": "S2-EXAM.html",
    "S3-1": "S3-1.html",
    "S3-2": "S3-2.html",
    "S3-3": "S3-3.html",
    "S3-4": "S3-4.html",
    "S3-5": "S3-5.html",
    "S3-6": "S3-6.html",
    "S3-7": "S3-7.html",
    "S3-8": "S3-8.html",
    "S3-EXAM": "S3-EXAM.html",
    "S4a-1": "S4a-1.html",
    "S4a-2": "S4a-2.html",
    "S4a-3": "S4a-3.html",
    "S4a-4": "S4a-4.html",
    "S4a-EXAM": "S4a-EXAM.html",
    "S4b-1": "S4b-1.html",
    "S4b-2": "S4b-2.html",
    "S4-EXAM": "S4-EXAM.html",
}


def flat() -> list[dict]:
    out, prev = [], None
    for sc_id, _titre, couleur, mods in SCENARIOS:
        for mid, mtitre in mods:
            out.append(
                {
                    "id": mid,
                    "titre": mtitre,
                    "scenario": sc_id,
                    "couleur": couleur,
                    "ouvert_par": prev,
                }
            )
            prev = mid
    return out


def as_js_data() -> list[dict]:
    by_sc = []
    flat_mods = {m["id"]: m for m in flat()}
    for sc_id, titre, couleur, mods in SCENARIOS:
        by_sc.append(
            {
                "id": sc_id,
                "titre": titre,
                "couleur": couleur,
                "modules": [
                    {
                        "id": mid,
                        "titre": mt,
                        "ouvert_par": flat_mods[mid]["ouvert_par"],
                        "produit": mid in PRODUITS,
                        "fichier": PRODUITS.get(mid),
                    }
                    for mid, mt in mods
                ],
            }
        )
    return by_sc
