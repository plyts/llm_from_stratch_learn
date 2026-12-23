/* Fichier généré par scripts/build_guides_data.py — ne pas éditer. */
window.PARCOURS = [
 {
  "id": "install",
  "titre": "Installation",
  "couleur": "#64748B",
  "modules": [
   {
    "id": "I-1",
    "titre": "Environnement",
    "ouvert_par": null,
    "produit": true,
    "fichier": "I-1.html"
   },
   {
    "id": "I-2",
    "titre": "Remise à niveau PyTorch",
    "ouvert_par": "I-1",
    "produit": true,
    "fichier": "I-2.html"
   },
   {
    "id": "I-3",
    "titre": "micrograd",
    "ouvert_par": "I-2",
    "produit": true,
    "fichier": "I-3.html"
   },
   {
    "id": "I-EXAM",
    "titre": "Examen Installation",
    "ouvert_par": "I-3",
    "produit": true,
    "fichier": "I-EXAM.html"
   }
  ]
 },
 {
  "id": "s1",
  "titre": "S1 Fondamentaux",
  "couleur": "#2563EB",
  "modules": [
   {
    "id": "S1-1",
    "titre": "Tokenisation (BPE fait main)",
    "ouvert_par": "I-EXAM",
    "produit": true,
    "fichier": "S1-1.html"
   },
   {
    "id": "S1-2",
    "titre": "Données : fenêtre glissante",
    "ouvert_par": "S1-1",
    "produit": true,
    "fichier": "S1-2.html"
   },
   {
    "id": "S1-3",
    "titre": "Embeddings tokens + positions",
    "ouvert_par": "S1-2",
    "produit": true,
    "fichier": "S1-3.html"
   },
   {
    "id": "S1-4",
    "titre": "Attention",
    "ouvert_par": "S1-3",
    "produit": true,
    "fichier": "S1-4.html"
   },
   {
    "id": "S1-5",
    "titre": "Bloc Transformer",
    "ouvert_par": "S1-4",
    "produit": true,
    "fichier": "S1-5.html"
   },
   {
    "id": "S1-6",
    "titre": "GPT-2 124M complet",
    "ouvert_par": "S1-5",
    "produit": true,
    "fichier": "S1-6.html"
   },
   {
    "id": "S1-EXAM",
    "titre": "Examen S1",
    "ouvert_par": "S1-6",
    "produit": true,
    "fichier": "S1-EXAM.html"
   }
  ]
 },
 {
  "id": "s2",
  "titre": "S2 Construction",
  "couleur": "#EAB308",
  "modules": [
   {
    "id": "S2-1",
    "titre": "Perte, perplexité, pré-entraînement",
    "ouvert_par": "S1-EXAM",
    "produit": true,
    "fichier": "S2-1.html"
   },
   {
    "id": "S2-2",
    "titre": "Décodage : température, top-k, top-p",
    "ouvert_par": "S2-1",
    "produit": true,
    "fichier": "S2-2.html"
   },
   {
    "id": "S2-3",
    "titre": "Poids OpenAI GPT-2",
    "ouvert_par": "S2-2",
    "produit": true,
    "fichier": "S2-3.html"
   },
   {
    "id": "S2-4",
    "titre": "Fine-tuning de classification",
    "ouvert_par": "S2-3",
    "produit": true,
    "fichier": "S2-4.html"
   },
   {
    "id": "S2-5",
    "titre": "Fine-tuning d'instructions",
    "ouvert_par": "S2-4",
    "produit": true,
    "fichier": "S2-5.html"
   },
   {
    "id": "S2-6",
    "titre": "Option : reproduction GPT-2 (Colab/Kaggle)",
    "ouvert_par": "S2-5",
    "produit": true,
    "fichier": "S2-6.html"
   },
   {
    "id": "S2-EXAM",
    "titre": "Examen S2",
    "ouvert_par": "S2-6",
    "produit": true,
    "fichier": "S2-EXAM.html"
   }
  ]
 },
 {
  "id": "s3",
  "titre": "S3 Approfondissement",
  "couleur": "#16A34A",
  "modules": [
   {
    "id": "S3-1",
    "titre": "GPT-2 → Llama 3",
    "ouvert_par": "S2-EXAM",
    "produit": true,
    "fichier": "S3-1.html"
   },
   {
    "id": "S3-2",
    "titre": "Qwen3",
    "ouvert_par": "S3-1",
    "produit": true,
    "fichier": "S3-2.html"
   },
   {
    "id": "S3-3",
    "titre": "MoE type DeepSeek V3",
    "ouvert_par": "S3-2",
    "produit": true,
    "fichier": "S3-3.html"
   },
   {
    "id": "S3-4",
    "titre": "OLMo 2 → OLMo 3",
    "ouvert_par": "S3-3",
    "produit": true,
    "fichier": "S3-4.html"
   },
   {
    "id": "S3-5",
    "titre": "Mistral et Gemma 3",
    "ouvert_par": "S3-4",
    "produit": true,
    "fichier": "S3-5.html"
   },
   {
    "id": "S3-6",
    "titre": "GPT-OSS",
    "ouvert_par": "S3-5",
    "produit": true,
    "fichier": "S3-6.html"
   },
   {
    "id": "S3-7",
    "titre": "GLM-4.5 et Kimi K2",
    "ouvert_par": "S3-6",
    "produit": true,
    "fichier": "S3-7.html"
   },
   {
    "id": "S3-8",
    "titre": "Qwen3-Next et hybrides",
    "ouvert_par": "S3-7",
    "produit": true,
    "fichier": "S3-8.html"
   },
   {
    "id": "S3-EXAM",
    "titre": "Examen S3",
    "ouvert_par": "S3-8",
    "produit": true,
    "fichier": "S3-EXAM.html"
   }
  ]
 },
 {
  "id": "s4",
  "titre": "S4 Rust",
  "couleur": "#EA580C",
  "modules": [
   {
    "id": "S4a-1",
    "titre": "Rust pour débutant",
    "ouvert_par": "S3-EXAM",
    "produit": true,
    "fichier": "S4a-1.html"
   },
   {
    "id": "S4a-2",
    "titre": "Tenseur fait main",
    "ouvert_par": "S4a-1",
    "produit": true,
    "fichier": "S4a-2.html"
   },
   {
    "id": "S4a-3",
    "titre": "Autograd fait main",
    "ouvert_par": "S4a-2",
    "produit": true,
    "fichier": "S4a-3.html"
   },
   {
    "id": "S4a-4",
    "titre": "Petit GPT-2 CPU en Rust",
    "ouvert_par": "S4a-3",
    "produit": true,
    "fichier": "S4a-4.html"
   },
   {
    "id": "S4a-EXAM",
    "titre": "Examen S4a",
    "ouvert_par": "S4a-4",
    "produit": true,
    "fichier": "S4a-EXAM.html"
   },
   {
    "id": "S4b-1",
    "titre": "candle : CPU puis CUDA",
    "ouvert_par": "S4a-EXAM",
    "produit": true,
    "fichier": "S4b-1.html"
   },
   {
    "id": "S4b-2",
    "titre": "GPT-2, Llama 3, Qwen3, MoE en candle",
    "ouvert_par": "S4b-1",
    "produit": true,
    "fichier": "S4b-2.html"
   },
   {
    "id": "S4-EXAM",
    "titre": "Examen S4",
    "ouvert_par": "S4b-2",
    "produit": true,
    "fichier": "S4-EXAM.html"
   }
  ]
 },
 {
  "id": "s5",
  "titre": "S5 Maîtrise",
  "couleur": "#7C3AED",
  "modules": [
   {
    "id": "S5-1",
    "titre": "SFT complet",
    "ouvert_par": "S4-EXAM",
    "produit": false,
    "fichier": null
   },
   {
    "id": "S5-2",
    "titre": "LoRA puis QLoRA",
    "ouvert_par": "S5-1",
    "produit": false,
    "fichier": null
   },
   {
    "id": "S5-3",
    "titre": "DPO",
    "ouvert_par": "S5-2",
    "produit": false,
    "fichier": null
   },
   {
    "id": "S5-4",
    "titre": "GRPO",
    "ouvert_par": "S5-3",
    "produit": false,
    "fichier": null
   },
   {
    "id": "S5-5",
    "titre": "Model merging",
    "ouvert_par": "S5-4",
    "produit": false,
    "fichier": null
   },
   {
    "id": "S5-6",
    "titre": "Évaluation",
    "ouvert_par": "S5-5",
    "produit": false,
    "fichier": null
   },
   {
    "id": "S5-EXAM",
    "titre": "Examen final",
    "ouvert_par": "S5-6",
    "produit": false,
    "fichier": null
   }
  ]
 }
];
