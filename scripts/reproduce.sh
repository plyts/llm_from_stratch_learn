#!/usr/bin/env bash
# Reproduit depuis un clone neuf tous les résultats CPU du dépôt.
# Usage : bash scripts/reproduce.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PORTE_MASQUER=1   # ne jamais afficher de syllabe
echo "== 1. Environnement Python figé (uv.lock)"
uv sync --locked
echo "== 2. Vérification de l'environnement"
uv run python scripts/check_env.py
echo "== 3. Lint"
uv run ruff check .
uv run ruff format --check .
echo "== 3b. Poids publiés de GPT-2 124M (548 Mo), SmolLM2-135M (271 Mo), Qwen3-0.6B (1,5 Go), biais de routage de DeepSeek-V3 (61 Ko), OLMo-2-0425-1B (5,9 Go), extraits de gpt-oss-20b (0,99 Go), de GLM-4.5-Air et de Kimi K2 (1,35 Go), Qwen3.5-0.8B et en-têtes de Qwen3-Next-80B (1,77 Go) et jeu SMS (478 Ko), SHA-256 vérifiés ; rien si déjà présents"
uv run python scripts/telecharger_gpt2.py
uv run python scripts/telecharger_smollm2.py
uv run python scripts/telecharger_qwen3.py
uv run python scripts/telecharger_deepseek_biais.py
uv run python scripts/telecharger_olmo2.py
uv run python scripts/telecharger_gptoss.py
uv run python scripts/telecharger_glm_kimi.py
uv run python scripts/telecharger_qwen35.py
uv run python scripts/telecharger_sms.py
echo "== 3c. Crates Rust de Cargo.lock (les tests Python compilent porte-rs hors ligne)"
(cd rust && cargo fetch --locked)
echo "== 4. Tests Python (CPU)"
uv run pytest -q
echo "== 4b. Page blanche sur la référence"
IMPL=python/portelib/solutions/i1.py uv run pytest exercises/I-1 -q
uv run python porte.py test I-2 --fichier python/install/i2_pytorch.py
uv run python porte.py test I-3 --fichier python/install/i3_micrograd.py
uv run python porte.py test S1-1 --fichier python/s1/s1_1_bpe.py
uv run python porte.py test S1-2 --fichier python/s1/s1_2_data.py
uv run python porte.py test S1-3 --fichier python/s1/s1_3_embeddings.py
uv run python porte.py test S1-4 --fichier python/s1/s1_4_attention.py
uv run python porte.py test S1-5 --fichier python/s1/s1_5_block.py
uv run python porte.py test S1-6 --fichier python/s1/s1_6_gpt.py
uv run python porte.py test S2-1 --fichier python/s2/s2_1_pretrain.py
uv run python porte.py test S2-2 --fichier python/s2/s2_2_decoding.py
uv run python porte.py test S2-3 --fichier python/s2/s2_3_weights.py
uv run python porte.py test S2-4 --fichier python/s2/s2_4_classify.py
uv run python porte.py test S2-5 --fichier python/s2/s2_5_instructions.py
uv run python porte.py test S2-6 --fichier python/s2/s2_6_distant.py
uv run python porte.py test S3-1 --fichier python/s3/s3_1_llama.py
uv run python porte.py test S3-2 --fichier python/s3/s3_2_qwen3.py
uv run python porte.py test S3-3 --fichier python/s3/s3_3_deepseek.py
uv run python porte.py test S3-4 --fichier python/s3/s3_4_olmo.py
uv run python porte.py test S3-5 --fichier python/s3/s3_5_mistral_gemma3.py
uv run python porte.py test S3-6 --fichier python/s3/s3_6_gpt_oss.py
uv run python porte.py test S3-7 --fichier python/s3/s3_7_glm_kimi.py
uv run python porte.py test S3-8 --fichier python/s3/s3_8_hybride.py
uv run python porte.py test S4a-1 --fichier rust/s4a-1-debutant/src
uv run python porte.py test S4a-2 --fichier rust/s4a-2-tenseur/src
uv run python porte.py test S4a-3 --fichier rust/s4a-3-autograd/src
uv run python porte.py test S4a-4 --fichier rust/s4a-4-gpt2/src
uv run python porte.py test S4b-1 --fichier rust/s4b-1-candle/src
uv run python porte.py test S4b-2 --fichier rust/s4b-2-modeles/src
uv run python python/s2/s2_2_vocab_corpus.py
uv run python python/s2/s2_3_memoire.py
uv run python scripts/mutants_s2_3.py
uv run python scripts/mutants_s2_4.py
uv run python scripts/mutants_s2_5.py
uv run python scripts/mutants_s2_6.py
uv run python scripts/mutants_s3_1.py
uv run python scripts/mutants_s3_2.py
uv run python scripts/mutants_s3_3.py
uv run python scripts/mutants_s3_4.py
uv run python scripts/mutants_s3_5.py
uv run python scripts/mutants_s3_6.py
uv run python scripts/mutants_s3_7.py
uv run python scripts/mutants_s3_8.py
uv run python scripts/mutants_s4a_1.py
uv run python scripts/mutants_s4a_2.py
uv run python scripts/mutants_s4a_3.py
uv run python scripts/mutants_s4a_4.py
uv run python scripts/mutants_s4b_1.py
uv run python scripts/mutants_s4b_2.py
uv run python scripts/mutants_porte_rs.py
uv run python python/s2/s2_6_distant.py carnet --check
uv run python scripts/build_guides_data.py --check
echo "== 4c. Tenseurs dorés : régénération identique"
uv run python golden/generate.py --check
echo "== 5. Tenseurs dorés : sommes de contrôle"
uv run python golden/verify.py
echo "== 6. Portes : ouverture avec les solutions de référence"
uv run python porte.py ci-verify --scan
echo "== 7. Rust"
(cd rust && cargo fmt --all -- --check && cargo clippy --all-targets --locked -- -D warnings && cargo test --locked -q)
if command -v node >/dev/null 2>&1; then
  echo "== 8. Interface (guides publics + scellés déchiffrés en mémoire)"
  uv run python scripts/ui_prepare.py
  (cd tests/ui && npm ci --no-audit --no-fund >/dev/null && GUIDES_DIR=build/ui/guides node run-ui-tests.mjs)
fi
echo "== REPRODUCTION OK"
