#!/usr/bin/env bash
# Remet le dépôt à zéro : caches et sorties générées. Ne touche ni au code ni aux résultats commités.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf .pytest_cache .ruff_cache build rust/target
find . -name "__pycache__" -type d -prune -exec rm -rf {} +
echo "reset : caches supprimés"
