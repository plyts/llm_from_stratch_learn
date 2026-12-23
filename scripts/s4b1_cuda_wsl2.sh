#!/usr/bin/env bash
# S4b-1 : candle avec CUDA sous WSL2 (repli si Windows natif échoue). EXÉCUTÉ PAR L'UTILISATEUR.
# L'IA n'a ni GPU NVIDIA ni nvcc : elle n'a jamais lancé ce script.
#
# Prérequis (une fois) :
#   1. côté Windows : pilote NVIDIA récent ; il expose le GPU à WSL2 (ne pas installer de pilote
#      Linux dans WSL2) ; `nvidia-smi` doit répondre dans le terminal Ubuntu ;
#   2. dans Ubuntu (WSL2) : le CUDA Toolkit pour WSL (paquet « cuda-toolkit » du dépôt NVIDIA
#      wsl-ubuntu, sans pilote), une version reconnue par cudarc 0.19.10 (de 11.4 à 13.4) ;
#      build-essential ; rustup (la version vient de rust-toolchain.toml) ;
#   3. le dépôt cloné DANS le système de fichiers Linux (~/...), pas sous /mnt/c : la compilation y
#      est beaucoup plus rapide.
#   bash scripts/s4b1_cuda_wsl2.sh
#
# Mémoire : WSL2 prend par défaut la moitié de la RAM de Windows (8 Go sur 16) ; si la compilation
# manque de mémoire, fixe `memory=10GB` dans %UserProfile%\.wslconfig, puis `wsl --shutdown`.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
journal="build/s4b1_cuda_wsl2.log"
echo "S4b-1 CUDA, WSL2, $(date '+%Y-%m-%d %H:%M')" > "$journal"
exec > >(tee -a "$journal") 2>&1

for outil in nvidia-smi nvcc cargo; do
  command -v "$outil" > /dev/null || { echo "$outil introuvable : voir les prérequis en tête du script."; exit 1; }
done
echo "== GPU, pilote, capacité de calcul"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
echo "== nvcc"
nvcc --version
if [ -z "${CUDA_COMPUTE_CAP:-}" ]; then
  CUDA_COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
  export CUDA_COMPUTE_CAP
fi
echo "CUDA_COMPUTE_CAP = $CUDA_COMPUTE_CAP"
export S4B_APPAREIL=cuda
cd rust
debut=$(date +%s)
echo "== compilation et 33 tests sur le GPU (S4B_APPAREIL=cuda)"
cargo test --release -p s4b1 --features cuda --locked
echo "durée : $(( $(date +%s) - debut )) s"
echo "== mesures sur le GPU (exemple appareil_s4b1)"
cargo run --release -p s4b1 --features cuda --locked --example appareil_s4b1
echo "== mémoire du GPU après les mesures"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
echo "Fini. Journal : $journal (garde-le : il sert de capture, marquée EXÉCUTÉ PAR L'UTILISATEUR)."
