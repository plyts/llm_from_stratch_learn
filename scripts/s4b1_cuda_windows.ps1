# S4b-1 : candle avec CUDA sous Windows natif. EXÉCUTÉ PAR L'UTILISATEUR.
# L'IA n'a ni GPU NVIDIA ni nvcc : elle n'a jamais lancé ce script.
#
# Prérequis (une fois) :
#   1. pilote NVIDIA récent (nvidia-smi doit répondre) ;
#   2. CUDA Toolkit, une version reconnue par cudarc 0.19.10 (de 11.4 à 13.4) et acceptée par ton
#      pilote (nvidia-smi affiche « CUDA Version », la plus haute qu'il accepte) ;
#   3. Visual Studio Build Tools, charge « Développement Desktop en C++ » : nvcc appelle cl.exe ;
#   4. lancer ce script depuis « Developer PowerShell for VS », à la racine du dépôt :
#        powershell -ExecutionPolicy Bypass -File scripts\s4b1_cuda_windows.ps1
#
# Ce qu'il fait : vérifie les outils, compile s4b1 avec la fonctionnalité cuda (long la première
# fois : les noyaux .cu de candle passent par nvcc), lance les 33 tests sur le GPU (les 32 communs
# et cuda_compile_et_present ; les deux tests « sans CUDA » ne sont pas compilés), puis les mesures
# de l'exemple appareil_s4b1, et garde tout dans build\s4b1_cuda_windows.log.
# Mémoire (estimation, pas une mesure) : moins de 0,7 Go de données sur le GPU (matrices 4096 x 4096,
# puis poids de GPT-2 124M en f32), plus le contexte CUDA (quelques centaines de Mo, lus par
# nvidia-smi à la fin) ; la compilation demande plusieurs Go de RAM : ferme le navigateur si les
# 16 Go saturent.
# Plan B : WSL2 (scripts/s4b1_cuda_wsl2.sh), ou rester sur CPU (tout le module se fait sans GPU).

# "Continue" : Windows PowerShell 5.1 arrêterait le script à la première ligne que cargo écrit sur
# stderr (sa progression) ; chaque étape vérifie plutôt le code de retour.
$ErrorActionPreference = "Continue"
$racine = Split-Path -Parent $PSScriptRoot
Set-Location $racine
New-Item -ItemType Directory -Force build | Out-Null
$journal = Join-Path $racine "build\s4b1_cuda_windows.log"
"S4b-1 CUDA, Windows natif, $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Out-File -Encoding utf8 $journal

function Etape([string]$titre, [scriptblock]$commande) {
    "`n== $titre" | Tee-Object -FilePath $journal -Append
    & $commande 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $journal -Append
    if ($LASTEXITCODE -ne 0) {
        "ÉCHEC ($titre, code $LASTEXITCODE) : voir la section « Si ça ne compile pas » du guide." |
            Tee-Object -FilePath $journal -Append
        exit $LASTEXITCODE
    }
}

foreach ($outil in "nvidia-smi", "nvcc", "cl", "cargo") {
    if (-not (Get-Command $outil -ErrorAction SilentlyContinue)) {
        "$outil introuvable : voir les prérequis en tête de ce script." | Tee-Object -FilePath $journal -Append
        exit 1
    }
}

Etape "GPU, pilote, capacité de calcul" {
    nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
}
Etape "nvcc" { nvcc --version }

# RTX 3050 : capacité 8.6. Sans cette variable, la compilation la lit avec nvidia-smi.
if (-not $env:CUDA_COMPUTE_CAP) {
    $cap = (nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim()
    $env:CUDA_COMPUTE_CAP = $cap -replace '\.', ''
}
"CUDA_COMPUTE_CAP = $env:CUDA_COMPUTE_CAP" | Tee-Object -FilePath $journal -Append
$env:S4B_APPAREIL = "cuda"

Push-Location rust
try {
    $debut = Get-Date
    Etape "compilation et 33 tests sur le GPU (S4B_APPAREIL=cuda)" {
        cargo test --release -p s4b1 --features cuda --locked
    }
    "durée : $([int]((Get-Date) - $debut).TotalSeconds) s" | Tee-Object -FilePath $journal -Append
    Etape "mesures sur le GPU (exemple appareil_s4b1)" {
        cargo run --release -p s4b1 --features cuda --locked --example appareil_s4b1
    }
    Etape "mémoire du GPU après les mesures" {
        nvidia-smi --query-gpu=memory.used,memory.total --format=csv
    }
} finally {
    Pop-Location
}
"`nFini. Journal : $journal (garde-le : il sert de capture, marquée EXÉCUTÉ PAR L'UTILISATEUR)." |
    Tee-Object -FilePath $journal -Append
