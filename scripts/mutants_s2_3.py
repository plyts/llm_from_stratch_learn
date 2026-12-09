"""Tests de mutation de S2-3 : chaque version fausse du module doit faire échouer la suite.

    uv run python scripts/mutants_s2_3.py

Crée chaque mutant dans un dossier temporaire, lance tests/test_s2_3_weights.py dessus (IMPL=...),
et affiche le bilan pytest. Code de retour 1 si un mutant passe toute la suite.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "s2" / "s2_3_weights.py"
MUTANTS = {
    "transposition de attn.c_proj oubliée": (
        'CONV1D = ("attn.c_attn.weight", "attn.c_proj.weight",',
        'CONV1D = ("attn.c_attn.weight",',
    ),
    "masques filtrés trop large (c_attn.bias perdu)": (
        r'r"h\.\d+\.attn\.(bias|masked_bias)"',
        r'r"h\.\d+\.attn\..*bias"',
    ),
    "alias au lieu de copie": ("params[k].copy_(t)", "params[k].data = t"),
    "tête non liée (zéros)": (
        'out["lm_head.weight"] = out["wte.weight"]',
        'out["lm_head.weight"] = torch.zeros_like(out["wte.weight"])',
    ),
    "formes non vérifiées": (
        "if tuple(t.shape) != tuple(target[k].shape):",
        "if False:",
    ),
}


def main() -> int:
    code = SRC.read_text(encoding="utf-8")
    survivants = 0
    with tempfile.TemporaryDirectory() as tmp:
        for nom, (old, new) in MUTANTS.items():
            assert code.count(old) == 1, f"motif introuvable : {old}"
            path = Path(tmp) / "mutant.py"
            path.write_text(code.replace(old, new), encoding="utf-8")
            r = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "tests/test_s2_3_weights.py",
                ],
                cwd=ROOT,
                env=dict(os.environ, IMPL=str(path)),
                capture_output=True,
                text=True,
            )
            bilan = r.stdout.strip().splitlines()[-1]
            tue = r.returncode != 0
            survivants += not tue
            print(f"{'tué    ' if tue else 'SURVIT '} {nom:48s} {bilan}")
    print(f"{len(MUTANTS) - survivants}/{len(MUTANTS)} mutants tués")
    return 1 if survivants else 0


if __name__ == "__main__":
    sys.exit(main())
