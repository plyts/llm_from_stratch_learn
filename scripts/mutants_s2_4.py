"""Tests de mutation de S2-4 : chaque version fausse du module doit faire échouer la suite.

    uv run python scripts/mutants_s2_4.py

Crée chaque mutant dans un dossier temporaire, lance tests/test_s2_4_classify.py dessus (IMPL=...),
et affiche le bilan pytest. Code de retour 1 si un mutant passe toute la suite.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "s2" / "s2_4_classify.py"
MUTANTS = {
    "lecture en position -1 (remplissage)": (
        "return logits[rows, lengths.to(ids.device) - 1]",
        "return logits[:, -1]",
    ),
    "remplissage à gauche": (
        "ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)",
        "ids[i, T - len(s) :] = torch.tensor(s, dtype=torch.long)",
    ),
    "troncature qui garde la fin": (
        "seqs = [encode(t)[:max_len] for t in texts]",
        "seqs = [encode(t)[-max_len:] for t in texts]",
    ),
    "doublons à étiquettes contradictoires gardés": (
        "if t not in seen and len(labels[t]) == 1:",
        "if t not in seen:",
    ),
    "découpe non stratifiée (mélange global)": [
        ("for label in sorted({y for y, _ in rows}):", "for label in [0]:"),
        ("cls = [r for r in rows if r[0] == label]", "cls = list(rows)"),
    ],
    "ln_f laissé gelé": (
        "for mod in [*blocks, model.ln_f, model.lm_head]:",
        "for mod in [*blocks, model.lm_head]:",
    ),
    "perte moyennée par lot (moyenne des moyennes)": [
        (
            "loss_sum += float(cross_entropy(z, y)) * len(y)",
            "loss_sum += float(cross_entropy(z, y))",
        ),
        ('return {"loss": loss_sum / n,', 'return {"loss": loss_sum / len(preds),'),
    ],
    "gradients jamais remis à zéro": ("opt.zero_grad(set_to_none=True)", "pass"),
    "précision et rappel inversés": (
        "precision = tp / pred_pos if pred_pos else 0.0",
        "precision = tp / true_pos if true_pos else 0.0",
    ),
}


def main() -> int:
    code = SRC.read_text(encoding="utf-8")
    survivants = 0
    with tempfile.TemporaryDirectory() as tmp:
        for nom, pairs in MUTANTS.items():
            mutant = code
            for old, new in pairs if isinstance(pairs, list) else [pairs]:
                assert mutant.count(old) == 1, f"motif introuvable : {old}"
                mutant = mutant.replace(old, new)
            path = Path(tmp) / "mutant.py"
            path.write_text(mutant, encoding="utf-8")
            r = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "tests/test_s2_4_classify.py",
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
