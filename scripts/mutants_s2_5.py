"""Tests de mutation de S2-5 : chaque version fausse du module doit faire échouer la suite.

    uv run python scripts/mutants_s2_5.py

Crée chaque mutant dans un dossier temporaire, lance tests/test_s2_5_instructions.py dessus (IMPL=...),
et affiche le bilan pytest et les tests qui le tuent. Code de retour 1 si un mutant passe toute la suite.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "s2" / "s2_5_instructions.py"
MUTANTS = {
    "réponse encodée sans l'espace": (
        'return prompt + encode(" " + response) + [eos], len(prompt)',
        "return prompt + encode(response) + [eos], len(prompt)",
    ),
    "ligne Input gardée quand l'entrée est vide": ("    if inp:\n", "    if True:\n"),
    "une cible de prompt de trop masquée": (
        "y[b, : n_prompt - 1] = ignore_index",
        "y[b, :n_prompt] = ignore_index",
    ),
    "fin de texte de la réponse masquée": (
        "y[b, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)",
        "y[b, : len(tgt) - 1] = torch.tensor(tgt[:-1], dtype=torch.long)",
    ),
    "remplissage de y par pad_id": (
        "y = torch.full((B, T), ignore_index, dtype=torch.long)",
        "y = torch.full((B, T), pad_id, dtype=torch.long)",
    ),
    "troncature qui garde la fin": (
        "inp, tgt = ids[:-1][:T], ids[1:][:T]",
        "inp, tgt = ids[:-1][-T:], ids[1:][-T:]",
    ),
    "moyenne sur les B·T positions": (
        "return (lse - picked).mean()",
        "return (lse - picked).sum() / targets.numel()",
    ),
    "ignore_index codé en dur à -100": ("keep = t != ignore_index", "keep = t != -100"),
    "cibles ignorées remplacées par le token 0": (
        "z, t = z[keep], t[keep]  # (N, V), (N,)",
        "t = t.clamp(min=0)  # (N, V), (N,)",
    ),
    "évaluation : moyenne des moyennes de lots": [
        ("total += loss.item() * k", "total += loss.item()"),
        ("            n += k\n", "            n += 1\n"),
    ],
    "évaluation : mode d'origine perdu": (
        "    finally:\n        model.train(was_training)\n    if n == 0:",
        "    finally:\n        pass\n    if n == 0:",
    ),
    "gradients jamais remis à zéro": ("opt.zero_grad(set_to_none=True)", "pass"),
    "fin de texte renvoyée avec la réponse": (
        "            if nxt == eos:\n                break\n            ids.append(nxt)\n"
        "            out.append(nxt)\n",
        "            ids.append(nxt)\n            out.append(nxt)\n"
        "            if nxt == eos:\n                break\n",
    ),
    "pas de recadrage au contexte": ("window = ids[-ctx:] if ctx else ids", "window = ids"),
    "correspondance insensible à la casse": (
        "return pred.strip() == ref.strip()",
        "return pred.strip().lower() == ref.strip().lower()",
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
                    "-rf",
                    "-p",
                    "no:cacheprovider",
                    "tests/test_s2_5_instructions.py",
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
            tests = [
                ln.split("::")[1].split(" ")[0]
                for ln in r.stdout.splitlines()
                if ln.startswith("FAILED ")
            ]
            print(f"        tué par : {', '.join(tests) or '-'}")
    print(f"{len(MUTANTS) - survivants}/{len(MUTANTS)} mutants tués")
    return 1 if survivants else 0


if __name__ == "__main__":
    sys.exit(main())
