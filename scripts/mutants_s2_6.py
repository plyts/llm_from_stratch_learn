"""Tests de mutation de S2-6 : chaque version fausse du module doit faire échouer la suite.

    uv run python scripts/mutants_s2_6.py

Crée chaque mutant dans un dossier temporaire, lance tests/test_s2_6_distant.py dessus (IMPL=...),
et affiche le bilan pytest et les tests qui le tuent. Code de retour 1 si un mutant passe toute la suite.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "s2" / "s2_6_distant.py"
MUTANTS = {
    "GPU absent : repli muet sur le CPU": (
        "            raise RuntimeError(\n",
        '            return "cpu"\n            raise RuntimeError(\n',
    ),
    "moments d'AdamW comptés sur tous les paramètres": ("adam = t * 8", "adam = n_params * 8"),
    "Go au lieu de Gio": ('"fits": total <= vram_gib * 2**30', '"fits": total <= vram_gib * 1e9'),
    "écriture directe, non atomique": (
        "        torch.save(payload, tmp)\n        os.replace(tmp, path)\n",
        "        torch.save(payload, path)\n",
    ),
    "générateurs aléatoires non restaurés": ('    set_rng_state(payload["rng"])\n', "    pass\n"),
    "optimiseur non restauré": (
        '        opt.load_state_dict(payload["optimizer"])\n',
        "        pass\n",
    ),
    "format du fichier non vérifié": (
        'if not isinstance(payload, dict) or payload.get("format") != FORMAT:',
        "if not isinstance(payload, dict):",
    ),
    "historique des pertes perdu à la reprise": (
        'step, losses = info["step"], list(info["extra"].get("losses", []))',
        'step, losses = info["step"], []',
    ),
    "aucun point de contrôle régulier": (
        "        if step % ckpt_every == 0:\n",
        "        if False:\n",
    ),
    "budget de temps ignoré": (
        '            stopped = "temps"\n            break\n',
        "            pass\n",
    ),
    "rien de sauvé à l'arrêt": ("    if saved_at != step:\n", "    if False:\n"),
    "carnet qui lance uv sync": (
        '"!pip install -q tiktoken safetensors pytest"',
        '"!uv sync && pip install -q tiktoken safetensors pytest"',
    ),
    "scan : chemins Windows oubliés": (
        r'"chemin_prive": re.compile(r"/home/[^/\s]+/|/Users/[^/\s]+/|[A-Za-z]:\\Users\\[^\\\s]+"),',
        r'"chemin_prive": re.compile(r"/home/[^/\s]+/|/Users/[^/\s]+/"),',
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
                    "tests/test_s2_6_distant.py",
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
