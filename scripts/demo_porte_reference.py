"""Démonstration (capture CAP-LOCK) : la porte avec un élève vide, puis avec les solutions de
référence. Fragments toujours masqués (PORTE_MASQUER=1 forcé). État écrit dans un dossier jetable.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from portelib import core  # noqa: E402

gate_id = sys.argv[1] if len(sys.argv) > 1 else "I-1"
env = dict(os.environ, PORTE_MASQUER="1")
with tempfile.TemporaryDirectory() as tmp:
    env["PORTE_STATE"] = str(Path(tmp) / "state.json")
    empty, ref = Path(tmp) / "vide", Path(tmp) / "reference"
    empty.mkdir()
    ref.mkdir()

    def run(*args):
        sys.stdout.flush()
        subprocess.run(
            [sys.executable, str(ROOT / "porte.py"), *args], env=env, cwd=ROOT, check=False
        )

    print(f"### 1. Porte {gate_id} fermée : élève sans réponse")
    run("check", gate_id, "--dossier", str(empty))
    smod = core.solutions_module(gate_id)
    smod.write_reference_student(core.load_gate(gate_id), ref)
    print(f"\n### 2. Porte {gate_id} avec les solutions de référence (fragments masqués)")
    run("check", gate_id, "--dossier", str(ref))
    print("\n### 3. Mauvaise clé pour le bloc suivant")
    run("open", core.NEXT_BLOCK[gate_id], "ma-mau-vai-se-cle")

nxt = core.NEXT_BLOCK[gate_id]
if core.block_path(nxt).exists():
    print(
        f"\n### 4. Bloc {nxt} déchiffré avec la clé reconstituée par la référence (clé non affichée)"
    )
    with tempfile.TemporaryDirectory() as tmp:
        key = core.reference_key(gate_id)
        names = core.open_block(nxt, key, Path(tmp))
        del key
        for n in names:
            print("  ", n)
