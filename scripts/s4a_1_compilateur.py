"""S4a-1 : le compilateur comme relecteur (capture CAP-S4A-002).

    uv run python scripts/s4a_1_compilateur.py

Compile deux versions du même petit programme dans un dossier temporaire : un Vec passé par valeur
puis réutilisé (refusé : E0382), puis la même fonction qui emprunte une tranche (acceptée, et
exécutée). Les fichiers sont nommés sans chemin, pour que l'erreur affichée ne montre aucun dossier
de la machine. La version de rustc est celle de rust-toolchain.toml (racine du dépôt).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from portelib.gates.s4a_1 import EXTRAITS  # noqa: E402

DEPLACE, EMPRUNTE = EXTRAITS[0][0], EXTRAITS[1][0]


def main() -> int:
    canal = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())["toolchain"]
    env = dict(os.environ, RUSTUP_TOOLCHAIN=canal["channel"])
    version = subprocess.run(["rustc", "--version"], env=env, capture_output=True, text=True)
    print(version.stdout.strip())
    code = 0
    with tempfile.TemporaryDirectory() as tmp:
        for nom, source, attendu in (("deplace.rs", DEPLACE, 1), ("emprunte.rs", EMPRUNTE, 0)):
            (Path(tmp) / nom).write_text(source, encoding="utf-8")
            print(f"\n== {nom}\n{source}")
            r = subprocess.run(
                ["rustc", "--edition", "2024", "-o", "prog", nom],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
            )
            print(f"-- rustc {nom} : code de retour {r.returncode}")
            if r.stderr:
                print(r.stderr.rstrip())
            if (r.returncode != 0) != bool(attendu):
                code = 1
            if r.returncode == 0:
                run = subprocess.run([str(Path(tmp) / "prog")], capture_output=True, text=True)
                print(f"-- exécution : {run.stdout.strip()}")
    print("\nverdict :", "OK (refus puis acceptation, comme prévu)" if code == 0 else "ÉCART")
    return code


if __name__ == "__main__":
    sys.exit(main())
