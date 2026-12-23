"""scripts/pic_memoire.py : pic de mémoire (RSS) du plus gros processus enfant d'une commande."""

import subprocess
import sys

from portelib import core

SCRIPT = core.ROOT / "scripts" / "pic_memoire.py"


def _lancer(*cmd):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--", *cmd], capture_output=True, text=True, check=False
    )


def test_pic_d_un_enfant_qui_alloue_200_mo():
    r = _lancer(
        sys.executable, "-c", "b = bytearray(200_000_000); b[::4096] = b'x' * len(b[::4096])"
    )
    assert r.returncode == 0, r.stderr
    ligne = [ln for ln in r.stdout.splitlines() if ln.startswith("pic mémoire")][0]
    mio = float(ligne.split(":")[1].split()[0].replace(",", "."))
    assert 190 <= mio <= 400, ligne


def test_code_de_retour_transmis():
    r = _lancer(sys.executable, "-c", "raise SystemExit(3)")
    assert r.returncode == 3
    assert "pic mémoire" in r.stdout
