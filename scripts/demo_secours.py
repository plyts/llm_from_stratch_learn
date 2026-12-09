"""Démonstration de la copie de secours, sans rien écrire dans le dépôt.

La clé de l'examen est reconstituée en mémoire par la référence ; la phrase est factice ;
tout se passe dans un dossier temporaire. Affichage masqué (PORTE_MASQUER=1).
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]
os.environ["PORTE_MASQUER"] = "1"

from portelib import core  # noqa: E402

import porte  # noqa: E402

PHRASE = "phrase factice de démonstration"


def main() -> int:
    scenario = sys.argv[1] if len(sys.argv) > 1 else "install"
    key = core.reference_key(porte.EXAMENS[scenario])
    with tempfile.TemporaryDirectory() as tmp:
        porte.ROOT, porte.SECOURS = Path(tmp), Path(tmp) / "secours"
        (Path(tmp) / "progress").mkdir()

        def ecrire(cle, p1, p2):
            entree = io.StringIO(f"{cle}\n{p1}\n{p2}\n")
            return porte.cmd_secours_ecrire(
                SimpleNamespace(scenario=scenario, cle_stdin=entree, remplacer=False)
            )

        def lire(p):
            return porte.cmd_secours_lire(
                SimpleNamespace(scenario=scenario, cle_stdin=io.StringIO(p + "\n"))
            )

        print("### 1. Mauvaise clé : refusée")
        print("code", ecrire(key + "-faux", PHRASE, PHRASE))
        print("### 2. Phrases différentes : refusé")
        print("code", ecrire(key, PHRASE, PHRASE + "!"))
        print("### 3. Clé de référence + phrase factice : copie écrite")
        print("code", ecrire(key, PHRASE, PHRASE))
        contenu = (Path(tmp) / "secours" / f"{scenario}.enc.json").read_text(encoding="utf-8")
        print("clé absente du fichier chiffré :", key not in contenu)
        print("### 4. Lecture avec une mauvaise phrase, puis la bonne")
        print("code", lire("mauvaise phrase"))
        print("code", lire(PHRASE))
        print("### 5. Journal d'usage (sans secret)")
        print((Path(tmp) / "progress" / "secours_usage.json").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
