"""Pic de mémoire d'une commande : RSS maximal du plus gros processus enfant (Linux, macOS).

    uv run python scripts/pic_memoire.py -- cargo test -p s4a1

Lance la commande, la laisse écrire sur la sortie, puis affiche « pic mémoire : X Mio » (le plus gros
processus attendu, par exemple rustc pendant une compilation : pas la somme des processus).
Le code de retour de la commande est rendu tel quel.
"""

from __future__ import annotations

import resource
import subprocess
import sys


def main() -> int:
    args = sys.argv[1:]
    if args[:1] == ["--"]:
        args = args[1:]
    if not args:
        print(__doc__)
        return 2
    rc = subprocess.run(args, check=False).returncode
    kio = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if sys.platform == "darwin":  # octets sous macOS, Kio sous Linux
        kio //= 1024
    print(f"pic mémoire : {kio / 1024:.1f} Mio (plus gros processus de : {' '.join(args)})")
    return rc


if __name__ == "__main__":
    sys.exit(main())
