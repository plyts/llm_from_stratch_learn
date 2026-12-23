"""Archive ZIP d'un scénario terminé : uniquement des fichiers suivis par git (rien de local).

    uv run python scripts/archive_scenario.py install   ->  build/archives/scenario-install-<commit>.zip

Contenu : guides publics, blocs scellés et portes du scénario (dans `locked/` et
`guides/assets/locked/`, les blocs du scénario seulement), captures (toutes : instantané du dépôt
à la fin du scénario), compagnons publics et glossaire, publications rédigées (FR/EN), code Python
et Rust, mesures (`benchmarks/`), tests, journal, rapport, et un MANIFEST.txt (SHA-256 de chaque
fichier). Aucune clé en clair : les blocs restent chiffrés, l'archive n'apporte rien de plus que le
dépôt.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from portelib import parcours  # noqa: E402

COMMUN = [
    "README.md",
    "LICENSE",
    "CREDITS.md",
    "CHANGELOG.md",
    "pyproject.toml",
    "uv.lock",
    "rust-toolchain.toml",
    "porte.py",
    "journal/",
    "rapport/",
    "scripts/",
    "python/",
    "golden/",
    "rust/",
    "benchmarks/",
    "tests/",
    "guides/",
    "secours/README.md",
    "publications/",
    "companions/glossaire/",
    ".github/",
]
LOCKED_JS = "guides/assets/locked/"


def main() -> int:
    sc = sys.argv[1]
    scen = {s[0]: s for s in parcours.SCENARIOS}[sc]
    ids = [m[0] for m in scen[3]]
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    def wanted(p: str) -> bool:
        if p.startswith(LOCKED_JS):  # un fichier par bloc chiffré : ceux du scénario seulement
            return Path(p).stem in ids
        if any(p == c or (c.endswith("/") and p.startswith(c)) for c in COMMUN):
            return True
        if p.startswith("captures/"):  # instantané complet des captures à la fin du scénario
            return True
        return any(
            f"{i}." in p or f"{i}/" in p or f"-{i}" in p or f"{i}-" in p for i in ids
        ) and p.startswith(("locked/", "companions/", "exercises/"))

    files = sorted(p for p in tracked if wanted(p))
    out = ROOT / "build" / "archives" / f"scenario-{sc}-{commit}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            data = (ROOT / p).read_bytes()
            lines.append(f"{hashlib.sha256(data).hexdigest()}  {p}")
            z.writestr(p, data)
        z.writestr("MANIFEST.txt", f"scénario {sc} — commit {commit}\n" + "\n".join(lines) + "\n")
    print(f"{out.relative_to(ROOT)} : {len(files)} fichiers, {out.stat().st_size / 2**20:.1f} Mio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
