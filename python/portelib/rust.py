"""Crates Rust assemblées à la volée : le src d'un élève (ou d'un mutant) + la suite de référence.

Sert à la page blanche Rust (`porte.py test S4a-1`) et aux tests de mutation de S4. La crate est
recopiée dans un dossier neuf, avec son propre espace de travail cargo : rien n'est écrit dans
rust/. CARGO_TARGET_DIR est partagé (build/cargo-target) pour ne pas tout recompiler à chaque essai.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .core import ROOT

WORKSPACE = ROOT / "rust"
TARGET = ROOT / "build" / "cargo-target"


@dataclass
class Resultat:
    compile: bool
    code: int
    reussis: int = 0
    echecs: list[str] = field(default_factory=list)
    sortie: str = ""


def _paquet(crate: Path) -> str:
    return tomllib.loads((crate / "Cargo.toml").read_text(encoding="utf-8"))["package"]["name"]


def _manifeste(crate: Path) -> str:
    """Cargo.toml de la crate, les champs `workspace = true` remplacés par leur valeur."""
    ws = tomllib.loads((WORKSPACE / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]
    valeurs = ws.get("package", {})
    lignes = []
    for ligne in (crate / "Cargo.toml").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([\w-]+)\.workspace\s*=\s*true\s*$", ligne)
        if m and m.group(1) in valeurs:
            v = valeurs[m.group(1)]
            lignes.append(f"{m.group(1)} = {v!r}".replace("'", '"'))
        else:
            lignes.append(ligne)
    return "\n".join(lignes) + "\n"


def assembler(src: Path, tests: Path, dest: Path, crate: Path | None = None) -> Path:
    """Crée dest/ : un espace de travail d'une crate (src donné, tests de référence). Rend dest."""
    crate = crate or tests.parent
    nom = _paquet(crate)
    if dest.exists():
        shutil.rmtree(dest)
    (dest / nom).mkdir(parents=True)
    (dest / "Cargo.toml").write_text(
        f'[workspace]\nmembers = ["{nom}"]\nresolver = "3"\n', encoding="utf-8"
    )
    for fichier in ("rust-toolchain.toml", "Cargo.lock"):
        if (WORKSPACE / fichier).exists():
            shutil.copy2(WORKSPACE / fichier, dest / fichier)
    (dest / nom / "Cargo.toml").write_text(_manifeste(crate), encoding="utf-8")
    # shutil.copy (pas copy2) : fichiers datés de maintenant. cargo compare les dates de
    # modification ; une date d'origine plus ancienne que le dernier binaire du dossier cible
    # partagé lui ferait réutiliser ce binaire au lieu de recompiler le code copié.
    shutil.copytree(src, dest / nom / "src", copy_function=shutil.copy)
    shutil.copytree(tests, dest / nom / "tests", copy_function=shutil.copy)
    return dest


def cargo_test(dest: Path, golden: Path | None = None) -> Resultat:
    """cargo test --no-fail-fast sur la crate assemblée ; compte les tests réussis et échoués."""
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(TARGET)
    env["GOLDEN_DIR"] = str(golden or ROOT / "golden")
    env.setdefault("CARGO_TERM_COLOR", "never")
    # un seul flux (stderr dans stdout) : l'ordre « Running tests/x.rs » puis « test … » est gardé
    r = subprocess.run(
        ["cargo", "test", "--offline", "--no-fail-fast"],
        cwd=dest,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    sortie = r.stdout
    resultats = re.findall(r"test result: \w+\. (\d+) passed; (\d+) failed", sortie)
    if not resultats:
        return Resultat(compile=False, code=r.returncode or 1, sortie=sortie)
    echecs = []
    courant = ""
    for ligne in sortie.splitlines():
        m = re.search(r"Running (?:tests/)?([\w-]+)\.rs", ligne)
        if m:
            courant = m.group(1)
        m = re.match(r"^test (\S+) \.\.\. FAILED$", ligne)
        if m:
            echecs.append(f"{courant}::{m.group(1)}")
    return Resultat(
        compile=True,
        code=r.returncode,
        reussis=sum(int(p) for p, _ in resultats),
        echecs=sorted(set(echecs)),
        sortie=sortie,
    )
