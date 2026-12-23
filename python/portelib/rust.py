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
TOOLCHAIN = ROOT / "rust-toolchain.toml"  # à la racine du dépôt : vaut pour tout ce qui est dessous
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
    """Cargo.toml de la crate, les champs `workspace = true` remplacés par leur valeur, et les
    dépendances par chemin relatif (`s4a2 = { path = "../s4a-2-tenseur" }`) rendues absolues : la
    crate assemblée ailleurs dépend toujours de la crate de référence du dépôt. Seules les sections
    de dépendances sont touchées : le `path` d'une cible ([[bin]], [lib]) désigne un fichier de la
    crate assemblée et reste relatif (ERR-0040)."""
    ws = tomllib.loads((WORKSPACE / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]
    valeurs = ws.get("package", {})
    lignes = []
    section = ""
    for ligne in (crate / "Cargo.toml").read_text(encoding="utf-8").splitlines():
        entete = re.match(r"^\s*\[+([^\]]+)\]+\s*$", ligne)
        if entete:
            section = entete.group(1).strip()
        m = re.match(r"^([\w-]+)\.workspace\s*=\s*true\s*$", ligne)
        if m and m.group(1) in valeurs:
            v = valeurs[m.group(1)]
            lignes.append(f"{m.group(1)} = {v!r}".replace("'", '"'))
        elif section.endswith("dependencies"):
            lignes.append(
                re.sub(
                    r'path\s*=\s*"([^"]+)"',
                    lambda p: f'path = "{(crate / p.group(1)).resolve().as_posix()}"',
                    ligne,
                )
            )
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
    # copié aussi pour un dossier hors du dépôt (tmp de pytest), où rustup ne le trouverait pas
    shutil.copy2(TOOLCHAIN, dest / "rust-toolchain.toml")
    if (WORKSPACE / "Cargo.lock").exists():
        shutil.copy2(WORKSPACE / "Cargo.lock", dest / "Cargo.lock")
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
    # un binaire de test par section « Running … » ; sans « test result », il s'est arrêté en route
    # (débordement de pile, abort) : ses tests ne sont pas comptés, la section devient un échec
    sections = re.split(r"^\s*Running ", sortie, flags=re.M)[1:]
    for section in sections:
        m = re.search(r"(?:tests/)?([\w-]+)\.rs", section.splitlines()[0])
        nom = m.group(1) if m else section.split()[0]
        echecs += [f"{nom}::{t}" for t in re.findall(r"^test (\S+) \.\.\. FAILED$", section, re.M)]
        if "test result:" not in section:
            cause = " : débordement de pile" if "overflowed its stack" in section else ""
            echecs.append(f"{nom} (binaire de test arrêté{cause})")
    return Resultat(
        compile=True,
        code=r.returncode,
        reussis=sum(int(p) for p, _ in resultats),
        echecs=sorted(set(echecs)),
        sortie=sortie,
    )


def executer_harnais(
    src: Path,
    harnais: str,
    dest: Path,
    paquet: str,
    delai: float = 30.0,
    dependances: str = "",
) -> tuple[bool, str]:
    """Compile le src/ d'un élève avec un harnais (binaire) puis l'exécute.

    Rend (True, sortie standard du harnais) ou (False, erreurs de cargo). Le Cargo.toml est écrit
    par la porte (nom de paquet fixe), pas repris de l'élève. `dependances` : lignes de la section
    [dependencies] (S4b : candle, versions exactes) ; le Cargo.lock de rust/ est alors recopié pour
    que cargo, hors ligne, prenne les mêmes versions que l'espace de travail.
    """
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    bin_nom = f"harnais_{paquet}"
    section = f"[dependencies]\n{dependances}\n" if dependances else ""
    (dest / "Cargo.toml").write_text(
        f'[package]\nname = "{paquet}"\nversion = "0.1.0"\nedition = "2024"\npublish = false\n\n'
        f'{section}[[bin]]\nname = "{bin_nom}"\npath = "harnais/main.rs"\n\n[workspace]\n',
        encoding="utf-8",
    )
    if dependances:
        shutil.copy2(WORKSPACE / "Cargo.lock", dest / "Cargo.lock")
    shutil.copy2(TOOLCHAIN, dest / "rust-toolchain.toml")
    shutil.copytree(src, dest / "src", copy_function=shutil.copy)  # dates du jour (ERR-0036)
    (dest / "harnais").mkdir()
    (dest / "harnais" / "main.rs").write_text(harnais, encoding="utf-8")
    env = dict(os.environ, CARGO_TARGET_DIR=str(TARGET), CARGO_TERM_COLOR="never")
    b = subprocess.run(
        ["cargo", "build", "--offline", "--bin", bin_nom],
        cwd=dest,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if b.returncode != 0:
        return False, b.stdout
    try:
        r = subprocess.run(
            [str(TARGET / "debug" / bin_nom)],
            cwd=dest,
            capture_output=True,
            text=True,
            timeout=delai,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return True, ""  # boucle sans fin : aucune réponse lue
    return True, r.stdout
