"""scripts/reproduce.sh rejoue toutes les pages blanches et tous les mutants (ERR-0056).

Deux fois, un module livré manquait au rejeu sur clone neuf (S3-8, puis S4a-4, S4b-1 et S4b-2),
alors que la CI les exécutait : ces tests comparent le script aux tables de porte.py et aux fichiers
scripts/mutants_*.py, pour qu'un oubli fasse échouer pytest au lieu de passer inaperçu.
"""

from __future__ import annotations

import re
from pathlib import Path

import porte_cli

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "scripts" / "reproduce.sh").read_text(encoding="utf-8")


def _blocs_testes() -> set[str]:
    blocs = set(re.findall(r"porte\.py test (\S+) --fichier", SCRIPT))
    if "pytest exercises/I-1" in SCRIPT:  # I-1 : page blanche lancée directement par pytest
        blocs.add("I-1")
    return blocs


def test_chaque_page_blanche_python_est_rejouee():
    manquants = sorted(set(porte_cli.PAGE_BLANCHE) - _blocs_testes())
    assert not manquants, f"pages blanches absentes de reproduce.sh : {manquants}"


def test_chaque_page_blanche_rust_est_rejouee_sur_sa_crate():
    for bloc, (crate, _eleve) in porte_cli.PAGE_BLANCHE_RUST.items():
        ligne = f"porte.py test {bloc} --fichier {crate}/src"
        assert ligne in SCRIPT, f"absent de reproduce.sh : {ligne}"


def test_chaque_script_de_mutants_est_rejoue():
    scripts = {p.name for p in (ROOT / "scripts").glob("mutants_*.py")}
    rejoues = set(re.findall(r"scripts/(mutants_\w+\.py)", SCRIPT))
    assert scripts, "aucun script de mutants trouvé"
    assert not sorted(scripts - rejoues), f"mutants absents : {sorted(scripts - rejoues)}"
    assert not sorted(rejoues - scripts), f"scripts inexistants : {sorted(rejoues - scripts)}"


def test_la_detection_voit_un_oubli():
    # Garde-fou du test lui-même : retirer une ligne doit être vu.
    amputé = SCRIPT.replace("porte.py test S4b-2 --fichier rust/s4b-2-modeles/src", "")
    blocs = set(re.findall(r"porte\.py test (\S+) --fichier", amputé))
    assert "S4b-2" not in blocs
