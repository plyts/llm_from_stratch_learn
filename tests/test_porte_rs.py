"""porte-rs (Rust) ouvre les vrais blocs comme portelib (Python) : mêmes fichiers, octet pour octet.

La clé de référence de chaque porte est recalculée (comme `porte.py ci-verify`) et passée au binaire
par l'entrée standard : elle n'apparaît ni dans les arguments, ni dans une sortie.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from portelib import core

RUST = core.ROOT / "rust"
EXE = RUST / "target" / "release" / ("porte.exe" if os.name == "nt" else "porte")
SCELLES = sorted(p.name.removesuffix(".enc.json") for p in core.LOCKED.glob("*.enc.json"))


@pytest.fixture(scope="module")
def porte_rs() -> Path:
    r = subprocess.run(
        ["cargo", "build", "--release", "--offline", "--locked", "-p", "porte-rs"],
        cwd=RUST,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr[-3000:]
    return EXE


def _arbre(d: Path) -> dict[str, bytes]:
    return {
        p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()
    }


def _ouvrir(exe: Path, bloc: str, cle: str, dest: Path, etat: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(exe), "--racine", str(core.ROOT), "--dest", str(dest), "open", bloc, "-"],
        input=cle + "\n",
        capture_output=True,
        text=True,
        env={**os.environ, "PORTE_STATE": str(etat)},
        check=False,
    )


def test_fixtures_a_jour():
    r = subprocess.run(
        [sys.executable, str(core.ROOT / "scripts" / "porte_rs_fixtures.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("bloc", SCELLES)
def test_meme_extraction_que_portelib(porte_rs, tmp_path, bloc):
    porte = json.loads(core.block_path(bloc).read_text(encoding="utf-8"))["ouvert_par"]
    cle = core.reference_key(porte)
    assert cle is not None
    py, rs = tmp_path / "python", tmp_path / "rust"
    noms_py = core.open_block(bloc, cle, dest=py)
    r = _ouvrir(porte_rs, bloc, cle, rs, tmp_path / "etat.json")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert cle not in r.stdout + r.stderr
    lignes = r.stdout.splitlines()
    assert lignes[0] == f"Bloc {bloc} ouvert : {len(noms_py)} fichier(s) extrait(s)."
    assert [ln.removeprefix("   ") for ln in lignes[1:]] == noms_py
    a, b = _arbre(py), _arbre(rs)
    assert sorted(a) == sorted(b)
    differents = [n for n in a if a[n] != b[n]]
    assert not differents, differents
    assert any(n.startswith("guides/") for n in a), "un bloc contient son guide"
    etat = json.loads((tmp_path / "etat.json").read_text(encoding="utf-8"))
    assert list(etat["_ouvertures"]) == [bloc]


def test_mauvaise_cle_sur_un_vrai_bloc(porte_rs, tmp_path):
    bloc = SCELLES[-1]
    r = _ouvrir(porte_rs, bloc, "pas-la-bonne-cle", tmp_path / "d", tmp_path / "etat.json")
    assert (r.returncode, r.stdout) == (1, "ÉCHEC : clé incorrecte\n")
    assert not (tmp_path / "d").exists() and not (tmp_path / "etat.json").exists()


def test_bloc_suivant_pas_encore_scelle(porte_rs, tmp_path):
    """La dernière porte construite mène à un bloc pas encore produit : la clé est seulement vérifiée."""
    portes = [g for g in core.REGISTRY if core.gate_path(g).exists()]
    suivants = {g: core.NEXT_BLOCK.get(g) for g in portes}
    g, bloc = next((g, b) for g, b in suivants.items() if b and not core.block_path(b).exists())
    cle = core.reference_key(g)
    r = _ouvrir(porte_rs, bloc, cle, tmp_path / "d", tmp_path / "etat.json")
    assert r.returncode == 0, r.stdout
    assert r.stdout.endswith("Clé : CORRECTE (gardée par toi, hors dépôt)\n")
    r = _ouvrir(porte_rs, bloc, "pas-la-bonne-cle", tmp_path / "d", tmp_path / "etat.json")
    assert (r.returncode, r.stdout.splitlines()[-1]) == (1, "Clé : INCORRECTE")


def test_porte_py_refuse_une_archive_qui_sort_du_dossier(tmp_path, monkeypatch, capsys):
    """Même message que porte-rs (avant : une trace Python) : le bloc T-9 des fixtures."""
    import porte as porte_py

    fixtures = RUST / "porte-rs" / "tests" / "fixtures"
    racine = tmp_path / "racine"
    shutil.copytree(fixtures / "racine", racine)
    cle = dict(
        ln.split(" ", 1) for ln in (fixtures / "cles_essai.txt").read_text().splitlines()[1:]
    )
    monkeypatch.setattr(core, "LOCKED", racine / "locked")
    monkeypatch.setattr(core, "GATES_DIR", racine / "locked" / "gates")
    monkeypatch.setattr(core, "ROOT", tmp_path / "dest")
    monkeypatch.setattr(porte_py, "STATE", tmp_path / "etat.json")
    assert porte_py.main(["open", "T-9", cle["T-0"]]) == 1
    assert capsys.readouterr().out == "ÉCHEC : entrée d'archive refusée : ../dehors.txt\n"
    assert not (tmp_path / "dest").exists() and not (tmp_path / "dehors.txt").exists()
