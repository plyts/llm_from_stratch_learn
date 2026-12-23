"""portelib.rust : assembler une crate (src de l'élève ou d'un mutant + tests de référence) et
lancer cargo test dessus. Sert à la page blanche Rust (porte.py test S4a-1) et aux mutants."""

import shutil

import pytest
from portelib import core, rust

pytestmark = pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo absent")
CRATE = core.ROOT / "rust" / "s4a-1-debutant"


def test_reference_passe(tmp_path):
    r = rust.cargo_test(rust.assembler(CRATE / "src", CRATE / "tests", tmp_path / "c"))
    assert r.compile and r.code == 0 and r.echecs == [] and r.reussis == 22, r.sortie[-3000:]


def test_squelette_echoue_test_par_test(tmp_path):
    src = tmp_path / "src"
    shutil.copytree(CRATE / "src", src)
    lib = src / "lib.rs"
    texte = lib.read_text(encoding="utf-8")
    debut = texte.index("pub fn mean")
    fin = texte.index("\n}\n", debut) + 3
    lib.write_text(
        texte[:debut]
        + "pub fn mean(xs: &[f32]) -> Option<f32> {\n    let _ = xs;\n    todo!()\n}\n"
        + texte[fin:],
        encoding="utf-8",
    )
    r = rust.cargo_test(rust.assembler(src, CRATE / "tests", tmp_path / "c"))
    assert r.compile and r.code != 0, r.sortie[-3000:]
    assert r.echecs == ["emprunts::moyenne_et_tranche_vide"]
    assert r.reussis == 21


def test_code_qui_ne_compile_pas(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "lib.rs").write_text("pub fn mean(", encoding="utf-8")
    r = rust.cargo_test(rust.assembler(src, CRATE / "tests", tmp_path / "c"))
    assert not r.compile and r.code != 0 and "error" in r.sortie


def test_assemblage_isole_du_depot(tmp_path):
    dest = rust.assembler(CRATE / "src", CRATE / "tests", tmp_path / "c")
    assert (dest / "Cargo.toml").exists() and (dest / "s4a1" / "tests" / "emprunts.rs").exists()
    # un nouvel assemblage repart de zéro (pas de reste d'un essai précédent)
    (dest / "s4a1" / "src" / "reste.rs").write_text("", encoding="utf-8")
    dest = rust.assembler(CRATE / "src", CRATE / "tests", tmp_path / "c")
    assert not (dest / "s4a1" / "src" / "reste.rs").exists()


def test_dependance_par_chemin_rendue_absolue(tmp_path):
    """Une crate qui dépend d'une autre par chemin relatif (S4a-3 -> s4a2) reste compilable une fois
    assemblée ailleurs : le chemin est réécrit en absolu, vers la crate de référence."""
    crate = tmp_path / "rust" / "fille"
    crate.mkdir(parents=True)
    (crate / "Cargo.toml").write_text(
        '[package]\nname = "fille"\nedition.workspace = true\n\n[dependencies]\n'
        'mere = { path = "../mere" }\nautre = "1"\n',
        encoding="utf-8",
    )
    texte = rust._manifeste(crate)
    attendu = (tmp_path / "rust" / "mere").resolve().as_posix()
    assert f'mere = {{ path = "{attendu}" }}' in texte
    assert 'autre = "1"' in texte and 'edition = "2024"' in texte


def test_chemin_d_une_cible_reste_relatif():
    """Le `path` d'une cible ([[bin]], [lib]) désigne un fichier de la crate assemblée, celui que le
    mutant a modifié : il reste relatif (sinon le binaire se compile depuis le dépôt et les mutants
    du binaire survivent, ERR-0040)."""
    texte = rust._manifeste(rust.WORKSPACE / "porte-rs")
    assert '[[bin]]\nname = "porte"\npath = "src/main.rs"\n' in texte


def _porte_test(*args):
    import subprocess
    import sys

    return subprocess.run(
        [sys.executable, "porte.py", "test", "S4a-1", *args],
        cwd=core.ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_porte_test_rust_sur_la_reference():
    r = _porte_test("--fichier", "rust/s4a-1-debutant/src")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "22 réussi(s), 0 échoué(s)" in r.stdout
    # un fichier lib.rs désigne son dossier src
    assert _porte_test("--fichier", "rust/s4a-1-debutant/src/lib.rs").returncode == 0


def test_porte_test_rust_nomme_les_echecs(tmp_path):
    src = tmp_path / "src"
    shutil.copytree(CRATE / "src", src)
    lib = src / "lib.rs"
    lib.write_text(
        lib.read_text(encoding="utf-8").replace('"relu" => Some(Box::new(Relu)),', ""),
        encoding="utf-8",
    )
    r = _porte_test("--fichier", str(src))
    assert r.returncode != 0
    assert "traits::choix_a_l_execution_par_le_nom" in r.stdout
    assert "21 réussi(s), 1 échoué(s)" in r.stdout


def test_porte_test_rust_code_qui_ne_compile_pas(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "lib.rs").write_text("pub fn mean(", encoding="utf-8")
    r = _porte_test("--fichier", str(src))
    assert r.returncode != 0 and "ne compile pas" in r.stdout


def test_porte_test_rust_dossier_absent():
    r = _porte_test("--fichier", "exercises/S4a-1/inexistant")
    assert r.returncode == 2 and "introuvable" in r.stdout + r.stderr


def test_binaire_de_test_arrete_compte_comme_echec(tmp_path):
    """Un fichier de tests dont le binaire s'arrête (ici un débordement de pile : Drop récursif sur
    une chaîne de 200 000 nœuds) n'imprime pas de « test result » : il doit apparaître dans les
    échecs, sinon la page blanche dirait « 0 échoué(s) »."""
    crate = core.ROOT / "rust" / "s4a-3-autograd"
    src = tmp_path / "src"
    shutil.copytree(crate / "src", src)
    lib = src / "lib.rs"
    texte = lib.read_text(encoding="utf-8")
    old = "let mut pile: Vec<Value> = self.parents.drain(..).map(|(p, _)| p).collect();"
    assert texte.count(old) == 1
    lib.write_text(texte.replace(old, "let mut pile: Vec<Value> = Vec::new();"), encoding="utf-8")
    r = rust.cargo_test(rust.assembler(src, crate / "tests", tmp_path / "c"))
    assert r.compile and r.code != 0
    assert r.echecs == ["profondeur (binaire de test arrêté : débordement de pile)"], r.echecs
    assert r.reussis == 22
