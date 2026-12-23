"""Examen S4a (S4a-EXAM) : la porte reprend les exercices des modules sans les changer.

Chaque exercice est tiré par le générateur de son module ; ses oracles (PyTorch, transformers,
safetensors) sont dans les tests de ce module (`tests/test_s4a_*_porte.py`). Ici : les données et
les réponses sont celles du module, chaque bug connu du module change encore la réponse, les
énoncés nomment le dossier de l'examen, et le Rust de référence, compilé avec le harnais de
l'examen, donne les réponses de Python.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess

import pytest
from portelib import core, rust
from portelib.gates import s4a_1, s4a_2, s4a_3, s4a_4
from portelib.gates import s4aexam as g
from portelib.solutions import s4aexam as s

GRAINES = range(20)

# Bugs connus de chaque exercice repris, tels que les modules les définissent.
BUGS = {
    "E1": s4a_2.E1_BUGS,
    "E2": s4a_4.E2_BUGS,
    "E3": s4a_1.E4_BUGS,
    "E4": s4a_3.E3_BUGS,
    "E5": s4a_4.E4_BUGS,
    "E6": tuple(s4a_2.SOMME_CACHES),
}


def _gate(seed: int) -> dict:
    return {"porte": "S4a-EXAM", "exercices": g.generate(random.Random(seed))}


def test_huit_exercices_dans_l_ordre_de_la_cle():
    ex = g.generate(random.Random(0))
    assert [e["id"] for e in ex] == s.ORDER == [f"E{i}" for i in range(1, 9)]
    assert set(BUGS) == set(g.SOURCES)


@pytest.mark.parametrize("graine", GRAINES)
def test_reponses_et_titres_comme_le_module(graine):
    """La réponse de référence est celle de la porte du module, sur les mêmes données."""
    gate = _gate(graine)
    ex = {e["id"]: e for e in gate["exercices"]}
    ref = s.reference_answers(gate)
    for eid, (mod, mid) in g.SOURCES.items():
        assert ref[eid] == getattr(mod, f"e{mid[1:]}_answer")(ex[eid]["donnees"]), eid
        titre = next(e["titre"] for e in mod.generate(random.Random(0)) if e["id"] == mid)
        assert ex[eid]["titre"] == titre, eid


def test_tirage_hors_e4_comme_le_module():
    """Hors E4 (tiré de nouveau tant que le filtre de l'examen refuse), même tirage que le module."""
    rng = random.Random(3)
    ex = {e["id"]: e for e in g.generate(random.Random(3))}
    for eid, (mod, mid) in g.SOURCES.items():
        if eid == "E4":
            break
        sub = random.Random(rng.randrange(2**32))
        assert ex[eid]["donnees"] == next(e for e in mod.generate(sub) if e["id"] == mid)["donnees"]


def test_ecrasement_sans_site_egale_le_module():
    for graine in range(10):
        d = g._module_exercise("E4", random.Random(graine))["donnees"]
        for c in d["cas"]:
            assert g.tape_ecrase_a(c, None) == s4a_3.ref_tape(c)


@pytest.mark.parametrize("graine", GRAINES)
def test_e4_chaque_ecrasement_binaire_change_la_reponse(graine):
    """ERR-0050 : `=` au lieu de `+=` à un seul endroit d'une opération binaire ferme la porte."""
    e4 = next(e for e in _gate(graine)["exercices"] if e["id"] == "E4")["donnees"]
    ref = g.reference("E4", e4)
    for site in g.SITES_BINAIRES:
        assert g.e4_ecrase_a(e4, site) != ref, site


@pytest.mark.parametrize("graine", GRAINES)
def test_chaque_bug_connu_change_la_reponse(graine):
    gate = _gate(graine)
    ex = {e["id"]: e for e in gate["exercices"]}
    for eid, bugs in BUGS.items():
        mod, mid = g.SOURCES[eid]
        repondre = getattr(mod, f"e{mid[1:]}_answer")
        ref = g.reference(eid, ex[eid]["donnees"])
        for b in bugs:
            fausse = core.safe_call(lambda f=repondre, d=ex[eid]["donnees"], b=b: f(d, bug=b))
            assert fausse != ref, (eid, b)


def test_enonces_dans_le_dossier_de_l_examen():
    for e in g.generate(random.Random(5)):
        assert not re.search(r"exercises/S4a-[1-4]/", e["enonce"]), e["id"]
    ex = {e["id"]: e for e in g.generate(random.Random(5))}
    for eid in ("E3", "E4", "E5", "E6"):
        assert g.EXAM_FILE in ex[eid]["enonce"], eid
    for eid in ("E1", "E2"):
        assert "exercises/S4a-EXAM/reponses.toml" in ex[eid]["enonce"], eid
    # le code à corriger de l'énoncé est celui des données
    assert ex["E6"]["donnees"]["code_bogue"] in ex["E6"]["enonce"]


def test_cartes_j7_des_quatre_paquets():
    questions = [q for q, _ in g.ANKI_POOL]
    assert len(questions) == len(set(questions))
    attendues = {q for m in (s4a_1, s4a_2, s4a_3, s4a_4) for q, _ in m.ANKI_POOL}
    assert set(questions) == attendues
    gate = _gate(7)
    e8 = next(e for e in gate["exercices"] if e["id"] == "E8")
    assert s.reference_answers(gate)["E8"] == [g.ANKI_POOL[i][1] for i in e8["donnees"]["idx"]]


def test_reference_rust_reprend_les_modules():
    """Chaque fonction de la référence est celle de la solution de son module, mot pour mot."""
    from portelib.solutions import s4a_1 as s1
    from portelib.solutions import s4a_3 as s3
    from portelib.solutions import s4a_4 as s4

    for src, debut in (
        (s1.REFERENCE_RS, "pub enum TopKError"),
        (s1.REFERENCE_RS, "pub fn top_k"),
        (s3.REFERENCE_RS, "pub fn grad_tape"),
        (s4.REFERENCE_RS, "pub fn causal_attention"),
    ):
        assert s.extrait(src, debut) in s.REFERENCE_RS, debut
    assert s4a_2.SOMME_CORRECTE in s.REFERENCE_RS


# ------------------------------------------------------------------ Rust

rustc = pytest.mark.skipif(shutil.which("rustc") is None, reason="rustc absent")


def _reponses_rust(gate, lib_rs: str, tmp_path) -> dict:
    src = tmp_path / "src"
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir(parents=True)
    (src / "lib.rs").write_text(lib_rs, encoding="utf-8")
    ok, sortie = rust.executer_harnais(src, g.harnais(gate), tmp_path / "crate", g.PAQUET)
    assert ok, sortie[-3000:]
    return g.answers_from_outputs(gate, g.lire_sorties(sortie))


CODE = ("E3", "E4", "E5", "E6")


@rustc
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_reference_rust_egale_reference_python(seed, tmp_path):
    gate = _gate(seed)
    ref = s.reference_answers(gate)
    rep = _reponses_rust(gate, s.REFERENCE_RS, tmp_path)
    for k in CODE:
        assert rep[k] == ref[k], k


# Un bug par fonction, écrit dans le Rust de référence ; chacun doit fermer la porte.
BUGS_RUST = {
    "E3": ("if k > n {", "if k > n + 1 {"),
    "E4": ("grads[i] += g * y;", "grads[i] = g * y;"),  # un seul endroit (ERR-0050)
    "E5": ("let scores: Vec<f32> = (0..=i)", "let scores: Vec<f32> = (0..t)"),
    "E6": ("        for k in 0..n {", "        for k in 1..n {"),
}


@rustc
@pytest.mark.parametrize("seed", [21, 22])
@pytest.mark.parametrize("ex_id", sorted(BUGS_RUST))
def test_chaque_bug_rust_ferme_la_porte(ex_id, seed, tmp_path):
    gate = _gate(seed)
    ref = s.reference_answers(gate)[ex_id]
    old, new = BUGS_RUST[ex_id]
    assert s.REFERENCE_RS.count(old) == 1, old
    rep = _reponses_rust(gate, s.REFERENCE_RS.replace(old, new), tmp_path)
    assert rep[ex_id] != ref, f"{ex_id} : le bug {new!r} passe"


@rustc
def test_squelette_compile_et_ne_repond_rien(tmp_path):
    gate = _gate(31)
    rep = _reponses_rust(gate, g.SKELETON, tmp_path)
    assert rep == {k: None for k in CODE}


@rustc
def test_code_qui_ne_compile_pas(tmp_path, capsys):
    gate = _gate(32)
    d = tmp_path / "eleve"
    (d / "porte" / "src").mkdir(parents=True)
    (d / "porte" / "src" / "lib.rs").write_text("pub fn top_k(", encoding="utf-8")
    rep = g.student_answers(gate, d)
    assert all(v is None for v in rep.values())
    assert "ne compile pas" in capsys.readouterr().out


def _codes_erreur(code: str, tmp_path) -> list[int]:
    f = tmp_path / "extrait.rs"
    f.write_text(code + "\nfn main() {}\n", encoding="utf-8")
    r = subprocess.run(
        ["rustc", "--edition", "2024", "--error-format=json", "-o", str(tmp_path / "e"), str(f)],
        cwd=core.ROOT,  # rust-toolchain.toml à la racine : même version que la CI
        capture_output=True,
        text=True,
        check=False,
    )
    codes = []
    for ligne in r.stderr.splitlines():
        try:
            m = json.loads(ligne)
        except json.JSONDecodeError:
            continue
        if m.get("level") == "error" and m.get("code"):
            codes.append(int(m["code"]["code"][1:]))
    return codes


@rustc
def test_le_sum_dim_de_l_enonce_ne_compile_pas(tmp_path):
    """E6 : l'erreur que voit le compilateur est E0596 (`out` modifié sans `mut`), et elle seule."""
    gate = _gate(9)
    code = next(e for e in gate["exercices"] if e["id"] == "E6")["donnees"]["code_bogue"]
    assert set(_codes_erreur(code, tmp_path)) == {596}
