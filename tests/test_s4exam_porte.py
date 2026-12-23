"""Examen S4 (S4-EXAM) : la porte reprend les exercices des modules sans les changer.

Chaque exercice est tiré par le générateur de son module ; ses oracles (PyTorch, candle lui-même,
transformers, les modules de S3) sont dans les tests de ce module (`tests/test_s4a_4_porte.py`,
`test_s4b_1_porte.py`, `test_s4b_2_porte.py`). Ici : les données et les réponses sont celles du
module, chaque bug connu du module change encore la réponse, les énoncés nomment le dossier et le
numéro de l'examen, et le Rust de référence, compilé avec candle et le harnais de l'examen, donne
les réponses de Python. Les tests marqués `rustc` compilent candle (une fois, dans
build/cargo-target).
"""

from __future__ import annotations

import random
import re
import shutil
import tomllib

import pytest
from portelib import core, rust
from portelib.gates import s4a_1, s4a_2, s4a_3, s4a_4, s4b_1, s4b_2
from portelib.gates import s4exam as g
from portelib.solutions import s4exam as s

GRAINES = range(20)

# Bugs connus de chaque exercice repris, tels que les modules les définissent (E1 et E2 sont des
# calculs vérifiés contre leurs oracles dans les tests des modules : pas de liste de bugs).
BUGS = {
    "E3": s4a_4.E5_BUGS,
    "E4": s4b_1.BUGS_E5,
    "E5": s4b_2.BUGS_E5,
    "E6": tuple(s4b_1.ATTENTION_CACHES),
}


def _gate(seed: int) -> dict:
    return {"porte": "S4-EXAM", "exercices": g.generate(random.Random(seed))}


def test_huit_exercices_dans_l_ordre_de_la_cle():
    ex = g.generate(random.Random(0))
    assert [e["id"] for e in ex] == s.ORDER == [f"E{i}" for i in range(1, 9)]
    assert set(BUGS) <= set(g.SOURCES)
    # chaque module de S4b est repris, et un exercice fait main de S4a relie les deux moitiés
    assert {m.__name__.rsplit(".", 1)[1] for m, _ in g.SOURCES.values()} == {
        "s4a_4",
        "s4b_1",
        "s4b_2",
    }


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


def test_tirage_comme_le_module():
    """Chaque exercice est le tirage du module, avec la sous-graine de l'examen."""
    rng = random.Random(3)
    ex = {e["id"]: e for e in g.generate(random.Random(3))}
    for eid, (mod, mid) in g.SOURCES.items():
        sub = random.Random(rng.randrange(2**32))
        assert ex[eid]["donnees"] == next(e for e in mod.generate(sub) if e["id"] == mid)["donnees"]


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


def test_enonces_dans_le_dossier_et_au_numero_de_l_examen():
    for graine in range(5):
        ex = {e["id"]: e for e in g.generate(random.Random(graine))}
        for e in ex.values():
            texte = e["enonce"] + " ".join(e["indices"])
            assert not re.search(r"exercises/S4[ab]-[1-4]/", texte), e["id"]
        for eid in ("E3", "E4", "E5", "E6"):
            assert g.EXAM_FILE in ex[eid]["enonce"], eid
        for eid in ("E1", "E2"):
            assert "exercises/S4-EXAM/reponses.toml" in ex[eid]["enonce"], eid
            assert f"`{eid} = [" in ex[eid]["enonce"], eid
        # E2 vient de l'E1 de S4b-2 : l'énoncé ne demande plus `E1 = ...`
        assert "`E1 = " not in ex["E2"]["enonce"]
        # le code à corriger de l'énoncé est celui des données
        assert ex["E6"]["donnees"]["code_bogue"] in ex["E6"]["enonce"]


def test_cartes_j7_des_six_paquets():
    questions = [q for q, _ in g.ANKI_POOL]
    assert len(questions) == len(set(questions))
    attendues = {q for m in (s4a_1, s4a_2, s4a_3, s4a_4, s4b_1, s4b_2) for q, _ in m.ANKI_POOL}
    assert set(questions) == attendues
    for _, a in g.ANKI_POOL:
        assert not isinstance(a, float), a  # crypto.canon refuse les flottants
    gate = _gate(7)
    e8 = next(e for e in gate["exercices"] if e["id"] == "E8")
    assert s.reference_answers(gate)["E8"] == [g.ANKI_POOL[i][1] for i in e8["donnees"]["idx"]]


def test_reference_rust_reprend_les_modules():
    """Chaque fonction de la référence est celle de la solution de son module, mot pour mot."""
    from portelib.solutions import s4a_4 as s4
    from portelib.solutions import s4b_1 as sb1
    from portelib.solutions import s4b_2 as sb2

    for src, debut in (
        (s4.REFERENCE_RS, "pub fn sample"),
        (sb1.REFERENCE_RS, "pub fn gradient"),
        (sb2.REFERENCE_RS, "pub fn router"),
    ):
        assert s.extrait(src, debut) in s.REFERENCE_RS, debut
    assert s4b_1.ATTENTION_CORRECTE in s.REFERENCE_RS


def test_cargo_toml_meme_candle_que_s4b():
    porte = tomllib.loads(g.CARGO_TOML)["dependencies"]
    assert porte == tomllib.loads(s4b_1.CARGO_TOML)["dependencies"]
    assert porte == {"candle-core": f"={g.CANDLE}", "candle-nn": f"={g.CANDLE}"}


def test_generation_rapide():
    import time

    debut = time.perf_counter()
    for graine in range(20):
        g.generate(random.Random(graine))
    assert time.perf_counter() - debut < 10


def test_sorties_illisibles_refusees():
    gate = _gate(4)
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    n3, n5 = len(ex["E3"]["cas"]), len(ex["E5"]["cas"])
    sorties = {f"E3.{i}": [1.0, 2.0] for i in range(n3)}  # deux ids pour un tirage
    sorties |= {f"E5.{i}": [0.5] for i in range(n5)}  # un nombre pour k experts
    rep = g.answers_from_outputs(gate, sorties)
    assert rep["E3"] is None and rep["E5"] is None and rep["E4"] is None and rep["E6"] is None


# ------------------------------------------------------------------ Rust avec candle

rustc = pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo absent")


def _compiler(lib_rs: str, harnais: str, tmp_path) -> tuple[bool, str]:
    src = tmp_path / "src"
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir(parents=True)
    (src / "lib.rs").write_text(lib_rs, encoding="utf-8")
    return rust.executer_harnais(
        src, harnais, tmp_path / "crate", g.PAQUET, delai=120.0, dependances=g.DEPENDANCES
    )


def _reponses_rust(gate, lib_rs: str, tmp_path) -> dict:
    ok, sortie = _compiler(lib_rs, g.harnais(gate), tmp_path)
    assert ok, sortie[-3000:]
    return g.answers_from_outputs(gate, g.lire_sorties(sortie))


ENTETE = "use candle_core::{D, DType, Device, Result, Tensor, Var};\n\n"


def _erreurs(lib_rs: str, tmp_path) -> list[int]:
    ok, sortie = _compiler(
        lib_rs, f"#[allow(unused_imports)]\nuse {g.PAQUET}::*;\nfn main() {{}}\n", tmp_path
    )
    return [] if ok else sorted({int(c) for c in re.findall(r"error\[E(\d{4})\]", sortie)}) or [-1]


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
    "E3": (".then(a.cmp(&b))", ".then(b.cmp(&a))"),
    "E4": (".tanh()?.sqr()?", ".sqr()?"),
    "E5": ("v.iter().take(2).sum()", "v.iter().sum()"),
    "E6": ("u8::from(j <= i)", "u8::from(j < i)"),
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
    (d / "porte" / "src" / "lib.rs").write_text("pub fn sample(", encoding="utf-8")
    rep = g.student_answers(gate, d)
    assert all(v is None for v in rep.values())
    assert "ne compile pas" in capsys.readouterr().out


@rustc
def test_l_attention_de_l_enonce_ne_compile_pas(tmp_path):
    """E6 : comme en S4b-1, un `?` manquant donne E0599 et E0308, et rien d'autre."""
    gate = _gate(9)
    code = next(e for e in gate["exercices"] if e["id"] == "E6")["donnees"]["code_bogue"]
    assert _erreurs(ENTETE + code, tmp_path) == [308, 599]
