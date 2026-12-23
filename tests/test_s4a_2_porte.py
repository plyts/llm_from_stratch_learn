"""Porte S4a-2 : références Python vérifiées contre PyTorch, harnais Rust, bugs connus vus en Rust.

Les tirages ne gardent que des données où chaque bug, simulé en Python, change la réponse. Ces tests
vérifient que la référence Python est celle de PyTorch (strides, diffusion, as_strided, softmax,
matmul, sum), puis la même chose sur du vrai Rust compilé : la référence Rust ouvre la porte, chaque
version fausse la ferme.
"""

import json
import math
import random
import shutil
import subprocess

import pytest
import torch
from portelib import core, rust
from portelib.gates import s4a_2 as g
from portelib.solutions import s4a_2 as s

GRAINES = range(40)


@pytest.mark.parametrize("graine", GRAINES)
def test_e1_strides_comme_pytorch(graine):
    d = g.gen_e1(random.Random(graine))
    x = torch.arange(math.prod(d["forme"])).reshape(d["forme"])
    for v in d["vues"]:
        if v[0] == "transpose":
            x = x.transpose(v[1], v[2])
        elif v[0] == "narrow":
            x = x.narrow(v[1], v[2], v[3])
        else:
            x = x.permute(*v[1])
    # arange : la valeur d'un élément est sa position dans le stockage
    attendu = [*x.stride(), x.storage_offset(), int(x[tuple(d["indice"])])]
    assert g.e1_answer(d) == attendu


@pytest.mark.parametrize("graine", GRAINES)
def test_e2_diffusion_comme_pytorch(graine):
    d = g.gen_e2(random.Random(graine))
    for (a, b), rep in zip(d["paires"], g.e2_answer(d), strict=True):
        try:
            attendu = "x".join(str(t) for t in torch.broadcast_shapes(a, b))
        except RuntimeError:
            attendu = "erreur"
        assert rep == attendu, (a, b)


@pytest.mark.parametrize("graine", GRAINES)
def test_e3_gather_comme_as_strided(graine):
    d = g.gen_e3(random.Random(graine))
    data = torch.tensor(d["data"], dtype=torch.float64)
    for c in d["cas"]:
        t = torch.as_strided(data, c["forme"], c["strides"], c["decalage"])
        assert g.ref_gather(d["data"], c) == t.flatten().tolist()


@pytest.mark.parametrize("graine", GRAINES)
def test_e4_softmax_marge_suffisante_en_float32(graine):
    d = g.gen_e4(random.Random(graine))
    vals = []
    for c in d["cas"]:
        t = torch.tensor(c["valeurs"], dtype=torch.float32).reshape(c["forme"])
        vals += torch.softmax(t, c["dim"]).flatten().tolist()
    assert g._reponse(vals) == g.e4_answer(d)


@pytest.mark.parametrize("graine", GRAINES)
def test_e5_produit_comme_torch_matmul(graine):
    d = g.gen_e5(random.Random(graine))
    reps = g.e5_answer(d)
    assert reps.count("impossible") == 2
    for c, rep in zip(d["cas"], reps, strict=True):
        a = torch.tensor(c["a"], dtype=torch.float64).reshape(c["a_forme"])
        b = torch.tensor(c["b"], dtype=torch.float64).reshape(c["b_forme"])
        try:
            r = torch.matmul(a, b)
        except RuntimeError:
            assert rep == "impossible"
            continue
        assert rep == [list(r.shape), [core.floor_milli(v) for v in r.flatten().tolist()]]


@pytest.mark.parametrize("graine", GRAINES)
def test_e6_somme_comme_torch_sum(graine):
    d, _cache, _code = g.gen_e6(random.Random(graine))
    t = torch.tensor(d["valeurs"], dtype=torch.float64).reshape(d["forme"])
    assert g.ref_sum_dim(d) == t.sum(d["dim"]).flatten().tolist()


rustc = pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo absent")


def _premiere_erreur(code: str, tmp_path) -> int:
    f = tmp_path / "extrait.rs"
    f.write_text(code, encoding="utf-8")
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
    assert len(set(codes)) <= 1, f"plusieurs erreurs différentes : {codes}"
    return codes[0] if codes else (0 if r.returncode == 0 else -1)


@rustc
def test_somme_correcte_compile(tmp_path):
    assert _premiere_erreur(g.SOMME_CORRECTE + "\nfn main() {}\n", tmp_path) == 0


@rustc
@pytest.mark.parametrize("cache", sorted(g.SOMME_CACHES))
def test_somme_bogue_ne_compile_pas(cache, tmp_path):
    code = g.SOMME_CORRECTE.replace(*g.SOMME_VISIBLE).replace(*g.SOMME_CACHES[cache])
    assert _premiere_erreur(code + "\nfn main() {}\n", tmp_path) == 596


def _gate(seed: int) -> dict:
    return {"porte": "S4a-2", "exercices": g.generate(random.Random(seed))}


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


def _dans_somme(old: str, new: str) -> tuple[str, str]:
    """Un bug de sum_dim appliqué à sa seule définition (`for k in 0..n` apparaît deux fois)."""
    return g.SOMME_CORRECTE, g.SOMME_CORRECTE.replace(old, new)


BUGS_RUST = {
    "E3": [
        ("data[offset + idx.iter()", "data[idx.iter()"),
        (
            "        let mut k = shape.len();\n        loop {\n            if k == 0 {\n"
            "                return out;\n            }\n            k -= 1;",
            "        let mut k = usize::MAX;\n        loop {\n            k = k.wrapping_add(1);\n"
            "            if k == shape.len() {\n                return out;\n            }",
        ),
        (".zip(strides).map(|(i, s)| i * s)", ".zip(strides).map(|(i, s)| i * s * 0 + i)"),
    ],
    "E4": [
        (
            "let max = (0..n).map(|k| data[pos(k)]).fold(f32::NEG_INFINITY, f32::max);",
            "let max = 0.0f32;",
        ),
        (
            "let max = (0..n).map(|k| data[pos(k)]).fold(f32::NEG_INFINITY, f32::max);",
            "let max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);",
        ),
        (
            "let pos = |k: usize| (o * n + k) * inner + i;",
            "let pos = |k: usize| o * n + k * inner + i;",
        ),
    ],
    "E5": [
        ("if x == y || y == 1 {", "if x == y {"),
        ("b[bb + p * n + j]", "b[bb + j * k + p]"),
        ("p[d] = if t == 1 { 0 } else { acc };", "p[d] = acc;"),
    ],
    "E6": [_dans_somme(old, new) for old, new in g.SOMME_CACHES.values()],
}


@rustc
@pytest.mark.parametrize("seed", [21, 22])
@pytest.mark.parametrize("ex_id", sorted(BUGS_RUST))
def test_chaque_bug_rust_ferme_la_porte(ex_id, seed, tmp_path):
    gate = _gate(seed)
    ref = s.reference_answers(gate)[ex_id]
    for i, (old, new) in enumerate(BUGS_RUST[ex_id]):
        assert s.REFERENCE_RS.count(old) == 1, old
        rep = _reponses_rust(gate, s.REFERENCE_RS.replace(old, new), tmp_path / str(i))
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
    (d / "porte" / "src" / "lib.rs").write_text("pub fn gather(", encoding="utf-8")
    rep = g.student_answers(gate, d)
    assert all(v is None for v in rep.values())
    assert "ne compile pas" in capsys.readouterr().out
