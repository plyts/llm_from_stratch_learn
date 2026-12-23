"""Porte S4a-1 : extraits vérifiés par le vrai rustc, harnais Rust, et bugs connus vus en Rust.

Les tirages ne gardent que des données où chaque bug, simulé en Python, change la réponse. Ces tests
vérifient la même chose sur du vrai Rust compilé : la référence Rust ouvre la porte, chaque version
fausse la ferme.
"""

import json
import random
import shutil
import subprocess

import pytest
from portelib import core, rust
from portelib.gates import s4a_1 as g
from portelib.solutions import s4a_1 as s

pytestmark = pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo absent")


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


@pytest.mark.parametrize("i", range(len(g.EXTRAITS)))
def test_extrait_verdict_de_rustc(i, tmp_path):
    code, attendu = g.EXTRAITS[i]
    assert _premiere_erreur(code, tmp_path) == attendu


@pytest.mark.parametrize("cache", sorted(g.LN_CACHES))
def test_layer_norm_bogue_ne_compile_pas(cache, tmp_path):
    code = g.LN_CORRECT.replace(*g.LN_VISIBLE).replace(*g.LN_CACHES[cache])
    assert _premiere_erreur(code + "\nfn main() {}\n", tmp_path) == 499


def _gate(seed: int) -> dict:
    return {"porte": "S4a-1", "exercices": g.generate(random.Random(seed))}


def _reponses_rust(gate, lib_rs: str, tmp_path) -> dict:
    src = tmp_path / "src"
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir(parents=True)
    (src / "lib.rs").write_text(lib_rs, encoding="utf-8")
    ok, sortie = rust.executer_harnais(src, g.harnais(gate), tmp_path / "crate", g.PAQUET)
    assert ok, sortie[-3000:]
    return g.answers_from_outputs(gate, g.lire_sorties(sortie))


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_reference_rust_egale_reference_python(seed, tmp_path):
    gate = _gate(seed)
    ref = s.reference_answers(gate)
    rep = _reponses_rust(gate, s.REFERENCE_RS, tmp_path)
    for k in ("E2", "E3", "E4", "E5"):
        assert rep[k] == ref[k], k


BUGS_RUST = {
    "E2": [
        (
            "let lse = xs.iter().map(|&x| (x - max).exp()).sum::<f32>().ln();\n"
            "    xs.iter().map(|&x| x - max - lse).collect()",
            "let s: f32 = xs.iter().map(|&x| x.exp()).sum();\n    let _ = max;\n"
            "    xs.iter().map(|&x| (x.exp() / s).ln()).collect()",
        ),
        (
            "let lse = xs.iter().map(|&x| (x - max).exp()).sum::<f32>().ln();\n"
            "    xs.iter().map(|&x| x - max - lse).collect()",
            "let s: f32 = xs.iter().map(|&x| (x - max).exp()).sum();\n"
            "    xs.iter().map(|&x| ((x - max).exp() / s).ln()).collect()",
        ),
        ("xs.iter().map(|&x| x - max - lse).collect()", "xs.iter().map(|&x| x - lse).collect()"),
    ],
    "E3": [
        ("self.base * (step + 1) as f32", "self.base * step as f32"),
        ("/ span).min(1.0);", "/ span);"),
        ("let span = (self.total - self.warmup).max(1) as f32;", "let span = self.total as f32;"),
    ],
    "E4": [
        ("if k > n {", "if k >= n {"),
        ("logits[b].total_cmp(&logits[a])", "logits[a].total_cmp(&logits[b])"),
        ("position(|x| !x.is_finite())", "position(|x| x.is_infinite())"),
        (
            "idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));",
            "idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(b.cmp(&a)));",
        ),
    ],
    "E5": [(old, new) for old, new in g.LN_CACHES.values()],
}


@pytest.mark.parametrize("seed", [21, 22])
@pytest.mark.parametrize("ex_id", sorted(BUGS_RUST))
def test_chaque_bug_rust_ferme_la_porte(ex_id, seed, tmp_path):
    gate = _gate(seed)
    ref = s.reference_answers(gate)[ex_id]
    for i, (old, new) in enumerate(BUGS_RUST[ex_id]):
        assert s.REFERENCE_RS.count(old) == 1, old
        rep = _reponses_rust(gate, s.REFERENCE_RS.replace(old, new), tmp_path / str(i))
        assert rep[ex_id] != ref, f"{ex_id} : le bug {new!r} passe"


def test_squelette_compile_et_ne_repond_rien(tmp_path):
    gate = _gate(31)
    rep = _reponses_rust(gate, g.SKELETON, tmp_path)
    assert rep == {"E2": None, "E3": None, "E4": None, "E5": None}


def test_code_qui_ne_compile_pas(tmp_path, capsys):
    gate = _gate(32)
    d = tmp_path / "eleve"
    (d / "porte" / "src").mkdir(parents=True)
    (d / "porte" / "src" / "lib.rs").write_text("pub fn log_softmax(", encoding="utf-8")
    rep = g.student_answers(gate, d)
    assert all(v is None for v in rep.values())
    assert "ne compile pas" in capsys.readouterr().out


def test_boucle_sans_fin_coupee(tmp_path):
    gate = _gate(33)
    src = tmp_path / "src"
    src.mkdir()
    lib = s.REFERENCE_RS.replace(
        "pub fn log_softmax(xs: &[f32]) -> Vec<f32> {\n",
        "pub fn log_softmax(xs: &[f32]) -> Vec<f32> {\n    loop {}\n    #[allow(unreachable_code)]\n",
    )
    (src / "lib.rs").write_text(lib, encoding="utf-8")
    ok, sortie = rust.executer_harnais(src, g.harnais(gate), tmp_path / "c", g.PAQUET, delai=2)
    assert ok and sortie == ""


def test_init_ecrit_une_crate_qui_compile(tmp_path, monkeypatch):
    import importlib

    cli = importlib.import_module("porte_cli")
    monkeypatch.setattr(cli, "STATE", tmp_path / "state.json")
    d = tmp_path / "eleve"
    assert cli.main(["init", "S4a-1", "--dossier", str(d)]) == 0
    for rel in g.INIT_FILES:
        assert (d / rel).exists(), rel
    r = subprocess.run(
        ["cargo", "build", "--offline", "--quiet"],
        cwd=d / "porte",
        env={**__import__("os").environ, "CARGO_TARGET_DIR": str(rust.TARGET)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr[-2000:]
