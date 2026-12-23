"""Porte S4a-3 : références Python vérifiées contre PyTorch (autograd), harnais Rust, bugs connus vus en Rust.

Les tirages ne gardent que des données où chaque bug, simulé en Python, change la réponse. Ces tests
vérifient que la référence Python est celle de PyTorch (autograd en float64), que les marges tiennent
en float32 (le même calcul fait par PyTorch en float32 donne les mêmes floor(1000·x)), puis la même
chose sur du vrai Rust compilé : la référence Rust ouvre la porte, chaque version fausse la ferme.
"""

import json
import math
import random
import shutil
import subprocess

import pytest
import torch
import torch.nn.functional as F
from portelib import core, rust
from portelib.gates import s4a_3 as g
from portelib.solutions import s4a_3 as s

GRAINES = range(40)


@pytest.mark.parametrize("graine", GRAINES)
def test_e1_gradients_comme_autograd(graine):
    d = g.gen_e1(random.Random(graine))
    attendu = []
    for p in d["points"]:
        a, b, c = (torch.tensor(float(x), dtype=torch.float64, requires_grad=True) for x in p)
        v = torch.relu(a * b + c)
        f = v * v * a + v * b - b * c
        f.backward()
        attendu += [f.item(), a.grad.item(), b.grad.item(), c.grad.item()]
    assert g.e1_answer(d) == [int(x) for x in attendu]
    assert all(float(x).is_integer() for x in attendu)


@pytest.mark.parametrize("graine", GRAINES)
def test_e2_comme_sum_to_size(graine):
    d = g.gen_e2(random.Random(graine))
    gt = torch.tensor(d["g"], dtype=torch.float64).reshape(d["forme"])
    for cible, rep in zip(d["cibles"], g.e2_answer(d), strict=True):
        assert rep == [int(x) for x in gt.sum_to_size(cible).flatten().tolist()], cible


def _bande_torch(c: dict, dtype) -> list[float]:
    vals = [torch.tensor(v, dtype=dtype, requires_grad=True) for v in c["feuilles"]]
    feuilles = list(vals)
    for kind, i, j in c["ops"]:
        x, y = vals[i], vals[j]
        vals.append(
            {
                "add": lambda x=x, y=y: x + y,
                "sub": lambda x=x, y=y: x - y,
                "mul": lambda x=x, y=y: x * y,
                "div": lambda x=x, y=y: x / y,
                "tanh": lambda x=x: torch.tanh(x),
                "exp": lambda x=x: torch.exp(x),
                "relu": lambda x=x: torch.relu(x),
            }[kind]()
        )
    grads = torch.autograd.grad(vals[-1], feuilles, allow_unused=True)
    return [0.0 if gr is None else gr.item() for gr in grads]


@pytest.mark.parametrize("graine", GRAINES)
def test_e3_bande_comme_autograd(graine):
    d = g.gen_e3(random.Random(graine))
    for c in d["cas"]:
        assert g.ref_tape(c) == pytest.approx(_bande_torch(c, torch.float64), rel=1e-9, abs=1e-12)
    # la marge tient en float32 : PyTorch float32 donne les mêmes floor(1000·g)
    f32 = [x for c in d["cas"] for x in _bande_torch(c, torch.float32)]
    assert g._reponse(f32) == g.e3_answer(d)


@pytest.mark.parametrize("graine", GRAINES)
def test_e3_bandes_avec_noeuds_partages(graine):
    d = g.gen_e3(random.Random(graine))
    for c in d["cas"]:
        usages = [x for _, i, j in c["ops"] for x in {i, j}]
        assert any(usages.count(n) > 1 for n in set(usages)), c


@pytest.mark.parametrize("graine", GRAINES)
def test_e4_comme_autograd_matmul(graine):
    d = g.gen_e4(random.Random(graine))
    nb, m, k, n = d["dims"]
    a = torch.tensor(d["a"], dtype=torch.float64).reshape(nb, m, k).requires_grad_()
    b = torch.tensor(d["b"], dtype=torch.float64).reshape(k, n).requires_grad_()
    gt = torch.tensor(d["g"], dtype=torch.float64).reshape(nb, m, n)
    (a @ b).backward(gt)
    assert g.ref_matmul_backward(d) == a.grad.flatten().tolist() + b.grad.flatten().tolist()


def _entropie_torch(d: dict, dtype) -> list[float]:
    x = torch.tensor(d["logits"], dtype=dtype).reshape(d["n"], d["c"]).requires_grad_()
    perte = F.cross_entropy(x, torch.tensor(d["cibles"]))
    perte.backward()
    return [perte.item(), *(x.grad * d["n"]).flatten().tolist()]


@pytest.mark.parametrize("graine", GRAINES)
def test_e5_comme_cross_entropy(graine):
    d = g.gen_e5(random.Random(graine))
    assert g.ref_cross_entropy(d) == pytest.approx(_entropie_torch(d, torch.float64), abs=1e-12)
    assert g._reponse(_entropie_torch(d, torch.float32)) == g.e5_answer(d)
    assert max(d["logits"]) > 100
    assert g.e5_answer(d, bug="max_oublie") == [g.NON_FINI]


def _sgd_torch(d: dict, dtype) -> list[float]:
    w = torch.tensor(d["w0"], dtype=dtype, requires_grad=True)
    b = torch.tensor(d["b0"], dtype=dtype, requires_grad=True)
    xs, ys = torch.tensor(d["xs"], dtype=dtype), torch.tensor(d["ys"], dtype=dtype)
    opt = torch.optim.SGD([w, b], lr=d["lr"])
    for _ in range(d["pas"]):
        opt.zero_grad()
        ((w * xs + b - ys) ** 2).mean().backward()
        opt.step()
    return [w.item(), b.item()]


@pytest.mark.parametrize("graine", GRAINES)
def test_e6_comme_torch_sgd(graine):
    d, _cache, _code = g.gen_e6(random.Random(graine))
    assert g.ref_train(d) == pytest.approx(_sgd_torch(d, torch.float64), rel=1e-12)
    assert g._reponse(_sgd_torch(d, torch.float32)) == g.e6_answer(d)


@pytest.mark.parametrize("graine", GRAINES)
def test_e6_le_gradient_non_remis_a_zero_change_tout(graine):
    d, _cache, _code = g.gen_e6(random.Random(graine))
    assert g.e6_answer(d, bug="zero_grad_oublie") != g.e6_answer(d)
    assert all(math.isfinite(v) for v in g.ref_train(d))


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
def test_sgd_correct_compile(tmp_path):
    assert _premiere_erreur(g.SGD_CORRECT + "\nfn main() {}\n", tmp_path) == 0


@rustc
@pytest.mark.parametrize("cache", sorted(g.SGD_CACHES))
def test_sgd_bogue_ne_compile_pas(cache, tmp_path):
    code = g.SGD_CORRECT.replace(*g.SGD_VISIBLE).replace(*g.SGD_CACHES[cache])
    assert _premiere_erreur(code + "\nfn main() {}\n", tmp_path) == 384


@rustc
@pytest.mark.parametrize("cache", sorted(g.SGD_CACHES))
def test_sgd_bug_cache_compile(cache, tmp_path):
    """Le bug caché seul compile : le compilateur ne le voit pas."""
    code = g.SGD_CORRECT.replace(*g.SGD_CACHES[cache])
    assert _premiere_erreur(code + "\nfn main() {}\n", tmp_path) == 0


def _gate(seed: int) -> dict:
    return {"porte": "S4a-3", "exercices": g.generate(random.Random(seed))}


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


def _dans_sgd(old: str, new: str) -> tuple[str, str]:
    return g.SGD_CORRECT, g.SGD_CORRECT.replace(old, new)


BUGS_RUST = {
    "E3": [
        (
            "grads[i] += g * y;\n                grads[j] += g * x;",
            "grads[i] = g * y;\n                grads[j] = g * x;",
        ),
        ("ops.iter().enumerate().rev()", "ops.iter().enumerate()"),
        ('"tanh" => grads[i] += g * (1.0 - s * s),', '"tanh" => grads[i] += g * (1.0 - s),'),
        ("grads[j] -= g * x / (y * y);", "grads[j] += g * x / (y * y);"),
    ],
    "E4": [
        (
            "da[(t * m + i) * k + p] += gij * b[p * n + j];",
            "da[(t * m + i) * k + p] += gij * b[j * k + p];",
        ),
        (
            "db[p * n + j] += a[(t * m + i) * k + p] * gij;",
            "db[p * n + j] += a[t * m * k + p * m + i] * gij;",
        ),
        ("da[(t * m + i) * k + p] += gij", "da[t * m * k + p * m + i] += gij"),
        (
            "db[p * n + j] += a[(t * m + i) * k + p] * gij;",
            "if t == 0 {\n                        db[p * n + j] += a[(t * m + i) * k + p] * gij;\n                    }",
        ),
    ],
    "E5": [
        ("let max = ligne.iter().copied().fold(f32::NEG_INFINITY, f32::max);", "let max = 0.0f32;"),
        ("grad.push((ej / s - un_chaud) / n as f32);", "grad.push(ej / s - un_chaud);"),
        (
            "let un_chaud = if j == t { 1.0 } else { 0.0 };",
            "let un_chaud = if j == t { 0.0 } else { 0.0 };",
        ),
        ("perte -= ligne[t] - max - s.ln();", "perte -= ligne[t] - max;"),
    ],
    "E6": [_dans_sgd(old, new) for old, new in g.SGD_CACHES.values()],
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
    (d / "porte" / "src" / "lib.rs").write_text("pub fn grad_tape(", encoding="utf-8")
    rep = g.student_answers(gate, d)
    assert all(v is None for v in rep.values())
    assert "ne compile pas" in capsys.readouterr().out
