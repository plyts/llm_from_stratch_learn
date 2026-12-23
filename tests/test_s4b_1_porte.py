"""Porte S4b-1 : références Python vérifiées contre PyTorch et candle, harnais Rust avec candle.

Les tirages ne gardent que des données où chaque bug, simulé en Python, change la réponse. Ces tests
vérifient que la référence Python est celle de PyTorch (cross_entropy, autograd, attention causale),
du GPTModel de S1-6 (nombre de paramètres) et d'arrondis écrits sans torch (struct et bits), puis la
même chose sur du vrai Rust compilé avec candle : la référence Rust ouvre la porte, chaque version
fausse la ferme. Les tests marqués `rustc` compilent candle (une fois, dans build/cargo-target).
"""

import math
import random
import re
import shutil
import struct
import tomllib

import pytest
import torch
import torch.nn.functional as F
from portelib import core, rust
from portelib.gates import s4b_1 as g
from portelib.solutions import s4b_1 as s

GRAINES = range(40)
rustc = pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo absent")


# ------------------------------------------------------------------ références Python


@pytest.mark.parametrize("graine", GRAINES)
def test_e1_comme_pytorch(graine):
    """torch et candle ont la même règle (strides, décalage, contiguïté sans les tailles 1)."""
    d = g.gen_e1(random.Random(graine))
    x = torch.arange(math.prod(d["forme"])).reshape(d["forme"])
    for v in d["vues"]:
        if v[0] == "transpose":
            x = x.transpose(v[1], v[2])
        elif v[0] == "narrow":
            x = x.narrow(v[1], v[2], v[3])
        else:
            x = x.permute(*v[1])
    attendu = [*x.stride(), x.storage_offset(), int(x.is_contiguous()), int(x[tuple(d["indice"])])]
    assert g.e1_answer(d) == attendu


def test_e1_contiguite_et_tailles_1():
    assert g.est_contigu([2, 1, 3], [3, 99, 1]) and not g.est_contigu([2, 3], [1, 2])
    assert g.est_contigu([1, 4], [1, 1]) and not g.est_contigu([3, 2], [1, 3])


def test_e1_tirages_varies():
    rep = [g.e1_answer(g.gen_e1(random.Random(i))) for i in range(200)]
    assert {r[4] for r in rep} == {0, 1}, "contigu et non contigu doivent tous deux sortir"


@pytest.mark.parametrize("graine", range(12))
def test_e2_parametres_comme_le_gptmodel_de_s1_6(graine):
    from s1.s1_6_gpt import GPTConfig, GPTModel

    d = g.gen_e2(random.Random(graine))
    c = d["config"]
    cfg = GPTConfig(
        vocab_size=c["vocab"],
        context_length=c["ctx"],
        d_model=c["d"],
        n_heads=c["n_head"],
        n_layers=c["n_layer"],
        dropout=0.0,
        tie_weights=True,
    )
    with torch.device("meta"):
        modele = GPTModel(cfg)
    n = sum(p.numel() for p in modele.parameters())  # le poids lié n'est compté qu'une fois
    assert g.e2_answer(d)[:2] == [n, 2 * n]


def test_e2_gpt2_124m_et_cache():
    gpt2 = {"vocab": 50257, "ctx": 1024, "d": 768, "n_head": 12, "n_layer": 12}
    assert g.n_params_gpt2(gpt2) == 124_439_808  # CAP-S4B-004 : n_params de candle
    d = {"config": gpt2, "lots": 1, "tokens": 1024}
    assert g.e2_answer(d)[2] == 2 * 12 * 1024 * 768 * 2  # 37,7 Mo : K et V, 12 blocs, f16


def _bf16_a_la_main(x: float) -> float:
    """Arrondi au plus proche, égalités vers le pair, sur les 16 bits de poids fort du float32."""
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", b))[0]


def _f16_par_struct(x: float) -> float:
    try:
        return struct.unpack("<e", struct.pack("<e", x))[0]  # même règle, sans torch
    except OverflowError:
        return math.copysign(math.inf, x)


@pytest.mark.parametrize("graine", GRAINES)
def test_e3_arrondis_comme_bits_et_struct(graine):
    d = g.gen_e3(random.Random(graine))
    xs = d["valeurs"]
    attendu = [_bf16_a_la_main(x) for x in xs] + [_f16_par_struct(x) for x in xs]
    assert g.e3_answer(d) == [g.bits_f32(v) for v in attendu]


def test_e3_cas_connus():
    assert g.ref_arrondis([1 / 3])[:1] == [0.333984375]  # golden S4b-1, CAP de la sonde
    assert g.ref_arrondis([70000.0])[1] == math.inf
    assert g.ref_arrondis([1.00390625])[:1] == [1.0]  # égalité : vers le pair


@pytest.mark.parametrize("graine", GRAINES)
def test_e4_comme_cross_entropy(graine):
    d = g.gen_e4(random.Random(graine))
    for c in d["cas"]:
        x = torch.tensor(c["logits"], dtype=torch.float64).reshape(c["n"], c["c"])
        attendu = F.cross_entropy(x, torch.tensor(c["cibles"])).item()
        assert g.ref_entropie(c) == pytest.approx(attendu, abs=1e-9)
    assert max(abs(v) for v in d["cas"][1]["logits"]) > 900  # le lot décalé l'est vraiment


@pytest.mark.parametrize("graine", GRAINES)
def test_e5_comme_autograd(graine):
    d = g.gen_e5(random.Random(graine))
    x = torch.tensor(d["x"], dtype=torch.float64).reshape(d["n"], d["d"])
    w = torch.tensor(d["w"], dtype=torch.float64).reshape(d["d"], d["k"]).requires_grad_()
    torch.tanh(x @ w).pow(2).mean().backward()
    assert g.ref_gradient(d) == pytest.approx(w.grad.flatten().tolist(), abs=1e-12)


@pytest.mark.parametrize("graine", GRAINES)
def test_e6_comme_sdpa_causal(graine):
    d, _cache, _code = g.gen_e6(random.Random(graine))
    t, dm, h = d["t"], d["d"], d["n_head"]
    qkv = torch.tensor(d["qkv"], dtype=torch.float64).reshape(t, 3 * dm)
    q, k, v = (
        qkv[:, i * dm : (i + 1) * dm].reshape(t, h, dm // h).transpose(0, 1) for i in range(3)
    )
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1).reshape(t * dm)
    assert g.ref_attention(d) == pytest.approx(y.tolist(), abs=1e-12)


def test_e6_le_code_a_corriger_contient_un_bug_cache():
    for graine in range(10):
        d, cache, code = g.gen_e6(random.Random(graine))
        assert code.count(g.ATTENTION_VISIBLE[1]) == 1
        assert g.ATTENTION_CACHES[cache][1] in code and d["n_head"] >= 2


@pytest.mark.parametrize("graine", range(20))
def test_chaque_bug_python_change_la_reponse(graine):
    gate = _gate(graine)
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    for eid, bugs, fn in (
        ("E3", g.BUGS_E3, g.e3_answer),
        ("E4", g.BUGS_E4, g.e4_answer),
        ("E5", g.BUGS_E5, g.e5_answer),
        ("E6", g.ATTENTION_CACHES, g.e6_answer),
    ):
        ref = fn(ex[eid])
        for b in bugs:
            assert core.safe_call(lambda b=b, f=fn, e=ex[eid]: f(e, bug=b)) != ref, (eid, b)


def test_generation_rapide():
    import time

    debut = time.perf_counter()
    for graine in range(20):
        g.generate(random.Random(graine))
    assert time.perf_counter() - debut < 5


def test_cargo_toml_de_la_porte_et_de_la_crate_meme_candle():
    porte = tomllib.loads(g.CARGO_TOML)["dependencies"]
    crate = tomllib.loads((core.ROOT / "rust" / "s4b-1-candle" / "Cargo.toml").read_text())
    assert (
        porte
        == {k: crate["dependencies"][k] for k in porte}
        == {
            "candle-core": f"={g.CANDLE}",
            "candle-nn": f"={g.CANDLE}",
        }
    )


# ------------------------------------------------------------------ Rust avec candle


def _gate(seed: int) -> dict:
    return {"porte": "S4b-1", "exercices": g.generate(random.Random(seed))}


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


@rustc
def test_disposition_candle_egale_reference_python(tmp_path):
    """E1 contre candle lui-même : la vue de l'énoncé, construite par candle, relue par layout()."""
    tirages = [g.gen_e1(random.Random(i)) for i in range(25)]
    corps = []
    for i, d in enumerate(tirages):
        a, b, c = d["forme"]
        idx = ", ".join(str(x) for x in d["indice"])
        corps.append(
            f"    let t = Tensor::arange(0f32, {a * b * c}.0, &Device::Cpu)?.reshape(({a}, {b}, {c}))?;\n"
            f"    let v = {g.vues_rust(d['vues'])};\n"
            f"    let p = v.i(({idx}))?.to_scalar::<f32>()? as usize;\n"
            f'    let s = v.stride();\n    println!("E1.{i} ok {{}} {{}} {{}} {{}} {{}} {{}}", s[0], s[1], s[2], '
            f"v.layout().start_offset(), u8::from(v.is_contiguous()), p);\n"
        )
    lib = (
        "use candle_core::{Device, IndexOp, Result, Tensor};\n\npub fn dispositions() -> Result<()> {\n"
        + "".join(corps)
        + "    Ok(())\n}\n"
    )
    ok, sortie = _compiler(
        lib, f"fn main() {{\n    {g.PAQUET}::dispositions().unwrap();\n}}\n", tmp_path
    )
    assert ok, sortie[-3000:]
    lues = g.lire_sorties(sortie)
    for i, d in enumerate(tirages):
        assert [int(x) for x in lues[f"E1.{i}"]] == g.e1_answer(d), d


@rustc
def test_attention_correcte_compile(tmp_path):
    assert _erreurs(ENTETE + g.ATTENTION_CORRECTE, tmp_path) == []


@rustc
@pytest.mark.parametrize("cache", sorted(g.ATTENTION_CACHES))
def test_attention_bogue_ne_compile_pas(cache, tmp_path):
    code = g.ATTENTION_CORRECTE.replace(*g.ATTENTION_VISIBLE).replace(*g.ATTENTION_CACHES[cache])
    # une seule cause, deux messages : `matmul` sur un Result (E0599), &Result passé pour un
    # &Tensor (E0308)
    assert _erreurs(ENTETE + code, tmp_path) == [308, 599]


CODE = ("E3", "E4", "E5", "E6")


@rustc
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_reference_rust_egale_reference_python(seed, tmp_path):
    gate = _gate(seed)
    ref = s.reference_answers(gate)
    rep = _reponses_rust(gate, s.REFERENCE_RS, tmp_path)
    for k in CODE:
        assert rep[k] == ref[k], k


def _dans_attention(old: str, new: str) -> tuple[str, str]:
    return g.ATTENTION_CORRECTE, g.ATTENTION_CORRECTE.replace(old, new)


BUGS_RUST = {
    "E3": [
        ("t.to_dtype(DType::BF16)?", "t.to_dtype(DType::F16)?"),
        (
            "out.extend(t.to_dtype(DType::F16)",
            "out.extend(t.clamp(-65504f32, 65504f32)?.to_dtype(DType::F16)",
        ),
        ("t.to_dtype(DType::BF16)?.to_dtype(DType::F32)?", "t.to_dtype(DType::F32)?"),
    ],
    "E4": [
        ("let z = x.broadcast_sub(&x.max_keepdim(1)?)?;", "let z = x.clone();"),
        ("        .mean_all()?\n        .to_scalar", "        .sum_all()?\n        .to_scalar"),
        ("&z.exp()?.sum_keepdim(1)?.log()?", "&z.exp()?.sum_keepdim(0)?.log()?"),
        ("        .neg()?\n", ""),
    ],
    "E5": [
        (".tanh()?.sqr()?.mean_all()?", ".tanh()?.sqr()?.sum_all()?"),
        (".tanh()?.sqr()?.mean_all()?", ".tanh()?.mean_all()?"),
        (".tanh()?.sqr()?.mean_all()?", ".sqr()?.mean_all()?"),
    ],
    "E6": [_dans_attention(old, new) for old, new in g.ATTENTION_CACHES.values()],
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
    (d / "porte" / "src" / "lib.rs").write_text("pub fn arrondis(", encoding="utf-8")
    rep = g.student_answers(gate, d)
    assert all(v is None for v in rep.values())
    assert "ne compile pas" in capsys.readouterr().out
