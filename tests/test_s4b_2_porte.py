"""Porte S4b-2 : références Python vérifiées contre S3 et PyTorch, harnais Rust avec candle.

Les tirages ne gardent que des données où chaque bug, simulé en Python, change la réponse. Ces tests
vérifient que la référence Python est celle des modules de S3 (nombres de paramètres de S3-1, S3-2
et S3-3, caches de S3-3, RoPE llama3 de S3-1, routeur de S3-3) et de PyTorch (attention, MLP), puis
la même chose sur du vrai Rust compilé avec candle : la référence Rust ouvre la porte, chaque
version fausse la ferme. Les tests marqués `rustc` compilent candle (une fois, dans
build/cargo-target).
"""

import dataclasses
import json
import math
import random
import re
import shutil
import tomllib

import pytest
import torch
import torch.nn.functional as F
from portelib import core, rust
from portelib.gates import s4b_2 as g
from portelib.solutions import s4b_2 as s
from s3 import s3_1_llama as L3
from s3 import s3_2_qwen3 as Q3
from s3 import s3_3_deepseek as DS

GRAINES = range(40)
rustc = pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo absent")


def _ex(graine: int) -> dict:
    return {e["id"]: e["donnees"] for e in g.generate(random.Random(graine))}


# ------------------------------------------------------------------ E1 et E2 : comptes


@pytest.mark.parametrize("graine", GRAINES)
def test_e1_comme_s3_1_et_s3_2(graine):
    d = g.gen_e1(random.Random(graine))
    c = d["config"]
    commun = {
        "vocab_size": c["vocab"],
        "d_model": c["d"],
        "n_layers": c["n_layer"],
        "n_heads": c["n_head"],
        "n_kv_heads": c["n_kv"],
        "hidden_dim": c["hidden"],
        "tie_embeddings": c["liee"],
    }
    if c["qk_norm"]:
        attendu = Q3.count_params(Q3.Qwen3Config(**commun, head_dim=c["head_dim"]))
    else:
        cfg = L3.LlamaConfig(**commun)
        assert cfg.head_dim == c["head_dim"]
        attendu = L3.count_params(cfg)
    cache = 2 * c["n_layer"] * c["n_kv"] * c["head_dim"] * d["tokens"] * 2
    assert g.e1_answer(d) == [attendu, cache]


def test_e1_vrais_modeles():
    smol = {"vocab": 49152, "d": 576, "n_layer": 30, "n_head": 9, "n_kv": 3, "head_dim": 64}
    smol |= {"hidden": 1536, "liee": True, "qk_norm": False}
    qwen = {"vocab": 151936, "d": 1024, "n_layer": 28, "n_head": 16, "n_kv": 8, "head_dim": 128}
    qwen |= {"hidden": 3072, "liee": True, "qk_norm": True}
    assert g.n_params_llama(smol) == 134_515_008
    assert g.n_params_llama(qwen) == 596_049_920
    # cache KV de SmolLM2 en float32 : 46 080 octets par token (CAP-S4B-011) ; en bf16, la moitié
    assert g.e1_answer({"config": smol, "tokens": 1})[1] == 46080 // 2


def test_e1_tirages_varies():
    vus = [g.gen_e1(random.Random(i))["config"] for i in range(60)]
    assert {c["qk_norm"] for c in vus} == {True, False}
    assert {c["liee"] for c in vus} == {True, False}
    assert any(c["head_dim"] * c["n_head"] != c["d"] for c in vus)


@pytest.mark.parametrize("graine", GRAINES)
def test_e2_comme_s3_3(graine):
    c = g.gen_e2(random.Random(graine))["config"]
    cfg = DS.DeepSeekV3Config(
        vocab_size=100,
        d_model=c["d"],
        n_layers=1,
        n_heads=c["n_head"],
        kv_lora_rank=c["kv_rang"],
        qk_nope_head_dim=c["nope"],
        qk_rope_head_dim=c["rope"],
        v_head_dim=c["v"],
        d_ff=0,  # bloc dense vide : la différence des deux comptes est le MLP du bloc MoE
        moe_d_ff=c["hidden_expert"],
        n_routed_experts=c["experts"],
        n_shared_experts=c["partages"],
        top_k=c["k"],
        n_group=c["groupes"],
        first_k_dense=0,
    )
    dense = dataclasses.replace(cfg, first_k_dense=1)
    total = DS.count_params(cfg) - DS.count_params(dense)
    actifs = DS.active_params(cfg) - DS.active_params(dense)
    mla = DS.mla_cache_bytes(cfg, T=1, bytes_per=1)
    mha = DS.mha_cache_bytes(cfg, T=1, bytes_per=1)
    assert g.e2_answer({"config": c}) == [total, actifs, mla, mha]


def test_e2_comme_le_fichier_du_mini_deepseek():
    """Les formes du fichier doré de S3-3 (un bloc MoE) donnent les mêmes comptes."""
    from safetensors.torch import load_file

    p = load_file(core.ROOT / "golden" / "S3-3" / "deepseek_mini.safetensors")
    cfg = p["cfg"].tolist()  # [V, C, L, h, qr, rk, nope, rp, v, H, Hm, E, S, K, G, TG, dense, ctx]
    c = {"d": cfg[1], "n_head": cfg[3], "kv_rang": cfg[5], "nope": cfg[6], "rope": cfg[7]}
    c |= {"v": cfg[8], "hidden_expert": cfg[10], "experts": cfg[11], "partages": cfg[12]}
    c |= {"k": cfg[13], "groupes": cfg[14]}
    pre = "w.layers.1."
    mlp = [k for k in p if k.startswith(pre + "mlp.") and "e_score_correction_bias" not in k]
    total = sum(p[k].numel() for k in mlp)
    un_expert = sum(p[k].numel() for k in mlp if ".experts.0." in k)
    actifs = total - (c["experts"] - c["k"]) * un_expert
    mla = p[pre + "self_attn.kv_a_proj_with_mqa.weight"].shape[0]
    mha = c["n_head"] * (c["nope"] + c["rope"] + c["v"])
    assert g.e2_answer({"config": c}) == [total, actifs, mla, mha]


# ------------------------------------------------------------------ E3 : RoPE de Llama 3.1


@pytest.mark.parametrize("graine", GRAINES)
def test_e3_comme_la_rope_de_s3_1(graine):
    d = g.gen_e3(random.Random(graine))
    facteur, bas, haut, contexte = d["reglages"]
    reglage = {"rope_type": "llama3", "factor": facteur, "low_freq_factor": bas}
    reglage |= {"high_freq_factor": haut, "original_max_position_embeddings": contexte}
    inv = L3.rope_inv_freq(d["dim"], d["theta"], reglage).double()
    assert g.frequences(d) == pytest.approx(inv.tolist(), rel=1e-6)
    pos = torch.arange(d["debut"], d["debut"] + d["t"], dtype=torch.float64)
    angles = pos[:, None] * torch.tensor(g.frequences(d), dtype=torch.float64)[None, :]
    emb = torch.cat([angles, angles], dim=-1)
    x = torch.tensor(d["x"], dtype=torch.float64).view(1, d["h"], d["t"], d["dim"])
    y = L3.apply_rope(x, emb.cos(), emb.sin()).reshape(-1)
    assert g.ref_rope(d) == pytest.approx(y.tolist(), abs=1e-12)


def test_e3_une_frequence_dans_la_bande_lissee():
    for graine in range(20):
        d = g.gen_e3(random.Random(graine))
        base = g.frequences(d, bug="sans_mise_a_l_echelle")
        f = g.frequences(d)
        facteur = d["reglages"][0]
        lisses = [b / a for a, b in zip(f, base, strict=True) if 1 + 1e-9 < b / a < facteur - 1e-9]
        assert len(lisses) == 1, (graine, [b / a for a, b in zip(f, base, strict=True)])


# ------------------------------------------------------------------ E4 : attention groupée


@pytest.mark.parametrize("graine", GRAINES)
def test_e4_comme_sdpa_avec_tetes_repetees(graine):
    d = g.gen_e4(random.Random(graine))
    hq, tq, hkv, tk, dk = d["hq"], d["tq"], d["hkv"], d["tk"], d["d"]
    q = torch.tensor(d["q"], dtype=torch.float64).view(hq, tq, dk)
    k = torch.tensor(d["k"], dtype=torch.float64).view(hkv, tk, dk)
    v = torch.tensor(d["v"], dtype=torch.float64).view(hkv, tk, dk)
    k, v = k.repeat_interleave(hq // hkv, 0), v.repeat_interleave(hq // hkv, 0)
    permis = torch.arange(tk)[None, :] <= (tk - tq + torch.arange(tq))[:, None]
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=permis).reshape(-1)
    assert g.ref_gqa(d) == pytest.approx(y.tolist(), abs=1e-12)


# ------------------------------------------------------------------ E5 : routeur


@pytest.mark.parametrize("graine", range(15))
def test_e5_comme_le_routeur_de_s3_3(graine):
    d = g.gen_e5(random.Random(graine))
    for c in d["cas"]:
        s_ = torch.tensor(c["s"], dtype=torch.float64)
        poids, idx = DS.route(
            torch.logit(s_)[None, :],
            torch.tensor(c["biais"], dtype=torch.float64),
            top_k=c["k"],
            n_group=c["groupes"],
            topk_group=c["gardes"],
            norm_topk_prob=True,
            scaling=c["echelle"],
        )
        experts, w = g.router(c)
        assert experts == idx[0].tolist()
        assert w == pytest.approx(poids[0].tolist(), rel=1e-5)


def test_e5_le_cas_a_douze_experts_separe_les_trois_notes_de_groupe():
    """Sur chaque tirage, les trois règles de groupe (meilleur seul, deux meilleurs, tous) donnent
    au moins deux réponses différentes au total (leçon d'ERR-0054)."""
    for graine in range(10):
        d = g.gen_e5(random.Random(graine))
        r = {b: g.e5_answer(d, bug=b) for b in ("groupe_meilleur_seul", "groupe_somme_de_tous")}
        assert g.e5_answer(d) not in r.values()


# ------------------------------------------------------------------ E6 : MLP de Llama


@pytest.mark.parametrize("graine", GRAINES)
def test_e6_comme_le_mlp_de_transformers(graine):
    import transformers

    d, _, _ = g.gen_e6(random.Random(graine))
    # une tête : transformers refuse sinon d = 4 avec ses 32 têtes par défaut (le MLP n'en a pas)
    cfg = transformers.LlamaConfig(
        hidden_size=d["d"], intermediate_size=d["h"], rms_norm_eps=1e-5, num_attention_heads=1
    )
    mlp = transformers.models.llama.modeling_llama.LlamaMLP(cfg).double()
    with torch.no_grad():
        mlp.gate_proj.weight.copy_(torch.tensor(d["gate"]).view(d["h"], d["d"]))
        mlp.up_proj.weight.copy_(torch.tensor(d["up"]).view(d["h"], d["d"]))
        mlp.down_proj.weight.copy_(torch.tensor(d["down"]).view(d["d"], d["h"]))
        x = torch.tensor(d["x"], dtype=torch.float64).view(d["t"], d["d"])
        # RMSNorm écrite ici en float64 : LlamaRMSNorm de transformers passe en float32 même sur
        # une entrée float64 (écart de 1e-7, mesuré), ce qui ne dirait rien de la référence
        z = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * torch.tensor(d["gain"])
        y = (x + mlp(z)).reshape(-1)
    assert g.ref_mlp(d) == pytest.approx(y.tolist(), abs=1e-12)


def test_e6_le_code_a_corriger_contient_un_bug_cache():
    for graine in range(10):
        _, cache, code = g.gen_e6(random.Random(graine))
        assert code.count(g.MLP_VISIBLE[1]) == 1
        assert g.MLP_CACHES[cache][1] in code


# ------------------------------------------------------------------ tous les bugs, la génération


@pytest.mark.parametrize("graine", range(20))
def test_chaque_bug_python_change_la_reponse(graine):
    ex = _ex(graine)
    for eid, bugs, fn in (
        ("E3", g.BUGS_E3, g.e3_answer),
        ("E4", g.BUGS_E4, g.e4_answer),
        ("E5", g.BUGS_E5, g.e5_answer),
        ("E6", g.MLP_CACHES, g.e6_answer),
    ):
        ref = fn(ex[eid])
        for b in bugs:
            assert core.safe_call(lambda b=b, f=fn, e=ex[eid]: f(e, bug=b)) != ref, (eid, b)


def test_reponses_discretes():
    """crypto.canon refuse les flottants : toutes les réponses de référence sont entières."""
    for graine in range(10):
        gate = {"porte": "S4b-2", "exercices": g.generate(random.Random(graine))}
        ref = s.reference_answers(gate)
        for k in ("E1", "E2", "E3", "E4", "E5", "E6"):
            assert all(isinstance(x, int) for x in ref[k]), k
        json.dumps(ref)


def test_generation_rapide():
    import time

    debut = time.perf_counter()
    for graine in range(20):
        g.generate(random.Random(graine))
    assert time.perf_counter() - debut < 5


def test_cargo_toml_de_la_porte_et_de_la_crate_meme_candle():
    porte = tomllib.loads(g.CARGO_TOML)["dependencies"]
    crate = tomllib.loads((core.ROOT / "rust" / "s4b-2-modeles" / "Cargo.toml").read_text())
    assert porte == {k: crate["dependencies"][k] for k in porte}
    assert porte == {"candle-core": f"={g.CANDLE}", "candle-nn": f"={g.CANDLE}"}


# ------------------------------------------------------------------ Rust avec candle


def _gate(seed: int) -> dict:
    return {"porte": "S4b-2", "exercices": g.generate(random.Random(seed))}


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


ENTETE = "use candle_core::{D, DType, Device, Result, Tensor};\n\n"


def _erreurs(lib_rs: str, tmp_path) -> list[int]:
    ok, sortie = _compiler(
        lib_rs, f"#[allow(unused_imports)]\nuse {g.PAQUET}::*;\nfn main() {{}}\n", tmp_path
    )
    return [] if ok else sorted({int(c) for c in re.findall(r"error\[E(\d{4})\]", sortie)}) or [-1]


@rustc
def test_mlp_correct_compile(tmp_path):
    assert _erreurs(ENTETE + g.MLP_CORRECT, tmp_path) == []


@rustc
@pytest.mark.parametrize("cache", sorted(g.MLP_CACHES))
def test_mlp_bogue_ne_compile_pas(cache, tmp_path):
    code = g.MLP_CORRECT.replace(*g.MLP_VISIBLE).replace(*g.MLP_CACHES[cache])
    # une seule cause : `t` appelé sur un Result (E0599)
    assert _erreurs(ENTETE + code, tmp_path) == [599]


CODE = ("E3", "E4", "E5", "E6")


@rustc
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_reference_rust_egale_reference_python(seed, tmp_path):
    gate = _gate(seed)
    ref = s.reference_answers(gate)
    rep = _reponses_rust(gate, s.REFERENCE_RS, tmp_path)
    for k in CODE:
        assert rep[k] == ref[k], k


def _dans_mlp(old: str, new: str) -> tuple[str, str]:
    return g.MLP_CORRECT, g.MLP_CORRECT.replace(old, new)


BUGS_RUST = {
    "E3": [
        ("if onde < contexte / haut {", "if onde > 0.0 {"),
        ("(1.0 - s) * f / facteur + s * f", "(1.0 - s) * f + s * f"),
        ("(debut + p) as f64 * f", "p as f64 * f"),
        (
            "let ra = (a.broadcast_mul(&c)? - b.broadcast_mul(&s)?)?;",
            "let ra = (a.broadcast_mul(&c)? + b.broadcast_mul(&s)?)?;",
        ),
    ],
    "E4": [
        (
            ".unsqueeze(1)?\n            .broadcast_as((hkv, g, tk, d))?",
            ".unsqueeze(0)?\n            .broadcast_as((g, hkv, tk, d))?",
        ),
        ("u8::from(j <= tk - tq + a)", "u8::from(j <= a)"),
        (
            "let scores = (q.matmul(&k.t()?)? / (d as f64).sqrt())?;",
            "let scores = q.matmul(&k.t()?)?;",
        ),
    ],
    "E5": [
        ("f64::from(a) + f64::from(b)", "f64::from(a)"),
        ("v.iter().take(2).sum()", "v.iter().take(1).sum()"),
        ("v.iter().take(2).sum()", "v.iter().sum()"),
        (".filter(|e| gardes.contains(&(e / par)))", ".filter(|_| true)"),
        ("(f64::from(s[e]) / total * echelle)", "(f64::from(s[e]) / total)"),
    ],
    "E6": [_dans_mlp(old, new) for old, new in g.MLP_CACHES.values()],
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
    (d / "porte" / "src" / "lib.rs").write_text("pub fn rope_llama3(", encoding="utf-8")
    rep = g.student_answers(gate, d)
    assert all(v is None for v in rep.values())
    assert "ne compile pas" in capsys.readouterr().out


def test_routage_illisible_refuse():
    assert g._routage_eleve([1.0, 0.5], 2) is None  # deux nombres pour k = 2 : il en faut quatre
    assert g._routage_eleve([1.5, 0.5], 1) is None  # un expert doit être un entier
    assert g._routage_eleve([3.0, math.inf], 1) == [g.NON_FINI]
    assert g._routage_eleve([3.0, 0.75], 1) == [3, 750]
