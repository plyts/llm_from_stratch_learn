"""Porte S4a-4 : références Python vérifiées contre safetensors, transformers et PyTorch, harnais
Rust, bugs connus vus en Rust.

Les tirages ne gardent que des données où chaque bug, simulé en Python, change la réponse. Ces tests
vérifient que la référence Python est celle d'une bibliothèque indépendante (le lecteur safetensors
officiel, le GPT2LMHeadModel et le cache de transformers, les fonctions de PyTorch en float64), que
les marges tiennent en float32 (le même calcul fait par PyTorch en float32 donne les mêmes
floor(1000·x)), puis la même chose sur du vrai Rust compilé : la référence Rust ouvre la porte,
chaque version fausse la ferme.
"""

import json
import random
import shutil
import subprocess

import pytest
import torch
import torch.nn.functional as F
from portelib import core, rust
from portelib.gates import s4a_4 as g
from portelib.solutions import s4a_4 as s

GRAINES = range(40)


# ------------------------------------------------------------------ E1 : safetensors


def _fichier_e1(d: dict, tmp_path):
    """Écrit le fichier entier (en-tête de la porte + données aléatoires) ; rend (chemin, octets)."""
    entete = json.loads(d["entete"])
    rng = random.Random(0)
    donnees = bytes(rng.randrange(256) for _ in range(d["donnees"]))
    brut = bytes.fromhex(d["octets_longueur"].replace(" ", "")) + d["entete"].encode() + donnees
    f = tmp_path / "porte.safetensors"
    f.write_bytes(brut)
    return f, brut, entete


@pytest.mark.parametrize("graine", GRAINES)
def test_e1_comme_le_lecteur_safetensors(graine, tmp_path):
    from safetensors import safe_open

    d = g.gen_e1(random.Random(graine))
    f, brut, entete = _fichier_e1(d, tmp_path)
    n, debut, fin, octets_f16, taille = g.e1_answer(d)
    assert taille == len(brut)
    assert n == len(d["entete"].encode()) and n % 8 == 0
    numpy_type = {"F32": "float32", "F16": "float16"}
    with safe_open(str(f), framework="numpy") as st:
        assert st.metadata() == {"format": "pt"}
        for nom, info in entete.items():
            if nom == "__metadata__":
                continue
            t = st.get_tensor(nom)
            assert list(t.shape) == info["shape"] and str(t.dtype) == numpy_type[info["dtype"]]
            # les octets que la bibliothèque rend sont ceux des positions absolues 8 + n + décalage
            a, b = info["data_offsets"]
            assert t.tobytes() == brut[8 + n + a : 8 + n + b]
        assert st.get_tensor(d["x"]).tobytes() == brut[debut : debut + st.get_tensor(d["x"]).nbytes]
        assert st.get_tensor(d["y"]).tobytes() == brut[fin - st.get_tensor(d["y"]).nbytes : fin]
        assert st.get_tensor(d["f16"]).nbytes == octets_f16


# ------------------------------------------------------------------ E2 : comptes d'un GPT-2


@pytest.mark.parametrize("graine", range(12))
def test_e2_parametres_comme_transformers(graine):
    import transformers

    d = g.gen_e2(random.Random(graine))
    cfg = transformers.GPT2Config(
        vocab_size=d["vocab"],
        n_positions=d["ctx"],
        n_embd=d["d"],
        n_layer=d["n_layer"],
        n_head=d["n_head"],
    )
    with torch.device("meta"):  # aucune mémoire : seules les formes comptent
        m = transformers.GPT2LMHeadModel(cfg)
    assert m.lm_head.weight is m.transformer.wte.weight  # tête liée
    assert g.e2_answer(d)[0] == sum(p.numel() for p in m.parameters())


def _petit_gpt2(seed: int):
    import transformers

    torch.manual_seed(seed)
    cfg = transformers.GPT2Config(
        vocab_size=60,
        n_positions=64,
        n_embd=16,
        n_layer=3,
        n_head=2,
        bos_token_id=0,
        eos_token_id=0,
    )
    return transformers.GPT2LMHeadModel(cfg).eval()


@pytest.mark.parametrize(("invite", "nouveaux"), [(3, 5), (7, 1), (5, 12), (10, 9)])
def test_e2_cache_comme_transformers(invite, nouveaux):
    m = _petit_gpt2(invite)
    c = m.config
    d = {"vocab": c.vocab_size, "ctx": c.n_positions, "d": c.n_embd, "n_head": c.n_head,
         "n_layer": c.n_layer, "invite": invite, "nouveaux": nouveaux}  # fmt: skip
    _, positions, octets, sans_cache = g.e2_answer(d)
    ids = torch.randint(0, c.vocab_size, (1, invite), generator=torch.Generator().manual_seed(1))
    commun = {"max_new_tokens": nouveaux, "min_new_tokens": nouveaux, "do_sample": False}
    commun |= {"pad_token_id": 0, "eos_token_id": None, "return_dict_in_generate": True}
    with torch.no_grad():
        out = m.generate(ids, use_cache=True, **commun)
    cache = out.past_key_values
    assert cache.get_seq_length() == positions
    assert octets == sum(
        t.numel() * t.element_size()
        for couche in cache.layers
        for t in (couche.keys, couche.values)
    )
    # sans cache : chaque appel du modèle refait toute la suite ; on compte les positions vues
    vues = []
    h = m.transformer.register_forward_pre_hook(
        lambda _mod, args, kw: vues.append(
            (kw.get("input_ids", args[0] if args else None)).shape[1]
        ),
        with_kwargs=True,
    )
    try:
        with torch.no_grad():
            sans = m.generate(ids, use_cache=False, **commun)
    finally:
        h.remove()
    assert torch.equal(sans.sequences, out.sequences)
    assert sum(vues) == sans_cache


# ------------------------------------------------------------------ E3 à E6 contre PyTorch


@pytest.mark.parametrize("graine", GRAINES)
def test_e3_comme_addmm(graine):
    d = g.gen_e3(random.Random(graine))
    n_out = len(d["b"])
    for dtype in (torch.float64, torch.float32):
        x = torch.tensor(d["x"], dtype=dtype).reshape(d["t"], d["n_in"])
        w = torch.tensor(d["w"], dtype=dtype).reshape(d["n_in"], n_out)  # rangement du fichier
        y = torch.addmm(torch.tensor(d["b"], dtype=dtype), x, w)
        assert g._reponse(y.flatten().tolist()) == g.e3_answer(d), dtype


def _attention_torch(d: dict, dtype) -> list[float]:
    t, dm, nh = d["t"], d["d"], d["n_head"]
    qkv = torch.tensor(d["qkv"], dtype=dtype).reshape(t, 3 * dm)
    q, k, v = (z.reshape(t, nh, dm // nh).transpose(0, 1) for z in qkv.split(dm, dim=1))
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # échelle 1/√hd par défaut
    return y.transpose(0, 1).reshape(-1).tolist()


@pytest.mark.parametrize("graine", GRAINES)
def test_e4_comme_scaled_dot_product_attention(graine):
    d = g.gen_e4(random.Random(graine))
    for dtype in (torch.float64, torch.float32):
        assert g._reponse(_attention_torch(d, dtype)) == g.e4_answer(d), dtype


def _sample_torch(c: dict) -> int:
    lg = torch.tensor(c["logits"], dtype=torch.float64)
    vals, idx = torch.sort(lg, descending=True, stable=True)  # stable : le plus petit id d'abord
    p = torch.softmax(vals[: c["k"]] / c["t"], dim=0)
    cumul = torch.cumsum(p, dim=0)
    j = int(torch.searchsorted(cumul, torch.tensor([c["u"]], dtype=torch.float64), right=True))
    return int(idx[min(j, c["k"] - 1)])


@pytest.mark.parametrize("graine", GRAINES)
def test_e5_comme_softmax_cumsum(graine):
    d = g.gen_e5(random.Random(graine))
    assert g.e5_answer(d) == [_sample_torch(c) for c in d["cas"]]
    assert any(len(set(c["logits"])) < len(c["logits"]) for c in d["cas"])  # des ex aequo


@pytest.mark.parametrize("graine", GRAINES)
def test_e6_comme_layer_norm(graine):
    d, _cache, _code = g.gen_e6(random.Random(graine))
    n = len(d["w"])
    for dtype in (torch.float64, torch.float32):
        x = torch.tensor(d["x"], dtype=dtype).reshape(-1, n)
        w, b = (torch.tensor(d[k], dtype=dtype) for k in ("w", "b"))
        y = F.layer_norm(x, (n,), w, b, eps=1e-5)
        assert g._reponse(y.flatten().tolist()) == g.e6_answer(d), dtype


# ------------------------------------------------------------------ E6 : ce que voit rustc

rustc = pytest.mark.skipif(shutil.which("rustc") is None, reason="rustc absent")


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
def test_layer_norm_correcte_compile(tmp_path):
    assert _premiere_erreur(g.LN_CORRECT + "\nfn main() {}\n", tmp_path) == 0


@rustc
@pytest.mark.parametrize("cache", sorted(g.LN_CACHES))
def test_layer_norm_bogue_ne_compile_pas(cache, tmp_path):
    code = g.LN_CORRECT.replace(*g.LN_VISIBLE).replace(*g.LN_CACHES[cache])
    assert _premiere_erreur(code + "\nfn main() {}\n", tmp_path) == 596


@rustc
@pytest.mark.parametrize("cache", sorted(g.LN_CACHES))
def test_layer_norm_bug_cache_compile(cache, tmp_path):
    """Le bug caché seul compile : le compilateur ne le voit pas."""
    code = g.LN_CORRECT.replace(*g.LN_CACHES[cache])
    assert _premiere_erreur(code + "\nfn main() {}\n", tmp_path) == 0


# ------------------------------------------------------------------ harnais Rust


def _gate(seed: int) -> dict:
    return {"porte": "S4a-4", "exercices": g.generate(random.Random(seed))}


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


def _dans_ln(old: str, new: str) -> tuple[str, str]:
    return g.LN_CORRECT, g.LN_CORRECT.replace(old, new)


BUGS_RUST = {
    "E3": [
        ("y[debut + j] += xk * w[k * n_out + j];", "y[debut + j] += xk * w[j * n_in + k];"),
        ("y.extend_from_slice(b);", "y.extend(std::iter::repeat_n(0.0, n_out));"),
    ],
    "E4": [
        ("let echelle = 1.0 / (hd as f32).sqrt();", "let echelle = 1.0 / (d as f32).sqrt();"),
        ("let scores: Vec<f32> = (0..=i)", "let scores: Vec<f32> = (0..t)"),
        ("let cols = h * hd..(h + 1) * hd;\n", "let cols = 0..d;\n"),
        (
            "let q = |i: usize, c: usize| qkv[i * 3 * d + c];",
            "let q = |i: usize, c: usize| qkv[i * 3 * d + d + c];",
        ),
    ],
    "E5": [
        (".then(a.cmp(&b))", ".then(b.cmp(&a))"),
        ("    ordre.truncate(top_k);\n", ""),
        (
            "((f64::from(logits[i]) - max) / temperature)",
            "((f64::from(logits[i]) - max) * temperature)",
        ),
        ("let cible = u * poids.iter().sum::<f64>();", "let cible = 0.0;"),
    ],
    "E6": [_dans_ln(old, new) for old, new in g.LN_CACHES.values()],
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
    (d / "porte" / "src" / "lib.rs").write_text("pub fn conv1d(", encoding="utf-8")
    rep = g.student_answers(gate, d)
    assert all(v is None for v in rep.values())
    assert "ne compile pas" in capsys.readouterr().out
