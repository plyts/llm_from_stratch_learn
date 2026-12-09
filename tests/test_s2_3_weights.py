"""S2-3 Poids OpenAI : lire le fichier publié de GPT-2 124M et le charger dans notre GPTModel (S1-6).

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S2-3

Deux oracles indépendants de notre code :
  - le tenseur doré golden/S2-3 (mini-GPT au format OpenAI, logits calculés à la main en float64) ;
  - la bibliothèque transformers (Hugging Face), qui lit le même format.
Les tests marqués « poids » demandent le vrai fichier (548 Mo) :
    uv run python scripts/telecharger_gpt2.py
"""

import hashlib
from pathlib import Path

import pytest
import torch
from portelib.impl import load
from s1.s1_6_gpt import GPTConfig, GPTModel
from safetensors.torch import load_file, save_file

w = load("s2.s2_3_weights")
ROOT = Path(__file__).resolve().parents[1]
POIDS = ROOT / "data" / "weights" / "gpt2-124M" / "model.safetensors"
SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
CONV1D = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def hf_state(V=13, ctx=8, C=16, L=2, seed=0, prefix="", buffers=True, lm_head=False):
    """Un état au format du fichier OpenAI : Conv1D (entrée, sortie), tampons attn.bias."""
    g = torch.Generator().manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=g) * 0.3

    sd = {"wte.weight": r(V, C), "wpe.weight": r(ctx, C)}
    for i in range(L):
        q = f"h.{i}."
        sd.update(
            {
                q + "ln_1.weight": 1 + r(C),
                q + "ln_1.bias": r(C),
                q + "attn.c_attn.weight": r(C, 3 * C),
                q + "attn.c_attn.bias": r(3 * C),
                q + "attn.c_proj.weight": r(C, C),
                q + "attn.c_proj.bias": r(C),
                q + "ln_2.weight": 1 + r(C),
                q + "ln_2.bias": r(C),
                q + "mlp.c_fc.weight": r(C, 4 * C),
                q + "mlp.c_fc.bias": r(4 * C),
                q + "mlp.c_proj.weight": r(4 * C, C),
                q + "mlp.c_proj.bias": r(C),
            }
        )
        if buffers:
            sd[q + "attn.bias"] = torch.tril(torch.ones(ctx, ctx)).view(1, 1, ctx, ctx)
            sd[q + "attn.masked_bias"] = torch.tensor(-1e4)
    sd["ln_f.weight"] = 1 + r(C)
    sd["ln_f.bias"] = r(C)
    out = {prefix + k: v for k, v in sd.items()}
    if lm_head:
        out["lm_head.weight"] = sd["wte.weight"].clone()
    return out


def tiny_model(V=13, ctx=8, C=16, h=2, L=2):
    cfg = GPTConfig(vocab_size=V, context_length=ctx, d_model=C, n_heads=h, n_layers=L, dropout=0.0)
    return GPTModel(cfg).eval()


# ------------------------------------------------------------------ tailles et en-tête


def test_tailles_gpt2():
    c = w.gpt2_config("gpt2")
    assert (c.vocab_size, c.context_length, c.d_model, c.n_heads, c.n_layers) == (
        50257,
        1024,
        768,
        12,
        12,
    )
    xl = w.gpt2_config("gpt2-xl")
    assert (xl.d_model, xl.n_heads, xl.n_layers) == (1600, 25, 48)
    assert w.gpt2_config("gpt2-medium").n_layers == 24
    assert w.gpt2_config("gpt2-large").d_model == 1280
    assert c.dropout == 0.0  # pour comparer et générer ; on le remonte pour réentraîner
    with pytest.raises(KeyError):
        w.gpt2_config("gpt2-geant")


def test_lire_en_tete_safetensors(tmp_path):
    p = tmp_path / "t.safetensors"
    save_file({"a": torch.randn(2, 3), "b": torch.zeros(4, dtype=torch.int64)}, p, {"x": "y"})
    n, tensors = w.read_header(p)
    assert tensors == {"a": ("F32", [2, 3]), "b": ("I64", [4])}  # métadonnées exclues
    assert p.stat().st_size == 8 + n + 2 * 3 * 4 + 4 * 8  # longueur, en-tête JSON, données


def test_config_depuis_les_formes():
    shapes = {k: tuple(v.shape) for k, v in hf_state(V=13, ctx=8, C=16, L=3).items()}
    c = w.config_from_hf(shapes, head_dim=8)
    assert (c.vocab_size, c.context_length, c.d_model, c.n_heads, c.n_layers) == (13, 8, 16, 2, 3)
    pref = {k: tuple(v.shape) for k, v in hf_state(L=3, prefix="transformer.").items()}
    assert w.config_from_hf(pref, head_dim=8) == c
    gpt2 = {"wte.weight": (50257, 768), "wpe.weight": (1024, 768)}
    gpt2.update({f"h.{i}.ln_1.weight": (768,) for i in range(12)})
    assert w.config_from_hf(gpt2) == w.gpt2_config("gpt2")  # têtes de 64 par défaut


# ------------------------------------------------------------------ conversion des noms et des formes


def test_conversion_transpose_les_conv1d():
    hf = hf_state(buffers=False)
    ours = w.convert_hf(hf)
    for k, v in hf.items():
        if k.endswith(CONV1D):
            assert torch.equal(ours[k], v.T)  # (entrée, sortie) -> (sortie, entrée) de nn.Linear
        else:
            assert torch.equal(ours[k], v)
    assert torch.equal(ours["lm_head.weight"], hf["wte.weight"])  # tête liée
    assert set(ours) == set(tiny_model().state_dict())


def test_conversion_retire_les_masques_garde_c_attn_bias():
    ours = w.convert_hf(hf_state())
    assert "h.0.attn.c_attn.bias" in ours  # un paramètre, pas un masque
    assert not any(
        k.endswith(("attn.bias", "attn.masked_bias")) and "c_attn" not in k for k in ours
    )


def test_conversion_prefixe_transformer_et_lm_head():
    bare = w.convert_hf(hf_state())
    pref = w.convert_hf(hf_state(prefix="transformer.", lm_head=True))
    assert set(bare) == set(pref)
    assert all(torch.equal(bare[k], pref[k]) for k in bare)


# ------------------------------------------------------------------ chargement


def test_tenseur_dore():
    g = load_file(ROOT / "golden" / "S2-3" / "openai_format.safetensors")
    V, ctx, C, h, L = (int(v) for v in g["cfg"])
    m = tiny_model(V, ctx, C, h, L)
    sd = {k[len("hf.") :]: v for k, v in g.items() if k.startswith("hf.")}
    w.load_gpt2_weights(m, sd)
    with torch.no_grad():
        out = m(g["idx"])
    assert torch.allclose(out, g["out"], atol=1e-5, rtol=0)


def test_egal_a_transformers_sur_un_modele_minuscule():
    import transformers  # dépendance de dev (uv sync) : absente -> échec, jamais un saut

    torch.manual_seed(0)
    cfg = transformers.GPT2Config(
        vocab_size=13,
        n_positions=8,
        n_embd=16,
        n_layer=2,
        n_head=2,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        bos_token_id=None,
        eos_token_id=None,
        attn_implementation="eager",
    )
    ref = transformers.GPT2LMHeadModel(cfg).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.2)  # biais et normes non triviaux
    m = tiny_model()
    w.load_gpt2_weights(m, ref.state_dict())
    idx = torch.randint(0, 13, (3, 8))
    with torch.no_grad():
        assert torch.allclose(m(idx), ref(idx).logits, atol=1e-5, rtol=0)


def test_poids_lies_et_copies():
    hf = hf_state()
    m = w.load_gpt2_weights(tiny_model(), hf)
    assert m.lm_head.weight is m.wte.weight  # un seul tenseur, comme GPT-2
    hf["wte.weight"].add_(1.0)  # modifier la source après coup ne touche pas le modèle
    assert not torch.equal(m.wte.weight, hf["wte.weight"])
    assert all(p.requires_grad for p in m.parameters())  # prêt pour l'affinage (S2-4)


def test_cle_manquante_ou_en_trop():
    hf = hf_state()
    del hf["h.1.ln_2.bias"]
    with pytest.raises(KeyError, match=r"h\.1\.ln_2\.bias"):
        w.load_gpt2_weights(tiny_model(), hf)
    hf = hf_state()
    hf["h.9.ln_1.weight"] = torch.ones(16)
    with pytest.raises(KeyError, match=r"h\.9\.ln_1\.weight"):
        w.load_gpt2_weights(tiny_model(), hf)


def test_forme_fausse():
    hf = hf_state(ctx=8)
    with pytest.raises(ValueError, match=r"wpe\.weight"):
        w.load_gpt2_weights(tiny_model(ctx=6), hf)


def test_echec_ne_modifie_pas_le_modele():
    m = tiny_model()
    avant = {k: v.clone() for k, v in m.state_dict().items()}
    hf = hf_state()
    del hf["ln_f.bias"]
    with pytest.raises(KeyError):
        w.load_gpt2_weights(m, hf)
    assert all(torch.equal(avant[k], v) for k, v in m.state_dict().items())  # tout ou rien


# ------------------------------------------------------------------ vrais poids (548 Mo)


@pytest.fixture(scope="module")
def poids():
    if not POIDS.exists():
        pytest.fail("poids absents : lance d'abord  uv run python scripts/telecharger_gpt2.py")
    return POIDS


@pytest.mark.poids
def test_fichier_publie_intact(poids):
    h = hashlib.sha256()
    with poids.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    assert h.hexdigest() == SHA256
    n, tensors = w.read_header(poids)
    assert len(tensors) == 160 and n == 14283
    assert sum(k.endswith(".attn.bias") and "c_attn" not in k for k in tensors) == 12
    assert w.config_from_hf({k: s for k, (_, s) in tensors.items()}) == w.gpt2_config("gpt2")


@pytest.fixture(scope="module")
def deux_modeles(poids):
    import transformers

    ours = w.from_pretrained(poids)
    ref = transformers.GPT2LMHeadModel(transformers.GPT2Config(attn_implementation="eager")).eval()
    res = ref.transformer.load_state_dict(load_file(poids), strict=False)
    assert not res.missing_keys
    assert all(k.endswith(".attn.bias") for k in res.unexpected_keys)  # masques seulement
    return ours, ref


@pytest.mark.poids
def test_from_pretrained_egal_a_transformers(deux_modeles):
    ours, ref = deux_modeles
    assert not ours.training
    assert sum(p.numel() for p in ours.parameters()) == 124_439_808
    import tiktoken

    ids = torch.tensor([tiktoken.get_encoding("gpt2").encode("Hello, I'm a language model, and")])
    with torch.no_grad():
        a, b = ours(ids), ref(ids).logits
    assert (a - b).abs().max() <= 1e-5 * b.abs().max()  # mesuré : 3,8e-7 (CAP-S2-010), marge × 26
    assert torch.equal(a.argmax(-1), b.argmax(-1))


@pytest.mark.poids
def test_generation_gloutonne_egale_a_transformers(deux_modeles):
    ours, ref = deux_modeles
    import tiktoken

    idx = torch.tensor([tiktoken.get_encoding("gpt2").encode("The capital of France is")])
    a = b = idx
    with torch.no_grad():
        for _ in range(12):
            a = torch.cat([a, ours(a)[:, -1].argmax(-1, keepdim=True)], dim=1)
            b = torch.cat([b, ref(b).logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(a, b)


@pytest.mark.gpu
@pytest.mark.poids
def test_poids_sur_gpu(poids):
    cpu = w.from_pretrained(poids)
    gpu = w.from_pretrained(poids, device="cuda")
    assert next(gpu.parameters()).device.type == "cuda"
    idx = torch.tensor([[464, 3139, 286, 4881, 318]])
    with torch.no_grad():
        a, b = cpu(idx), gpu(idx.cuda()).cpu()
    assert (a - b).abs().max() <= 1e-4 * a.abs().max()
