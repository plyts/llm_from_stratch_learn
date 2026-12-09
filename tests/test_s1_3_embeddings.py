"""S1-3 Embeddings : tokens + positions, comme à l'entrée de GPT-2.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S1-3
"""

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from portelib.impl import load
from safetensors.torch import load_file

emb = load("s1.s1_3_embeddings")
ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------- une table de vecteurs


def test_lookup_egal_une_ligne_de_la_table():
    torch.manual_seed(0)
    W = torch.randn(11, 4)
    ids = torch.tensor([[3, 0, 3], [10, 7, 1]])
    out = emb.embedding_lookup(W, ids)
    assert tuple(out.shape) == (2, 3, 4)
    for b in range(2):
        for t in range(3):
            assert torch.equal(out[b, t], W[ids[b, t]])


def test_lookup_egal_one_hot_fois_W():
    torch.manual_seed(1)
    W = torch.randn(50, 8)
    ids = torch.randint(0, 50, (4, 6))
    ref = F.one_hot(ids, 50).float() @ W  # (4, 6, 50) @ (50, 8)
    assert torch.allclose(emb.one_hot_matmul(W, ids), ref, atol=1e-6)
    assert torch.allclose(emb.embedding_lookup(W, ids), ref, atol=1e-6)


def test_lookup_identique_a_nn_embedding():
    torch.manual_seed(2)
    e = torch.nn.Embedding(20, 5)
    ids = torch.randint(0, 20, (3, 7))
    assert torch.equal(emb.embedding_lookup(e.weight, ids), e(ids))


# ------------------------------------------------ module tokens + positions


@pytest.fixture
def module():
    torch.manual_seed(3)
    return emb.GPTEmbeddings(vocab_size=30, context_length=8, d_model=6)


def test_module_attributs_et_shapes(module):
    assert isinstance(module.tok_emb, torch.nn.Embedding)
    assert isinstance(module.pos_emb, torch.nn.Embedding)
    assert tuple(module.tok_emb.weight.shape) == (30, 6)
    assert tuple(module.pos_emb.weight.shape) == (8, 6)
    idx = torch.randint(0, 30, (2, 5))
    assert tuple(module(idx).shape) == (2, 5, 6)


def test_module_somme_token_plus_position(module):
    idx = torch.tensor([[4, 4, 9], [0, 29, 4]])
    out = module(idx)
    for b in range(2):
        for t in range(3):
            ref = module.tok_emb.weight[idx[b, t]] + module.pos_emb.weight[t]
            assert torch.allclose(out[b, t], ref, atol=0)
    # même token, positions différentes -> vecteurs différents
    assert not torch.allclose(out[0, 0], out[0, 1])


def test_module_refuse_une_sequence_trop_longue(module):
    with pytest.raises(ValueError):
        module(torch.zeros((1, 9), dtype=torch.long))
    assert tuple(module(torch.zeros((1, 8), dtype=torch.long)).shape) == (1, 8, 6)


def test_initialisation_gpt2_normale_std_002():
    torch.manual_seed(4)
    m = emb.GPTEmbeddings(vocab_size=2000, context_length=256, d_model=64)
    for w in (m.tok_emb.weight, m.pos_emb.weight):
        assert abs(w.mean().item()) < 2e-3
        assert abs(w.std().item() - 0.02) < 1e-3


def test_compte_des_parametres():
    m = emb.GPTEmbeddings(vocab_size=30, context_length=8, d_model=6)
    assert sum(p.numel() for p in m.parameters()) == emb.count_embedding_params(30, 8, 6) == 228
    # GPT-2 124M : 50257 x 768 + 1024 x 768
    assert emb.count_embedding_params(50257, 1024, 768) == 39_383_808


# ------------------------------------------------------- gradient creux


def test_gradient_seulement_sur_les_lignes_utilisees(module):
    idx = torch.tensor([[4, 4, 9], [0, 29, 4]])
    module(idx).sum().backward()
    g = module.tok_emb.weight.grad
    used = {0, 4, 9, 29}
    for r in range(30):
        if r in used:
            assert g[r].abs().sum() > 0
        else:
            assert torch.equal(g[r], torch.zeros(6))
    # le token 4 apparaît 3 fois : son gradient s'accumule 3 fois
    assert torch.allclose(g[4], torch.full((6,), 3.0))
    # position 0 utilisée par les 2 séquences du batch
    assert torch.allclose(module.pos_emb.weight.grad[0], torch.full((6,), 2.0))
    assert torch.equal(module.pos_emb.weight.grad[3:], torch.zeros(5, 6))


# ---------------------------------------------- positions sinusoïdales


def test_positions_sinusoidales_formule():
    T, d = 7, 6
    pe = emb.sinusoidal_positions(T, d)
    assert tuple(pe.shape) == (T, d)
    for pos in range(T):
        for i in range(d // 2):
            angle = pos / 10000 ** (2 * i / d)
            assert math.isclose(pe[pos, 2 * i].item(), math.sin(angle), abs_tol=1e-6)
            assert math.isclose(pe[pos, 2 * i + 1].item(), math.cos(angle), abs_tol=1e-6)


def test_positions_sinusoidales_dimension_impaire_refusee():
    with pytest.raises(ValueError):
        emb.sinusoidal_positions(4, 5)


# ---------------------------------------------------------- tenseur doré


def test_tenseur_dore():
    g = load_file(ROOT / "golden" / "S1-3" / "embeddings.safetensors")
    V, d = g["wte"].shape
    ctx = g["wpe"].shape[0]
    m = emb.GPTEmbeddings(vocab_size=V, context_length=ctx, d_model=d)
    with torch.no_grad():
        m.tok_emb.weight.copy_(g["wte"])
        m.pos_emb.weight.copy_(g["wpe"])
    out = m(g["idx"])
    assert out.dtype == torch.float32
    assert torch.allclose(out, g["out"], atol=1e-5, rtol=0)
