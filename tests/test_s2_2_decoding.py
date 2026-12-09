"""S2-2 Décodage : température, top-k, top-p, échantillonnage reproductible, arrêt sur fin de texte.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S2-2
"""

import math
from pathlib import Path

import pytest
import torch
from portelib.impl import load
from s1.s1_6_gpt import GPTConfig, GPTModel
from safetensors.torch import load_file

dec = load("s2.s2_2_decoding")
ROOT = Path(__file__).resolve().parents[1]
NEG = float("-inf")


def tiny_model(seed=0, V=13, ctx=6):
    torch.manual_seed(seed)
    m = GPTModel(
        GPTConfig(vocab_size=V, context_length=ctx, d_model=16, n_heads=2, n_layers=1, dropout=0.0)
    )
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(25)  # logits contrastés : l'argmax est net
    return m.eval()


# ------------------------------------------------------------------ température


def test_temperature_divise_les_logits():
    z = torch.tensor([[2.0, 1.0, 0.0]])
    assert torch.allclose(dec.apply_temperature(z, 0.5), torch.tensor([[4.0, 2.0, 0.0]]))
    assert torch.allclose(dec.apply_temperature(z, 1.0), z)


def test_temperature_invalide():
    with pytest.raises(ValueError):
        dec.apply_temperature(torch.zeros(1, 3), 0.0)
    with pytest.raises(ValueError):
        dec.apply_temperature(torch.zeros(1, 3), -1.0)


def test_entropie():
    assert abs(dec.entropy(torch.full((1, 4), 0.25)).item() - math.log(4)) < 1e-6
    assert dec.entropy(torch.tensor([[1.0, 0.0, 0.0]])).item() == 0.0  # 0·log 0 = 0, pas nan


def test_haute_temperature_aplatit_basse_temperature_pique():
    z = torch.tensor([[3.0, 1.0, 0.5, -1.0]])
    h = [
        dec.entropy(torch.softmax(dec.apply_temperature(z, t), -1)).item() for t in (0.5, 1.0, 2.0)
    ]
    assert h[0] < h[1] < h[2] < math.log(4)


# ------------------------------------------------------------------------ top-k


def test_top_k_garde_les_k_plus_grands():
    z = torch.tensor([[1.0, 5.0, 3.0, 4.0, 2.0]])
    out = dec.top_k_filter(z, 2)
    assert torch.equal(out, torch.tensor([[NEG, 5.0, NEG, 4.0, NEG]]))


def test_top_k_garde_les_egalites_au_seuil():
    z = torch.tensor([[1.0, 3.0, 3.0, 0.0]])
    out = dec.top_k_filter(z, 1)
    assert torch.equal(out, torch.tensor([[NEG, 3.0, 3.0, NEG]]))


def test_top_k_par_ligne_et_k_trop_grand():
    z = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    assert torch.equal(dec.top_k_filter(z, 1), torch.tensor([[NEG, NEG, 3.0], [3.0, NEG, NEG]]))
    assert torch.equal(dec.top_k_filter(z, 10), z)
    with pytest.raises(ValueError):
        dec.top_k_filter(z, 0)


# ------------------------------------------------------------------------ top-p


def test_top_p_noyau_minimal():
    # probabilités 0,5 0,3 0,15 0,05 : p = 0,7 -> on garde 0,5 et 0,3 (cumul 0,8 ≥ 0,7)
    z = torch.log(torch.tensor([[0.15, 0.5, 0.05, 0.3]]))
    out = dec.top_p_filter(z, 0.7)
    assert torch.isinf(out[0, 0]) and torch.isinf(out[0, 2])
    assert torch.allclose(out[0, [1, 3]], z[0, [1, 3]])


def test_top_p_seuil_atteint_des_le_premier_et_premier_toujours_garde():
    z = torch.log(torch.tensor([[0.5, 0.25, 0.25]]))
    out = dec.top_p_filter(z, 0.45)  # 0,5 ≥ 0,45 dès le premier : on s'arrête là
    assert torch.isfinite(out[0, 0]) and torch.isinf(out[0, 1:]).all()
    out = dec.top_p_filter(torch.log(torch.tensor([[0.9, 0.1]])), 0.01)
    assert torch.isfinite(out[0, 0]) and torch.isinf(out[0, 1])


def test_top_p_un_ne_change_rien_et_p_invalide():
    z = torch.randn(3, 7)
    assert torch.equal(dec.top_p_filter(z, 1.0), z)
    for p in (0.0, 1.5):
        with pytest.raises(ValueError):
            dec.top_p_filter(z, p)


def test_top_p_par_ligne():
    z = torch.log(torch.tensor([[0.6, 0.3, 0.1], [0.1, 0.3, 0.6]]))
    out = dec.top_p_filter(z, 0.8)
    assert torch.isfinite(out).tolist() == [[True, True, False], [False, True, True]]


def test_tenseur_dore():
    g = load_file(ROOT / "golden" / "S2-2" / "decode.safetensors")
    z = dec.apply_temperature(g["logits"], float(g["temperature"]))
    z = dec.top_k_filter(z, int(g["top_k"]))
    z = dec.top_p_filter(z, float(g["top_p"]))
    probs = torch.softmax(z, dim=-1)
    assert torch.allclose(probs, g["probs"], atol=1e-5, rtol=0)


# ------------------------------------------------------------------ échantillonnage


def test_temperature_zero_est_gloutonne():
    z = torch.tensor([[0.1, 2.0, 1.9], [5.0, 0.0, 4.0]])
    assert dec.sample_next(z, temperature=0.0).tolist() == [1, 0]


def test_echantillonnage_reproductible_avec_un_generateur():
    z = torch.zeros(4, 50)
    a = dec.sample_next(z, generator=torch.Generator().manual_seed(7))
    b = dec.sample_next(z, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b) and a.shape == (4,)


def test_frequences_suivent_softmax_sur_T():
    z = torch.tensor([2.0, 1.0, 0.0, -1.0])
    T, n = 1.5, 40000
    g = torch.Generator().manual_seed(0)
    draws = dec.sample_next(z.expand(n, 4), temperature=T, generator=g)
    freq = torch.bincount(draws, minlength=4).double() / n
    expected = torch.softmax(z.double() / T, -1)
    assert torch.allclose(freq, expected, atol=0.01)  # ±0,01 pour 40 000 tirages


def test_tokens_filtres_jamais_tires():
    z = torch.tensor([3.0, 2.5, 2.0, 1.0, 0.0, -1.0])
    g = torch.Generator().manual_seed(1)
    d1 = dec.sample_next(z.expand(20000, 6), temperature=2.0, top_k=3, generator=g)
    assert set(d1.tolist()) == {0, 1, 2}
    d2 = dec.sample_next(z.expand(20000, 6), temperature=1.0, top_p=0.5, generator=g)
    assert set(d2.tolist()) <= {0, 1}


# ------------------------------------------------------------------------ génération


def test_generate_glouton_egal_a_s1_6():
    from s1.s1_6_gpt import generate_greedy

    m = tiny_model()
    idx = torch.tensor([[1, 2, 3], [4, 5, 6]])
    ref = generate_greedy(m, idx, 8, 6)
    assert torch.equal(dec.generate(m, idx, 8, 6, temperature=0.0), ref)


def test_generate_reproductible_et_recadre():
    m = tiny_model()
    idx = torch.tensor([[1, 2, 3, 4, 5]])
    a = dec.generate(
        m, idx, 12, 6, temperature=1.0, top_k=5, generator=torch.Generator().manual_seed(3)
    )
    b = dec.generate(
        m, idx, 12, 6, temperature=1.0, top_k=5, generator=torch.Generator().manual_seed(3)
    )
    assert torch.equal(a, b) and a.shape == (1, 17)
    assert torch.equal(a[:, :5], idx)


def test_generate_s_arrete_sur_fin_de_texte():
    m = tiny_model()
    idx = torch.tensor([[1, 2, 3]])
    full = dec.generate(m, idx, 10, 6, temperature=0.0)
    eos = int(full[0, 5])  # le 3e token généré sert de « fin de texte »
    first = next(i for i in range(3, 13) if int(full[0, i]) == eos)
    out = dec.generate(m, idx, 10, 6, temperature=0.0, eos_id=eos)
    assert torch.equal(out, full[:, : first + 1])  # s'arrête juste après le premier eos


def test_generate_eos_par_ligne():
    m = tiny_model(seed=4)
    idx = torch.tensor([[0, 1, 2], [7, 8, 9]])
    full = dec.generate(m, idx, 6, 6, temperature=0.0)
    eos = int(full[0, 3])  # la ligne 0 finit dès le premier pas
    # Préconditions : le cas doit séparer « eos par ligne » des erreurs courantes.
    assert (
        int(full[1, 3]) != eos
    )  # la ligne 1 ne finit pas au premier pas (arrêt au 1er eos du batch)
    assert not (full[0, 4:] == eos).all()  # sans remplissage, la ligne 0 écrirait autre chose
    assert (
        full[1, 3:-1] == eos
    ).any()  # la ligne 1 finit avant max_new_tokens (arrêt quand tout est fini)
    out = dec.generate(m, idx, 6, 6, temperature=0.0, eos_id=eos)
    assert (out[0, 3:] == eos).all()  # une ligne finie ne produit plus que eos
    hits = (full[1, 3:] == eos).nonzero()
    end = 3 + (
        int(hits[0]) + 1 if len(hits) else 6
    )  # fin de la ligne 1 : son eos ou max_new_tokens
    assert out.shape[1] == end  # la boucle s'arrête quand toutes les lignes ont fini
    assert torch.equal(out[1], full[1, :end])


def test_generate_sans_gradient():
    m = tiny_model()
    out = dec.generate(
        m, torch.tensor([[1]]), 3, 6, temperature=1.0, generator=torch.Generator().manual_seed(0)
    )
    assert not out.requires_grad and out.dtype == torch.long
