"""S1-2 Données : fenêtre glissante, DataLoader, découpage train/val.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S1-2
"""

from pathlib import Path

import pytest
import tiktoken
import torch
from portelib.impl import load
from safetensors.torch import load_file

data = load("s1.s1_2_data")
ROOT = Path(__file__).resolve().parents[1]


def naive_windows(ids, L, stride):
    """Version la plus bête possible, écrite à part : la référence des tests."""
    xs, ys, start = [], [], 0
    while start + L < len(ids):  # il faut L + 1 tokens pour une paire (x, y)
        xs.append(list(ids[start : start + L]))
        ys.append(list(ids[start + 1 : start + L + 1]))
        start += stride
    return xs, ys


# ------------------------------------------------------------ compter


@pytest.mark.parametrize("n", [0, 3, 4, 5, 6, 17, 100])
@pytest.mark.parametrize("L,stride", [(4, 1), (4, 2), (4, 4), (4, 5), (1, 1), (8, 3)])
def test_count_windows_egale_la_version_naive(n, L, stride):
    xs, _ = naive_windows(list(range(n)), L, stride)
    assert data.count_windows(n, L, stride) == len(xs)


def test_count_windows_cas_limites():
    assert data.count_windows(4, 4, 1) == 0  # L tokens : pas de cible pour le dernier
    assert data.count_windows(5, 4, 1) == 1  # L + 1 tokens : une fenêtre
    assert data.count_windows(5, 4, 100) == 1


@pytest.mark.parametrize("L,stride", [(0, 1), (4, 0), (-1, 2)])
def test_parametres_invalides(L, stride):
    with pytest.raises(ValueError):
        data.count_windows(10, L, stride)
    with pytest.raises(ValueError):
        data.SlidingWindowDataset(list(range(10)), L, stride)


# -------------------------------------------------------- fenêtres


@pytest.mark.parametrize("L,stride", [(4, 1), (4, 3), (4, 4), (6, 7)])
def test_sliding_windows_egale_la_version_naive(L, stride):
    ids = [(7 * i + 3) % 50 for i in range(41)]
    X, Y = data.sliding_windows(ids, L, stride)
    xs, ys = naive_windows(ids, L, stride)
    assert X.dtype == torch.int64 and Y.dtype == torch.int64
    assert tuple(X.shape) == (len(xs), L) and tuple(Y.shape) == (len(xs), L)
    assert X.tolist() == xs and Y.tolist() == ys


def test_cible_decalee_d_un_token():
    ids = torch.arange(100, 130)
    X, Y = data.sliding_windows(ids, 5, 2)
    assert torch.equal(X[:, 1:], Y[:, :-1])  # y[t] = x[t + 1]
    starts = X[:, 0] - 100
    assert torch.equal(starts, torch.arange(0, 2 * len(X), 2))  # fenêtre i commence à i * stride
    assert torch.equal(Y[:, -1], ids[starts + 5])  # la dernière cible est le token après x


def test_dataset_meme_contenu_que_sliding_windows():
    ids = list(range(1000, 1063))
    ds = data.SlidingWindowDataset(ids, 8, 3)
    X, Y = data.sliding_windows(ids, 8, 3)
    assert len(ds) == len(X) == data.count_windows(63, 8, 3)
    for i in (0, 1, len(ds) - 1):
        x, y = ds[i]
        assert x.dtype == torch.int64 and tuple(x.shape) == (8,)
        assert torch.equal(x, X[i]) and torch.equal(y, Y[i])


def test_stride_egal_L_chaque_cible_vue_une_fois():
    ids = torch.arange(1, 42)
    _, Y = data.sliding_windows(ids, 8, 8)
    vus = Y.flatten().tolist()
    assert len(vus) == len(set(vus))  # aucune cible répétée : pas de recouvrement


# -------------------------------------------------------- DataLoader


def test_dataloader_shapes_et_nombre_de_batches():
    ids = list(range(203))
    W = data.count_windows(203, 16, 4)
    dl = data.create_dataloader(ids, batch_size=5, context_length=16, stride=4, shuffle=False)
    batches = list(dl)
    assert len(batches) == data.count_batches(W, 5, drop_last=True) == W // 5
    x, y = batches[0]
    assert tuple(x.shape) == (5, 16) and tuple(y.shape) == (5, 16)
    assert x.dtype == torch.int64


def test_count_batches_drop_last():
    assert data.count_batches(10, 4, drop_last=True) == 2
    assert data.count_batches(10, 4, drop_last=False) == 3
    assert data.count_batches(8, 4, drop_last=False) == 2
    assert data.count_batches(3, 4, drop_last=True) == 0


def test_dataloader_sans_melange_garde_l_ordre():
    ids = list(range(60))
    dl = data.create_dataloader(
        ids, batch_size=2, context_length=4, stride=4, shuffle=False, drop_last=False
    )
    firsts = [int(v) for x, _ in dl for v in x[:, 0]]
    assert firsts == list(range(0, 4 * len(firsts), 4))


def test_melange_reproductible_avec_la_graine():
    ids = list(range(500))

    def ordre(seed):
        dl = data.create_dataloader(
            ids,
            batch_size=4,
            context_length=8,
            stride=8,
            shuffle=True,
            seed=seed,
            drop_last=False,  # sinon les fenêtres écartées dépendent du mélange
        )
        return [int(v) for x, _ in dl for v in x[:, 0]]

    a, b, c = ordre(0), ordre(0), ordre(1)
    assert a == b  # même graine : même ordre
    assert a != c  # autre graine : autre ordre
    assert a != sorted(a)  # vraiment mélangé
    assert sorted(a) == sorted(c)  # mêmes fenêtres, autre ordre


# ----------------------------------------------------- train / val


def test_split_par_position_sans_fuite():
    ids = list(range(1000))
    train, val = data.train_val_split(ids, 0.9)
    assert len(train) == 900 and len(val) == 100
    assert list(train) + list(val) == ids  # rien perdu, rien mélangé
    Xt, Yt = data.sliding_windows(train, 16, 4)
    Xv, _ = data.sliding_windows(val, 16, 4)
    assert int(Yt.max()) < int(Xv.min())  # aucune fenêtre ne traverse la frontière


def test_split_ratio_invalide():
    with pytest.raises(ValueError):
        data.train_val_split(list(range(10)), 1.0)
    with pytest.raises(ValueError):
        data.train_val_split(list(range(10)), 0.0)


# ------------------------------------------------ intégration GPT-2


def test_texte_tokenise_avec_gpt2_puis_loader():
    enc = tiktoken.get_encoding("gpt2")
    texte = "Le petit chat boit du lait. " * 40
    ids = enc.encode(texte)
    dl = data.create_dataloader(ids, batch_size=4, context_length=32, stride=32, shuffle=False)
    x, y = next(iter(dl))
    assert tuple(x.shape) == (4, 32)
    assert int(x.max()) < 50257
    assert enc.decode(x[0].tolist()) + enc.decode(y[0, -1:].tolist()) == enc.decode(ids[:33])


def test_tenseur_dore():
    g = load_file(ROOT / "golden" / "S1-2" / "fenetres.safetensors")
    ids = g["ids"].tolist()
    L, stride, B = (int(v) for v in g["params"])
    dl = data.create_dataloader(
        ids, batch_size=B, context_length=L, stride=stride, shuffle=False, drop_last=False
    )
    xs, ys = zip(*list(dl), strict=True)
    assert torch.equal(torch.cat(xs), g["X"]) and torch.equal(torch.cat(ys), g["Y"])
