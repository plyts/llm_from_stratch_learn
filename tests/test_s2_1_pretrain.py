"""S2-1 Perte, perplexité, pré-entraînement : entropie croisée à la main, évaluation, planning du
taux d'apprentissage, boucle d'entraînement, points de contrôle.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S2-1
"""

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from portelib.impl import load
from s1.s1_6_gpt import GPTConfig, GPTModel
from safetensors.torch import load_file

pt = load("s2.s2_1_pretrain")
ROOT = Path(__file__).resolve().parents[1]


def tiny_model(seed=0, V=12, ctx=8):
    torch.manual_seed(seed)
    cfg = GPTConfig(
        vocab_size=V, context_length=ctx, d_model=32, n_heads=2, n_layers=2, dropout=0.0
    )
    return GPTModel(cfg)


def cyclic_batches(V=12, T=8, B=4, n=1000):
    """Suite 0, 1, …, V-1, 0, 1, … : parfaitement prévisible ; (x, y) décalés d'un token."""
    seq = torch.arange(n) % V
    out = []
    for i in range(0, n - T - 1, T):
        out.append((seq[i : i + T], seq[i + 1 : i + T + 1]))
    xs = torch.stack([x for x, _ in out])
    ys = torch.stack([y for _, y in out])
    return [(xs[i : i + B], ys[i : i + B]) for i in range(0, len(xs) - B + 1, B)]


# -------------------------------------------------------- entropie croisée


def test_entropie_croisee_egale_pytorch():
    torch.manual_seed(0)
    logits = torch.randn(3, 7, 50)
    targets = torch.randint(0, 50, (3, 7))
    ref = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    assert torch.allclose(pt.cross_entropy(logits, targets), ref, atol=1e-6)


def test_entropie_croisee_stable_pour_de_grands_logits():
    logits = torch.tensor([[[1e4, 0.0, -1e4], [0.0, 1e4, 3.0]]])
    targets = torch.tensor([[1, 1]])
    out = pt.cross_entropy(logits, targets)
    assert torch.isfinite(out)
    ref = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    assert torch.allclose(out, ref, atol=1e-3)


def test_logits_uniformes_donnent_ln_V():
    V = 50257
    out = pt.cross_entropy(torch.zeros(2, 3, V), torch.randint(0, V, (2, 3)))
    assert abs(float(out) - math.log(V)) < 1e-5


def test_perplexite():
    assert abs(pt.perplexity(math.log(50257)) - 50257) < 1e-6 * 50257
    assert pt.perplexity(0.0) == 1.0


def test_gradient_softmax_moins_one_hot():
    torch.manual_seed(1)
    logits = torch.randn(2, 3, 5, dtype=torch.float64, requires_grad=True)
    targets = torch.randint(0, 5, (2, 3))
    pt.cross_entropy(logits, targets).backward()
    expected = (logits.detach().softmax(-1) - F.one_hot(targets, 5).double()) / 6  # N = B·T
    assert torch.allclose(logits.grad, expected, atol=1e-12)


def test_tenseur_dore():
    g = load_file(ROOT / "golden" / "S2-1" / "ce.safetensors")
    logits = g["logits"].clone().requires_grad_(True)
    loss = pt.cross_entropy(logits, g["targets"])
    loss.backward()
    assert abs(float(loss.detach()) - float(g["loss"])) < 1e-5
    assert torch.allclose(logits.grad, g["dlogits"], atol=1e-5, rtol=0)


# ------------------------------------------------------------- évaluation


def test_evaluate_moyenne_et_mode_restaure():
    m = tiny_model()
    batches = cyclic_batches()[:3]
    m.train()
    val = pt.evaluate(m, batches)
    assert m.training  # le mode d'origine est rétabli
    with torch.no_grad():
        m.eval()
        ref = sum(float(pt.cross_entropy(m(x), y)) for x, y in batches) / 3
    assert abs(val - ref) < 1e-6


def test_evaluate_max_batches():
    m = tiny_model().eval()
    batches = cyclic_batches()
    with torch.no_grad():
        ref = sum(float(pt.cross_entropy(m(x), y)) for x, y in batches[:2]) / 2
    assert abs(pt.evaluate(m, batches, max_batches=2) - ref) < 1e-6


def test_evaluate_sans_gradient():
    m = tiny_model()
    pt.evaluate(m, cyclic_batches()[:2])
    assert all(p.grad is None for p in m.parameters())


# ----------------------------------------------------------------- planning


def test_lr_echauffement_lineaire_puis_cosinus():
    kw = dict(max_lr=1e-3, min_lr=1e-4, warmup=10, total=110)
    assert abs(pt.lr_at(0, **kw) - 1e-4) < 1e-12  # (0 + 1) / 10 du max
    assert abs(pt.lr_at(9, **kw) - 1e-3) < 1e-12  # fin de l'échauffement
    assert abs(pt.lr_at(10, **kw) - 1e-3) < 1e-12  # début du cosinus
    mid = pt.lr_at(60, **kw)  # milieu du cosinus : moyenne de max et min
    assert abs(mid - 5.5e-4) < 1e-9
    assert abs(pt.lr_at(110, **kw) - 1e-4) < 1e-12
    assert abs(pt.lr_at(500, **kw) - 1e-4) < 1e-12  # au-delà : min_lr
    lrs = [pt.lr_at(s, **kw) for s in range(10, 111)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:], strict=False))  # décroissant


# --------------------------------------------------------------- entraînement


def test_train_step_rogne_le_gradient():
    m = tiny_model()
    opt = torch.optim.SGD(m.parameters(), lr=0.0)
    x, y = cyclic_batches()[0]
    loss = pt.train_step(m, opt, x, y, clip=1e-3)
    assert math.isfinite(loss)
    norm = torch.sqrt(sum((p.grad**2).sum() for p in m.parameters() if p.grad is not None))
    assert float(norm) <= 1e-3 * (1 + 1e-4)


def test_le_modele_apprend_une_suite_cyclique():
    m = tiny_model(seed=0)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
    batches = cyclic_batches()
    start = pt.evaluate(m, batches)
    hist = pt.train(m, opt, batches, batches, steps=150, eval_every=50, eval_batches=4)
    end = pt.evaluate(m, batches)
    assert start > 2.0  # environ ln 12 = 2,48 au départ
    assert end < 0.05  # la suite est parfaitement prévisible
    assert hist["step"] == [0, 50, 100, 149]


def test_historique_tokens_vus_et_lr():
    m = tiny_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    batches = cyclic_batches(B=4, T=8)
    sched = dict(max_lr=1e-3, min_lr=1e-4, warmup=5, total=20)
    hist = pt.train(m, opt, batches, batches, steps=20, eval_every=10, eval_batches=1, sched=sched)
    assert hist["tokens_seen"] == [32, 352, 640]  # 4 × 8 tokens par pas : pas 0, 10, 19
    assert len(hist["train_loss"]) == len(hist["val_loss"]) == 3
    assert abs(hist["lr"][-1] - pt.lr_at(19, **sched)) < 1e-12
    assert abs(opt.param_groups[0]["lr"] - pt.lr_at(19, **sched)) < 1e-12


# ------------------------------------------------------------- point de contrôle


def test_point_de_controle_aller_retour(tmp_path):
    m = tiny_model(seed=1)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    batches = cyclic_batches()
    pt.train(m, opt, batches, batches, steps=5, eval_every=5, eval_batches=1)
    path = tmp_path / "ckpt.pt"
    pt.save_checkpoint(path, m, opt, step=5)
    m2 = tiny_model(seed=99)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    assert pt.load_checkpoint(path, m2, opt2) == 5
    for (n, a), (_, b) in zip(m.state_dict().items(), m2.state_dict().items(), strict=True):
        assert torch.equal(a, b), n
    x, y = batches[0]
    la = pt.train_step(m, opt, x, y)
    lb = pt.train_step(m2, opt2, x, y)
    assert la == lb  # même état d'optimiseur : même pas suivant


def test_device_inconnu_refuse():
    with pytest.raises(ValueError):
        pt.pick_device("tpu")
    assert pt.pick_device("cpu") == torch.device("cpu")


@pytest.mark.gpu
def test_un_pas_sur_gpu():
    """Exclu de la CI ; chez l'élève : uv run pytest -m gpu tests/test_s2_1_pretrain.py"""
    if not torch.cuda.is_available():
        pytest.skip("pas de GPU CUDA visible")
    dev = pt.pick_device("cuda")
    m = tiny_model().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x, y = cyclic_batches()[0]
    loss = pt.train_step(m, opt, x.to(dev), y.to(dev))
    assert math.isfinite(loss)
