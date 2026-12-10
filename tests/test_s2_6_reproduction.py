"""S2-6 Reproduction réduite de GPT-2 124M façon Karpathy (données, lots, boucle, carnet).

Écrits AVANT le code (tests d'abord), dans le même module que le point de contrôle : la page
blanche de S2-6 passe les deux fichiers de tests sur un seul fichier.

Oracles indépendants : tiktoken (encode_ordinary), un fichier parquet écrit ici par pyarrow,
lr_at de S2-1, un lot de 4 séquences comparé à deux micro-lots de 2 (accumulation), l'attention
écrite à la main de S1-4 comparée à l'attention fusionnée de PyTorch, et l'entraînement sans
coupure comparé bit à bit à l'entraînement coupé puis repris. Le téléchargement de FineWeb-Edu
(2,15 Go) n'est pas testé ici : seuls l'adresse et la vérification d'intégrité le sont.
Aucun test n'a besoin d'un GPU, sauf celui marqué « gpu ».
"""

import csv
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tiktoken
import torch
from portelib.impl import load

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from s2.s2_1_pretrain import lr_at  # noqa: E402

c = load("s2.s2_6_distant")
ENC = tiktoken.get_encoding("gpt2")


class Crash(Exception):
    pass


class FakeClock:
    def __init__(self, crash_at: int | None = None):
        self.n, self.crash_at = 0, crash_at

    def __call__(self) -> float:
        self.n += 1
        if self.crash_at is not None and self.n == self.crash_at:
            raise Crash(f"coupure simulée à la lecture {self.n} de l'horloge")
        return float(self.n - 1)


def tokens(n: int, seed: int = 0) -> np.ndarray:
    # 64 tokens seulement : la fréquence s'apprend (sur 50 257 tirés au hasard, rien à apprendre)
    return np.random.default_rng(seed).integers(0, 64, size=n, dtype=np.uint16)


FUMEE = getattr(c, "REPRO_PRESETS", {}).get("fumee")  # None tant que le code manque


# ------------------------------------------------------------------ préréglages


def test_prereglages_et_accumulation():
    p = c.REPRO_PRESETS["gpt2-reduit"]
    assert (p.d_model, p.n_layers, p.n_heads, p.context_length) == (768, 12, 12, 1024)
    assert p.tokens_per_step == 2**17 and p.micro_batch == 8
    assert c.grad_accum_steps(p) == 16  # 131 072 / (8 × 1 024)
    assert c.grad_accum_steps(p, micro_batch=4) == 32
    with pytest.raises(ValueError):
        c.grad_accum_steps(p, micro_batch=3)  # 131 072 n'est pas un multiple de 3 × 1 024
    assert p.max_steps * p.tokens_per_step == 196_608_000
    m = c.make_model(p)
    assert sum(t.numel() for t in m.parameters()) == 124_439_808  # GPT-2 124M, poids liés
    assert m.cfg.dropout == 0.0 and m.lm_head.weight is m.wte.weight
    assert c.grad_accum_steps(FUMEE) == FUMEE.tokens_per_step // (
        FUMEE.micro_batch * FUMEE.context_length
    )


# ------------------------------------------------------------------ 4.4 données


def test_source_fineweb_et_integrite(tmp_path):
    f = c.FINEWEB
    assert f["repo"] == "HuggingFaceFW/fineweb-edu" and len(f["revision"]) == 40
    url = c.fineweb_url()
    assert url.startswith("https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/")
    assert f["revision"] in url and url.endswith(f["file"])
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc" * 100)
    digest = hashlib.sha256(b"abc" * 100).hexdigest()
    assert c.verify_file(p, 300, digest) is True
    assert c.verify_file(p, 301, digest) is False  # taille fausse
    assert c.verify_file(p, 300, "0" * 64) is False  # empreinte fausse
    assert c.verify_file(tmp_path / "absent.bin", 300, digest) is False


def test_lecture_parquet(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    texts = [f"document {i} : du texte" for i in range(7)]
    pq.write_table(pa.table({"text": texts, "id": list(range(7))}), tmp_path / "d.parquet")
    assert list(c.iter_parquet_texts(tmp_path / "d.parquet", batch_rows=3)) == texts


def test_encodage_des_documents():
    texts = ["Hello world.", "Un texte avec <|endoftext|> écrit dedans.", "x"]
    docs = list(c.encode_documents(texts))
    assert docs == [[c.EOT] + ENC.encode_ordinary(t) for t in texts]
    assert docs[1].count(c.EOT) == 1  # la chaîne écrite reste du texte : seul le séparateur compte


def test_fichiers_de_tokens(tmp_path):
    docs = [[c.EOT, *range(1, 6)], [c.EOT, 50000, 7], [c.EOT, *range(10, 20)]]  # 6 + 3 + 11
    meta = c.write_token_files(iter(docs), tmp_path, n_val=4, n_train=12, source="test")
    flat = [t for d in docs for t in d]
    val, train = c.read_tokens(tmp_path / "val.bin"), c.read_tokens(tmp_path / "train.bin")
    assert val.dtype == np.uint16 and train.dtype == np.uint16
    assert val.tolist() == flat[:4] and train.tolist() == flat[4:16]  # val d'abord, coupe nette
    assert meta == {"n_val": 4, "n_train": 12, "dtype": "uint16", "source": "test"}
    assert json.loads((tmp_path / "meta.json").read_text(encoding="utf-8")) == meta
    with pytest.raises(ValueError):
        c.write_token_files(iter(docs), tmp_path / "trop", n_val=4, n_train=100, source="test")


def test_lot_par_numero_de_pas_et_de_micro_lot():
    tok = np.arange(1000, dtype=np.uint16) % 50257
    B, T, accum = 2, 5, 3
    x, y = c.batch_at(tok, step=0, micro=0, B=B, T=T, accum=accum)
    assert x.shape == (B, T) and y.shape == (B, T) and x.dtype == torch.long
    assert x.flatten().tolist() == list(range(10)) and y.flatten().tolist() == list(range(1, 11))
    x1, _ = c.batch_at(tok, step=0, micro=1, B=B, T=T, accum=accum)
    x3, _ = c.batch_at(tok, step=1, micro=0, B=B, T=T, accum=accum)
    assert x1.flatten().tolist() == list(range(10, 20))  # micro-lot suivant : fenêtre suivante
    assert x3.flatten().tolist() == list(range(30, 40))  # pas 1 = fenêtre 1 × 3 + 0
    again, _ = c.batch_at(tok, step=0, micro=1, B=B, T=T, accum=accum)
    assert torch.equal(again, x1)  # même (pas, micro-lot) -> même lot, quoi qu'on ait fait avant
    n_windows = (1000 - 1) // (B * T)  # 99 fenêtres complètes (la dernière garde sa cible)
    xw, yw = c.batch_at(tok, step=33, micro=0, B=B, T=T, accum=accum)  # 99 % 99 = 0
    assert n_windows == 99 and torch.equal(xw, x) and torch.equal(yw, y)


# ------------------------------------------------------------------ 4.5 modèle et optimiseur


def test_attention_fusionnee_identique():
    torch.manual_seed(0)
    m = c.make_model(FUMEE).eval()
    keys = list(m.state_dict())
    idx = torch.randint(0, 50257, (2, FUMEE.context_length))
    with torch.no_grad():
        ref = m(idx)
    assert c.fuse_attention_(m) == FUMEE.n_layers
    calls = []
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(*a, **k):
        calls.append(k.get("is_causal"))
        return real(*a, **k)

    torch.nn.functional.scaled_dot_product_attention = spy
    try:
        with torch.no_grad():
            out = m(idx)
    finally:
        torch.nn.functional.scaled_dot_product_attention = real
    assert calls == [True] * FUMEE.n_layers  # chaque bloc passe bien par le noyau fusionné, causal
    assert list(m.state_dict()) == keys  # mêmes poids, mêmes noms
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    m.train()
    m(idx).sum().backward()  # la version fusionnée se rétropropage


def test_groupes_de_parametres():
    m = c.make_model(FUMEE)
    groups = c.param_groups(m, 0.1)
    decay, no_decay = groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"])  # matrices et plongements
    assert all(p.dim() < 2 for p in no_decay["params"])  # biais et LayerNorm
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(m.parameters()))  # wte lié compté une fois
    opt = c.make_optimizer(m, FUMEE)
    assert opt.defaults["betas"] == (0.9, 0.95) and opt.defaults["eps"] == 1e-8
    assert c.amp_dtype_for("cpu") is None


# ------------------------------------------------------------------ 4.5 la boucle


def run(tmp_path, name, preset=FUMEE, **kw):
    train, val = tokens(4000, 1), tokens(600, 2)
    return c.pretrain(preset, train, val, tmp_path / name, **kw)


def test_boucle_historique_lr_et_evaluation(tmp_path):
    res = run(tmp_path, "a.pt")
    p = FUMEE
    hist = res["history"]
    assert res["step"] == p.max_steps and res["stopped"] == "fin" and res["resumed_from"] == 0
    assert [h[0] for h in hist["train"]] == list(range(1, p.max_steps + 1))
    for step, loss, lr, norm in hist["train"]:
        assert lr == pytest.approx(lr_at(step - 1, p.max_lr, p.min_lr, p.warmup, p.max_steps))
        assert np.isfinite(loss) and norm > 0
    val_steps = [s for s in range(1, p.max_steps + 1) if s % p.eval_every == 0 or s == p.max_steps]
    assert [v[0] for v in hist["val"]] == val_steps
    assert hist["train"][-1][1] < hist["train"][0][1]  # elle apprend quelque chose
    assert (tmp_path / "a.pt").exists()


def test_accumulation_egale_un_grand_lot(tmp_path):
    one = dataclasses.replace(FUMEE, max_steps=1)
    a = run(tmp_path, "acc.pt", one, micro_batch=FUMEE.micro_batch)  # 2 micro-lots
    b = run(tmp_path, "big.pt", one, micro_batch=2 * FUMEE.micro_batch)  # 1 lot deux fois plus gros
    assert c.grad_accum_steps(one, FUMEE.micro_batch) == 2 * c.grad_accum_steps(
        one, 2 * FUMEE.micro_batch
    )
    (_, loss_a, _, norm_a), (_, loss_b, _, norm_b) = (
        a["history"]["train"][0],
        b["history"]["train"][0],
    )
    assert loss_a == pytest.approx(loss_b, abs=1e-5)
    # l'oracle fort : la norme du gradient accumulé (avant rognage) est celle du grand lot ; un
    # oubli de « / accumulation » la doublerait, une remise à zéro entre micro-lots la changerait
    assert norm_a == pytest.approx(norm_b, rel=1e-5)
    # après UN pas d'Adam (≈ lr × g/|g|), un gradient presque nul (token absent des données, relié
    # par lm_head) amplifie le bruit d'arrondi : tolérance à l'échelle de lr (3e-3), pas 1e-6
    for p, q in zip(a["model"].parameters(), b["model"].parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=1e-4, rtol=1e-5)


def test_le_lr_du_planning_est_applique(tmp_path):
    # Échauffement très long : au pas 0, lr = max_lr / 1000. Le premier pas d'Adam déplace chaque
    # poids d'au plus lr × (1 + weight_decay × |poids|) : un lr resté à max_lr se verrait 1 000 fois.
    p = dataclasses.replace(FUMEE, max_steps=1, warmup=1000)
    lr0 = lr_at(0, p.max_lr, p.min_lr, p.warmup, p.max_steps)
    torch.manual_seed(p.seed)
    init = c.make_model(p)
    res = run(tmp_path, "lr.pt", p)
    moved = max(
        (a - b).abs().max().item()
        for a, b in zip(res["model"].parameters(), init.parameters(), strict=True)
    )
    assert 0 < moved <= 1.5 * lr0


def test_journal_sans_doublon_apres_reprise(tmp_path):
    path = tmp_path / "journal.csv"
    c.trim_journal(path, 1)  # absent : en-tête seul
    assert list(csv.reader(path.open(encoding="utf-8"))) == [c.JOURNAL_HEADER]
    with path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([[s, 1.0, 0.1, 1.0, "", 100] for s in range(1, 9)])
    c.trim_journal(path, 7)  # reprise au pas 6 : le premier pas journalisé sera le 7
    rows = list(csv.reader(path.open(encoding="utf-8")))
    assert rows[0] == c.JOURNAL_HEADER and [int(r[0]) for r in rows[1:]] == list(range(1, 7))


def test_rognage_de_la_norme(tmp_path, monkeypatch):
    calls = []
    real = torch.nn.utils.clip_grad_norm_

    def spy(params, max_norm, *a, **k):
        params = list(params)
        calls.append((len(params), max_norm))
        return real(params, max_norm, *a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    res = run(tmp_path, "clip.pt", dataclasses.replace(FUMEE, max_steps=3))
    n_params = len(list(res["model"].parameters()))
    assert calls == [(n_params, 1.0)] * 3  # une fois par pas, sur tous les paramètres


def test_coupure_puis_reprise_identique(tmp_path):
    full = run(tmp_path, "plein.pt")
    with pytest.raises(Crash):  # 8e lecture = juste avant le pas 7 : 6 pas faits, sauvé au pas 6
        run(tmp_path, "coupe.pt", deadline_s=1e9, clock=FakeClock(crash_at=8))
    res = run(tmp_path, "coupe.pt")
    assert res["resumed_from"] == 6 and res["step"] == FUMEE.max_steps
    assert res["history"] == full["history"]  # historique complet, identique
    for p, q in zip(res["model"].parameters(), full["model"].parameters(), strict=True):
        assert torch.equal(p, q)  # bit à bit


def test_budget_de_temps_puis_reprise(tmp_path):
    r1 = run(tmp_path, "t.pt", deadline_s=4.5, clock=FakeClock())
    assert r1["step"] == 4 and r1["stopped"] == "temps"
    r2 = run(tmp_path, "t.pt", deadline_s=4.5, clock=FakeClock())
    assert r2["resumed_from"] == 4 and r2["step"] == 8 and r2["stopped"] == "temps"
    r3 = run(tmp_path, "t.pt")
    assert r3["resumed_from"] == 8 and r3["step"] == FUMEE.max_steps and r3["stopped"] == "fin"
    assert r3["history"] == run(tmp_path, "direct.pt")["history"]


def test_ligne_de_commande_entrainer(tmp_path):
    data = tmp_path / "donnees"
    docs = iter([[c.EOT, *tokens(3000, 3).tolist()], [c.EOT, *tokens(3000, 4).tolist()]])
    c.write_token_files(docs, data, n_val=600, n_train=4000, source="test")
    ck, journal = tmp_path / "ck" / "ckpt.pt", tmp_path / "journal.csv"
    argv = ["entrainer", "--preset", "fumee", "--donnees", str(data), "--ckpt", str(ck)]
    argv += ["--device", "cpu", "--journal", str(journal)]
    assert c.main(argv) == 0
    assert ck.exists()
    rows = list(csv.reader(journal.open(encoding="utf-8")))
    assert rows[0] == ["pas", "perte", "lr", "norme", "val", "tokens_par_s"]
    assert [int(r[0]) for r in rows[1:]] == list(range(1, FUMEE.max_steps + 1))
    assert c.main(argv) == 0  # relancer : rien à refaire, le point de contrôle est au bout


def test_carnet_contient_la_reproduction():
    code = "\n".join(src for kind, src in c.colab_cells() if kind == "code")
    assert "s2_6_distant.py preparer" in code and "s2_6_distant.py entrainer" in code
    assert "--budget-min" in code and "drive.mount" in code
    assert "pyarrow" in code.split("pip install", 1)[1].split("\n")[0]
    assert "uv sync" not in code


# ------------------------------------------------------------------ GPU (élève)


@pytest.mark.gpu
def test_reproduction_sur_gpu(tmp_path):
    train, val = tokens(4000, 1), tokens(600, 2)
    res = c.pretrain(FUMEE, train, val, tmp_path / "g.pt", device="cuda", fused=True)
    assert res["step"] == FUMEE.max_steps
    assert all(np.isfinite(h[1]) for h in res["history"]["train"])
    again = c.pretrain(FUMEE, train, val, tmp_path / "g.pt", device="cuda", fused=True)
    assert again["resumed_from"] == FUMEE.max_steps
