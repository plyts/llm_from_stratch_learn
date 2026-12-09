"""Script de pré-entraînement de S2-1 (outil du cours, hors page blanche) : corpus figé et fumée."""

import csv
import shutil

import pytest
import torch
from s2 import s2_1_pretrain as pt
from s2 import s2_1_train as tr


def test_corpus_fige_et_coupe_par_fichier():
    train, val = tr.split_corpus()
    assert int((train == tr.EOT).sum()) >= 2 and int((val == tr.EOT).sum()) >= 2
    assert int(train[-1]) == tr.EOT and int(val[-1]) == tr.EOT
    assert 0.85 < len(train) / (len(train) + len(val)) < 0.95


def test_corpus_modifie_refuse(tmp_path, monkeypatch):
    copie = tmp_path / "corpus"
    shutil.copytree(tr.CORPUS, copie)
    with (copie / "texte.txt").open("a", encoding="utf-8") as f:
        f.write("ajout")
    monkeypatch.setattr(tr, "CORPUS", copie)
    with pytest.raises(SystemExit):
        tr.split_corpus()


def test_fumee_de_bout_en_bout(tmp_path):
    out, ckpt = tmp_path / "h.csv", tmp_path / "m.pt"
    rows = tr.run("fumee", "cpu", out, ckpt)
    assert [r["step"] for r in rows] == [0, 2]
    with out.open(encoding="utf-8") as f:
        lus = list(csv.DictReader(f))
    assert len(lus) == 2 and lus[0]["device"] == "cpu"
    assert float(lus[1]["val_loss"]) == pytest.approx(rows[1]["val_loss"])
    p = tr.PRESETS["fumee"]
    cfg = tr.GPTConfig(
        vocab_size=50257,
        context_length=p.context_length,
        d_model=p.d_model,
        n_heads=p.n_heads,
        n_layers=p.n_layers,
    )
    model = tr.GPTModel(cfg)
    assert pt.load_checkpoint(ckpt, model) == p.steps
    assert torch.isfinite(next(model.parameters())).all()
