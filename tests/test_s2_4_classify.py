"""S2-4 Fine-tuning de classification : GPT-2 décide « spam » ou « ham » pour un SMS.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S2-4

Oracles indépendants de notre code :
  - le tenseur doré golden/S2-4 (logits de classe calculés à la main en float64, séquence par
    séquence, sans remplissage) ;
  - chaque séquence passée seule, sans remplissage, dans le même modèle ;
  - des matrices de confusion comptées à la main.
Les tests marqués « donnees » demandent le jeu SMS (478 Ko) :
    uv run python scripts/telecharger_sms.py
Les tests marqués « poids » demandent aussi GPT-2 124M : uv run python scripts/telecharger_gpt2.py
"""

import hashlib
from pathlib import Path

import pytest
import torch
from portelib.impl import load
from s1.s1_5_block import count_block_params
from s1.s1_6_gpt import GPTConfig, GPTModel
from safetensors.torch import load_file

c = load("s2.s2_4_classify")
ROOT = Path(__file__).resolve().parents[1]
SMS = ROOT / "data" / "sms" / "SMSSpamCollection"
SMS_SHA256 = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"
POIDS = ROOT / "data" / "weights" / "gpt2-124M" / "model.safetensors"


def tiny_model(V=11, ctx=8, C=16, h=2, L=2, seed=0):
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=V, context_length=ctx, d_model=C, n_heads=h, n_layers=L, dropout=0.0)
    return GPTModel(cfg).eval()


def enc(s):
    """Tokeniseur jouet : un chiffre par caractère, tokens 0 à 9 (10 = remplissage)."""
    return [int(ch) for ch in s]


# ------------------------------------------------------------------ données


def test_read_sms(tmp_path):
    f = tmp_path / "sms.tsv"
    f.write_text(
        "ham\tSee you at 6\nspam\tWIN a prize now\tor never\nham\t  spaces kept \n", "utf-8"
    )
    assert c.read_sms(f) == [
        (0, "See you at 6"),
        (1, "WIN a prize now\tor never"),
        (0, "  spaces kept "),
    ]
    f.write_text("ham\tok\neggs\tunknown label\n", "utf-8")
    with pytest.raises(ValueError):
        c.read_sms(f)
    f.write_text("ham no tab here\n", "utf-8")
    with pytest.raises(ValueError):
        c.read_sms(f)


def test_dedupe_garde_la_premiere_et_retire_les_conflits():
    rows = [(0, "a"), (1, "b"), (0, "a"), (0, "c"), (1, "c"), (1, "b"), (0, "d")]
    # "a" et "b" en double : gardés une fois ; "c" porte deux étiquettes : retiré
    assert c.dedupe(rows) == [(0, "a"), (1, "b"), (0, "d")]
    assert c.dedupe([]) == []


def test_split_stratifie_disjoint_et_reproductible():
    rows = [(0, f"h{i}") for i in range(50)] + [(1, f"s{i}") for i in range(10)]
    # par classe, coupures à round(n·0,7) et round(n·0,8) : ham 35/5/10, spam 7/1/2, pour TOUTE graine
    for seed in range(20):
        parts = c.stratified_split(rows, fracs=(0.7, 0.1, 0.2), seed=seed)
        for part, (n_ham, n_spam) in zip(parts, ((35, 7), (5, 1), (10, 2)), strict=True):
            assert sum(y == 0 for y, _ in part) == n_ham and sum(y == 1 for y, _ in part) == n_spam
    tr, va, te = c.stratified_split(rows, fracs=(0.7, 0.1, 0.2), seed=3)
    texts = [t for part in (tr, va, te) for _, t in part]
    assert sorted(texts) == sorted(t for _, t in rows)  # disjoints et complets
    assert c.stratified_split(rows, seed=3) == (tr, va, te)
    assert c.stratified_split(rows, seed=4) != (tr, va, te)
    assert rows[:3] == [(0, "h0"), (0, "h1"), (0, "h2")]  # l'entrée n'est pas modifiée
    with pytest.raises(ValueError):
        c.stratified_split(rows, fracs=(0.7, 0.2, 0.2))


def test_balance_sous_echantillonne_la_classe_majoritaire():
    rows = [(0, f"h{i}") for i in range(30)] + [(1, f"s{i}") for i in range(6)]
    out = c.balance(rows, seed=1)
    assert sum(y == 0 for y, _ in out) == 6 and sum(y == 1 for y, _ in out) == 6
    assert set(out) <= set(rows) and len(set(out)) == 12
    assert {t for y, t in out if y == 1} == {
        f"s{i}" for i in range(6)
    }  # minoritaire gardée entière
    assert c.balance(rows, seed=1) == out
    assert [y for y, _ in out] != [0] * 6 + [1] * 6  # mélangé, pas trié par classe


def test_encode_batch_tronque_et_complete_a_droite():
    ids, lengths = c.encode_batch(["123", "45", "6789012"], enc, max_len=5, pad_id=10)
    assert ids.dtype == torch.long and lengths.dtype == torch.long
    assert ids.tolist() == [[1, 2, 3, 10, 10], [4, 5, 10, 10, 10], [6, 7, 8, 9, 0]]
    assert lengths.tolist() == [3, 2, 5]  # le 3e est tronqué : on garde le DÉBUT
    ids, lengths = c.encode_batch(["12", "3"], enc, max_len=5, pad_id=10)
    assert ids.shape == (2, 2)  # T = la plus longue séquence du lot, pas max_len
    with pytest.raises(ValueError):
        c.encode_batch(["12", ""], enc, max_len=5, pad_id=10)  # rien à classer


def test_make_batches():
    rows = [(0, "12"), (1, "345"), (0, "6"), (1, "78"), (0, "9")]
    bs = c.make_batches(rows, enc, batch_size=2, max_len=4, pad_id=10)
    assert [b[0].shape for b in bs] == [(2, 3), (2, 2), (1, 1)]
    assert [b[2].tolist() for b in bs] == [[0, 1], [0, 1], [0]]
    assert bs[0][1].tolist() == [2, 3]
    sh = c.make_batches(rows, enc, batch_size=2, max_len=4, pad_id=10, shuffle=True, seed=5)
    assert sorted(y for b in sh for y in b[2].tolist()) == [0, 0, 0, 1, 1]
    assert (
        c.make_batches(rows, enc, 2, 4, 10, shuffle=True, seed=5)[0][0].tolist()
        == sh[0][0].tolist()
    )


# ------------------------------------------------------------------ tête et gel


def test_tete_de_classification_remplace_lm_head():
    m = tiny_model()
    wte = m.wte.weight.detach().clone()
    head = c.add_classifier_head(m, n_classes=2)
    assert m.lm_head is head and head.weight.shape == (2, 16) and head.bias.shape == (2,)
    assert m.lm_head.weight is not m.wte.weight  # la liaison wte/lm_head est rompue
    assert torch.equal(m.wte.weight, wte)  # wte intact
    assert m(torch.tensor([[1, 2, 3]])).shape == (1, 3, 2)  # (B, T, 2)


def test_gel_compte_les_parametres_entrainables():
    m = tiny_model(C=16, L=2)
    c.add_classifier_head(m, 2)
    C = 16
    n = c.freeze_for_classification(m, n_trainable_blocks=1)
    assert n == count_block_params(C) + 2 * C + (2 * C + 2)  # dernier bloc + ln_f + tête
    assert n == sum(p.numel() for p in m.parameters() if p.requires_grad)
    trainable = {k for k, p in m.named_parameters() if p.requires_grad}
    assert all(k.startswith(("h.1.", "ln_f.", "lm_head.")) for k in trainable)
    assert not m.wte.weight.requires_grad and not m.h[0].attn.c_attn.weight.requires_grad
    assert c.freeze_for_classification(m, n_trainable_blocks=0) == 2 * C + 2 * C + 2
    assert (
        c.freeze_for_classification(m, n_trainable_blocks=2)
        == 2 * count_block_params(C) + 4 * C + 2
    )


# ------------------------------------------------------------------ dernier token réel


def test_logits_au_dernier_token_reel():
    m = tiny_model(seed=1)
    c.add_classifier_head(m, 2)
    texts = ["1234567", "12", "8", "9012"]
    ids, lengths = c.encode_batch(texts, enc, max_len=8, pad_id=10)
    with torch.no_grad():
        got = c.class_logits(m, ids, lengths)  # (B, 2)
        alone = torch.stack([m(torch.tensor([enc(t)]))[0, -1] for t in texts])
        last_pos = m(ids)[:, -1]  # position -1 : un token de remplissage pour 3 lignes sur 4
    assert got.shape == (4, 2)
    assert torch.allclose(got, alone, atol=1e-6)  # le remplissage à droite ne change rien
    assert not torch.allclose(
        last_pos[1:], alone[1:], atol=1e-3
    )  # précondition : -1 ≠ dernier réel
    with pytest.raises(ValueError):
        c.class_logits(m, ids, torch.tensor([7, 0, 1, 4]))
    with pytest.raises(ValueError):
        c.class_logits(m, ids, torch.tensor([8, 2, 1, 4]))  # longueur > T


def test_tenseur_dore():
    g = load_file(ROOT / "golden" / "S2-4" / "class_logits.safetensors")
    V, ctx, C, h, L, K, _pad = g["cfg"].tolist()
    m = tiny_model(V=V, ctx=ctx, C=C, h=h, L=L)
    c.add_classifier_head(m, K)
    m.load_state_dict({k[2:]: v for k, v in g.items() if k.startswith("p.")}, strict=True)
    with torch.no_grad():
        got = c.class_logits(m, g["idx"], g["lengths"])
    assert (got - g["out"]).abs().max() <= 1e-5


# ------------------------------------------------------------------ mesures


def test_matrice_de_confusion_et_scores():
    preds = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0, 0])
    labels = torch.tensor([1, 1, 0, 0, 1, 0, 0, 0, 0])
    cm = c.confusion_matrix(preds, labels, n_classes=2)
    assert cm.tolist() == [[4, 2], [1, 2]]  # lignes = vérité, colonnes = prédiction ; FP ≠ FN
    s = c.scores(cm, positive=1)
    assert s["accuracy"] == pytest.approx(6 / 9)
    assert s["precision"] == pytest.approx(2 / 4)  # VP / (VP + FP)
    assert s["recall"] == pytest.approx(2 / 3)  # VP / (VP + FN)
    assert s["f1"] == pytest.approx(4 / 7)  # 2·P·R / (P + R)
    s = c.scores(
        c.confusion_matrix(torch.zeros(5, dtype=torch.long), torch.tensor([0, 0, 0, 1, 1]))
    )
    assert s["accuracy"] == pytest.approx(0.6)  # « toujours ham » : 60 % sans rien apprendre
    assert s["precision"] == 0.0 and s["recall"] == 0.0 and s["f1"] == 0.0  # 0/0 -> 0


def test_evaluate_classifier():
    m = tiny_model(seed=2)
    c.add_classifier_head(m, 2)
    rows = [(0, "12"), (1, "345"), (0, "6"), (1, "78"), (0, "9")]
    bs = c.make_batches(rows, enc, batch_size=2, max_len=4, pad_id=10)
    m.train()
    r = c.evaluate_classifier(m, bs)
    assert m.training  # mode d'origine rétabli
    with torch.no_grad():
        m.eval()
        logits = torch.cat([c.class_logits(m, i, n) for i, n, _ in bs])
    y = torch.tensor([y for y, _ in rows])
    assert r["confusion"].tolist() == c.confusion_matrix(logits.argmax(-1), y).tolist()
    assert r["loss"] == pytest.approx(float(torch.nn.functional.cross_entropy(logits, y)), rel=1e-5)
    assert r["accuracy"] == pytest.approx(float((logits.argmax(-1) == y).float().mean()))


def test_entrainement_apprend_et_ne_touche_pas_au_gele():
    m = tiny_model(C=16, L=2, seed=3)
    c.add_classifier_head(m, 2)
    c.freeze_for_classification(m, n_trainable_blocks=1)
    frozen = {
        k: v.detach().clone()
        for k, v in m.named_parameters()
        if not k.startswith(("h.1.", "ln_f.", "lm_head."))
    }
    trained = {
        k: v.detach().clone() for k, v in m.named_parameters() if k.startswith(("h.1.", "lm_head."))
    }
    g = torch.Generator().manual_seed(0)
    rows = []
    for i in range(16):  # étiquette : le message contient-il un 7 ?
        s = "".join(
            str(int(d))
            for d in torch.randint(
                0, 7, (int(torch.randint(2, 7, (1,), generator=g)),), generator=g
            )
        )
        rows.append((1, s[:-1] + "7") if i % 2 else (0, s))
    bs = c.make_batches(rows, enc, batch_size=8, max_len=8, pad_id=10)
    hist = c.train_classifier(m, bs, bs, epochs=60, lr=3e-3)
    assert len(hist) == 60 and set(hist[0]) >= {"epoch", "train_loss", "val"}
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert hist[-1]["val"]["accuracy"] == 1.0  # 16 exemples : il doit les apprendre par cœur
    assert not m.training
    assert all(torch.equal(v, dict(m.named_parameters())[k]) for k, v in frozen.items())
    assert all(not torch.equal(v, dict(m.named_parameters())[k]) for k, v in trained.items())


def test_entrainement_egal_a_une_boucle_ecrite_a_la_main():
    """Deux époques de deux lots : la tête doit finir exactement comme avec une boucle AdamW écrite
    ici (zero_grad, backward, step), perte de PyTorch. Un oubli de zero_grad change la tête de ~lr."""
    import copy

    m = tiny_model(C=16, L=2, seed=6)
    c.add_classifier_head(m, 2)
    c.freeze_for_classification(m, n_trainable_blocks=1)
    ref = copy.deepcopy(m)
    rows = [(0, "123"), (1, "4567"), (1, "89"), (0, "1"), (1, "2345"), (0, "67")]
    bs = c.make_batches(rows, enc, batch_size=3, max_len=8, pad_id=10)
    hist = c.train_classifier(m, bs, bs, epochs=2, lr=1e-3, weight_decay=0.1)
    opt = torch.optim.AdamW(
        [p for p in ref.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.1
    )
    ref.train()
    losses = []
    for _ in range(2):
        for ids, lengths, y in bs:
            z = ref(ids)[torch.arange(len(y)), lengths - 1]
            loss = torch.nn.functional.cross_entropy(z, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
    for name in ("lm_head.weight", "lm_head.bias", "ln_f.weight", "ln_f.bias"):
        a, b = dict(m.named_parameters())[name], dict(ref.named_parameters())[name]
        assert (a - b).abs().max() <= 1e-5, name
    assert hist[0]["train_loss"] == pytest.approx(sum(losses[:2]) / 2, rel=1e-5)
    assert hist[1]["train_loss"] == pytest.approx(sum(losses[2:]) / 2, rel=1e-5)


def test_predict():
    m = tiny_model(seed=4)
    c.add_classifier_head(m, 2)
    label, p_spam = c.predict(m, enc, "123", max_len=8)
    with torch.no_grad():
        ref = torch.softmax(m(torch.tensor([[1, 2, 3]]))[0, -1], -1)
    assert label == int(ref.argmax()) and p_spam == pytest.approx(float(ref[1]), rel=1e-6)
    label, _ = c.predict(m, enc, "1234567890123", max_len=8)  # tronqué à max_len
    assert label in (0, 1)


# ------------------------------------------------------------------ vrai jeu de données


@pytest.fixture(scope="module")
def sms():
    if not SMS.exists():
        pytest.fail("jeu absent : lance d'abord  uv run python scripts/telecharger_sms.py")
    return SMS


@pytest.mark.donnees
def test_jeu_sms_publie(sms):
    assert hashlib.sha256(sms.read_bytes()).hexdigest() == SMS_SHA256
    rows = c.read_sms(sms)
    assert len(rows) == 5574 and sum(y for y, _ in rows) == 747
    uniq = c.dedupe(rows)
    assert len(uniq) == 5171 and sum(y for y, _ in uniq) == 653
    tr, va, te = c.stratified_split(uniq, seed=0)
    assert len(tr) + len(va) + len(te) == 5171
    assert not {t for _, t in tr} & {t for _, t in te}  # aucune fuite : pas un texte en commun


@pytest.mark.poids
@pytest.mark.donnees
def test_gpt2_avec_tete_de_classification(sms):
    import tiktoken

    if not POIDS.exists():
        pytest.fail("poids absents : lance d'abord  uv run python scripts/telecharger_gpt2.py")
    from s2.s2_3_weights import from_pretrained  # toujours la référence : IMPL vise S2-4

    m = from_pretrained(POIDS)
    torch.manual_seed(0)
    c.add_classifier_head(m, 2)
    n = c.freeze_for_classification(m, n_trainable_blocks=1)
    assert n == count_block_params(768) + 2 * 768 + (2 * 768 + 2)  # 7 090 946
    tok = tiktoken.get_encoding("gpt2")
    texts = [t for _, t in c.read_sms(sms)[:3]]
    ids, lengths = c.encode_batch(texts, tok.encode, max_len=128)
    with torch.no_grad():
        got = c.class_logits(m, ids, lengths)
        alone = torch.stack([m(torch.tensor([tok.encode(t)[:128]]))[0, -1] for t in texts])
    assert (got - alone).abs().max() <= 1e-4 * alone.abs().max()


@pytest.mark.gpu
def test_classification_sur_gpu():
    m = tiny_model(seed=5)
    c.add_classifier_head(m, 2)
    ids, lengths = c.encode_batch(["1234", "56"], enc, max_len=8, pad_id=10)
    with torch.no_grad():
        a = c.class_logits(m, ids, lengths)
        b = c.class_logits(m.cuda(), ids.cuda(), lengths.cuda()).cpu()
    assert (a - b).abs().max() <= 1e-4
    c.freeze_for_classification(m, 1)
    bs = [
        (i.cuda(), n.cuda(), y.cuda())
        for i, n, y in c.make_batches([(0, "12"), (1, "77")], enc, 2, 8, 10)
    ]
    hist = c.train_classifier(m, bs, bs, epochs=2, lr=1e-3)
    assert len(hist) == 2
