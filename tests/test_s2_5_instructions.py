"""S2-5 Fine-tuning d'instructions : GPT-2 apprend à suivre des consignes courtes.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S2-5

Oracles indépendants de notre code :
  - le tenseur doré golden/S2-5 (entropie croisée avec ignore_index et son gradient, calculés avec math) ;
  - torch.nn.functional.cross_entropy(ignore_index=-100) de PyTorch ;
  - des lots construits à la main, token par token.
Le test marqué « poids » demande GPT-2 124M : uv run python scripts/telecharger_gpt2.py
"""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from portelib.impl import load
from s1.s1_6_gpt import GPTConfig, GPTModel
from s2.s2_1_pretrain import cross_entropy as ce_s2_1
from s2.s2_5_taches import HELD_OUT, TASKS, make_dataset, make_item
from safetensors.torch import load_file

c = load("s2.s2_5_instructions")
ROOT = Path(__file__).resolve().parents[1]
POIDS = ROOT / "data" / "weights" / "gpt2-124M" / "model.safetensors"


def tiny_model(V=12, ctx=16, C=16, h=2, L=2, seed=0):
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=V, context_length=ctx, d_model=C, n_heads=h, n_layers=L, dropout=0.0)
    return GPTModel(cfg).eval()


# ------------------------------------------------------------------ le jeu synthétique (donné)


def test_jeu_synthetique_juste_et_sans_fuite():
    d = make_dataset(seed=0)
    assert {k: len(v) for k, v in d.items()} == {
        "train": 720,
        "val": 80,
        "test": 160,
        "held_out": 20,
    }
    assert d == make_dataset(seed=0)
    for part in ("train", "val", "test"):
        assert {e["task"] for e in d[part]} == set(TASKS)
    assert {e["task"] for e in d["held_out"]} == set(HELD_OUT)
    for task in TASKS:  # aucune entrée commune entre parties, pour une même tâche
        sets = [{e["input"] for e in d[p] if e["task"] == task} for p in ("train", "val", "test")]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    for e in d["train"] + d["test"] + d["held_out"]:  # réponses recalculées autrement
        w, r = e["input"].split(), e["response"]
        expected = {
            "upper": e["input"].upper(),
            "reverse": " ".join(w[::-1]),
            "count": str(len(w)),
            "last": w[-1],
            "first": w[0],
            "spell": "-".join(e["input"]),
            "parity": ("odd", "even")[int(e["input"]) % 2 == 0] if e["task"] == "parity" else None,
            "add": str(sum(int(x) for x in e["input"].split(" and ")))
            if e["task"] == "add"
            else None,
            "sort": ", ".join(str(n) for n in sorted(int(x) for x in e["input"].split(", ")))
            if e["task"] == "sort"
            else None,
        }[e["task"]]
        assert r == expected, e
    with pytest.raises(KeyError):
        make_item("inconnue", __import__("random").Random(0))


# ------------------------------------------------------------------ format et lots


def test_format_prompt():
    assert c.format_prompt("Add the two numbers.", "3 and 4") == (
        "Instruction: Add the two numbers.\nInput: 3 and 4\nResponse:"
    )
    assert c.format_prompt("Say hello.", "") == "Instruction: Say hello.\nResponse:"


def test_encode_example():
    enc = lambda s: [ord(ch) % 7 for ch in s]  # noqa: E731 - tokeniseur jouet
    ids, n_prompt = c.encode_example(enc, "Add.", "1", "2", eos=9)
    prompt = c.format_prompt("Add.", "1")
    assert n_prompt == len(enc(prompt))
    assert ids == enc(prompt) + enc(" 2") + [9]  # réponse précédée d'une espace, puis fin de texte


def test_collate_masque_le_prompt_et_le_remplissage():
    ex = [
        ([1, 2, 3, 4, 5, 9], 2),
        ([6, 7, 8, 9], 2),
    ]  # (ids, longueur du prompt) ; 9 = fin de texte
    x, y = c.collate(ex, pad_id=9, ignore_index=-100, mask_prompt=True)
    assert x.dtype == torch.long and y.dtype == torch.long
    assert x.tolist() == [[1, 2, 3, 4, 5], [6, 7, 8, 9, 9]]  # entrées : ids[:-1], complétées
    assert y.tolist() == [
        [-100, 3, 4, 5, 9],
        [-100, 8, 9, -100, -100],
    ]  # la 1re fin de texte compte
    x, y = c.collate(ex, pad_id=9, ignore_index=-100, mask_prompt=False)
    assert y.tolist() == [[2, 3, 4, 5, 9], [7, 8, 9, -100, -100]]
    x, y = c.collate(ex, pad_id=9, ignore_index=-100, mask_prompt=True, max_len=3)
    assert x.tolist() == [[1, 2, 3], [6, 7, 8]] and y.tolist() == [[-100, 3, 4], [-100, 8, 9]]
    x, y = c.collate([([1, 2, 3, 4, 9], 3)], pad_id=9, mask_prompt=True)
    assert y.tolist() == [[-100, -100, 4, 9]]  # prompt de 3 tokens : 2 cibles masquées


# ------------------------------------------------------------------ entropie croisée avec ignore_index


def test_cross_entropy_ignore_index_egale_pytorch():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 6, 11, generator=g) * 3
    targets = torch.randint(0, 11, (3, 6), generator=g)
    assert c.cross_entropy(logits, targets).item() == pytest.approx(
        ce_s2_1(logits, targets).item(), rel=1e-6
    )
    targets[0, :2] = -100
    targets[2, 4:] = -100
    ref = F.cross_entropy(logits.reshape(-1, 11), targets.reshape(-1), ignore_index=-100)
    got = c.cross_entropy(logits, targets)
    assert got.item() == pytest.approx(ref.item(), rel=1e-6)
    assert got.item() != pytest.approx(ce_s2_1(logits, targets.clamp(min=0)).item(), rel=1e-3)
    assert c.cross_entropy(
        logits, torch.where(targets == -100, -1, targets), ignore_index=-1
    ).item() == (pytest.approx(ref.item(), rel=1e-6))
    with pytest.raises(ValueError):
        c.cross_entropy(logits, torch.full((3, 6), -100))  # rien à apprendre : erreur, pas NaN


def test_tenseur_dore_perte_et_gradient():
    g = load_file(ROOT / "golden" / "S2-5" / "ignore_index.safetensors")
    z = g["logits"].clone().requires_grad_(True)
    loss = c.cross_entropy(z, g["targets"])
    loss.backward()
    assert abs(loss.item() - g["loss"].item()) <= 1e-5
    assert (z.grad - g["grad"]).abs().max() <= 1e-5
    ignored = g["targets"] == -100
    assert z.grad[ignored].abs().max() == 0  # aucune information ne vient des positions ignorées


# ------------------------------------------------------------------ entraînement et génération


def _toy_examples():
    """Consigne jouet : prompt [1, 2, a] -> réponse [a + 3, a + 3] puis fin de texte (11)."""
    return [([1, 2, a, a + 3, a + 3, 11], 3) for a in range(4, 8)]


def test_evaluate_loss_moyenne_par_token():
    m = tiny_model(seed=1)
    batches = [c.collate(_toy_examples()[:3], pad_id=11), c.collate(_toy_examples()[3:], pad_id=11)]
    m.train()
    got = c.evaluate_loss(m, batches)
    assert m.training  # mode d'origine rétabli
    with torch.no_grad():
        m.eval()
        z = torch.cat([m(x).reshape(-1, 12) for x, _ in batches])
        y = torch.cat([t.reshape(-1) for _, t in batches])
    assert got == pytest.approx(F.cross_entropy(z, y, ignore_index=-100).item(), rel=1e-5)


def test_entrainement_apprend_la_consigne():
    m = tiny_model(seed=2)
    batches = [c.collate(_toy_examples(), pad_id=11, mask_prompt=True)]
    hist = c.train_instructions(m, batches, epochs=150, lr=1e-2)
    assert len(hist) == 150 and hist[-1]["train_loss"] < 0.05 < hist[0]["train_loss"]
    assert not m.training
    for ids, n in _toy_examples():
        out = c.generate_ids(m, ids[:n], max_new_tokens=5, eos=11)
        assert out == ids[n:-1]  # la réponse, sans la fin de texte


class _Scripted(torch.nn.Module):
    """Faux modèle : à la longueur L, le token le plus probable est script[L]."""

    def __init__(self, script, V=12):
        super().__init__()
        self.script, self.V = script, V
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.calls = []

    def forward(self, idx):
        B, T = idx.shape
        self.calls.append(T)
        z = torch.zeros(B, T, self.V)
        z[:, -1, self.script.get(T, 0)] = 5.0
        return z


def test_generate_ids_s_arrete_a_la_fin_de_texte():
    m = _Scripted({3: 5, 4: 6, 5: 11, 6: 7})
    assert c.generate_ids(m, [1, 2, 3], max_new_tokens=10, eos=11) == [5, 6]
    m = _Scripted({3: 5, 4: 6, 5: 4, 6: 7})
    assert c.generate_ids(m, [1, 2, 3], max_new_tokens=3, eos=11) == [5, 6, 4]  # borne respectée
    assert m.calls == [3, 4, 5]


def test_generate_ids_recadre_au_contexte():
    m = _Scripted({4: 8, 5: 11})
    m.cfg = GPTConfig(vocab_size=12, context_length=4, d_model=8, n_heads=2, n_layers=1)
    # contexte de 4 : le modèle ne voit jamais plus de 4 tokens (les 4 derniers)
    assert c.generate_ids(m, [1, 2, 3, 4, 5], max_new_tokens=2, eos=11) == [8, 8]
    assert m.calls == [4, 4]


def test_exact_match():
    assert c.exact_match("  HELLO WORLD \n", "HELLO WORLD")
    assert not c.exact_match("hello world", "HELLO WORLD")  # la casse compte
    assert not c.exact_match("7, 2", "7,2")


def test_respond_decode_la_reponse():
    m = _Scripted({})  # script vide : le token 0 est toujours le plus probable, jamais la fin

    def enc(s):
        return [3] * len(s.split())

    def dec(ids):
        return " " + " ".join(str(i) for i in ids) + " "

    assert (
        c.respond(m, enc, dec, "Say.", "a b", max_new_tokens=3, eos=11) == "0 0 0"
    )  # espaces retirées
    assert m.calls == [6, 7, 8]  # « Instruction: Say.\nInput: a b\nResponse: » = 6 mots


# ------------------------------------------------------------------ vrai tokeniseur, vrais poids


def test_tokens_gpt2_du_format():
    import tiktoken

    tok = tiktoken.get_encoding("gpt2")
    ids, n = c.encode_example(tok.encode, "Add the two numbers.", "3 and 4", "7")
    assert tok.decode(ids[:n]) == c.format_prompt("Add the two numbers.", "3 and 4")
    assert tok.decode(ids[n:-1]) == " 7" and ids[-1] == 50256


@pytest.mark.poids
def test_gpt2_un_pas_sur_le_jeu_synthetique():
    import tiktoken

    if not POIDS.exists():
        pytest.fail("poids absents : lance d'abord  uv run python scripts/telecharger_gpt2.py")
    from s2.s2_3_weights import from_pretrained  # toujours la référence : IMPL vise S2-5

    tok = tiktoken.get_encoding("gpt2")
    m = from_pretrained(POIDS)
    data = make_dataset(seed=0)["train"][:4]
    ex = [c.encode_example(tok.encode, e["instruction"], e["input"], e["response"]) for e in data]
    x, y = c.collate(ex)
    with torch.no_grad():
        loss = c.cross_entropy(m(x), y)
    n_kept = int((y != -100).sum())
    assert n_kept == sum(len(ids) - n for ids, n in ex)  # réponse + fin de texte, rien d'autre
    assert 0.0 < loss.item() < 15.0


@pytest.mark.gpu
def test_instructions_sur_gpu():
    m = tiny_model(seed=3).cuda()
    x, y = c.collate(_toy_examples(), pad_id=11)
    hist = c.train_instructions(m, [(x.cuda(), y.cuda())], epochs=2, lr=1e-3)
    assert len(hist) == 2
    assert len(c.generate_ids(m, [1, 2, 4], max_new_tokens=3, eos=11)) <= 3
