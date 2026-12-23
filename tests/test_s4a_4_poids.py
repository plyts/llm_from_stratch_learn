"""S4a-4 contre deux oracles indépendants, sur le vrai GPT-2 124M (marqueur « poids »).

  - le GPTModel PyTorch de S2-3 (poids chargés par notre code Python, vérifié contre transformers) :
    mêmes logits à 1e-5 près (relatif au-delà de 1), même suite gloutonne ;
  - tiktoken : mêmes octets pour chacun des 50 257 tokens, même texte décodé.

Demande les poids et le vocabulaire (uv run python scripts/telecharger_gpt2.py) et cargo : les
exemples generer et decoder sont compilés en --release une fois pour le module.
"""

import json
import random
import subprocess
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
DOSSIER = ROOT / "data" / "weights" / "gpt2-124M"
TOL = 1e-5  # la tolérance des tenseurs dorés, relative au-delà de 1
INVITES = ["The capital of France is", "Hello, my name is", "In 1905, Albert Einstein published"]
N = 12

pytestmark = pytest.mark.poids


@pytest.fixture(scope="module")
def exemples():
    for f in ("model.safetensors", "vocab.json"):
        if not (DOSSIER / f).exists():
            pytest.fail(f"{f} absent : lance d'abord  uv run python scripts/telecharger_gpt2.py")
    r = subprocess.run(
        ["cargo", "build", "--release", "--offline", "-p", "s4a4", "--examples"]
        + ["--message-format=json"],
        cwd=ROOT / "rust",
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-3000:]
    chemins = {}
    for ligne in r.stdout.splitlines():
        m = json.loads(ligne)
        if m.get("reason") == "compiler-artifact" and m.get("executable"):
            chemins[m["target"]["name"]] = m["executable"]
    assert {"generer", "decoder"} <= chemins.keys(), chemins
    return chemins


def _lancer(exe: str, *args: str) -> dict[str, str]:
    r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    # « clé : valeur » (typographie française) ou « clé: valeur » : la clé sans ses espaces
    paires = (ligne.split(":", 1) for ligne in r.stdout.splitlines() if ":" in ligne)
    return {k.strip(): v.strip() for k, v in paires}


@pytest.fixture(scope="module")
def enc():
    import tiktoken

    return tiktoken.get_encoding("gpt2")


@pytest.fixture(scope="module")
def torch_gpt2():
    from s2.s2_3_weights import from_pretrained

    return from_pretrained(DOSSIER / "model.safetensors")


@pytest.mark.parametrize("texte", INVITES)
def test_logits_et_glouton_comme_pytorch(exemples, enc, torch_gpt2, texte):
    ids = enc.encode(texte)
    sortie = _lancer(
        exemples["generer"], "--ids", ",".join(map(str, ids)), "--n", str(N), "--logits"
    )
    assert sortie["modèle"].startswith("124439808 paramètres, 12 blocs, d = 768, 12 têtes")
    rust = torch.tensor([float(x) for x in sortie["logits"].split()])
    rust_ids = [int(x) for x in sortie["ids"].split()]
    with torch.no_grad():
        attendu = torch_gpt2(torch.tensor([ids]))[0, -1]
        suite, marges = list(ids), []
        for _ in range(N):
            logits = torch_gpt2(torch.tensor([suite]))[0, -1]
            haut = torch.topk(logits, 2).values
            marges.append(float(haut[0] - haut[1]))
            suite.append(int(logits.argmax()))
    assert rust.shape == attendu.shape == (50257,)
    ecart = (rust - attendu).abs()
    assert (ecart <= TOL * attendu.abs().clamp(min=1)).all(), float(ecart.max())
    # l'égalité des suites ne dit quelque chose que si aucun argmax n'est à un écart près
    assert min(marges) > 10 * float(ecart.max()), (min(marges), float(ecart.max()))
    assert rust_ids == suite


def test_chaque_token_comme_tiktoken(exemples, enc):
    sortie = subprocess.run(
        [exemples["decoder"], "--tous"], capture_output=True, text=True, check=True
    ).stdout
    lignes = sortie.splitlines()
    assert len(lignes) == enc.n_vocab == 50257
    for ligne in lignes:
        i, h = (ligne.split(" ") + [""])[:2]
        assert bytes.fromhex(h) == enc.decode_single_token_bytes(int(i)), i


def test_decodage_comme_tiktoken(exemples, enc):
    rng = random.Random(4404)
    emoji = enc.encode("😀")  # plusieurs tokens pour un caractère de 4 octets
    assert len(emoji) > 1
    cas = [enc.encode("Café, naïve, 東京 et 😀 !"), [50256, 198, 220]]
    # octets seuls hors UTF-8 (0xA1, 0xA2 : 344 tokens du vocabulaire ne sont pas de l'UTF-8 seuls),
    # puis un caractère coupé avant sa fin
    cas += [[94], [94, 95], emoji[:-1], emoji[:-1] + enc.encode(" ok")]
    cas += [[rng.randrange(50257) for _ in range(rng.randint(1, 30))] for _ in range(20)]
    remplaces = 0
    for ids in cas:
        sortie = _lancer(exemples["decoder"], "--ids", ",".join(map(str, ids)))
        assert bytes.fromhex(sortie["octets"]) == enc.decode_bytes(ids), ids
        # tiktoken décode avec errors="replace", comme String::from_utf8_lossy
        texte = bytes.fromhex(sortie["texte"]).decode()
        assert texte == enc.decode(ids), ids
        remplaces += "\ufffd" in texte
    assert remplaces >= 4  # les cas choisis passent bien par le remplacement
