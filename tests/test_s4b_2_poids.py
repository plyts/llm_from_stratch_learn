"""S4b-2 sur les vrais poids (marqueur « poids ») : le même code candle que sur les mini-modèles dorés.

  - GPT-2 124M contre le GPTModel PyTorch de S2-3 (lui-même vérifié contre transformers) ;
  - SmolLM2-135M (architecture Llama) contre transformers.LlamaForCausalLM ;
  - Qwen3-0.6B contre transformers.Qwen3ForCausalLM.

Pour chacun : logits de toute l'invite à 1e-4 × max|logit| près, mêmes argmax à chaque position, et
même suite gloutonne de N tokens (candle avec son cache KV, l'oracle sans cache), avec une marge
d'argmax plus grande que dix fois l'écart mesuré.

Pourquoi 1e-4 et pas le 1e-5 des tests de S3 (journal/ERREURS.md, ERR-0053) : le produit matriciel
de candle sur CPU (crate gemm 0.19) accumule en float32 avec environ 7 fois l'erreur de celui de
PyTorch. Mesuré sur SmolLM2 coupé après 0 bloc (plongements, norme, tête), contre transformers en
float64 : candle 1,63e-4, transformers float32 2,16e-5 ; avec ses seuls produits matriciels passés en
float64, candle tombe à 2,02e-5. Après 30 blocs, l'écart atteint 4,19e-4 pour un logit maximal de
25,9 (1,6e-5 en relatif). Les tests contre les tenseurs dorés, eux, restent à 1e-5.

Demande les poids (scripts/telecharger_gpt2.py, telecharger_smollm2.py, telecharger_qwen3.py) et
cargo : l'exemple generer_s4b2 est compilé en --release une fois pour le module.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
POIDS = ROOT / "data" / "weights"
TOL = 1e-4  # relative au plus grand logit ; voir plus haut (ERR-0053)
N = 12
TEXTE = "The capital of France is Paris, and the capital of"

pytestmark = pytest.mark.poids


@pytest.fixture(scope="module")
def generer():
    r = subprocess.run(
        ["cargo", "build", "--release", "--offline", "-p", "s4b2", "--examples"]
        + ["--message-format=json"],
        cwd=ROOT / "rust",
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-3000:]
    for ligne in r.stdout.splitlines():
        m = json.loads(ligne)
        if m.get("reason") == "compiler-artifact" and m["target"]["name"] == "generer_s4b2":
            return m["executable"]
    pytest.fail("exemple generer_s4b2 introuvable")


def _lancer(exe: str, dossier: Path, ids: list[int], tmp: Path) -> tuple[dict, torch.Tensor]:
    fichier = tmp / "logits.bin"
    args = ["--dossier", str(dossier), "--ids", ",".join(map(str, ids)), "--n", str(N)]
    r = subprocess.run(
        [exe, *args, "--logits", str(fichier)], capture_output=True, text=True, timeout=1200
    )
    assert r.returncode == 0, r.stderr[-3000:]
    paires = (ligne.split(":", 1) for ligne in r.stdout.splitlines() if ":" in ligne)
    sortie = {k.strip(): v.strip() for k, v in paires}
    logits = torch.from_numpy(np.fromfile(fichier, dtype="<f4").copy()).view(len(ids), -1)
    return sortie, logits


def _comparer(sortie: dict, a: torch.Tensor, oracle, ids: list[int]) -> float:
    """Logits, argmax et suite gloutonne de candle contre l'oracle (un appel sans cache par pas)."""
    with torch.no_grad():
        b = oracle(torch.tensor([ids]))[0]
        suite, marges = list(ids), []
        for _ in range(N):
            dernier = oracle(torch.tensor([suite]))[0, -1]
            haut = torch.topk(dernier, 2).values
            marges.append(float(haut[0] - haut[1]))
            suite.append(int(dernier.argmax()))
    assert a.shape == b.shape, (a.shape, b.shape)
    ecart = float((a - b).abs().max())
    assert ecart <= TOL * float(b.abs().max()), (ecart, float(b.abs().max()))
    assert torch.equal(a.argmax(-1), b.argmax(-1))
    # l'égalité des suites ne dit quelque chose que si aucun argmax n'est à un écart près
    assert min(marges) > 10 * ecart, (min(marges), ecart)
    assert [int(x) for x in sortie["ids"].split()] == suite
    print(
        f"\n{sortie['modèle'].split(',')[0]} : écart max {ecart:.3e}, max|logit| "
        f"{float(b.abs().max()):.3f} ({ecart / float(b.abs().max()):.2e} relatif), "
        f"marge d'argmax min {min(marges):.3f}, {N} tokens identiques"
    )
    return ecart


def _present(dossier: Path, script: str) -> Path:
    if not (dossier / "model.safetensors").exists():
        pytest.fail(f"poids absents : lance d'abord  uv run python scripts/{script}")
    return dossier


def test_gpt2_124m_comme_pytorch(generer, tmp_path):
    import tiktoken
    from s2.s2_3_weights import from_pretrained

    dossier = _present(POIDS / "gpt2-124M", "telecharger_gpt2.py")
    ids = tiktoken.get_encoding("gpt2").encode(TEXTE)
    sortie, a = _lancer(generer, dossier, ids, tmp_path)
    assert sortie["modèle"] == "gpt2, 12 blocs, d = 768, 12 têtes, 124439808 paramètres"
    oracle = from_pretrained(dossier / "model.safetensors").eval()
    _comparer(sortie, a, oracle, ids)


def test_smollm2_135m_comme_transformers(generer, tmp_path):
    import tokenizers
    import transformers
    from safetensors.torch import load_file

    dossier = _present(POIDS / "smollm2-135M", "telecharger_smollm2.py")
    tok = tokenizers.Tokenizer.from_file(str(dossier / "tokenizer.json"))
    ids = tok.encode(TEXTE).ids
    sortie, a = _lancer(generer, dossier, ids, tmp_path)
    assert sortie["modèle"] == (
        "llama, 30 blocs, d = 576, 9 têtes (3 kv), head_dim 64, 134515008 paramètres"
    )
    d = json.loads((dossier / "config.json").read_text())
    ref = transformers.LlamaForCausalLM(
        transformers.LlamaConfig(**d, attn_implementation="eager")
    ).float()
    res = ref.load_state_dict(load_file(dossier / "model.safetensors"), strict=False)
    assert not res.unexpected_keys and set(res.missing_keys) <= {"lm_head.weight"}
    ref.tie_weights()
    ref.eval()
    _comparer(sortie, a, lambda x: ref(x).logits, ids)


def test_qwen3_0_6b_comme_transformers(generer, tmp_path):
    import tokenizers
    import transformers

    dossier = _present(POIDS / "qwen3-0.6B", "telecharger_qwen3.py")
    tok = tokenizers.Tokenizer.from_file(str(dossier / "tokenizer.json"))
    ids = tok.encode(TEXTE).ids
    sortie, a = _lancer(generer, dossier, ids, tmp_path)
    assert sortie["modèle"] == (
        "qwen3, 28 blocs, d = 1024, 16 têtes (8 kv), head_dim 128, 596049920 paramètres"
    )
    ref = transformers.Qwen3ForCausalLM.from_pretrained(
        str(dossier), dtype=torch.float32, attn_implementation="eager"
    ).eval()
    _comparer(sortie, a, lambda x: ref(x).logits, ids)
