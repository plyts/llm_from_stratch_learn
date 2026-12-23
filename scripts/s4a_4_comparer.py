"""S4a-4 : le GPT-2 en Rust comparé à PyTorch et à tiktoken, chiffres affichés (CAP-S4A-018).

    uv run python scripts/s4a_4_comparer.py

Compile les exemples generer et decoder (--release), puis, pour trois invites : écart des logits de
la dernière position au GPTModel de S2-3 (absolu, et relatif au-delà de 1), plus petite marge entre
les deux meilleurs logits pendant 12 pas gloutons, égalité des suites ; enfin les octets des 50 257
tokens et le texte décodé contre tiktoken. Le test qui décide, avec les mêmes calculs, est
tests/test_s4a_4_poids.py (marqueur « poids ») ; ce script montre les chiffres.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

INVITES = ["The capital of France is", "Hello, my name is", "In 1905, Albert Einstein published"]
N = 12


def compiler() -> dict[str, str]:
    r = subprocess.run(
        ["cargo", "build", "--release", "--offline", "-p", "s4a4", "--examples"]
        + ["--message-format=json"],
        cwd=ROOT / "rust",
        capture_output=True,
        text=True,
        check=True,
    )
    chemins = {}
    for ligne in r.stdout.splitlines():
        m = json.loads(ligne)
        if m.get("reason") == "compiler-artifact" and m.get("executable"):
            chemins[m["target"]["name"]] = m["executable"]
    return chemins


def lancer(exe: str, *args: str) -> dict[str, str]:
    out = subprocess.run([exe, *args], capture_output=True, text=True, check=True).stdout
    paires = (ligne.split(":", 1) for ligne in out.splitlines() if ":" in ligne)
    return {k.strip(): v.strip() for k, v in paires}


def main() -> int:
    import tiktoken
    import torch
    from s2.s2_3_weights import from_pretrained

    exe = compiler()
    enc = tiktoken.get_encoding("gpt2")
    modele = from_pretrained(ROOT / "data" / "weights" / "gpt2-124M" / "model.safetensors")
    ok = True
    print(f"== logits et {N} pas gloutons : Rust (f32) contre le GPTModel PyTorch de S2-3 (f32)")
    for texte in INVITES:
        ids = enc.encode(texte)
        s = lancer(exe["generer"], "--ids", ",".join(map(str, ids)), "--n", str(N), "--logits")
        rust = torch.tensor([float(x) for x in s["logits"].split()])
        with torch.no_grad():
            attendu = modele(torch.tensor([ids]))[0, -1]
            suite, marges = list(ids), []
            for _ in range(N):
                lg = modele(torch.tensor([suite]))[0, -1]
                haut = torch.topk(lg, 2).values
                marges.append(float(haut[0] - haut[1]))
                suite.append(int(lg.argmax()))
        ecart = (rust - attendu).abs()
        relatif = float((ecart / attendu.abs().clamp(min=1)).max())
        memes = [int(x) for x in s["ids"].split()] == suite
        ok &= relatif <= 1e-5 and memes
        print(f"{texte!r} : {len(ids)} ids")
        print(
            f"  écart max {float(ecart.max()):.3e}, relatif (au-delà de 1) {relatif:.3e}, "
            f"|logit| max {float(attendu.abs().max()):.1f}"
        )
        print(
            f"  marge min entre les deux meilleurs logits {min(marges):.4f} ; mêmes ids : {memes}"
        )
        print(f"  suite : {enc.decode(suite[len(ids) :])!r}")
    print("\n== décodage : Rust contre tiktoken")
    tous = subprocess.run(
        [exe["decoder"], "--tous"], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    egaux = sum(
        bytes.fromhex((ligne.split(" ") + [""])[1]) == enc.decode_single_token_bytes(i)
        for i, ligne in enumerate(tous)
    )
    print(f"octets des tokens identiques : {egaux} / {enc.n_vocab}")
    emoji = enc.encode("😀")
    cas = {"accents et emoji": enc.encode("Café, naïve, 東京 et 😀 !"), "emoji coupé": emoji[:-1]}
    for nom, ids in cas.items():
        s = lancer(exe["decoder"], "--ids", ",".join(map(str, ids)))
        texte = bytes.fromhex(s["texte"]).decode()
        print(f"{nom} : ids {ids} -> {texte!r} ; comme tiktoken : {texte == enc.decode(ids)}")
        ok &= texte == enc.decode(ids)
    ok &= egaux == enc.n_vocab == len(tous)
    print(f"\nbilan : {'OK' if ok else 'ÉCHEC'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
