"""S1-1 : expériences de tokenisation (sorties réelles, CPU).

    uv run python python/s1/s1_1_experiences.py            # expériences
    uv run python python/s1/s1_1_experiences.py --bench    # + écrit benchmarks/results/s1_1_tokenizer.csv

Corpus : textes originaux du dépôt (articles FR/EN, glossaire, code Python du dépôt, licence MIT).
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import tiktoken  # noqa: E402
from s1 import s1_1_bpe as bpe  # noqa: E402


def corpus_texte() -> str:
    parts = [
        ROOT / "publications" / "fr" / "01_installation_article.md",
        ROOT / "publications" / "en" / "01_installation_article.md",
        ROOT / "companions" / "glossaire" / "glossaire.md",
    ]
    return "\n".join(p.read_text(encoding="utf-8") for p in parts)


def corpus_code() -> str:
    files = sorted((ROOT / "python").rglob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))
    return "\n".join(p.read_text(encoding="utf-8") for p in files)


def titre(t: str) -> None:
    print(f"\n## {t}")


def main() -> int:
    ref = tiktoken.get_encoding("gpt2")

    titre("1. BPE à la main sur « aaabdaaabac » (3 fusions)")
    tok = bpe.BasicTokenizer()
    tok.train("aaabdaaabac", 256 + 3, verbose=True)
    for (a, b), idx in tok.merges.items():
        print(f"  {idx} = {tok.vocab[idx]!r}")
    ids = tok.encode("aaabdaaabac")
    print(f"11 octets -> {len(ids)} tokens : {ids}")

    titre("2. Taille du vocabulaire et compression (BPE avec découpage GPT-2, corpus du dépôt)")
    texte = corpus_texte()
    print(f"corpus : {len(texte.encode('utf-8'))} octets")
    for n in (0, 50, 200, 500):
        t = bpe.RegexTokenizer()
        t0 = time.perf_counter()
        t.train(texte, 256 + n)
        dur = time.perf_counter() - t0
        r = bpe.compression_ratio(texte, t)
        print(f"  vocabulaire {256 + n:4d} : {r:.3f} octets/token  (entraînement {dur:.2f} s)")
    longs = sorted(t.vocab.values(), key=len, reverse=True)[:5]
    print("  5 plus longs tokens appris :", [v.decode("utf-8", "replace") for v in longs])

    titre("3. GPT-2 reconstruit contre tiktoken")
    t0 = time.perf_counter()
    gpt2 = bpe.GPT2Tokenizer()
    print(
        f"fusions retrouvées : {len(gpt2.merges)} en {time.perf_counter() - t0:.2f} s ; "
        f"vocabulaire + spéciaux : {len(gpt2.vocab) + len(gpt2.special_tokens)}"
    )
    for s in (texte, corpus_code()):
        same = gpt2.encode(s, allowed_special="none") == ref.encode(s, disallowed_special=())
        print(f"  {len(s.encode('utf-8'))} octets : identifiants identiques = {same}")

    titre("4. Pièges")
    for a in ("hello", " hello", "Hello", " Hello", "HELLO"):
        print(f"  {a!r:10} -> {gpt2.encode(a)}")
    for a in ("2026", "12345678", "3.14159"):
        print(f"  {a!r:10} -> {[gpt2.decode([i]) for i in gpt2.encode(a)]}")
    print(f"  'ç' = {len('ç'.encode())} octets -> {gpt2.encode('ç')} ; 'c' -> {gpt2.encode('c')}")
    print(f"  '👋' = {len('👋'.encode())} octets -> {len(gpt2.encode('👋'))} tokens")
    fin = "fin   "
    print(f"  {fin!r} -> {[gpt2.decode([i]) for i in gpt2.encode(fin)]}")
    eot = "<|endoftext|>"
    print(
        f"  {eot!r} en texte ordinaire -> {len(gpt2.encode(eot, allowed_special='none'))} tokens ;"
        f" reconnu -> {gpt2.encode(eot, allowed_special='all')}"
    )

    titre("5. Même sens, deux langues : coût en tokens")
    fr = (ROOT / "publications" / "fr" / "01_installation_article.md").read_text(encoding="utf-8")
    en = (ROOT / "publications" / "en" / "01_installation_article.md").read_text(encoding="utf-8")
    for nom, s in (("FR", fr), ("EN", en)):
        n = len(gpt2.encode(s))
        print(
            f"  article {nom} : {len(s)} caractères, {n} tokens, {len(s.encode()) / n:.2f} octets/token"
        )

    if "--bench" in sys.argv:
        bench(ref)
    return 0


def bench(ref) -> None:
    titre("6. Banc d'essai : tokens/s et mémoire (texte = code Python du dépôt)")
    s = corpus_code()
    rows = []
    for impl in ("maison (Python, cache par morceau)", "tiktoken (Rust)"):
        tracemalloc.start()
        t0 = time.perf_counter()
        if impl.startswith("maison"):
            tok = bpe.GPT2Tokenizer()  # cache vide : mesure à froid, chargement compris
            ids = tok.encode(s, allowed_special="none")
        else:
            ids = ref.encode(s, disallowed_special=())
        dur = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append(
            {
                "date": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M"),
                "machine": f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}",
                "implementation": impl,
                "octets": len(s.encode("utf-8")),
                "tokens": len(ids),
                "secondes": f"{dur:.3f}",
                "tokens_par_s": f"{len(ids) / dur:.0f}",
                "pic_memoire_python_mio": f"{peak / 2**20:.1f}",
            }
        )
        print(
            f"  {impl:34} {len(ids)} tokens en {dur:.3f} s -> {len(ids) / dur:,.0f} tokens/s ; "
            f"pic mémoire Python {peak / 2**20:.1f} Mio"
        )
    out = ROOT / "benchmarks" / "results" / "s1_1_tokenizer.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(
        f"  écrit : {out.relative_to(ROOT)} (tracemalloc ne voit pas la mémoire allouée par Rust)"
    )


if __name__ == "__main__":
    sys.exit(main())
