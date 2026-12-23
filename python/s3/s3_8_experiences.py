"""S3-8 : expériences avec Qwen3.5-0.8B et Qwen3-Next-80B (sorties réelles).

Les nombres « calculés » viennent des vrais config.json (formules vérifiées par les tests contre
transformers et contre les en-têtes du vrai fichier de Qwen3-Next-80B). Les nombres « mesurés »
viennent de Qwen3.5-0.8B (vrais poids, 752 millions de paramètres de texte, float32 sur CPU) et de
modèles miniatures comparés à transformers. Qwen3-Next-80B ne tient pas en mémoire : rien ici ne
prétend le mesurer ; on n'en lit que la configuration et les en-têtes.

uv run python scripts/telecharger_qwen35.py               # une fois, 1,77 Go
uv run python python/s3/s3_8_experiences.py               # expériences (CPU, environ 7 Gio de RAM)
uv run python python/s3/s3_8_experiences.py --bench       # + benchmarks/results/s3_8_hybride_cpu.csv
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import torch  # noqa: E402

from s3 import s3_8_hybride as H  # noqa: E402
from s3.s3_7_glm_kimi import config_diff  # noqa: E402

W = ROOT / "data" / "weights"
Q35, NEXT = W / "qwen3.5-0.8B", W / "qwen3-next-80b"
TEXTES = ["The capital of France is", "def fibonacci(n):", "Le chat dort sur le"]


def nb(n: float) -> str:
    return f"{n:,.0f}".replace(",", " ")


def titre(t: str) -> None:
    print(f"\n## {t}", flush=True)


def rjson(p: Path) -> dict:
    return json.loads(p.read_text())


def tests_module():
    """Jumeaux transformers et configurations des tests (une seule définition)."""
    if str(ROOT / "tests") not in sys.path:
        sys.path.insert(0, str(ROOT / "tests"))
    import test_s3_8_hybride

    return test_s3_8_hybride


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).abs().max() / b.double().abs().max()).item()


def section_configs() -> tuple[H.HybridConfig, H.HybridConfig]:
    titre("1. Qwen3.5-0.8B -> Qwen3-Next-80B, lu comme un diff (vrais config.json)")
    small = H.config_from_hf(rjson(Q35 / "config.json"))
    big = H.config_from_hf(rjson(NEXT / "config.json"))
    a, b = dataclasses.asdict(small), dataclasses.asdict(big)
    a["layer_types"] = f"{small.layer_types.count('full_attention')} attention / {small.n_layers}"
    b["layer_types"] = f"{big.layer_types.count('full_attention')} attention / {big.n_layers}"
    for k, (x, y) in config_diff(a, b).items():
        print(f"  {k:22s} {x!s:>18} -> {y!s}")
    print(f"  inchangés : {', '.join(k for k in a if a[k] == b[k])}")
    titre("2. Comptes (formules vérifiées contre les fichiers)")
    for nom, c in (("Qwen3.5-0.8B", small), ("Qwen3-Next-80B", big)):
        n, act = H.count_params(c), H.active_params(c)
        emb = c.vocab_size * c.d_model * (1 if c.tie_embeddings else 2)
        print(
            f"  {nom:15s} {nb(n):>15} paramètres, {nb(act):>14} actifs par jeton "
            f"({nb(act - emb)} hors tables d'embedding et de sortie)"
        )
    h = rjson(NEXT / "entetes.json")
    flat = {k: v for shard in h.values() for k, v in shard.items()}
    mtp = sum(torch.Size(s).numel() for k, (_, s) in flat.items() if k.startswith("mtp."))
    print(f"  fichier de Qwen3-Next-80B : {len(flat)} tenseurs, dont la couche MTP ({nb(mtp)})")
    return small, big


def section_cache(small: H.HybridConfig, big: H.HybridConfig) -> None:
    titre("3. Mémoire du cache en bfloat16 (calculée), lot de 1")
    for nom, c in (("Qwen3.5-0.8B", small), ("Qwen3-Next-80B", big)):
        tout = dataclasses.replace(c, layer_types=("full_attention",) * c.n_layers)
        print(f"  {nom} : hybride (3 DeltaNet + 1 attention) contre attention dans chaque bloc")
        for T in (1024, 32768, 262144):
            hy, at = H.cache_bytes(c, T), H.cache_bytes(tout, T)
            print(
                f"    T = {T:>7} : hybride {hy['total'] / 2**20:9.1f} Mio "
                f"(KV {hy['kv'] / 2**20:8.1f} + état fixe {(hy['conv'] + hy['delta']) / 2**20:5.1f})"
                f"   tout attention {at['total'] / 2**20:9.1f} Mio   rapport {at['total'] / hy['total']:4.2f}"
            )


def section_rappel() -> None:
    titre("4. Mémoire associative : règle delta contre attention linéaire (mesuré)")
    print("  N paires (clé unitaire aléatoire, valeur aléatoire) écrites dans S de 128 × 128,")
    print("  puis relues avec chaque clé : cosinus entre la valeur lue et la vraie, en moyenne")
    print("  sur toutes les paires, sur les 16 dernières écrites et sur les 16 premières.")
    g = torch.Generator().manual_seed(8)
    dk = dv = 128
    cos = torch.nn.functional.cosine_similarity
    for N in (16, 64, 128, 256, 1024):
        k = H.l2norm(torch.randn(1, N, 1, dk, generator=g, dtype=torch.float64))
        v = torch.randn(1, N, 1, dv, generator=g, dtype=torch.float64)
        zero = torch.zeros(1, N, 1, dtype=torch.float64)
        _, s_delta = H.gated_delta_rule(k, k, v, zero, zero + 1.0, None)  # β = 1, sans oubli
        s_lin = torch.einsum("bthk,bthv->bhkv", k, v)  # attention linéaire : S += k vᵀ
        cols = []
        for S in (s_delta, s_lin):
            c = cos(torch.einsum("bhkv,bthk->bthv", S, k), v, dim=-1)[0, :, 0]
            cols.append(
                f"{c.mean().item():6.3f} {c[-16:].mean().item():6.3f} {c[:16].mean().item():6.3f}"
            )
        print(f"    N = {N:5d} : delta (tout, récentes, anciennes) {cols[0]}   linéaire {cols[1]}")


def section_blocs() -> None:
    titre("5. Règle delta par blocs contre jeton par jeton (mesuré, float32)")
    g = torch.Generator().manual_seed(9)
    B, T, Hh, dk, dv = 1, 1024, 16, 128, 128
    q = H.l2norm(torch.randn(B, T, Hh, dk, generator=g)) * dk**-0.5
    k = H.l2norm(torch.randn(B, T, Hh, dk, generator=g))
    v = torch.randn(B, T, Hh, dv, generator=g)
    gg = -torch.rand(B, T, Hh, generator=g) * 0.5
    b = torch.rand(B, T, Hh, generator=g)
    t0 = time.perf_counter()
    o1, s1 = H.gated_delta_rule(q, k, v, gg, b)
    t1 = time.perf_counter()
    o2, s2 = H.gated_delta_rule_chunked(q, k, v, gg, b, chunk_size=64)
    t2 = time.perf_counter()
    print(
        f"  T = {T}, 16 têtes de 128 : jeton par jeton {t1 - t0:6.2f} s, par blocs de 64 {t2 - t1:6.2f} s"
    )
    print(
        f"  écart max des sorties {(o1 - o2).abs().max().item():.2e}, des états {(s1 - s2).abs().max().item():.2e}"
    )


def section_miniatures() -> None:
    titre("6. Miniatures contre transformers (poids aléatoires)")
    tm = tests_module()
    for nom, c in (("mini-Qwen3.5 (dense)", tm.hcfg()), ("mini-Qwen3-Next (MoE)", tm.ncfg())):
        ours, hf = tm.twins(c, seed=3)
        x = tm.ids(c)
        print(f"  {nom:22s} : écart relatif max des logits {rel(ours(x), hf(x).logits):.2e}")
        want = hf.generate(x[:1, :4], max_new_tokens=8, do_sample=False, min_new_tokens=8)
        print(
            f"  {'':22s}   génération gloutonne identique : {torch.equal(H.generate(ours, x[:1, :4], 8), want)}"
        )


def section_qwen35():
    import transformers

    transformers.utils.logging.disable_progress_bar()  # pas de barre animée dans la capture
    titre("7. Qwen3.5-0.8B : vrais poids, comparés à transformers (float32, CPU)")
    t0 = time.perf_counter()
    ours = H.from_pretrained(Q35)
    t1 = time.perf_counter()
    hf = transformers.Qwen3_5ForCausalLM.from_pretrained(
        str(Q35), dtype=torch.float32, attn_implementation="eager"
    ).eval()
    print(f"  chargement : le nôtre {t1 - t0:.1f} s, transformers {time.perf_counter() - t1:.1f} s")
    tok = H.load_tokenizer(Q35)
    for text in TEXTES:
        x = torch.tensor([tok.encode(text).ids])
        a, b = ours(x), hf(x).logits
        top = a[0, -1].softmax(-1).topk(5)
        mots = ", ".join(
            f"{tok.decode([i])!r} {p:.2f}" for p, i in zip(top.values, top.indices, strict=True)
        )
        print(
            f"  {text!r:28s} {x.shape[1]} jetons : écart max {(a - b).abs().max().item():.2e} "
            f"(relatif {rel(a, b):.2e}) ; suivants : {mots}"
        )
    x = torch.tensor([tok.encode(TEXTES[0]).ids])
    got = H.generate(ours, x, 20)
    want = hf.generate(x, max_new_tokens=20, do_sample=False, min_new_tokens=20)
    print(f"  glouton, 20 jetons : {tok.decode(got[0].tolist())!r}")
    print(f"  identique à transformers.generate : {torch.equal(got, want)}")
    del hf
    return ours, tok


def section_portes(ours: H.HybridModel, tok) -> None:
    titre("8. Ce que le vrai modèle a appris : portes et oubli (mesuré sur un vrai texte)")
    text = (ROOT / "data" / "corpus" / "texte.txt").read_text(encoding="utf-8")[2000:3200]
    x = torch.tensor([tok.encode(text).ids[:200]])
    gates, betas = {}, {}

    def hook_attn(i):
        def f(mod, args):
            q, gate = H.split_query_gate(mod.q_proj(args[0]), mod.c.n_heads, mod.c.head_dim)
            gates[i] = torch.sigmoid(gate).mean().item()

        return f

    def hook_lin(i):
        def f(mod, args):
            _, beta = H.decay_and_beta(
                mod.in_proj_a(args[0]), mod.in_proj_b(args[0]), mod.A_log, mod.dt_bias
            )
            betas[i] = beta.mean().item()

        return f

    hs = []
    for i, blk in enumerate(ours.layers):
        mod = blk.self_attn if blk.kind == "full_attention" else blk.linear_attn
        hs.append(
            mod.register_forward_pre_hook(
                hook_attn(i) if blk.kind == "full_attention" else hook_lin(i)
            )
        )
    ours(x)
    for h in hs:
        h.remove()
    print(f"  {x.shape[1]} jetons du corpus du projet")
    print("  porte de sortie de l'attention, moyenne de sigmoïde(porte) par bloc d'attention :")
    print("    " + "  ".join(f"bloc {i}: {v:.3f}" for i, v in gates.items()))
    print("  β moyen (taux d'écriture de la règle delta) par bloc DeltaNet :")
    print("    " + "  ".join(f"{i}: {v:.2f}" for i, v in betas.items()))
    A = torch.stack(
        [blk.linear_attn.A_log.exp() for blk in ours.layers if blk.kind == "linear_attention"]
    )
    print(
        f"  vitesse d'oubli exp(A_log), {A.numel()} têtes : min {A.min().item():.3g}, "
        f"médiane {A.median().item():.3g}, max {A.max().item():.3g}"
    )


def bench(ours: H.HybridModel, tok) -> None:
    titre("9. Banc d'essai CPU : temps par jeton généré selon la longueur du contexte (float32)")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    rows = []
    g = torch.Generator().manual_seed(10)
    for T in (64, 512, 2048):
        x = torch.randint(0, 248000, (1, T), generator=g)
        cache = H.HybridCache(ours.cfg)
        t0 = time.perf_counter()
        logits = ours(x, cache=cache)
        pre = time.perf_counter() - t0
        nxt = logits[:, -1:].argmax(-1)
        t0 = time.perf_counter()
        for _ in range(8):
            nxt = ours(nxt, cache=cache)[:, -1:].argmax(-1)
        step = (time.perf_counter() - t0) / 8
        mem = cache.nbytes()
        print(
            f"  contexte {T:5d} : préfixe {pre:6.2f} s ({T / pre:7.1f} jetons/s), "
            f"un jeton {step * 1e3:6.1f} ms ; cache KV {mem['kv'] / 2**20:6.1f} Mio, "
            f"état fixe {(mem['conv'] + mem['delta']) / 2**20:5.1f} Mio (float32)"
        )
        rows.append([now, machine, "prefixe_s", 1, T, f"{pre:.2f}"])
        rows.append([now, machine, "jeton_ms", 1, T, f"{step * 1e3:.1f}"])
    out = ROOT / "benchmarks" / "results" / "s3_8_hybride_cpu.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["date", "machine", "mesure", "B", "T", "valeur"])
        wr.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


def main() -> int:
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    if not (Q35 / "config.json").exists() or not (NEXT / "entetes.json").exists():
        print("fichiers absents : uv run python scripts/telecharger_qwen35.py")
        return 1
    small, big = section_configs()
    section_cache(small, big)
    section_rappel()
    section_blocs()
    section_miniatures()
    ours, tok = section_qwen35()
    section_portes(ours, tok)
    if "--bench" in sys.argv:
        bench(ours, tok)
    pic = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"\npic de mémoire résidente du processus : {pic:.2f} Gio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
