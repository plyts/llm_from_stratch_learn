"""S3-1 : expériences avec notre Llama et les vrais poids de SmolLM2-135M (sorties réelles).

Prérequis :
    uv run python scripts/telecharger_smollm2.py                    # 269 Mo, SHA-256 vérifiés

uv run python python/s3/s3_1_experiences.py                  # expériences (CPU)
uv run python python/s3/s3_1_experiences.py --bench          # + benchmarks/results/s3_1_llama_<device>.csv
uv run python python/s3/s3_1_experiences.py --device cuda    # sur GPU NVIDIA (non exécuté par l'IA)
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import torch  # noqa: E402
from s1.s1_6_gpt import GPTConfig, count_gpt_params  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from s3 import s3_1_llama as L3  # noqa: E402

PATH = L3.DEFAULT_DIR
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Gravity is the force that",
]
# Constantes de Llama 3.1 citées dans le code de transformers (modeling_rope_utils.py,
# _compute_llama3_parameters : « `8` / `1` / `4` / `8192` in the original implementation »).
LLAMA31_SCALING = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 8192,
}


def nb(n: float) -> str:
    """Entier avec espaces des milliers : 134 515 008."""
    return f"{n:,.0f}".replace(",", " ")


def titre(t: str) -> None:
    print(f"\n## {t}")


def chrono(fn, device: str, n: int = 3) -> float:
    fn()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def hf_reference(device: str):
    import transformers

    d = json.loads((PATH / "config.json").read_text())
    ref = transformers.LlamaForCausalLM(
        transformers.LlamaConfig(**d, attn_implementation="eager")
    ).float()
    ref.load_state_dict(load_file(PATH / "model.safetensors"), strict=False)
    ref.tie_weights()
    return ref.to(device).eval()


def main() -> int:
    device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
    if not (PATH / "model.safetensors").exists():
        print("poids absents : uv run python scripts/telecharger_smollm2.py")
        return 1
    torch.set_num_threads(os.cpu_count() or 1)
    import tokenizers

    tok = tokenizers.Tokenizer.from_file(str(PATH / "tokenizer.json"))
    t0 = time.perf_counter()
    model = L3.from_pretrained(PATH, device=device)
    t_load = time.perf_counter() - t0
    cfg = model.cfg

    titre("1. Ce qui change entre GPT-2 124M et SmolLM2-135M (architecture Llama)")
    C, hd = cfg.d_model, cfg.head_dim
    emb = cfg.vocab_size * C
    attn = 2 * C * cfg.n_heads * hd + 2 * C * cfg.n_kv_heads * hd
    mlp = 3 * C * cfg.hidden_dim
    norms = cfg.n_layers * 2 * C + C
    total = L3.count_params(cfg)
    assert (
        total
        == sum(p.numel() for p in model.parameters())
        == emb + cfg.n_layers * (attn + mlp) + norms
    )
    print(
        f"  SmolLM2-135M : {cfg.n_layers} blocs, d = {C}, {cfg.n_heads} têtes q de {hd}, "
        f"{cfg.n_kv_heads} têtes kv, SwiGLU {cfg.hidden_dim}, vocabulaire {cfg.vocab_size}"
    )
    print(f"  paramètres : {nb(total)}")
    for nom, n in (
        ("embeddings (liés à la tête)", emb),
        ("attention (q, k, v, o)", cfg.n_layers * attn),
        ("SwiGLU (gate, up, down)", cfg.n_layers * mlp),
        ("RMSNorm (gains seuls)", norms),
    ):
        print(f"    {nom:30s} {nb(n):>12s} ({n / total:5.1%})")
    gpt2 = count_gpt_params(GPTConfig(dropout=0.0))
    print(f"  GPT-2 124M pour mémoire : {nb(gpt2)} paramètres")
    print("  disparus : wpe (positions apprises), tous les biais, la moyenne des normes")
    kv_par_bloc = 2 * C * cfg.n_kv_heads * hd
    print(
        f"  k_proj + v_proj par bloc : {nb(kv_par_bloc)} paramètres au lieu de "
        f"{nb(2 * C * cfg.n_heads * hd)} en MHA (GQA : {cfg.n_kv_heads} têtes kv au lieu de "
        f"{cfg.n_heads})"
    )

    titre("2. Mêmes logits que transformers (vrais poids, float32)")
    ref = hf_reference(device)
    pire = 0.0
    with torch.no_grad():
        for p in PROMPTS:
            ids = torch.tensor([tok.encode(p).ids], device=device)
            a, b = model(ids), ref(ids).logits
            d = float((a - b).abs().max())
            pire = max(pire, d / float(b.abs().max()))
            same = bool(torch.equal(a.argmax(-1), b.argmax(-1)))
            print(f"  {p!r:30s} T = {ids.shape[1]:2d}  écart max {d:.2e}  argmax identiques {same}")
    print(f"  pire écart relatif (écart / max |logit|) : {pire:.2e}")
    g = load_file(ROOT / "golden" / "S3-1" / "llama_mini.safetensors")
    V, Cg, Lg, hg, kvg, Hg, ctx = (int(v) for v in g["cfg"])
    theta, eps, factor, low, high, orig = (float(v) for v in g["hyper"])
    mini = L3.LlamaModel(
        L3.LlamaConfig(
            V,
            Cg,
            Lg,
            hg,
            kvg,
            Hg,
            theta,
            eps,
            ctx,
            True,
            {
                "rope_type": "llama3",
                "factor": factor,
                "low_freq_factor": low,
                "high_freq_factor": high,
                "original_max_position_embeddings": int(orig),
            },
        )
    ).eval()
    L3.load_hf_weights(mini, {k[3:]: v for k, v in g.items() if k.startswith("hf.")})
    with torch.no_grad():
        dg = float((mini(g["idx"]) - g["out"]).abs().max())
    print(f"  tenseur doré S3-1 (mini-Llama calculé à la main en float64) : écart max {dg:.2e}")

    titre("3. Génération gloutonne avec cache KV (30 jetons)")
    for p in PROMPTS:
        ids = torch.tensor([tok.encode(p).ids], device=device)
        out = L3.generate(model, ids, max_new_tokens=30, use_cache=True)
        texte = tok.decode(out[0].tolist())
        print(f"  {texte!r}")

    titre("4. Cache KV : même sortie, beaucoup moins de calcul")
    base = tok.encode(" ".join(PROMPTS) * 20).ids
    assert len(base) >= 200, len(base)
    n_new = 64
    for T0 in (8, 200):
        ids = torch.tensor([base[:T0]], device=device)
        with_c = L3.generate(model, ids, n_new, use_cache=True)
        without = L3.generate(model, ids, n_new, use_cache=False)
        s_c = chrono(lambda ids=ids: L3.generate(model, ids, n_new, use_cache=True), device, n=2)
        s_n = chrono(lambda ids=ids: L3.generate(model, ids, n_new, use_cache=False), device, n=2)
        print(
            f"  préfixe {T0:3d} jetons, {n_new} nouveaux : avec cache {n_new / s_c:6.1f} jetons/s, "
            f"sans cache {n_new / s_n:6.1f} jetons/s (× {s_n / s_c:.1f}) ; "
            f"sorties identiques {bool(torch.equal(with_c, without))}"
        )

    titre("5. Mémoire du cache KV : ce que GQA économise")
    cache = L3.KVCache()
    with torch.no_grad():
        model(torch.tensor([base[:200]], device=device), cache=cache)
    k0, _ = cache.layers[0]
    print(f"  mesuré après 200 jetons : k du bloc 0 de forme {tuple(k0.shape)} (B, kv, T, hd)")
    print(
        f"  cache.nbytes() = {nb(cache.nbytes())} octets ; formule kv_cache_bytes "
        f"(float32) = {nb(L3.kv_cache_bytes(cfg, T=200, bytes_per=4))}"
    )
    print(f"  calculé pour T = {cfg.context_length} jetons en bfloat16 (2 octets) :")
    for nom, kv in (("MHA", cfg.n_heads), ("GQA (SmolLM2)", cfg.n_kv_heads), ("MQA", 1)):
        c2 = L3.LlamaConfig(**{**cfg.__dict__, "n_kv_heads": kv})
        b = L3.kv_cache_bytes(c2, T=cfg.context_length, bytes_per=2)
        print(f"    {nom:14s} {kv} tête(s) kv : {b / 2**20:7.1f} Mio")

    titre("6. RoPE : le score ne dépend que de la distance (vrais poids, bloc 0, tête 0)")
    blk = model.layers[0]
    with torch.no_grad():
        x = blk.input_layernorm(model.embed_tokens(torch.tensor([base[:2]], device=device)))
        q = blk.self_attn.q_proj(x)[0, 0, :hd].cpu()
        k = blk.self_attn.k_proj(x)[0, 1, :hd].cpu()

    def score(m: int, n: int) -> float:
        cos, sin = L3.rope_cos_sin(torch.tensor([m, n]), model.inv_freq)
        qq = L3.apply_rope(q.view(1, 1, 1, hd), cos[:1], sin[:1]).flatten()
        kk = L3.apply_rope(k.view(1, 1, 1, hd), cos[1:], sin[1:]).flatten()
        return float(qq @ kk) / math.sqrt(hd)

    s0 = score(10, 3)
    ecarts = [abs(score(10 + s, 3 + s) - s0) for s in (1, 100, 1000, 5000)]
    print(f"  score(q en 10, k en 3) = {s0:.4f}")
    print(f"  mêmes vecteurs décalés de 1, 100, 1000, 5000 : écart max {max(ecarts):.1e}")
    print(f"  autre distance, q en 20 et k en 3 : {score(20, 3):.4f}")

    titre("7. RoPE de Llama 3.1 : quelles fréquences la mise à l'échelle touche")
    inv = L3.rope_inv_freq(hd, cfg.rope_theta)
    sc = L3.rope_inv_freq(hd, cfg.rope_theta, LLAMA31_SCALING)
    wl = 2 * math.pi / inv
    n_orig = LLAMA31_SCALING["original_max_position_embeddings"]
    haut = int((wl < n_orig / 4).sum())
    bas = int((wl > n_orig / 1).sum())
    print(
        f"  constantes de Llama 3.1 (facteur 8, contexte d'origine {n_orig}) appliquées aux "
        f"{hd // 2} fréquences de SmolLM2 (θ = {cfg.rope_theta:.0f}, d = {hd}) :"
    )
    print(
        f"    inchangées {haut}, divisées par 8 : {bas}, mélangées : {hd // 2 - haut - bas} ; "
        f"rapport min/max après/avant : {float((sc / inv).min()):.3f} / {float((sc / inv).max()):.3f}"
    )
    print(
        f"    longueur d'onde la plus courte {float(wl.min()):.1f} jetons ; "
        f"la plus longue {nb(float(wl.max()))} jetons"
    )

    if "--bench" in sys.argv:
        bench(model, device, t_load)
    return 0


def bench(model, device: str, t_load: float) -> None:
    titre(f"8. Banc d'essai SmolLM2-135M ({device}, float32)")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    if device == "cuda":
        machine = f"GPU {torch.cuda.get_device_name(0)}"
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    rows = [[now, machine, "chargement_s", "", "", f"{t_load:.3f}"]]
    g = torch.Generator().manual_seed(3)
    for B, T in ((1, 128), (1, 1024), (8, 128)):
        x = torch.randint(0, model.cfg.vocab_size, (B, T), generator=g).to(device)
        with torch.no_grad():
            s = chrono(lambda x=x: model(x), device)
        print(f"  forward B = {B}, T = {T:4d} : {s * 1e3:8.1f} ms")
        rows.append([now, machine, "forward_ms", B, T, f"{s * 1e3:.1f}"])
    idx = torch.randint(0, model.cfg.vocab_size, (1, 200), generator=g).to(device)
    n_new = 64
    for cache in (True, False):
        s = chrono(lambda c=cache: L3.generate(model, idx, n_new, use_cache=c), device, n=2)
        nom = "generation_cache_tokens_par_s" if cache else "generation_sans_cache_tokens_par_s"
        print(f"  {nom} (préfixe 200) : {n_new / s:6.1f}")
        rows.append([now, machine, nom, 1, 200, f"{n_new / s:.1f}"])
    out = ROOT / "benchmarks" / "results" / f"s3_1_llama_{device}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "machine", "mesure", "B", "T", "valeur"])
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
