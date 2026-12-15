"""S3-2 : expériences avec notre Qwen3 et les vrais poids de Qwen3-0.6B (sorties réelles).

Prérequis :
    uv run python scripts/telecharger_qwen3.py                      # 1,5 Go, SHA-256 vérifiés
    uv run python scripts/telecharger_smollm2.py                    # pour la comparaison (S3-1)

uv run python python/s3/s3_2_experiences.py                  # expériences (CPU)
uv run python python/s3/s3_2_experiences.py --bench          # + benchmarks/results/s3_2_qwen3_<device>.csv
uv run python python/s3/s3_2_experiences.py --device cuda    # sur GPU NVIDIA (non exécuté par l'IA)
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
from safetensors.torch import load_file  # noqa: E402

from s3 import s3_1_llama as L3  # noqa: E402
from s3 import s3_2_qwen3 as Q3  # noqa: E402

PATH = Q3.DEFAULT_DIR
SMOL = L3.DEFAULT_DIR
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Le chat dort sur le",
]
QUESTION = "What is the capital of France? Answer in one word."


def nb(n: float) -> str:
    """Entier avec espaces des milliers : 596 049 920."""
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


def scores_par_couche(model: Q3.Qwen3Model, ids: torch.Tensor):
    """Pour chaque bloc : max |score| avec QK-norm (le vrai calcul), sans QK-norm (mêmes
    projections, q et k tournés sans être normés), et la borne max|g_q|·max|g_k|·sqrt(hd)."""
    T = ids.shape[1]
    cos, sin = L3.rope_cos_sin(torch.arange(T), model.inv_freq)
    x = model.embed_tokens(ids)
    rows = []
    for blk in model.layers:
        a = blk.self_attn
        h = blk.input_layernorm(x)
        q, k, _ = a.qkv(h, cos, sin)
        rep = a.n_heads // a.n_kv_heads
        s = q @ L3.repeat_kv(k, rep).transpose(-2, -1) / math.sqrt(a.head_dim)
        B = h.shape[0]
        rq = a.q_proj(h).view(B, T, a.n_heads, a.head_dim).transpose(1, 2)
        rk = a.k_proj(h).view(B, T, a.n_kv_heads, a.head_dim).transpose(1, 2)
        rq, rk = L3.apply_rope(rq, cos, sin), L3.apply_rope(rk, cos, sin)
        s_raw = rq @ L3.repeat_kv(rk, rep).transpose(-2, -1) / math.sqrt(a.head_dim)
        causal = torch.ones(T, T, dtype=torch.bool).tril()
        rows.append(
            (
                float(s[..., causal].abs().max()),
                float(s_raw[..., causal].abs().max()),
                Q3.qk_score_bound(a),
            )
        )
        x = blk(x, cos, sin)
    return rows


def forward_mul(self, x, cos, sin, cache=None, layer=0):
    """QKNormAttention.forward avec l'échelle multipliée par head_dim ** -0.5 (comme transformers)."""
    B, T, _ = x.shape
    q, k, v = self.qkv(x, cos, sin)
    if cache is not None:
        k, v = cache.update(layer, k, v)
    n_rep = self.n_heads // self.n_kv_heads
    k, v = L3.repeat_kv(k, n_rep), L3.repeat_kv(v, n_rep)
    S = k.shape[2]
    scores = (q @ k.transpose(-2, -1)) * self.head_dim**-0.5
    mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
    weights = torch.softmax(scores.masked_fill(~mask, float("-inf")).float(), dim=-1).to(q.dtype)
    return self.o_proj((weights @ v).transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim))


def main() -> int:
    device = "cuda" if "--device" in sys.argv and "cuda" in sys.argv else "cpu"
    if not (PATH / "model.safetensors").exists():
        print("poids absents : uv run python scripts/telecharger_qwen3.py")
        return 1
    torch.manual_seed(0)
    torch.set_grad_enabled(False)  # inférence seulement
    t0 = time.perf_counter()
    model = Q3.from_pretrained(PATH, device=device)
    t_load = time.perf_counter() - t0
    cfg = model.cfg
    tok = Q3.load_tokenizer(PATH)

    titre("1. Qwen3-0.6B face au Llama de S3-1 (SmolLM2-135M) : les deux config.json")
    qd = json.loads((PATH / "config.json").read_text())
    sd = json.loads((SMOL / "config.json").read_text()) if (SMOL / "config.json").exists() else {}
    champs = [
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "intermediate_size",
        "vocab_size",
        "rope_theta",
        "rms_norm_eps",
        "max_position_embeddings",
        "tie_word_embeddings",
        "attention_bias",
    ]
    print(f"  {'champ':26s} {'SmolLM2-135M':>14s} {'Qwen3-0.6B':>14s}")
    for c in champs:
        print(f"  {c:26s} {str(sd.get(c, '—')):>14s} {str(qd.get(c, '—')):>14s}")
    n = Q3.count_params(cfg)
    n_mod = sum(p.numel() for p in model.parameters())
    emb = cfg.vocab_size * cfg.d_model
    C, hd = cfg.d_model, cfg.head_dim
    attn = cfg.n_layers * (C * cfg.n_heads * hd * 2 + C * cfg.n_kv_heads * hd * 2)
    mlp = cfg.n_layers * 3 * C * cfg.hidden_dim
    qk = cfg.n_layers * 2 * hd
    norms = n - emb - attn - mlp
    print(f"  paramètres (tête liée) : formule {nb(n)}, modèle {nb(n_mod)}")
    print(f"    embeddings  {nb(emb):>12s}  ({emb / n:.1%})")
    print(f"    attention   {nb(attn):>12s}  ({attn / n:.1%})")
    print(f"    SwiGLU      {nb(mlp):>12s}  ({mlp / n:.1%})")
    print(f"    normes      {nb(norms):>12s}  dont q_norm + k_norm : {nb(qk)}")
    stored = stored_values(PATH / "model.safetensors")
    print(
        f"  valeurs stockées dans le fichier : {nb(stored)} "
        f"(lm_head stockée en plus de l'embedding : {nb(stored - n)})"
    )

    titre("2. Nos logits contre transformers (Qwen3ForCausalLM, mêmes poids, float32)")
    import transformers

    ref = transformers.Qwen3ForCausalLM.from_pretrained(
        str(PATH), dtype=torch.float32, attn_implementation="eager"
    ).eval()
    for p in PROMPTS:
        ids = torch.tensor([tok.encode(p).ids])
        with torch.no_grad():
            a, b = model(ids.to(device)).cpu(), ref(ids).logits
        top = tok.decode([int(a[0, -1].argmax())])
        print(
            f"  {p!r:30s} T = {ids.shape[1]:2d}  écart max {float((a - b).abs().max()):.2e}"
            f"  (|logit| max {float(b.abs().max()):.1f})  jeton suivant {top!r}"
        )
    # Même calcul, une seule différence : l'échelle multipliée par head_dim ** -0.5 comme transformers
    ids = torch.tensor([tok.encode(PROMPTS[-1]).ids])
    with torch.no_grad():
        b = ref(ids).logits
        avant = float((model(ids.to(device)).cpu() - b).abs().max())
        Q3.QKNormAttention.forward, origine = forward_mul, Q3.QKNormAttention.forward
        try:
            apres = float((model(ids.to(device)).cpu() - b).abs().max())
        finally:
            Q3.QKNormAttention.forward = origine
    print(
        f"  {PROMPTS[-1]!r} : écart {avant:.2e} avec / sqrt({hd}) ; {apres:.2e} avec * {hd} ** -0.5"
        f" (1 / sqrt({hd}) == {hd} ** -0.5 en Python : {1 / math.sqrt(hd) == hd**-0.5})"
    )
    del ref
    g = load_file(ROOT / "golden" / "S3-2" / "qwen3_mini.safetensors")
    V, Cg, Lg, hg, kvg, hdg, Hg, ctx = (int(v) for v in g["cfg"])
    th, eps = (float(v) for v in g["hyper"])
    mcfg = Q3.Qwen3Config(
        vocab_size=V,
        d_model=Cg,
        n_layers=Lg,
        n_heads=hg,
        n_kv_heads=kvg,
        head_dim=hdg,
        hidden_dim=Hg,
        rope_theta=th,
        rms_eps=eps,
        context_length=ctx,
        tie_embeddings=True,
    )
    mini = Q3.load_hf_weights(
        Q3.Qwen3Model(mcfg).eval(), {k[3:]: v for k, v in g.items() if k.startswith("hf.")}
    )
    with torch.no_grad():
        ecart = float((mini(g["idx"]) - g["out"]).abs().max())
    print(f"  tenseur doré golden/S3-2 (mini-Qwen3, float64 à la main) : écart max {ecart:.2e}")

    titre("3. QK-norm sur les vrais poids : |score| max par bloc, avec et sans la norme")
    ids = torch.tensor([tok.encode(" ".join(PROMPTS) * 8).ids])
    assert ids.shape[1] >= 100, ids.shape  # la section 6 mesure le cache sur 100 jetons
    rows = scores_par_couche(model.cpu() if device != "cpu" else model, ids)
    print(f"  texte de {ids.shape[1]} jetons ; borne = max|g_q| · max|g_k| · sqrt({hd})")
    print(f"  {'bloc':>4s} {'avec QK-norm':>13s} {'borne':>9s} {'sans QK-norm':>13s}")
    for i, (s, raw, bound) in enumerate(rows):
        if i < 3 or i >= len(rows) - 3 or i % 6 == 0:
            print(f"  {i:4d} {s:13.2f} {bound:9.1f} {raw:13.2f}")
    assert all(s <= b * (1 + 1e-5) for s, _, b in rows)
    avec, sans = [s for s, _, _ in rows], [r for _, r, _ in rows]
    print(f"  {len(rows)} blocs, tous sous leur borne")
    print(f"  avec QK-norm : |score| max de {min(avec):.2f} à {max(avec):.2f} selon le bloc")
    print(f"  projections brutes (sans la norme) : de {min(sans):.2f} à {max(sans):.2f}")
    print(
        "  (poids entraînés AVEC la norme : la colonne « sans » n'est pas un modèle sans QK-norm)"
    )
    if device != "cpu":
        model.to(device)

    titre("4. Invariance à l'échelle : W_q × 10 et W_k × 7 dans le bloc 0")
    a = model.layers[0].self_attn
    x = model.layers[0].input_layernorm(model.embed_tokens(ids[:, :16].to(device)))
    cos, sin = L3.rope_cos_sin(torch.arange(16, device=device), model.inv_freq.to(device))
    with torch.no_grad():
        y0 = a(x, cos, sin)
        wq, wk = a.q_proj.weight.clone(), a.k_proj.weight.clone()
        a.q_proj.weight.mul_(10.0)
        a.k_proj.weight.mul_(7.0)
        y1 = a(x, cos, sin)
        a.q_proj.weight.copy_(wq)
        a.k_proj.weight.copy_(wk)
    print(
        f"  sortie de l'attention : écart max {float((y1 - y0).abs().max()):.2e} "
        f"pour |sortie| max {float(y0.abs().max()):.2f}"
    )

    titre("5. head_dim découplé : 16 têtes de 128 pour d_model = 1024")
    for h in (128, 64):
        c2 = Q3.Qwen3Config(head_dim=h)
        att = C * c2.n_heads * h * 2 + C * c2.n_kv_heads * h * 2
        print(
            f"  head_dim {h:3d} : q_proj {c2.n_heads * h} x {C}, attention {nb(att)} par bloc,"
            f" modèle {nb(Q3.count_params(c2))}"
        )

    titre("6. Cache KV : taille mesurée et calculée")
    cache = Q3.KVCache()
    with torch.no_grad():
        model(ids[:, :100].to(device), cache=cache)
    print(
        f"  {cache.length} jetons, float32 : mesuré {nb(cache.nbytes())} octets, "
        f"formule {nb(Q3.kv_cache_bytes(cfg, 100, bytes_per=4))}"
    )
    smol_cfg = L3.config_from_hf(sd) if sd else None
    for T in (8192, 40960):
        q_mib = Q3.kv_cache_bytes(cfg, T) / 2**20
        s_txt = ""
        if smol_cfg:
            hors = " (au-delà de son contexte)" if T > smol_cfg.context_length else ""
            s_txt = f", SmolLM2 {nb(L3.kv_cache_bytes(smol_cfg, T) / 2**20)} Mio{hors}"
        print(f"  {T:5d} jetons en bfloat16 : Qwen3-0.6B {nb(q_mib)} Mio{s_txt}")
    inv = Q3.rope_inv_freq(cfg.head_dim, cfg.rope_theta)
    wl = 2 * math.pi / inv
    print(
        f"  RoPE theta {cfg.rope_theta:.0e} : longueur d'onde de {float(wl.min()):.1f} "
        f"à {nb(float(wl.max()))} jetons"
    )

    titre("7. Gabarit de conversation et réponse gloutonne (vérification, pas qualité)")
    msgs = [{"role": "user", "content": QUESTION}]
    for think in (False, True):
        texte = Q3.chat_prompt(msgs, enable_thinking=think)
        ids_c = tok.encode(texte).ids
        print(f"  enable_thinking={think} : {len(ids_c)} jetons, texte {texte!r}")
    rep = Q3.chat(model, tok, msgs, max_new_tokens=16, enable_thinking=False)
    print(f"  réponse (réflexion coupée, glouton, 16 jetons max) : {rep!r}")
    ids_t = torch.tensor([tok.encode(Q3.chat_prompt(msgs)).ids], device=device)
    out = Q3.generate(model, ids_t, 12, use_cache=True)
    debut = tok.decode(out[0, ids_t.shape[1] :].tolist(), skip_special_tokens=False)
    print(f"  réflexion permise, 12 premiers jetons générés : {debut!r}")

    if "--bench" in sys.argv:
        bench(model, device, t_load)
    import resource

    pic = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # Linux : ru_maxrss en Kio
    print(f"\npic de mémoire résidente du processus : {pic:.1f} Gio (transformers compris)")
    return 0


def stored_values(path: Path) -> int:
    """Nombre de valeurs stockées dans un fichier safetensors, lu dans son seul en-tête."""
    import struct

    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return sum(math.prod(v["shape"]) for v in h.values())


def bench(model, device: str, t_load: float) -> None:
    titre(f"8. Banc d'essai Qwen3-0.6B ({device}, float32)")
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
    n_new = 32
    for cache in (True, False):
        s = chrono(lambda c=cache: Q3.generate(model, idx, n_new, use_cache=c), device, n=2)
        nom = "generation_cache_tokens_par_s" if cache else "generation_sans_cache_tokens_par_s"
        print(f"  {nom} (préfixe 200) : {n_new / s:6.1f}")
        rows.append([now, machine, nom, 1, 200, f"{n_new / s:.1f}"])
    out = ROOT / "benchmarks" / "results" / f"s3_2_qwen3_{device}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "machine", "mesure", "B", "T", "valeur"])
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
