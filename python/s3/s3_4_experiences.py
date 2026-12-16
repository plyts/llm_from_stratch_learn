"""S3-4 : expériences avec notre OLMo et les vrais poids d'OLMo-2-0425-1B (sorties réelles).

Prérequis :
    uv run python scripts/telecharger_olmo2.py                      # 5,9 Go, SHA-256 vérifiés

uv run python python/s3/s3_4_experiences.py                  # expériences (CPU, environ 8 Gio de RAM)
uv run python python/s3/s3_4_experiences.py --bench          # + benchmarks/results/s3_4_olmo_<device>.csv
uv run python python/s3/s3_4_experiences.py --device cuda    # sur GPU NVIDIA (non exécuté par l'IA)

Sur GPU, les poids sont chargés en bfloat16 (3,0 Go) : en float32 (5,9 Go) ils ne tiennent pas dans
6 Go de VRAM. Les comparaisons à transformers se font toujours sur CPU en float32.
"""

from __future__ import annotations

import csv
import datetime as dt
import gc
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

from s3 import s3_4_olmo as OL  # noqa: E402

PATH = OL.DEFAULT_DIR
QWEN = ROOT / "data" / "weights" / "qwen3-0.6B"
CORPUS = ROOT / "data" / "corpus" / "texte.txt"  # textes du projet (licence MIT)
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Le chat dort sur le",
]
S, F = OL.SLIDING, OL.FULL
# config.json d'allenai/Olmo-3-1025-7B, révision a81bae4 (licence Apache-2.0) : champs utiles
OLMO3_7B = {
    "vocab_size": 100278,
    "hidden_size": 4096,
    "intermediate_size": 11008,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 32,
    "max_position_embeddings": 65536,
    "rms_norm_eps": 1e-06,
    "rope_scaling": {
        "attention_factor": 1.2079441541679836,
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 8.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "yarn",
    },
    "rope_theta": 500000,
    "sliding_window": 4096,
    "layer_types": [S, S, S, F] * 8,
    "tie_word_embeddings": False,
    "attention_bias": False,
}


def nb(n: float) -> str:
    """Entier avec espaces des milliers : 1 484 916 736."""
    return f"{n:,.0f}".replace(",", " ")


def titre(t: str) -> None:
    print(f"\n## {t}", flush=True)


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


def memoire() -> str:
    """Mémoire résidente (Linux) : anonyme (calculs, copies) et adossée au fichier (poids mmap)."""
    st = Path("/proc/self/status")
    if not st.exists():
        return "mémoire : /proc absent (pas Linux)"
    d = {}
    for line in st.read_text().splitlines():
        k, _, v = line.partition(":")
        if k in ("RssAnon", "RssFile"):
            d[k] = int(v.split()[0]) / 2**20  # Kio -> Gio
    return f"mémoire : anonyme {d['RssAnon']:.2f} Gio, fichier (mmap) {d['RssFile']:.2f} Gio"


def rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt())


def set_windows(model: OL.OlmoModel, types: tuple[str, ...], window: int | None) -> None:
    """Change les types de couches d'un modèle déjà chargé (mêmes poids) : pour expérimenter."""
    cfg = model.cfg
    cfg.layer_types, cfg.sliding_window = types, window
    for blk, t in zip(model.layers, types, strict=True):
        blk.self_attn.window = window if t == S else None


def llama_order_forward(self, x):
    """RMSNorm dans l'ordre de Llama (S3-1) : arrondi au type d'entrée AVANT le gain."""
    dtype = x.dtype
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
    return self.weight * x32.to(dtype)


def loss_per_token(model, ids: torch.Tensor) -> float:
    with torch.no_grad():
        logits = model(ids)
    return float(torch.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, 1:]))


def main() -> int:
    device = "cuda" if "--device" in sys.argv and "cuda" in sys.argv else "cpu"
    if not (PATH / "model-00001-of-00002.safetensors").exists():
        print("poids absents : uv run python scripts/telecharger_olmo2.py")
        return 1
    torch.manual_seed(0)
    torch.set_grad_enabled(False)  # inférence seulement
    tok = OL.load_tokenizer(PATH)
    cfg = OL.config_from_hf(json.loads((PATH / "config.json").read_text()))

    titre("1. OLMo 2 1B, OLMo 3 7B, Qwen3-0.6B : les config.json")
    od = json.loads((PATH / "config.json").read_text())
    qd = json.loads((QWEN / "config.json").read_text()) if (QWEN / "config.json").exists() else {}
    champs = [
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "intermediate_size",
        "vocab_size",
        "rope_theta",
        "rms_norm_eps",
        "max_position_embeddings",
        "tie_word_embeddings",
        "sliding_window",
    ]
    print(f"  {'champ':26s} {'OLMo-2-0425-1B':>15s} {'Olmo-3-1025-7B':>15s} {'Qwen3-0.6B':>12s}")
    for c in champs:
        print(
            f"  {c:26s} {str(od.get(c, '—')):>15s} {str(OLMO3_7B.get(c, '—')):>15s}"
            f" {str(qd.get(c, '—')):>12s}"
        )
    c7 = OL.config_from_hf(OLMO3_7B)
    print(f"  OLMo 3 7B : layer_types {c7.layer_types[:4]} × 8, rope_scaling {c7.rope_scaling}")
    n = OL.count_params(cfg)
    idx_json = json.loads((PATH / "model.safetensors.index.json").read_text())
    C, hd, L = cfg.d_model, cfg.head_dim, cfg.n_layers
    emb = cfg.vocab_size * C
    attn = L * 4 * C * C
    qk = L * (cfg.n_heads + cfg.n_kv_heads) * hd
    mlp = L * 3 * C * cfg.hidden_dim
    norms = L * 2 * C + C
    print(f"  OLMo 2 1B : {nb(n)} paramètres ; total_size de l'index / 4 = ", end="")
    print(f"{nb(idx_json['metadata']['total_size'] / 4)} (float32)")
    for nom, v in [
        ("embeddings", emb),
        ("lm_head (non liée)", emb),
        ("attention q, k, v, o", attn),
        ("q_norm + k_norm", qk),
        ("SwiGLU", mlp),
        ("normes de sortie + finale", norms),
    ]:
        print(f"    {nom:26s} {nb(v):>14s}  ({v / n:.1%})")
    assert emb * 2 + attn + qk + mlp + norms == n
    print(f"  OLMo 3 7B : {nb(OL.count_params(c7))} paramètres")

    titre("2. Nos logits contre transformers (Olmo2ForCausalLM, mêmes poids, CPU, float32)")
    import transformers

    transformers.utils.logging.disable_progress_bar()
    t0 = time.perf_counter()
    ref = transformers.Olmo2ForCausalLM.from_pretrained(
        str(PATH), dtype=torch.float32, attn_implementation="eager"
    ).eval()
    print(f"  transformers chargé en {time.perf_counter() - t0:.1f} s")
    ids_p = [torch.tensor([tok.encode(p).ids]) for p in PROMPTS]
    ref_logits = [ref(i).logits for i in ids_p]
    print(f"  après transformers : {memoire()}")
    del ref
    gc.collect()  # libéré avant de charger le nôtre : jamais deux fois 5,9 Go
    print(f"  transformers libéré : {memoire()}")
    t0 = time.perf_counter()
    model = OL.from_pretrained(PATH)
    t_load = time.perf_counter() - t0
    print(f"  notre modèle construit en {t_load:.2f} s : {memoire()}")
    print("  (les tenseurs pointent dans le fichier projeté en mémoire ; lus au premier usage)")
    for p, i, b in zip(PROMPTS, ids_p, ref_logits, strict=True):
        a = model(i)
        top = tok.decode([int(a[0, -1].argmax())])
        print(
            f"  {p!r:24s} T = {i.shape[1]:2d}  écart max {float((a - b).abs().max()):.2e}"
            f"  (|logit| max {float(b.abs().max()):.1f})  jeton suivant {top!r}"
        )
    print(f"  après trois forward : {memoire()}")
    out = OL.generate(model, ids_p[0], 12, use_cache=True)
    print(
        f"  suite gloutonne de {PROMPTS[0]!r} : {tok.decode(out[0, ids_p[0].shape[1] :].tolist())!r}"
    )
    g = load_file(ROOT / "golden" / "S3-4" / "olmo3_mini.safetensors")
    V, Cg, Lg, hg, kvg, Hg, ctx, Wg = (int(v) for v in g["cfg"])
    th, thl, eps = (float(v) for v in g["hyper"])
    mcfg = OL.OlmoConfig(
        vocab_size=V,
        d_model=Cg,
        n_layers=Lg,
        n_heads=hg,
        n_kv_heads=kvg,
        hidden_dim=Hg,
        rope_theta=th,
        rms_eps=eps,
        context_length=ctx,
        sliding_window=Wg,
        layer_types=tuple(S if int(t) else F for t in g["sliding"]),
        rope_theta_sliding=thl,
    )
    mini = OL.load_hf_weights(
        OL.OlmoModel(mcfg).eval(), {k[3:]: v for k, v in g.items() if k.startswith("hf.")}
    )
    ecart = float((mini(g["idx"]) - g["out"]).abs().max())
    print(f"  tenseur doré golden/S3-4 (mini-OLMo 3, float64 à la main) : écart max {ecart:.2e}")

    texte = CORPUS.read_text(encoding="utf-8")
    long_ids = torch.tensor([tok.encode(texte).ids[:1024]])
    assert long_ids.shape[1] == 1024, long_ids.shape

    section_normes(model, long_ids)
    section_qk_norm(model, long_ids)

    titre("5. bfloat16 : l'ordre gain / arrondi de la RMSNorm (calcul sur CPU)")
    ref32 = [model(long_ids[:, :n_]) for n_ in (64, 256)]
    del model
    gc.collect()
    m16 = OL.from_pretrained(PATH, dtype=torch.bfloat16)
    for ordre in ("OLMo (gain en float32, un arrondi)", "Llama (arrondi, puis gain)"):
        if ordre.startswith("Llama"):
            OL.OlmoRMSNorm.forward, origine = llama_order_forward, OL.OlmoRMSNorm.forward
        try:
            for a32, n_ in zip(ref32, (64, 256), strict=True):
                b16 = m16(long_ids[:, :n_]).float()
                acc = float((a32.argmax(-1) == b16.argmax(-1)).float().mean())
                print(
                    f"  {ordre:36s} T = {n_:3d} : accord argmax avec float32 {acc:.3f},"
                    f" écart max {float((a32 - b16).abs().max()):.3f},"
                    f" écart moyen {float((a32 - b16).abs().mean()):.4f}"
                )
        finally:
            if ordre.startswith("Llama"):
                OL.OlmoRMSNorm.forward = origine
    for p, i in zip(PROMPTS, ids_p, strict=True):
        b16 = m16(i).float()
        print(f"  {p!r:24s} jeton suivant en bfloat16 : {tok.decode([int(b16[0, -1].argmax())])!r}")
    print(f"  modèle bfloat16 (copie convertie) : {memoire()}")
    del m16, ref32
    gc.collect()
    model = OL.from_pretrained(PATH)

    titre(
        "6. Fenêtre glissante sur des poids entraînés SANS elle (OLMo 2 1B) : perte sur 1024 jetons"
    )
    print(
        "  OLMo 2 n'a pas été entraîné avec une fenêtre : on mesure ce qu'elle coupe, pas OLMo 3."
    )
    essais = [
        ("toutes globales (OLMo 2 tel quel)", (F,) * L, None),
        ("3 glissantes : 1 globale, W = 512", OL.olmo3_layer_types(L), 512),
        ("3 glissantes : 1 globale, W = 64", OL.olmo3_layer_types(L), 64),
        ("toutes glissantes, W = 512", (S,) * L, 512),
        ("toutes glissantes, W = 64", (S,) * L, 64),
    ]
    for nom, types, W in essais:
        set_windows(model, types, W)
        t0 = time.perf_counter()
        loss = loss_per_token(model, long_ids)
        champ = OL.receptive_field(model.cfg)
        champ_txt = "infini" if champ == math.inf else nb(champ)
        print(
            f"  {nom:36s} perte {loss:.4f} (perplexité {math.exp(loss):7.2f})"
            f"  champ réceptif {champ_txt:>6s}  {time.perf_counter() - t0:5.1f} s"
        )
    set_windows(model, (F,) * L, None)

    titre("7. Cache à fenêtre : mémoire mesurée et calculée")
    set_windows(model, OL.olmo3_layer_types(L), 512)
    cache = OL.WindowKVCache()
    model(long_ids, cache=cache)
    print(
        f"  OLMo 2 1B au motif 3:1, W = 512, après 1024 jetons (float32) : mesuré "
        f"{nb(cache.nbytes())} octets, formule {nb(OL.kv_cache_bytes(model.cfg, 1024, bytes_per=4))}"
    )
    tout = OL.kv_cache_bytes(OL.OlmoConfig(), 1024, bytes_per=4)
    print(f"  le même modèle sans fenêtre : {nb(tout)} octets ({cache.nbytes() / tout:.1%})")
    set_windows(model, (F,) * L, None)
    del cache
    print(f"  {memoire()}")
    sans = OL.OlmoConfig(**{**c7.__dict__, "sliding_window": None, "layer_types": ()})
    print(f"  OLMo 3 7B en bfloat16 (32 couches dont 8 globales, W = {c7.sliding_window}) :")
    print(f"  {'T':>6s} {'motif 3:1':>12s} {'tout global':>12s} {'rapport':>8s}")
    for T in (1024, 4096, 8192, 32768, 65536):
        a_ = OL.kv_cache_bytes(c7, T)
        b_ = OL.kv_cache_bytes(sans, T)
        print(f"  {T:6d} {a_ / 2**20:9.0f} Mio {b_ / 2**20:9.0f} Mio {a_ / b_:8.1%}")

    if "--bench" in sys.argv:
        if device != "cpu":
            del model
            gc.collect()
            t0 = time.perf_counter()
            model = OL.from_pretrained(PATH, device=device, dtype=torch.bfloat16)
            t_load = time.perf_counter() - t0
        bench(model, device, t_load, long_ids)
    import resource

    pic = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # Linux : ru_maxrss en Kio
    print(f"\npic de mémoire résidente du processus : {pic:.1f} Gio (transformers compris)")
    return 0


def section_normes(model: OL.OlmoModel, long_ids: torch.Tensor) -> None:
    """Section 3. Fonction à part : ses variables locales (des couches du modèle) disparaissent
    au retour. Un seul tenseur gardé retient TOUT le fichier projeté en mémoire (mmap)."""
    L = model.cfg.n_layers
    titre(
        "3. Normes à la sortie des branches : le flux résiduel et ses mises à jour, bloc par bloc"
    )
    x = model.embed_tokens(long_ids[:, :256])
    pos = torch.arange(256)
    cos, sin = OL.rope_cos_sin(pos, model.inv_freq[F])
    print(f"  256 jetons de {CORPUS.relative_to(ROOT)} ; racine carrée moyenne (RMS) par bloc")
    print(
        f"  {'bloc':>4s} {'flux x':>9s} {'màj attn':>9s} {'gain attn':>10s} {'màj MLP':>9s} {'gain MLP':>9s}"
    )
    lignes = []
    for i, blk in enumerate(model.layers):
        u_a = blk.post_attention_layernorm(blk.self_attn(x, cos, sin, pos))
        h = x + u_a
        u_m = blk.post_feedforward_layernorm(blk.mlp(h))
        ga = rms(blk.post_attention_layernorm.weight)
        gm = rms(blk.post_feedforward_layernorm.weight)
        lignes.append((rms(x), rms(u_a), ga, rms(u_m), gm))
        if i < 3 or i >= L - 3 or i % 4 == 0:
            print(f"  {i:4d} {rms(x):9.3f} {rms(u_a):9.3f} {ga:10.3f} {rms(u_m):9.3f} {gm:9.3f}")
        x = h + u_m
    print(
        f"  sortie du dernier bloc : RMS {rms(x):.3f} ; après model.norm : {rms(model.norm(x)):.3f}"
    )
    ratios = [ua / ga for _, ua, ga, _, _ in lignes] + [um / gm for _, _, _, um, gm in lignes]
    print(
        f"  RMS de la mise à jour / RMS du gain : de {min(ratios):.3f} à {max(ratios):.3f} sur les"
        f" {2 * L} branches (vaudrait 1 si le vecteur normé avait des coordonnées de même taille)"
    )
    flux = [fx for fx, _, _, _, _ in lignes]
    print(
        f"  le flux x n'est jamais normé : RMS de {min(flux):.3f} (entrée) à {rms(x):.3f} (sortie)"
    )


def section_qk_norm(model: OL.OlmoModel, long_ids: torch.Tensor) -> None:
    """Section 4 (même raison d'être une fonction que la section 3)."""
    L, hd = model.cfg.n_layers, model.cfg.head_dim
    titre("4. QK-norm sur toute la largeur : la part de chaque tête (vrais poids)")
    p64 = torch.arange(64)
    c64, s64 = OL.rope_cos_sin(p64, model.inv_freq[F])
    xb = model.embed_tokens(long_ids[:, :64])
    for b, blk in enumerate(model.layers):
        if b in (0, L // 2, L - 1):  # entrée réelle du bloc b
            a = blk.self_attn
            raw = a.q_proj(xb)  # (1, 64, 2048)
            u = raw * torch.rsqrt(raw.pow(2).mean(-1, keepdim=True) + a.q_norm.eps)  # sans gain
            per_head = u.view(1, 64, a.n_heads, hd).pow(2).mean(-1).sqrt()  # (1, 64, 16)
            moy = per_head.mean(1)[0]
            print(
                f"  bloc {b:2d} : RMS par tête (avant gain, moyenne sur 64 jetons) de "
                f"{float(moy.min()):.2f} à {float(moy.max()):.2f} ; moyenne des carrés sur les"
                f" 16 têtes {float(per_head.pow(2).mean(-1).mean()):.4f}"
            )
        xb = blk(xb, c64, s64, p64)
    a = model.layers[0].self_attn
    xb = model.embed_tokens(long_ids[:, :64])
    q_avant = a.q_norm(a.q_proj(xb)).view(1, 64, a.n_heads, hd)
    w0 = a.q_proj.weight[:hd].clone()
    a.q_proj.weight[:hd].mul_(10.0)
    q_apres = a.q_norm(a.q_proj(xb)).view(1, 64, a.n_heads, hd)
    a.q_proj.weight[:hd].copy_(w0)
    f_autres = rms(q_apres[:, :, 1:]) / rms(q_avant[:, :, 1:])
    f_t0 = rms(q_apres[:, :, 0]) / rms(q_avant[:, :, 0])
    print(
        f"  bloc 0, W_q de la tête 0 × 10 : RMS de la tête 0 × {f_t0:.2f}, des 15 autres × {f_autres:.3f}"
        " (Qwen3, norme par tête : × 1 pour toutes)"
    )


def bench(model, device: str, t_load: float, long_ids: torch.Tensor) -> None:
    dtype = next(model.parameters()).dtype
    titre(f"8. Banc d'essai OLMo-2-0425-1B ({device}, {str(dtype).removeprefix('torch.')})")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    if device == "cuda":
        machine = f"GPU {torch.cuda.get_device_name(0)}"
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    rows = [[now, machine, "chargement_s", "", "", f"{t_load:.3f}"]]
    g = torch.Generator().manual_seed(4)
    for B, T in ((1, 128), (1, 1024), (4, 128)):
        x = torch.randint(0, model.cfg.vocab_size, (B, T), generator=g).to(device)
        s = chrono(lambda x=x: model(x), device, n=2)
        print(f"  forward B = {B}, T = {T:4d} : {s * 1e3:8.1f} ms")
        rows.append([now, machine, "forward_ms", B, T, f"{s * 1e3:.1f}"])
    L = model.cfg.n_layers
    idx = long_ids.to(device)
    n_new = 16
    for nom, types, W in (
        ("decodage_cache_global", (F,) * L, None),
        ("decodage_cache_fenetre_3_1_W128", OL.olmo3_layer_types(L), 128),
    ):
        set_windows(model, types, W)
        cache = OL.WindowKVCache()
        nxt = model(idx, cache=cache)[:, -1].argmax(-1, keepdim=True)  # préfixe, hors chrono
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_new):
            nxt = model(nxt, cache=cache)[:, -1].argmax(-1, keepdim=True)
        if device == "cuda":
            torch.cuda.synchronize()
        s = time.perf_counter() - t0
        print(
            f"  {nom} (après 1024 jetons, {n_new} pas) : {n_new / s:6.2f} jetons/s,"
            f" cache {cache.nbytes() / 2**20:.0f} Mio"
        )
        rows.append([now, machine, nom + "_tokens_par_s", 1, 1024, f"{n_new / s:.2f}"])
    set_windows(model, (F,) * L, None)
    out = ROOT / "benchmarks" / "results" / f"s3_4_olmo_{device}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "machine", "mesure", "B", "T", "valeur"])
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
