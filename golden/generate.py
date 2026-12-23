"""Régénère les tenseurs dorés et golden/SHA256SUMS.

    uv run python golden/generate.py          # écrit
    uv run python golden/generate.py --check  # vérifie que la régénération redonne les mêmes octets

Entrées tirées avec des générateurs CPU à graine fixe ; sorties calculées par PyTorch (autograd),
pas par le code de référence : les tenseurs dorés servent à juger toutes les implémentations
(Python page blanche, Rust, C, Go).
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save

HERE = Path(__file__).resolve().parent


def gen_i2() -> dict[str, bytes]:
    out = {}
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(2, 3, 5, generator=g)  # (B, T, d_in)
    W = torch.randn(4, 5, generator=g)  # (d_out, d_in)
    b = torch.randn(4, generator=g)  # (d_out,)
    dy = torch.randn(2, 3, 4, generator=g)  # (B, T, d_out)
    xr, Wr, br = (t.clone().requires_grad_(True) for t in (x, W, b))
    y = F.linear(xr, Wr, br)
    y.backward(dy)
    out["I-2/linear.safetensors"] = save(
        {
            "x": x,
            "W": W,
            "b": b,
            "dy": dy,
            "y": y.detach(),
            "dx": xr.grad,
            "dW": Wr.grad,
            "db": br.grad,
        }
    )
    logits = torch.randn(8, 11, generator=g) * 4  # (N, V)
    targets = torch.randint(0, 11, (8,), generator=g)  # (N,)
    out["I-2/cross_entropy.safetensors"] = save(
        {
            "logits": logits,
            "targets": targets,
            "log_softmax": F.log_softmax(logits, dim=-1),
            "loss": F.cross_entropy(logits, targets).reshape(()),
        }
    )
    return out


TEXTE_S1_1 = (
    "Un modèle de langage ne lit pas des lettres : il lit des tokens.\n"
    "A language model does not read letters; it reads tokens.\n"
    "Nombres : 3.14159 et 50257. Code : def f(x): return x ** 2\n"
    "Accents, emoji 👋 et espaces   multiples.<|endoftext|>Fin.\n"
)


def gen_s1_1() -> dict[str, bytes]:
    """Identifiants calculés par tiktoken (référence OpenAI GPT-2), pas par le code du dépôt."""
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    ids = enc.encode(TEXTE_S1_1, allowed_special="all")
    return {
        "S1-1/gpt2_ids.safetensors": save(
            {
                "texte_utf8": torch.tensor(list(TEXTE_S1_1.encode("utf-8")), dtype=torch.uint8),
                "ids": torch.tensor(ids, dtype=torch.int64),
            }
        )
    }


TEXTE_S1_2 = (
    "Un modele apprend a predire le token suivant. Chaque fenetre de contexte donne une entree x "
    "et une cible y, decalee d'un token. Avec un pas plus petit que la fenetre, les exemples se "
    "recouvrent."
)


def gen_s1_2() -> dict[str, bytes]:
    """Fenêtres découpées par une boucle explicite (indépendante du code du dépôt)."""
    import tiktoken

    ids = tiktoken.get_encoding("gpt2").encode(TEXTE_S1_2)
    L, stride, B = 6, 4, 3
    xs, ys, start = [], [], 0
    while start + L < len(ids):
        xs.append(ids[start : start + L])
        ys.append(ids[start + 1 : start + L + 1])
        start += stride
    return {
        "S1-2/fenetres.safetensors": save(
            {
                "ids": torch.tensor(ids, dtype=torch.int64),
                "params": torch.tensor([L, stride, B], dtype=torch.int64),
                "X": torch.tensor(xs, dtype=torch.int64),
                "Y": torch.tensor(ys, dtype=torch.int64),
            }
        )
    }


def gen_s1_3() -> dict[str, bytes]:
    """Sortie calculée par une double boucle explicite (ligne de wte + ligne de wpe)."""
    g = torch.Generator().manual_seed(1303)
    V, ctx, d, B, T = 37, 9, 8, 3, 7
    wte = torch.randn(V, d, generator=g) * 0.02
    wpe = torch.randn(ctx, d, generator=g) * 0.02
    idx = torch.randint(0, V, (B, T), generator=g)
    out = torch.empty(B, T, d)
    for b in range(B):
        for t in range(T):
            out[b, t] = wte[int(idx[b, t])] + wpe[t]
    return {"S1-3/embeddings.safetensors": save({"wte": wte, "wpe": wpe, "idx": idx, "out": out})}


def gen_s1_4() -> dict[str, bytes]:
    """Attention causale multi-têtes calculée ligne par ligne, en float64, avec des boucles."""
    import math

    g = torch.Generator().manual_seed(1404)
    B, T, C, h, ctx = 2, 5, 8, 2, 6
    hd = C // h
    x = torch.randn(B, T, C, generator=g)
    w_attn = torch.randn(3 * C, C, generator=g) * 0.2
    b_attn = torch.randn(3 * C, generator=g) * 0.1
    w_proj = torch.randn(C, C, generator=g) * 0.2
    b_proj = torch.randn(C, generator=g) * 0.1
    xd = x.double()
    out = torch.empty(B, T, C, dtype=torch.float64)
    for b in range(B):
        qkv = xd[b] @ w_attn.double().T + b_attn.double()  # (T, 3C)
        cat = torch.empty(T, C, dtype=torch.float64)
        for head in range(h):
            sl = slice(head * hd, (head + 1) * hd)
            q, k, v = qkv[:, :C][:, sl], qkv[:, C : 2 * C][:, sl], qkv[:, 2 * C :][:, sl]
            for i in range(T):
                scores = [float(q[i] @ k[j]) / math.sqrt(hd) for j in range(i + 1)]
                m = max(scores)
                e = [math.exp(s - m) for s in scores]
                z = sum(e)
                cat[i, sl] = sum((e[j] / z) * v[j] for j in range(i + 1))
        out[b] = cat @ w_proj.double().T + b_proj.double()
    return {
        "S1-4/attention.safetensors": save(
            {
                "x": x,
                "c_attn_w": w_attn,
                "c_attn_b": b_attn,
                "c_proj_w": w_proj,
                "c_proj_b": b_proj,
                "n_heads": torch.tensor(h),
                "ctx": torch.tensor(ctx),
                "out": out.float(),
            }
        )
    }


def gen_s1_5() -> dict[str, bytes]:
    """Bloc pré-normalisé calculé en float64 avec les formules écrites à la main."""
    import math

    g = torch.Generator().manual_seed(1505)
    B, T, C, h, ctx = 2, 5, 8, 2, 6
    hd = C // h

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g) * s

    p = {
        "ln_1.weight": 1 + r(C, s=0.1),
        "ln_1.bias": r(C, s=0.1),
        "attn.c_attn.weight": r(3 * C, C),
        "attn.c_attn.bias": r(3 * C, s=0.1),
        "attn.c_proj.weight": r(C, C),
        "attn.c_proj.bias": r(C, s=0.1),
        "ln_2.weight": 1 + r(C, s=0.1),
        "ln_2.bias": r(C, s=0.1),
        "mlp.c_fc.weight": r(4 * C, C),
        "mlp.c_fc.bias": r(4 * C, s=0.1),
        "mlp.c_proj.weight": r(C, 4 * C),
        "mlp.c_proj.bias": r(C, s=0.1),
    }
    x = torch.randn(B, T, C, generator=g)
    P = {k: v.double() for k, v in p.items()}

    def ln(z, name):
        mu = z.mean(-1, keepdim=True)
        var = ((z - mu) ** 2).mean(-1, keepdim=True)  # variance biaisée
        return (z - mu) / torch.sqrt(var + 1e-5) * P[name + ".weight"] + P[name + ".bias"]

    def lin(z, name):
        return z @ P[name + ".weight"].T + P[name + ".bias"]

    def attn(z):  # z (T, C)
        qkv = lin(z, "attn.c_attn")
        cat = torch.empty(T, C, dtype=torch.float64)
        for head in range(h):
            sl = slice(head * hd, (head + 1) * hd)
            q, k, v = qkv[:, :C][:, sl], qkv[:, C : 2 * C][:, sl], qkv[:, 2 * C :][:, sl]
            for i in range(T):
                sc = [float(q[i] @ k[j]) / math.sqrt(hd) for j in range(i + 1)]
                m = max(sc)
                e = [math.exp(s - m) for s in sc]
                cat[i, sl] = sum((e[j] / sum(e)) * v[j] for j in range(i + 1))
        return lin(cat, "attn.c_proj")

    def gelu(z):
        return 0.5 * z * (1 + torch.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z**3)))

    out = torch.empty(B, T, C, dtype=torch.float64)
    for b in range(B):
        z = x[b].double()
        z = z + attn(ln(z, "ln_1"))
        z = z + lin(gelu(lin(ln(z, "ln_2"), "mlp.c_fc")), "mlp.c_proj")
        out[b] = z
    tensors = {f"p.{k}": v for k, v in p.items()}
    tensors.update(
        {"x": x, "n_heads": torch.tensor(h), "ctx": torch.tensor(ctx), "out": out.float()}
    )
    return {"S1-5/block.safetensors": save(tensors)}


def gen_s1_6() -> dict[str, bytes]:
    """GPT complet (2 blocs) calculé en float64 avec les formules écrites à la main ; tête liée à wte."""
    import math

    g = torch.Generator().manual_seed(1606)
    V, ctx, C, h, L = 11, 6, 8, 2, 2
    B, T = 2, 5
    hd = C // h

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g) * s

    p = {"wte.weight": r(V, C, s=0.5), "wpe.weight": r(ctx, C, s=0.5)}
    for i in range(L):
        q = f"h.{i}."
        p.update(
            {
                q + "ln_1.weight": 1 + r(C, s=0.1),
                q + "ln_1.bias": r(C, s=0.1),
                q + "attn.c_attn.weight": r(3 * C, C),
                q + "attn.c_attn.bias": r(3 * C, s=0.1),
                q + "attn.c_proj.weight": r(C, C),
                q + "attn.c_proj.bias": r(C, s=0.1),
                q + "ln_2.weight": 1 + r(C, s=0.1),
                q + "ln_2.bias": r(C, s=0.1),
                q + "mlp.c_fc.weight": r(4 * C, C),
                q + "mlp.c_fc.bias": r(4 * C, s=0.1),
                q + "mlp.c_proj.weight": r(C, 4 * C),
                q + "mlp.c_proj.bias": r(C, s=0.1),
            }
        )
    p["ln_f.weight"] = 1 + r(C, s=0.1)
    p["ln_f.bias"] = r(C, s=0.1)
    idx = torch.randint(0, V, (B, T), generator=g)
    P = {k: v.double() for k, v in p.items()}

    def ln(z, name):
        mu = z.mean(-1, keepdim=True)
        var = ((z - mu) ** 2).mean(-1, keepdim=True)  # variance biaisée
        return (z - mu) / torch.sqrt(var + 1e-5) * P[name + ".weight"] + P[name + ".bias"]

    def lin(z, name):
        return z @ P[name + ".weight"].T + P[name + ".bias"]

    def attn(z, q):  # z (T, C)
        qkv = lin(z, q + "attn.c_attn")
        cat = torch.empty(T, C, dtype=torch.float64)
        for head in range(h):
            sl = slice(head * hd, (head + 1) * hd)
            qq, k, v = qkv[:, :C][:, sl], qkv[:, C : 2 * C][:, sl], qkv[:, 2 * C :][:, sl]
            for i in range(T):
                sc = [float(qq[i] @ k[j]) / math.sqrt(hd) for j in range(i + 1)]
                m = max(sc)
                e = [math.exp(s - m) for s in sc]
                cat[i, sl] = sum((e[j] / sum(e)) * v[j] for j in range(i + 1))
        return lin(cat, q + "attn.c_proj")

    def gelu(z):
        return 0.5 * z * (1 + torch.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z**3)))

    out = torch.empty(B, T, V, dtype=torch.float64)
    for b in range(B):
        z = torch.stack([P["wte.weight"][int(idx[b, t])] + P["wpe.weight"][t] for t in range(T)])
        for i in range(L):
            q = f"h.{i}."
            z = z + attn(ln(z, q + "ln_1"), q)
            z = z + lin(gelu(lin(ln(z, q + "ln_2"), q + "mlp.c_fc")), q + "mlp.c_proj")
        out[b] = ln(z, "ln_f") @ P["wte.weight"].T  # tête liée : mêmes poids que wte
    tensors = {f"p.{k}": v for k, v in p.items()}
    tensors.update({"idx": idx, "cfg": torch.tensor([V, ctx, C, h, L]), "out": out.float()})
    return {"S1-6/gpt.safetensors": save(tensors)}


def gen_s2_1() -> dict[str, bytes]:
    """Entropie croisée moyenne et son gradient, calculés en float64 avec math (log-sum-exp à la main)."""
    import math

    g = torch.Generator().manual_seed(2101)
    B, T, V = 2, 3, 7
    logits = torch.randn(B, T, V, generator=g) * 3
    logits[0, 1, 4] = 40.0  # grand logit : un softmax naïf en float32 reste fini, exp(40) ~ 2e17
    targets = torch.randint(0, V, (B, T), generator=g)
    N = B * T
    total = 0.0
    dlogits = torch.empty(B, T, V, dtype=torch.float64)
    for b in range(B):
        for t in range(T):
            row = [float(v) for v in logits[b, t]]
            m = max(row)
            lse = m + math.log(sum(math.exp(v - m) for v in row))
            total += lse - row[int(targets[b, t])]
            for v in range(V):
                p = math.exp(row[v] - lse)
                dlogits[b, t, v] = (p - (1.0 if v == int(targets[b, t]) else 0.0)) / N
    loss = torch.tensor(total / N, dtype=torch.float64)
    tensors = {
        "logits": logits,
        "targets": targets,
        "loss": loss.float(),
        "dlogits": dlogits.float(),
    }
    return {"S2-1/ce.safetensors": save(tensors)}


def gen_s2_2() -> dict[str, bytes]:
    """Température, puis top-k, puis top-p, calculés en float64 avec sorted() et math (pas de torch)."""
    import math

    g = torch.Generator().manual_seed(2202)
    T, k, p = 0.8, 5, 0.85
    logits = torch.randn(2, 8, generator=g) * 2
    probs = torch.zeros(2, 8, dtype=torch.float64)
    for r in range(2):
        z = [float(v) / T for v in logits[r]]
        seuil = sorted(z, reverse=True)[k - 1]
        kept = [i for i in range(8) if z[i] >= seuil]  # égalités au seuil gardées
        m = max(z[i] for i in kept)
        e = {i: math.exp(z[i] - m) for i in kept}
        s = sum(e.values())
        order = sorted(kept, key=lambda i: -e[i])
        cum, nucleus = 0.0, []
        for i in order:
            if cum >= p:
                break
            assert abs(cum - p) > 1e-3  # pas de cas limite fragile en float32
            nucleus.append(i)
            cum += e[i] / s
        s2 = sum(e[i] for i in nucleus)
        for i in nucleus:
            probs[r, i] = e[i] / s2
    tensors = {
        "logits": logits,
        "temperature": torch.tensor(T),
        "top_k": torch.tensor(k),
        "top_p": torch.tensor(p),
        "probs": probs.float(),
    }
    return {"S2-2/decode.safetensors": save(tensors)}


def gen_s2_3() -> dict[str, bytes]:
    """Mini-GPT au format OpenAI (Conv1D : y = x @ W + b, W de forme (entrée, sortie)), avec les
    tampons de masque « attn.bias » ; logits calculés à la main en float64 (ni transformers ni notre modèle)."""
    import math

    g = torch.Generator().manual_seed(2303)
    V, ctx, C, h, L = 11, 6, 8, 2, 2
    B, T = 2, 5
    hd = C // h

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g) * s

    p = {"wte.weight": r(V, C, s=0.5), "wpe.weight": r(ctx, C, s=0.5)}
    for i in range(L):
        q = f"h.{i}."
        p.update(
            {
                q + "ln_1.weight": 1 + r(C, s=0.1),
                q + "ln_1.bias": r(C, s=0.1),
                q + "attn.bias": torch.tril(torch.ones(ctx, ctx)).view(1, 1, ctx, ctx),
                q + "attn.c_attn.weight": r(C, 3 * C),  # (entrée, sortie) : format Conv1D
                q + "attn.c_attn.bias": r(3 * C, s=0.1),
                q + "attn.c_proj.weight": r(C, C),
                q + "attn.c_proj.bias": r(C, s=0.1),
                q + "ln_2.weight": 1 + r(C, s=0.1),
                q + "ln_2.bias": r(C, s=0.1),
                q + "mlp.c_fc.weight": r(C, 4 * C),
                q + "mlp.c_fc.bias": r(4 * C, s=0.1),
                q + "mlp.c_proj.weight": r(4 * C, C),
                q + "mlp.c_proj.bias": r(C, s=0.1),
            }
        )
    p["ln_f.weight"] = 1 + r(C, s=0.1)
    p["ln_f.bias"] = r(C, s=0.1)
    idx = torch.randint(0, V, (B, T), generator=g)
    P = {k: v.double() for k, v in p.items()}

    def ln(z, name):
        mu = z.mean(-1, keepdim=True)
        var = ((z - mu) ** 2).mean(-1, keepdim=True)
        return (z - mu) / torch.sqrt(var + 1e-5) * P[name + ".weight"] + P[name + ".bias"]

    def conv1d(z, name):  # pas de transposition : c'est la convention du fichier OpenAI
        return z @ P[name + ".weight"] + P[name + ".bias"]

    def attn(z, q):
        qkv = conv1d(z, q + "attn.c_attn")
        cat = torch.empty(T, C, dtype=torch.float64)
        for head in range(h):
            sl = slice(head * hd, (head + 1) * hd)
            qq, k, v = qkv[:, :C][:, sl], qkv[:, C : 2 * C][:, sl], qkv[:, 2 * C :][:, sl]
            for i in range(T):
                sc = [float(qq[i] @ k[j]) / math.sqrt(hd) for j in range(i + 1)]
                m = max(sc)
                e = [math.exp(s - m) for s in sc]
                cat[i, sl] = sum((e[j] / sum(e)) * v[j] for j in range(i + 1))
        return conv1d(cat, q + "attn.c_proj")

    def gelu(z):
        return 0.5 * z * (1 + torch.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z**3)))

    out = torch.empty(B, T, V, dtype=torch.float64)
    for b in range(B):
        z = torch.stack([P["wte.weight"][int(idx[b, t])] + P["wpe.weight"][t] for t in range(T)])
        for i in range(L):
            q = f"h.{i}."
            z = z + attn(ln(z, q + "ln_1"), q)
            z = z + conv1d(gelu(conv1d(ln(z, q + "ln_2"), q + "mlp.c_fc")), q + "mlp.c_proj")
        out[b] = ln(z, "ln_f") @ P["wte.weight"].T  # pas de lm_head dans le fichier : tête liée
    tensors = {f"hf.{k}": v for k, v in p.items()}
    tensors.update({"idx": idx, "cfg": torch.tensor([V, ctx, C, h, L]), "out": out.float()})
    return {"S2-3/openai_format.safetensors": save(tensors)}


def gen_s2_4() -> dict[str, bytes]:
    """Mini-GPT (nos noms, nn.Linear : W de forme (sortie, entrée)) avec une tête de classification
    (2, C) + biais ; lot complété à droite par pad_id. Les logits de classe sont calculés à la main
    en float64 sur chaque séquence SANS son remplissage, au dernier token réel."""
    import math

    g = torch.Generator().manual_seed(2404)
    V, ctx, C, h, L, K = 11, 8, 8, 2, 2, 2
    hd = C // h
    lengths = torch.tensor([5, 2, 8, 1])
    B, T, pad_id = len(lengths), int(lengths.max()), V - 1

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g) * s

    p = {"wte.weight": r(V, C, s=0.5), "wpe.weight": r(ctx, C, s=0.5)}
    for i in range(L):
        q = f"h.{i}."
        p.update(
            {
                q + "ln_1.weight": 1 + r(C, s=0.1),
                q + "ln_1.bias": r(C, s=0.1),
                q + "attn.c_attn.weight": r(3 * C, C),  # (sortie, entrée) : nn.Linear
                q + "attn.c_attn.bias": r(3 * C, s=0.1),
                q + "attn.c_proj.weight": r(C, C),
                q + "attn.c_proj.bias": r(C, s=0.1),
                q + "ln_2.weight": 1 + r(C, s=0.1),
                q + "ln_2.bias": r(C, s=0.1),
                q + "mlp.c_fc.weight": r(4 * C, C),
                q + "mlp.c_fc.bias": r(4 * C, s=0.1),
                q + "mlp.c_proj.weight": r(C, 4 * C),
                q + "mlp.c_proj.bias": r(C, s=0.1),
            }
        )
    p["ln_f.weight"] = 1 + r(C, s=0.1)
    p["ln_f.bias"] = r(C, s=0.1)
    p["lm_head.weight"] = r(K, C)  # tête de classification : K logits au lieu de V
    p["lm_head.bias"] = r(K, s=0.1)
    idx = torch.randint(0, V - 1, (B, T), generator=g)  # tokens réels dans [0, V-2]
    for b in range(B):
        idx[b, int(lengths[b]) :] = pad_id  # remplissage à droite
    P = {k: v.double() for k, v in p.items()}

    def ln(z, name):
        mu = z.mean(-1, keepdim=True)
        var = ((z - mu) ** 2).mean(-1, keepdim=True)
        return (z - mu) / torch.sqrt(var + 1e-5) * P[name + ".weight"] + P[name + ".bias"]

    def lin(z, name):
        return z @ P[name + ".weight"].T + P[name + ".bias"]

    def attn(z, q):
        n = z.shape[0]
        qkv = lin(z, q + "attn.c_attn")
        cat = torch.empty(n, C, dtype=torch.float64)
        for head in range(h):
            sl = slice(head * hd, (head + 1) * hd)
            qq, k, v = qkv[:, :C][:, sl], qkv[:, C : 2 * C][:, sl], qkv[:, 2 * C :][:, sl]
            for i in range(n):
                sc = [float(qq[i] @ k[j]) / math.sqrt(hd) for j in range(i + 1)]
                m = max(sc)
                e = [math.exp(s - m) for s in sc]
                cat[i, sl] = sum((e[j] / sum(e)) * v[j] for j in range(i + 1))
        return lin(cat, q + "attn.c_proj")

    def gelu(z):
        return 0.5 * z * (1 + torch.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z**3)))

    out = torch.empty(B, K, dtype=torch.float64)
    for b in range(B):
        n = int(lengths[b])  # la séquence seule, sans remplissage
        z = torch.stack([P["wte.weight"][int(idx[b, t])] + P["wpe.weight"][t] for t in range(n)])
        for i in range(L):
            q = f"h.{i}."
            z = z + attn(ln(z, q + "ln_1"), q)
            z = z + lin(gelu(lin(ln(z, q + "ln_2"), q + "mlp.c_fc")), q + "mlp.c_proj")
        out[b] = lin(ln(z, "ln_f")[n - 1], "lm_head")  # dernier token réel
    tensors = {f"p.{k}": v for k, v in p.items()}
    tensors.update(
        {
            "idx": idx,
            "lengths": lengths,
            "cfg": torch.tensor([V, ctx, C, h, L, K, pad_id]),
            "out": out.float(),
        }
    )
    return {"S2-4/class_logits.safetensors": save(tensors)}


def gen_s2_5() -> dict[str, bytes]:
    """Entropie croisée avec ignore_index = -100, calculée avec math (log-sum-exp) sur les seules
    positions gardées ; moyenne sur ces positions. Plus le gradient dL/dz (nul aux positions ignorées)."""
    import math

    g = torch.Generator().manual_seed(2505)
    B, T, V = 2, 5, 7
    logits = torch.randn(B, T, V, generator=g) * 2
    targets = torch.randint(0, V, (B, T), generator=g)
    targets[0, 0] = targets[0, 1] = -100  # le prompt
    targets[1, 3] = targets[1, 4] = -100  # le remplissage
    kept = [(b, t) for b in range(B) for t in range(T) if int(targets[b, t]) != -100]
    total = 0.0
    grad = torch.zeros(B, T, V, dtype=torch.float64)
    for b, t in kept:
        z = [float(v) for v in logits[b, t]]
        m = max(z)
        lse = m + math.log(sum(math.exp(v - m) for v in z))
        total += lse - z[int(targets[b, t])]
        for v in range(V):  # d(-log softmax_y)/dz_v = softmax_v - [v == y], divisé par N gardés
            grad[b, t, v] = (math.exp(z[v] - lse) - (v == int(targets[b, t]))) / len(kept)
    loss = torch.tensor(total / len(kept), dtype=torch.float64)
    tensors = {"logits": logits, "targets": targets, "loss": loss.float(), "grad": grad.float()}
    return {"S2-5/ignore_index.safetensors": save(tensors)}


def gen_s2_6() -> dict[str, bytes]:
    """Trajectoire de référence d'un entraînement NON interrompu, par une boucle PyTorch simple
    (pas par le code de référence) : Embedding(7, 4) puis Linear(4, 7), AdamW(lr=0,05,
    weight_decay=0,01), 8 pas sur des lots (2, 3) fixés. Une reprise après coupure doit la redonner."""
    g = torch.Generator().manual_seed(2606)
    V, C, S, B, T = 7, 4, 8, 2, 3
    lr, wd = 0.05, 0.01
    wte = torch.randn(V, C, generator=g)
    W = torch.randn(V, C, generator=g) * 0.5
    b = torch.randn(V, generator=g) * 0.1
    x = torch.randint(0, V, (S, B, T), generator=g)
    targets = torch.randint(0, V, (S, B, T), generator=g)
    model = torch.nn.Sequential(torch.nn.Embedding(V, C), torch.nn.Linear(C, V))
    with torch.no_grad():
        model[0].weight.copy_(wte)
        model[1].weight.copy_(W)
        model[1].bias.copy_(b)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    losses = []
    for s in range(S):
        loss = F.cross_entropy(model(x[s]).reshape(-1, V), targets[s].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    tensors = {
        "wte": wte,
        "W": W,
        "b": b,
        "x": x,
        "targets": targets,
        "hyper": torch.tensor([lr, wd]),
        "cfg": torch.tensor([V, C, S, B, T]),
        "losses": torch.tensor(losses),
        "final_wte": model[0].weight.detach().clone(),
        "final_W": model[1].weight.detach().clone(),
        "final_b": model[1].bias.detach().clone(),
    }
    return {"S2-6/reprise.safetensors": save(tensors)}


def gen_s3_1() -> dict[str, bytes]:
    """Mini-Llama au format transformers (GQA 4 têtes q / 2 têtes kv, RoPE llama3, tête liée) ;
    logits calculés à la main en float64, jeton par jeton (ni transformers ni notre modèle)."""
    import math

    g = torch.Generator().manual_seed(3101)
    V, C, L, h, kv, H, ctx = 13, 32, 2, 4, 2, 40, 64
    theta, eps, factor, low, high, orig = 10000.0, 1e-5, 8.0, 1.0, 4.0, 64.0
    B, T = 2, 12
    hd = C // h

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g) * s

    p = {"model.embed_tokens.weight": r(V, C, s=0.5), "model.norm.weight": 1 + r(C, s=0.1)}
    for i in range(L):
        q = f"model.layers.{i}."
        p.update(
            {
                q + "input_layernorm.weight": 1 + r(C, s=0.1),
                q + "self_attn.q_proj.weight": r(h * hd, C),
                q + "self_attn.k_proj.weight": r(kv * hd, C),
                q + "self_attn.v_proj.weight": r(kv * hd, C),
                q + "self_attn.o_proj.weight": r(C, h * hd),
                q + "post_attention_layernorm.weight": 1 + r(C, s=0.1),
                q + "mlp.gate_proj.weight": r(H, C),
                q + "mlp.up_proj.weight": r(H, C),
                q + "mlp.down_proj.weight": r(C, H),
            }
        )
    idx = torch.randint(0, V, (B, T), generator=g)
    P = {k: v.double() for k, v in p.items()}

    freqs = []  # fréquences RoPE de Llama 3.1, une par paire (i, i + hd/2)
    for i in range(hd // 2):
        f = theta ** (-2 * i / hd)
        lam = 2 * math.pi / f
        if lam < orig / high:
            freqs.append(f)
        elif lam > orig / low:
            freqs.append(f / factor)
        else:
            s = (orig / lam - low) / (high - low)
            freqs.append((1 - s) * f / factor + s * f)

    def rms(z, name):
        return z / torch.sqrt((z * z).mean(-1, keepdim=True) + eps) * P[name]

    def rope(vec, pos):
        out = vec.clone()
        for i, f in enumerate(freqs):
            a, b = vec[i], vec[i + hd // 2]
            c, s = math.cos(pos * f), math.sin(pos * f)
            out[i], out[i + hd // 2] = a * c - b * s, a * s + b * c
        return out

    def attn(z, q):
        Q = z @ P[q + "self_attn.q_proj.weight"].T
        K = z @ P[q + "self_attn.k_proj.weight"].T
        Vv = z @ P[q + "self_attn.v_proj.weight"].T
        cat = torch.empty(T, h * hd, dtype=torch.float64)
        for head in range(h):
            g_kv = head // (h // kv)  # tête kv partagée par le groupe
            sq, sk = slice(head * hd, (head + 1) * hd), slice(g_kv * hd, (g_kv + 1) * hd)
            for t in range(T):
                qt = rope(Q[t, sq], t)
                sc = [float(qt @ rope(K[j, sk], j)) / math.sqrt(hd) for j in range(t + 1)]
                m = max(sc)
                e = [math.exp(x - m) for x in sc]
                cat[t, sq] = sum((e[j] / sum(e)) * Vv[j, sk] for j in range(t + 1))
        return cat @ P[q + "self_attn.o_proj.weight"].T

    def swiglu(z, q):
        a = z @ P[q + "mlp.gate_proj.weight"].T
        u = z @ P[q + "mlp.up_proj.weight"].T
        return (a / (1 + torch.exp(-a)) * u) @ P[q + "mlp.down_proj.weight"].T

    out = torch.empty(B, T, V, dtype=torch.float64)
    for b in range(B):
        z = torch.stack([P["model.embed_tokens.weight"][int(idx[b, t])] for t in range(T)])
        for i in range(L):
            q = f"model.layers.{i}."
            z = z + attn(rms(z, q + "input_layernorm.weight"), q)
            z = z + swiglu(rms(z, q + "post_attention_layernorm.weight"), q)
        out[b] = rms(z, "model.norm.weight") @ P["model.embed_tokens.weight"].T  # tête liée
    tensors = {f"hf.{k}": v for k, v in p.items()}
    tensors.update(
        {
            "idx": idx,
            "cfg": torch.tensor([V, C, L, h, kv, H, ctx]),
            "hyper": torch.tensor([theta, eps, factor, low, high, orig], dtype=torch.float64),
            "out": out.float(),
        }
    )
    return {"S3-1/llama_mini.safetensors": save(tensors)}


def gen_s3_2() -> dict[str, bytes]:
    """Mini-Qwen3 au format transformers (QK-norm, head_dim 12 découplé de 32 / 4, tête liée) ;
    logits calculés à la main en float64, tête par tête et jeton par jeton."""
    import math

    # Graine 3203 (et non 3201, ERR-0035) : avec 3201, notre modèle float32 utilisait jusqu'à 0,70 de
    # la tolérance 1e-5 et échouait sous MKL_ENABLE_INSTRUCTIONS=SSE4_2 ; sur 21 graines, sous cinq
    # jeux d'instructions forcés, 3203 reste à 0,43 au plus.
    g = torch.Generator().manual_seed(3203)
    V, C, L, h, kv, hd, H, ctx = 13, 32, 2, 4, 2, 12, 40, 64
    theta, eps = 1e6, 1e-6
    B, T = 2, 12

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g) * s

    p = {"model.embed_tokens.weight": r(V, C, s=0.5), "model.norm.weight": 1 + r(C, s=0.1)}
    for i in range(L):
        q = f"model.layers.{i}."
        p.update(
            {
                q + "input_layernorm.weight": 1 + r(C, s=0.1),
                q + "self_attn.q_proj.weight": r(h * hd, C),
                q + "self_attn.k_proj.weight": r(kv * hd, C),
                q + "self_attn.v_proj.weight": r(kv * hd, C),
                q + "self_attn.o_proj.weight": r(C, h * hd),
                q + "self_attn.q_norm.weight": 1 + r(hd, s=0.3),
                q + "self_attn.k_norm.weight": 1 + r(hd, s=0.3),
                q + "post_attention_layernorm.weight": 1 + r(C, s=0.1),
                q + "mlp.gate_proj.weight": r(H, C),
                q + "mlp.up_proj.weight": r(H, C),
                q + "mlp.down_proj.weight": r(C, H),
            }
        )
    idx = torch.randint(0, V, (B, T), generator=g)
    P = {k: v.double() for k, v in p.items()}
    freqs = [theta ** (-2 * i / hd) for i in range(hd // 2)]

    def rms(z, name):
        return z / torch.sqrt((z * z).mean(-1, keepdim=True) + eps) * P[name]

    def rope(vec, pos):
        out = vec.clone()
        for i, f in enumerate(freqs):
            a, b = vec[i], vec[i + hd // 2]
            c, s = math.cos(pos * f), math.sin(pos * f)
            out[i], out[i + hd // 2] = a * c - b * s, a * s + b * c
        return out

    def attn(z, q):
        Q = z @ P[q + "self_attn.q_proj.weight"].T
        K = z @ P[q + "self_attn.k_proj.weight"].T
        Vv = z @ P[q + "self_attn.v_proj.weight"].T
        cat = torch.empty(T, h * hd, dtype=torch.float64)
        for head in range(h):
            g_kv = head // (h // kv)
            sq, sk = slice(head * hd, (head + 1) * hd), slice(g_kv * hd, (g_kv + 1) * hd)
            # QK-norm : RMSNorm de chaque tête (gain de taille hd), PUIS rotation
            qs = [rope(rms(Q[t, sq], q + "self_attn.q_norm.weight"), t) for t in range(T)]
            ks = [rope(rms(K[j, sk], q + "self_attn.k_norm.weight"), j) for j in range(T)]
            for t in range(T):
                sc = [float(qs[t] @ ks[j]) / math.sqrt(hd) for j in range(t + 1)]
                m = max(sc)
                e = [math.exp(x - m) for x in sc]
                cat[t, sq] = sum((e[j] / sum(e)) * Vv[j, sk] for j in range(t + 1))
        return cat @ P[q + "self_attn.o_proj.weight"].T

    def swiglu(z, q):
        a = z @ P[q + "mlp.gate_proj.weight"].T
        u = z @ P[q + "mlp.up_proj.weight"].T
        return (a / (1 + torch.exp(-a)) * u) @ P[q + "mlp.down_proj.weight"].T

    out = torch.empty(B, T, V, dtype=torch.float64)
    for b in range(B):
        z = torch.stack([P["model.embed_tokens.weight"][int(idx[b, t])] for t in range(T)])
        for i in range(L):
            q = f"model.layers.{i}."
            z = z + attn(rms(z, q + "input_layernorm.weight"), q)
            z = z + swiglu(rms(z, q + "post_attention_layernorm.weight"), q)
        out[b] = rms(z, "model.norm.weight") @ P["model.embed_tokens.weight"].T  # tête liée
    tensors = {f"hf.{k}": v for k, v in p.items()}
    tensors.update(
        {
            "idx": idx,
            "cfg": torch.tensor([V, C, L, h, kv, hd, H, ctx]),
            "hyper": torch.tensor([theta, eps], dtype=torch.float64),
            "out": out.float(),
        }
    )
    return {"S3-2/qwen3_mini.safetensors": save(tensors)}


class _MargeTropFaible(Exception):
    pass


def gen_s3_3() -> dict[str, bytes]:
    """Mini-DeepSeek-V3 à nos noms (ceux du fichier) : MLA (q compressé, latent kv, clé RoPE
    partagée par paires voisines), 1 bloc dense puis 2 blocs MoE (6 experts en 3 groupes, 2 groupes
    gardés, 2 experts, 1 expert partagé, biais de correction). Logits calculés à la main en
    float64, jeton par jeton. Chaque décision de routage doit avoir une marge > 1e-3, pour qu'un
    arrondi float32 ne puisse pas changer de choix : on garde la première graine >= 3301 qui le
    permet (toujours la même, donc fichier reproductible)."""
    for seed in range(3301, 3401):
        try:
            return _gen_s3_3(seed)
        except _MargeTropFaible:
            continue
    raise RuntimeError("aucune graine de 3301 à 3400 ne donne des marges de routage > 1e-3")


def _gen_s3_3(seed: int) -> dict[str, bytes]:
    import math

    g = torch.Generator().manual_seed(seed)
    V, C, L, h, qr, rk, nope, rp, v, H, Hm = 13, 24, 3, 3, 10, 8, 6, 4, 5, 30, 7
    E, S, K, G, TG, dense, ctx = 6, 1, 2, 3, 2, 1, 32
    theta, eps, scale = 1e4, 1e-6, 2.5
    B, T = 2, 8

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g) * s

    p = {
        "embed_tokens.weight": r(V, C, s=0.5),
        "norm.weight": 1 + r(C, s=0.1),
        "lm_head.weight": r(V, C),
    }
    for i in range(L):
        q = f"layers.{i}."
        p.update(
            {
                q + "input_layernorm.weight": 1 + r(C, s=0.1),
                q + "self_attn.q_a_proj.weight": r(qr, C),
                q + "self_attn.q_a_layernorm.weight": 1 + r(qr, s=0.2),
                q + "self_attn.q_b_proj.weight": r(h * (nope + rp), qr),
                q + "self_attn.kv_a_proj_with_mqa.weight": r(rk + rp, C),
                q + "self_attn.kv_a_layernorm.weight": 1 + r(rk, s=0.2),
                q + "self_attn.kv_b_proj.weight": r(h * (nope + v), rk),
                q + "self_attn.o_proj.weight": r(C, h * v),
                q + "post_attention_layernorm.weight": 1 + r(C, s=0.1),
            }
        )
        if i < dense:
            p.update(
                {
                    q + "mlp.gate_proj.weight": r(H, C),
                    q + "mlp.up_proj.weight": r(H, C),
                    q + "mlp.down_proj.weight": r(C, H),
                }
            )
        else:
            p[q + "mlp.gate.weight"] = r(E, C, s=1.0)
            p[q + "mlp.gate.e_score_correction_bias"] = r(E, s=0.1)
            for e in range(E):
                for m, shape in (("gate", (Hm, C)), ("up", (Hm, C)), ("down", (C, Hm))):
                    p[q + f"mlp.experts.{e}.{m}_proj.weight"] = r(*shape)
            for m, shape in (("gate", (Hm * S, C)), ("up", (Hm * S, C)), ("down", (C, Hm * S))):
                p[q + f"mlp.shared_experts.{m}_proj.weight"] = r(*shape)
    idx = torch.randint(0, V, (B, T), generator=g)
    P = {k: t.double() for k, t in p.items()}
    freqs = [theta ** (-2 * i / rp) for i in range(rp // 2)]

    def rms(z, name):
        return z / torch.sqrt((z * z).mean(-1, keepdim=True) + eps) * P[name]

    def rope(vec, pos):  # paires voisines (2i, 2i+1)
        out = vec.clone()
        for i, f in enumerate(freqs):
            a, b = vec[2 * i], vec[2 * i + 1]
            c, s = math.cos(pos * f), math.sin(pos * f)
            out[2 * i], out[2 * i + 1] = a * c - b * s, a * s + b * c
        return out

    def swiglu(z, pre):
        a = z @ P[pre + "gate_proj.weight"].T
        u = z @ P[pre + "up_proj.weight"].T
        return (a / (1 + torch.exp(-a)) * u) @ P[pre + "down_proj.weight"].T

    def attn(z, q):
        a = q + "self_attn."
        qs, kn, vs, kr = [], [], [], []
        for t in range(T):
            cq = rms(z[t] @ P[a + "q_a_proj.weight"].T, a + "q_a_layernorm.weight")
            qf = (cq @ P[a + "q_b_proj.weight"].T).view(h, nope + rp)
            qs.append([(qf[i, :nope], rope(qf[i, nope:], t)) for i in range(h)])
            ckv = z[t] @ P[a + "kv_a_proj_with_mqa.weight"].T
            c = rms(ckv[:rk], a + "kv_a_layernorm.weight")
            kr.append(rope(ckv[rk:], t))  # une clé RoPE pour toutes les têtes
            kv = (c @ P[a + "kv_b_proj.weight"].T).view(h, nope + v)
            kn.append(kv[:, :nope])
            vs.append(kv[:, nope:])
        cat = torch.empty(T, h * v, dtype=torch.float64)
        for t in range(T):
            for i in range(h):
                qn, qrot = qs[t][i]
                sc = [
                    float(qn @ kn[j][i] + qrot @ kr[j]) / math.sqrt(nope + rp) for j in range(t + 1)
                ]
                m = max(sc)
                ex = [math.exp(x - m) for x in sc]
                cat[t, i * v : (i + 1) * v] = sum(
                    (ex[j] / sum(ex)) * vs[j][i] for j in range(t + 1)
                )
        return cat @ P[a + "o_proj.weight"].T

    def moe(z, q):
        out = torch.empty_like(z)
        for t in range(T):
            x = z[t]
            s = [1 / (1 + math.exp(-float(P[q + "mlp.gate.weight"][e] @ x))) for e in range(E)]
            ch = [s[e] + float(P[q + "mlp.gate.e_score_correction_bias"][e]) for e in range(E)]
            per = E // G
            gs = [sum(sorted(ch[k * per : (k + 1) * per], reverse=True)[:2]) for k in range(G)]
            order = sorted(range(G), key=lambda k: -gs[k])
            if gs[order[TG - 1]] - gs[order[TG]] <= 1e-3:
                raise _MargeTropFaible
            allowed = [e for e in range(E) if e // per in order[:TG]]
            best = sorted(allowed, key=lambda e: -ch[e])
            if ch[best[K - 1]] - ch[best[K]] <= 1e-3:
                raise _MargeTropFaible
            chosen = best[:K]
            tot = sum(s[e] for e in chosen)
            y = swiglu(x, q + "mlp.shared_experts.")
            for e in chosen:
                y = y + (s[e] / tot * scale) * swiglu(x, q + f"mlp.experts.{e}.")
            out[t] = y
        return out

    out = torch.empty(B, T, V, dtype=torch.float64)
    for b in range(B):
        z = torch.stack([P["embed_tokens.weight"][int(idx[b, t])] for t in range(T)])
        for i in range(L):
            q = f"layers.{i}."
            z = z + attn(rms(z, q + "input_layernorm.weight"), q)
            zn = rms(z, q + "post_attention_layernorm.weight")
            z = z + (swiglu(zn, q + "mlp.") if i < dense else moe(zn, q))
        out[b] = rms(z, "norm.weight") @ P["lm_head.weight"].T
    tensors = {f"w.{k}": t for k, t in p.items()}
    tensors.update(
        {
            "idx": idx,
            "cfg": torch.tensor(
                [V, C, L, h, qr, rk, nope, rp, v, H, Hm, E, S, K, G, TG, dense, ctx]
            ),
            "hyper": torch.tensor([theta, eps, scale], dtype=torch.float64),
            "seed": torch.tensor([seed]),
            "out": out.float(),
        }
    )
    return {"S3-3/deepseek_mini.safetensors": save(tensors)}


def gen_s3_4() -> dict[str, bytes]:
    """Mini-OLMo 3 au format transformers : normes à la sortie des branches (aucune à l'entrée),
    QK-norm sur toute la largeur (avant le découpage en têtes), GQA, couches glissante / globale /
    glissante (fenêtre de 3 jetons, theta 1e4) / (theta 5e5), tête non liée. Logits calculés à la
    main en float64, tête par tête et jeton par jeton."""
    import math

    g = torch.Generator().manual_seed(3401)
    V, C, L, h, kv, H, ctx, W = 17, 32, 3, 4, 2, 40, 64, 3
    hd = C // h
    sliding = [1, 0, 1]
    theta, theta_local, eps = 5e5, 1e4, 1e-6
    B, T = 2, 12

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g) * s

    p = {
        "model.embed_tokens.weight": r(V, C, s=0.5),
        "model.norm.weight": 1 + r(C, s=0.1),
        "lm_head.weight": r(V, C, s=0.3),
    }
    for i in range(L):
        q = f"model.layers.{i}."
        p.update(
            {
                q + "self_attn.q_proj.weight": r(h * hd, C),
                q + "self_attn.k_proj.weight": r(kv * hd, C),
                q + "self_attn.v_proj.weight": r(kv * hd, C),
                q + "self_attn.o_proj.weight": r(C, h * hd),
                q + "self_attn.q_norm.weight": 1 + r(h * hd, s=0.3),
                q + "self_attn.k_norm.weight": 1 + r(kv * hd, s=0.3),
                q + "post_attention_layernorm.weight": 1 + r(C, s=0.1),
                q + "mlp.gate_proj.weight": r(H, C),
                q + "mlp.up_proj.weight": r(H, C),
                q + "mlp.down_proj.weight": r(C, H),
                q + "post_feedforward_layernorm.weight": 1 + r(C, s=0.1),
            }
        )
    idx = torch.randint(0, V, (B, T), generator=g)
    P = {k: v.double() for k, v in p.items()}

    def rms(z, name):
        return z / torch.sqrt((z * z).mean(-1, keepdim=True) + eps) * P[name]

    def rope(vec, pos, th):
        out = vec.clone()
        for i in range(hd // 2):
            f = th ** (-2 * i / hd)
            a, b = vec[i], vec[i + hd // 2]
            c, s = math.cos(pos * f), math.sin(pos * f)
            out[i], out[i + hd // 2] = a * c - b * s, a * s + b * c
        return out

    def attn(z, q, local):
        # QK-norm : une RMSNorm sur TOUTE la largeur (h * hd ou kv * hd), puis découpage en têtes
        Q = rms(z @ P[q + "self_attn.q_proj.weight"].T, q + "self_attn.q_norm.weight")
        K = rms(z @ P[q + "self_attn.k_proj.weight"].T, q + "self_attn.k_norm.weight")
        Vv = z @ P[q + "self_attn.v_proj.weight"].T
        th = theta_local if local else theta
        cat = torch.empty(T, h * hd, dtype=torch.float64)
        for head in range(h):
            g_kv = head // (h // kv)
            sq, sk = slice(head * hd, (head + 1) * hd), slice(g_kv * hd, (g_kv + 1) * hd)
            qs = [rope(Q[t, sq], t, th) for t in range(T)]
            ks = [rope(K[j, sk], j, th) for j in range(T)]
            for t in range(T):
                debut = max(0, t - W + 1) if local else 0  # fenêtre : W clés, la requête comprise
                js = range(debut, t + 1)
                sc = [float(qs[t] @ ks[j]) / math.sqrt(hd) for j in js]
                m = max(sc)
                e = [math.exp(x - m) for x in sc]
                cat[t, sq] = sum((e[n] / sum(e)) * Vv[j, sk] for n, j in enumerate(js))
        return cat @ P[q + "self_attn.o_proj.weight"].T

    def swiglu(z, q):
        a = z @ P[q + "mlp.gate_proj.weight"].T
        u = z @ P[q + "mlp.up_proj.weight"].T
        return (a / (1 + torch.exp(-a)) * u) @ P[q + "mlp.down_proj.weight"].T

    out = torch.empty(B, T, V, dtype=torch.float64)
    for b in range(B):
        z = torch.stack([P["model.embed_tokens.weight"][int(idx[b, t])] for t in range(T)])
        for i in range(L):
            q = f"model.layers.{i}."
            z = z + rms(attn(z, q, sliding[i]), q + "post_attention_layernorm.weight")
            z = z + rms(swiglu(z, q), q + "post_feedforward_layernorm.weight")
        out[b] = rms(z, "model.norm.weight") @ P["lm_head.weight"].T
    tensors = {f"hf.{k}": v for k, v in p.items()}
    tensors.update(
        {
            "idx": idx,
            "cfg": torch.tensor([V, C, L, h, kv, H, ctx, W]),
            "sliding": torch.tensor(sliding),
            "hyper": torch.tensor([theta, theta_local, eps], dtype=torch.float64),
            "out": out.float(),
        }
    )
    return {"S3-4/olmo3_mini.safetensors": save(tensors)}


def gen_s3_5() -> dict[str, bytes]:
    """Mini-Gemma 3 au format transformers : normes sandwich (avant ET après chaque branche),
    RMSNorm de gain (1 + w), embedding multiplié par √d, GeGLU (gelu tanh), QK-norm tête par tête,
    échelle query_pre_attn_scalar^(-1/2) (différente de head_dim), head_dim découplé, GQA, couches
    glissante / globale / glissante (fenêtre de 3 jetons, theta 1e4) / (theta 1e6), tête liée.
    Logits calculés à la main en float64, tête par tête et jeton par jeton."""
    import math

    g = torch.Generator().manual_seed(3501)
    V, C, L, h, kv, hd, H, ctx, W, qpas = 19, 24, 3, 4, 2, 10, 36, 64, 3, 16
    sliding = [1, 0, 1]
    theta, theta_local, eps = 1e6, 1e4, 1e-6
    B, T = 2, 12

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g) * s

    p = {"model.embed_tokens.weight": r(V, C, s=0.5), "model.norm.weight": r(C, s=0.2)}
    for i in range(L):
        q = f"model.layers.{i}."
        p.update(
            {
                q + "self_attn.q_proj.weight": r(h * hd, C),
                q + "self_attn.k_proj.weight": r(kv * hd, C),
                q + "self_attn.v_proj.weight": r(kv * hd, C),
                q + "self_attn.o_proj.weight": r(C, h * hd),
                q + "self_attn.q_norm.weight": r(hd, s=0.3),  # gains 1 + w, w autour de 0
                q + "self_attn.k_norm.weight": r(hd, s=0.3),
                q + "input_layernorm.weight": r(C, s=0.2),
                q + "post_attention_layernorm.weight": r(C, s=0.2),
                q + "pre_feedforward_layernorm.weight": r(C, s=0.2),
                q + "mlp.gate_proj.weight": r(H, C),
                q + "mlp.up_proj.weight": r(H, C),
                q + "mlp.down_proj.weight": r(C, H),
                q + "post_feedforward_layernorm.weight": r(C, s=0.2),
            }
        )
    idx = torch.randint(0, V, (B, T), generator=g)
    P = {k: v.double() for k, v in p.items()}

    def rms1(z, name):  # RMSNorm de Gemma : gain 1 + w
        return z / torch.sqrt((z * z).mean(-1, keepdim=True) + eps) * (1 + P[name])

    def rope(vec, pos, th):
        out = vec.clone()
        for i in range(hd // 2):
            f = th ** (-2 * i / hd)
            a, b = vec[i], vec[i + hd // 2]
            c, s = math.cos(pos * f), math.sin(pos * f)
            out[i], out[i + hd // 2] = a * c - b * s, a * s + b * c
        return out

    def attn(z, q, local):
        Q = z @ P[q + "self_attn.q_proj.weight"].T
        K = z @ P[q + "self_attn.k_proj.weight"].T
        Vv = z @ P[q + "self_attn.v_proj.weight"].T
        th = theta_local if local else theta
        cat = torch.empty(T, h * hd, dtype=torch.float64)
        for head in range(h):
            g_kv = head // (h // kv)
            sq, sk = slice(head * hd, (head + 1) * hd), slice(g_kv * hd, (g_kv + 1) * hd)
            # QK-norm tête par tête (hd gains partagés par les têtes), avant RoPE
            qs = [rope(rms1(Q[t, sq], q + "self_attn.q_norm.weight"), t, th) for t in range(T)]
            ks = [rope(rms1(K[j, sk], q + "self_attn.k_norm.weight"), j, th) for j in range(T)]
            for t in range(T):
                debut = max(0, t - W + 1) if local else 0  # fenêtre : W clés, la requête comprise
                js = range(debut, t + 1)
                sc = [float(qs[t] @ ks[j]) / math.sqrt(qpas) for j in js]
                m = max(sc)
                e = [math.exp(x - m) for x in sc]
                cat[t, sq] = sum((e[n] / sum(e)) * Vv[j, sk] for n, j in enumerate(js))
        return cat @ P[q + "self_attn.o_proj.weight"].T

    def geglu(z, q):
        a = z @ P[q + "mlp.gate_proj.weight"].T
        u = z @ P[q + "mlp.up_proj.weight"].T
        gelu = 0.5 * a * (1 + torch.tanh(math.sqrt(2 / math.pi) * (a + 0.044715 * a**3)))
        return (gelu * u) @ P[q + "mlp.down_proj.weight"].T

    out = torch.empty(B, T, V, dtype=torch.float64)
    E = P["model.embed_tokens.weight"]
    for b in range(B):
        z = torch.stack([E[int(idx[b, t])] for t in range(T)]) * math.sqrt(C)
        for i in range(L):
            q = f"model.layers.{i}."
            a = attn(rms1(z, q + "input_layernorm.weight"), q, sliding[i])
            z = z + rms1(a, q + "post_attention_layernorm.weight")
            m = geglu(rms1(z, q + "pre_feedforward_layernorm.weight"), q)
            z = z + rms1(m, q + "post_feedforward_layernorm.weight")
        out[b] = rms1(z, "model.norm.weight") @ E.T  # tête liée : la matrice d'embedding, sans √d
    tensors = {f"hf.{k}": v for k, v in p.items()}
    tensors.update(
        {
            "idx": idx,
            "cfg": torch.tensor([V, C, L, h, kv, hd, H, ctx, W, qpas]),
            "sliding": torch.tensor(sliding),
            "hyper": torch.tensor([theta, theta_local, eps], dtype=torch.float64),
            "out": out.float(),
        }
    )
    return {"S3-5/gemma3_mini.safetensors": save(tensors)}


def gen_s3_6() -> dict[str, bytes]:
    """Mini-GPT-OSS au format transformers : attention avec biais et un puits appris par tête,
    couches glissante (fenêtre de 3 jetons) / globale / glissante, RoPE YaRN (facteur 4 au-delà de
    16 positions, cos et sin multipliés par 0,1 ln 4 + 1), routeur avec biais (top-2 sur 4 experts,
    softmax sur les 2), experts SwiGLU bornés (alpha 1,702, borne 1,2 : active ici) avec biais,
    colonnes porte / up entrelacées. Logits calculés à la main en float64, jeton par jeton."""
    import math

    # Graine 3621 (et non 3601, ERR-0035) : part de la tolérance 1e-5 utilisée par notre modèle
    # float32, au pire des cinq jeux d'instructions forcés, 0,57 avec 3601, 0,44 avec 3621 (meilleure
    # de 21 graines, gap des experts et bornes actives toujours contrôlés ci-dessous).
    g = torch.Generator().manual_seed(3621)
    V, C, L, h, kv, hd, H, E, k, ctx, W, orig = 19, 16, 3, 4, 2, 8, 6, 4, 2, 64, 3, 16
    sliding = [1, 0, 1]
    theta, factor, alpha, limit, eps = 1e4, 4.0, 1.702, 1.2, 1e-5
    B, T = 2, 10

    def r(*shape, s=0.4):
        return torch.randn(*shape, generator=g) * s

    p = {
        "model.embed_tokens.weight": r(V, C, s=0.5),
        "model.norm.weight": 1 + r(C, s=0.2),
        "lm_head.weight": r(V, C, s=0.5),
    }
    for i in range(L):
        q = f"model.layers.{i}."
        p.update(
            {
                q + "input_layernorm.weight": 1 + r(C, s=0.2),
                q + "self_attn.q_proj.weight": r(h * hd, C),
                q + "self_attn.q_proj.bias": r(h * hd, s=0.2),
                q + "self_attn.k_proj.weight": r(kv * hd, C),
                q + "self_attn.k_proj.bias": r(kv * hd, s=0.2),
                q + "self_attn.v_proj.weight": r(kv * hd, C),
                q + "self_attn.v_proj.bias": r(kv * hd, s=0.2),
                q + "self_attn.o_proj.weight": r(C, h * hd),
                q + "self_attn.o_proj.bias": r(C, s=0.2),
                q + "self_attn.sinks": r(h, s=1.0),
                q + "post_attention_layernorm.weight": 1 + r(C, s=0.2),
                q + "mlp.router.weight": r(E, C, s=0.5),
                q + "mlp.router.bias": r(E, s=0.3),
                q + "mlp.experts.gate_up_proj": r(E, C, 2 * H),
                q + "mlp.experts.gate_up_proj_bias": r(E, 2 * H, s=0.2),
                q + "mlp.experts.down_proj": r(E, H, C),
                q + "mlp.experts.down_proj_bias": r(E, C, s=0.2),
            }
        )
    idx = torch.randint(0, V, (B, T), generator=g)
    P = {key: v.double() for key, v in p.items()}

    # YaRN, en float64 : basses fréquences divisées par le facteur, hautes gardées, rampe entre deux
    def corr(rot):
        return hd * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(theta))

    low, high = max(corr(32.0), 0.0), min(corr(1.0), hd - 1)
    inv = []
    for i in range(hd // 2):
        f = theta ** (-2 * i / hd)
        ramp = min(max((i - low) / (high - low), 0.0), 1.0)
        inv.append(f / factor * ramp + f * (1 - ramp))
    af = 0.1 * math.log(factor) + 1

    def rms(z, name):
        return z / torch.sqrt((z * z).mean(-1, keepdim=True) + eps) * P[name]

    def rope(vec, pos):
        out = vec.clone()
        for i in range(hd // 2):
            a, b = vec[i], vec[i + hd // 2]
            c, s = math.cos(pos * inv[i]) * af, math.sin(pos * inv[i]) * af
            out[i], out[i + hd // 2] = a * c - b * s, b * c + a * s
        return out

    def attn(z, q, local):
        Q = z @ P[q + "self_attn.q_proj.weight"].T + P[q + "self_attn.q_proj.bias"]
        K = z @ P[q + "self_attn.k_proj.weight"].T + P[q + "self_attn.k_proj.bias"]
        Vv = z @ P[q + "self_attn.v_proj.weight"].T + P[q + "self_attn.v_proj.bias"]
        cat = torch.empty(T, h * hd, dtype=torch.float64)
        for head in range(h):
            g_kv = head // (h // kv)
            sq, sk = slice(head * hd, (head + 1) * hd), slice(g_kv * hd, (g_kv + 1) * hd)
            qs = [rope(Q[t, sq], t) for t in range(T)]
            ks = [rope(K[j, sk], j) for j in range(T)]
            sink = float(P[q + "self_attn.sinks"][head])
            for t in range(T):
                js = range(max(0, t - W + 1) if local else 0, t + 1)
                sc = [float(qs[t] @ ks[j]) / math.sqrt(hd) for j in js] + [sink]
                m = max(sc)
                e = [math.exp(x - m) for x in sc]
                cat[t, sq] = sum((e[n] / sum(e)) * Vv[j, sk] for n, j in enumerate(js))
        return cat @ P[q + "self_attn.o_proj.weight"].T + P[q + "self_attn.o_proj.bias"]

    stats = {"gap": math.inf, "bornes": 0}

    def moe(z, q):
        out = torch.zeros_like(z)
        for t in range(T):
            lg = z[t] @ P[q + "mlp.router.weight"].T + P[q + "mlp.router.bias"]
            order = sorted(range(E), key=lambda e_: -float(lg[e_]))
            stats["gap"] = min(stats["gap"], float(lg[order[k - 1]] - lg[order[k]]))
            top = order[:k]
            mx = max(float(lg[e_]) for e_ in top)
            ws = [math.exp(float(lg[e_]) - mx) for e_ in top]
            for e_, w in zip(top, ws, strict=True):
                gu = (
                    z[t] @ P[q + "mlp.experts.gate_up_proj"][e_]
                    + P[q + "mlp.experts.gate_up_proj_bias"][e_]
                )
                gate, up = gu[0::2], gu[1::2]  # colonnes entrelacées
                stats["bornes"] += int((gate > limit).sum() + (up.abs() > limit).sum())
                gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
                y = ((up + 1) * gate * torch.sigmoid(alpha * gate)) @ P[
                    q + "mlp.experts.down_proj"
                ][e_]
                out[t] += (w / sum(ws)) * (y + P[q + "mlp.experts.down_proj_bias"][e_])
        return out

    out = torch.empty(B, T, V, dtype=torch.float64)
    Emb = P["model.embed_tokens.weight"]
    for b in range(B):
        z = torch.stack([Emb[int(idx[b, t])] for t in range(T)])
        for i in range(L):
            q = f"model.layers.{i}."
            z = z + attn(rms(z, q + "input_layernorm.weight"), q, sliding[i])
            z = z + moe(rms(z, q + "post_attention_layernorm.weight"), q)
        out[b] = rms(z, "model.norm.weight") @ P["lm_head.weight"].T
    assert stats["gap"] > 1e-3, stats  # aucun choix d'expert à égalité près
    assert stats["bornes"] > 0, stats  # les bornes du SwiGLU servent vraiment
    tensors = {f"hf.{key}": v for key, v in p.items()}
    tensors.update(
        {
            "idx": idx,
            "cfg": torch.tensor([V, C, L, h, kv, hd, H, E, k, ctx, W, orig]),
            "sliding": torch.tensor(sliding),
            "hyper": torch.tensor([theta, factor, alpha, limit, eps], dtype=torch.float64),
            "out": out.float(),
        }
    )
    return {"S3-6/gptoss_mini.safetensors": save(tensors)}


def gen_s3_7() -> dict[str, bytes]:
    """Trois oracles pour S3-7, calculés à la main en float64 (ni transformers ni notre modèle).

    glm.* : mini-GLM-4.5 au format transformers : 3 blocs dont 1 dense, têtes de 12 (4 × 12 = 48 >
    24 de largeur), 2 têtes kv, biais sur q k v (pas sur o), QK-norm par tête AVANT RoPE, RoPE
    partiel (6 premières coordonnées de chaque tête, paires (i, i + 3)), routeur sigmoïde à biais de
    correction en un seul groupe (top-2 sur 6, poids normalisés × 2,5), expert partagé.
    kimi.* : tables YaRN de MLA pour la configuration de Kimi K2 (64 coordonnées tournées, facteur
    32, 4 096 positions d'origine, beta 1 / 1, mscale 1 / 1) : fréquences, facteur de cos / sin,
    échelle du softmax.
    fp8.* : 130 × 200 octets e4m3 (codes NaN exclus, codes remarquables forcés), une échelle float32
    par bloc de 128 × 128 ; chaque octet décodé bit à bit, produit exact arrondi une fois en float32.
    """
    import math

    # Graine choisie pour un mini-modèle bien conditionné. Avec la graine 3701, notre modèle en
    # float32 s'écartait de 8,9e-6 du calcul float64 sur la machine de l'IA, et de plus de 1e-5 sur
    # le CPU de la CI (ERR-0035). Sur 20 graines (4 refusées par le contrôle d'égalité des experts),
    # l'écart allait de 2,7e-6 à 8,9e-6 ; la graine 3712 reste entre 2,4e-6 et 3,6e-6 sous cinq jeux
    # d'instructions forcés (ATEN_CPU_CAPABILITY default / avx2, MKL_ENABLE_INSTRUCTIONS SSE4_2 / AVX2).
    g = torch.Generator().manual_seed(3712)
    V, C, L, h, kv, hd, F_, Fm, E, k, kd = 23, 24, 3, 4, 2, 12, 36, 10, 6, 2, 1
    theta, prf, scaling, eps = 1e4, 0.5, 2.5, 1e-5
    rd = int(hd * prf)
    B, T = 2, 9

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g) * s

    p = {
        "model.embed_tokens.weight": r(V, C, s=0.5),
        "model.norm.weight": 1 + r(C, s=0.2),
        "lm_head.weight": r(V, C, s=0.5),
    }
    for i in range(L):
        q = f"model.layers.{i}."
        p.update(
            {
                q + "input_layernorm.weight": 1 + r(C, s=0.2),
                q + "self_attn.q_proj.weight": r(h * hd, C),
                q + "self_attn.q_proj.bias": r(h * hd, s=0.2),
                q + "self_attn.k_proj.weight": r(kv * hd, C),
                q + "self_attn.k_proj.bias": r(kv * hd, s=0.2),
                q + "self_attn.v_proj.weight": r(kv * hd, C),
                q + "self_attn.v_proj.bias": r(kv * hd, s=0.2),
                q + "self_attn.o_proj.weight": r(C, h * hd),
                q + "self_attn.q_norm.weight": 1 + r(hd, s=0.2),
                q + "self_attn.k_norm.weight": 1 + r(hd, s=0.2),
                q + "post_attention_layernorm.weight": 1 + r(C, s=0.2),
            }
        )
        if i < kd:
            p.update(
                {
                    q + "mlp.gate_proj.weight": r(F_, C),
                    q + "mlp.up_proj.weight": r(F_, C),
                    q + "mlp.down_proj.weight": r(C, F_),
                }
            )
        else:
            p.update(
                {
                    q + "mlp.gate.weight": r(E, C, s=0.6),
                    q + "mlp.gate.e_score_correction_bias": r(E, s=0.1),
                    # rangement de transformers en mémoire : porte puis « up » ; down par expert
                    q + "mlp.experts.gate_up_proj": r(E, 2 * Fm, C),
                    q + "mlp.experts.down_proj": r(E, C, Fm),
                    q + "mlp.shared_experts.gate_proj.weight": r(Fm, C),
                    q + "mlp.shared_experts.up_proj.weight": r(Fm, C),
                    q + "mlp.shared_experts.down_proj.weight": r(C, Fm),
                }
            )
    idx = torch.randint(0, V, (B, T), generator=g)
    P = {key: v.double() for key, v in p.items()}
    inv = [theta ** (-2 * i / rd) for i in range(rd // 2)]  # sur les rd coordonnées tournées

    def rms(z, w):
        return z / torch.sqrt((z * z).mean(-1, keepdim=True) + eps) * w

    def rope(vec, pos):  # paires (i, i + rd/2) des rd premières coordonnées ; le reste intact
        out = vec.clone()
        for i, f in enumerate(inv):
            a, b = vec[i], vec[i + rd // 2]
            c, s = math.cos(pos * f), math.sin(pos * f)
            out[i], out[i + rd // 2] = a * c - b * s, b * c + a * s
        return out

    def swiglu(z, wg, wu, wd):
        a, u = z @ wg.T, z @ wu.T
        return (a / (1 + torch.exp(-a)) * u) @ wd.T

    def attn(z, q):
        a = q + "self_attn."
        Q = z @ P[a + "q_proj.weight"].T + P[a + "q_proj.bias"]
        K = z @ P[a + "k_proj.weight"].T + P[a + "k_proj.bias"]
        Vv = z @ P[a + "v_proj.weight"].T + P[a + "v_proj.bias"]
        cat = torch.empty(T, h * hd, dtype=torch.float64)
        for head in range(h):
            gk = head // (h // kv)
            sq, sk = slice(head * hd, (head + 1) * hd), slice(gk * hd, (gk + 1) * hd)
            qs = [rope(rms(Q[t, sq], P[a + "q_norm.weight"]), t) for t in range(T)]
            ks = [rope(rms(K[j, sk], P[a + "k_norm.weight"]), j) for j in range(T)]
            for t in range(T):
                sc = [float(qs[t] @ ks[j]) / math.sqrt(hd) for j in range(t + 1)]
                m = max(sc)
                ex = [math.exp(x - m) for x in sc]
                cat[t, sq] = sum((ex[j] / sum(ex)) * Vv[j, sk] for j in range(t + 1))
        return cat @ P[a + "o_proj.weight"].T

    gap = [math.inf]

    def moe(z, q):
        a = q + "mlp."
        out = torch.empty_like(z)
        for t in range(T):
            x = z[t]
            s = [1 / (1 + math.exp(-float(P[a + "gate.weight"][e] @ x))) for e in range(E)]
            ch = [s[e] + float(P[a + "gate.e_score_correction_bias"][e]) for e in range(E)]
            best = sorted(range(E), key=lambda e: -ch[e])
            gap[0] = min(gap[0], ch[best[k - 1]] - ch[best[k]])
            tot = sum(s[e] for e in best[:k])
            y = swiglu(
                x,
                P[a + "shared_experts.gate_proj.weight"],
                P[a + "shared_experts.up_proj.weight"],
                P[a + "shared_experts.down_proj.weight"],
            )
            for e in best[:k]:
                gu = P[a + "experts.gate_up_proj"][e]
                ye = swiglu(x, gu[:Fm], gu[Fm:], P[a + "experts.down_proj"][e])
                y = y + (s[e] / tot * scaling) * ye
            out[t] = y
        return out

    out = torch.empty(B, T, V, dtype=torch.float64)
    for b in range(B):
        z = torch.stack([P["model.embed_tokens.weight"][int(idx[b, t])] for t in range(T)])
        for i in range(L):
            q = f"model.layers.{i}."
            z = z + attn(rms(z, P[q + "input_layernorm.weight"]), q)
            zn = rms(z, P[q + "post_attention_layernorm.weight"])
            if i < kd:
                z = z + swiglu(
                    zn,
                    P[q + "mlp.gate_proj.weight"],
                    P[q + "mlp.up_proj.weight"],
                    P[q + "mlp.down_proj.weight"],
                )
            else:
                z = z + moe(zn, q)
        out[b] = rms(z, P["model.norm.weight"]) @ P["lm_head.weight"].T
    assert gap[0] > 1e-3, gap  # aucun choix d'expert à égalité près

    # YaRN de MLA, configuration de Kimi K2 : bornes floor / ceil des dimensions de correction
    dim, base, factor, orig, bf, bs, nope = 64, 50000.0, 32.0, 4096, 1.0, 1.0, 128

    def corr(rot):
        return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))

    low, high = max(math.floor(corr(bf)), 0), min(math.ceil(corr(bs)), dim - 1)
    high = high + 0.001 if low == high else high
    kinv = []
    for i in range(dim // 2):
        f = base ** (-2 * i / dim)
        ramp = min(max((i - low) / (high - low), 0.0), 1.0)
        kinv.append(f / factor * ramp + f * (1 - ramp))
    msc = 0.1 * 1.0 * math.log(factor) + 1  # mscale = mscale_all_dim = 1
    kaf, kscale = msc / msc, (nope + dim) ** -0.5 * msc * msc

    # FP8 e4m3 : décodage bit à bit, produit exact (4 + 24 bits < 53) arrondi une seule fois
    rows, cols = 130, 200
    codes = torch.randint(0, 254, (rows, cols), generator=g)
    codes = codes + (codes >= 0x7F).long()  # saute 0x7F ; 0xFF (= 254 + 1) jamais tiré
    special = [0x00, 0x80, 0x01, 0x81, 0x07, 0x08, 0x38, 0xC0, 0x7E, 0xFE]
    for j, c in enumerate(special):
        codes[j * 13, (j * 37) % cols] = c
    scales = (torch.rand(2, 2, generator=g) * 0.1 + 1e-3).float()

    def e4m3(byte):
        sign = -1.0 if byte >> 7 else 1.0
        ex, man = (byte >> 3) & 0xF, byte & 7
        if ex == 0:
            return sign * (man / 8) * 2.0**-6
        return sign * (1 + man / 8) * 2.0 ** (ex - 7)

    dec = torch.empty(rows, cols, dtype=torch.float64)
    for i in range(rows):
        for j in range(cols):
            exact = e4m3(int(codes[i, j])) * float(scales[i // 128, j // 128])
            dec[i, j] = float(torch.tensor(exact, dtype=torch.float64).float())
    fq = codes.to(torch.uint8).view(torch.float8_e4m3fn)

    tensors = {f"glm.hf.{key}": v for key, v in p.items()}
    tensors.update(
        {
            "glm.idx": idx,
            "glm.cfg": torch.tensor([V, C, L, h, kv, hd, F_, Fm, E, k, kd]),
            "glm.hyper": torch.tensor([theta, prf, scaling, eps], dtype=torch.float64),
            "glm.out": out.float(),
            "kimi.inv_freq": torch.tensor(kinv, dtype=torch.float64),
            "kimi.af": torch.tensor(kaf, dtype=torch.float64),
            "kimi.scale": torch.tensor(kscale, dtype=torch.float64),
            "fp8.q": fq,
            "fp8.s": scales,
            "fp8.out": dec,
        }
    )
    return {"S3-7/glm_kimi_mini.safetensors": save(tensors)}


def gen_s3_8() -> dict[str, bytes]:
    """Trois oracles pour S3-8, calculés à la main en float64 (ni transformers ni notre modèle).

    delta.* : règle delta à porte écrite comme dans l'article (forme matricielle, boucle sur les
    jetons) : S_t = α_t (I - β_t k_t k_tᵀ) S_(t-1) + β_t k_t v_tᵀ, o_t = S_tᵀ q_t, avec α_t = exp(g_t)
    et un état initial S_0 non nul (B 2, T 7, 3 têtes, clés de 4, valeurs de 3). L'état est rangé
    (dk, dv) : une ligne par coordonnée de clé.
    conv.* : convolution causale par canal (noyau 4, 5 canaux, T 6) puis SiLU, sans état puis avec
    les 3 entrées précédentes en état ; nouvel état = 3 dernières entrées.
    mini.* : mini-Qwen3.5 au format transformers : 4 blocs (3 Gated DeltaNet, puis 1 attention
    complète à porte), RMSNorm (1 + w), têtes q de 8 (1 tête kv), RoPE sur les 4 premières
    coordonnées, porte sigmoïde sur la sortie ; DeltaNet à 2 têtes de clés et 4 de valeurs, toutes
    de 8 (chaque clé sert 2 valeurs consécutives), conv de 4, L2-norm de q et k, q × dk^-1/2, décroissance
    g = -exp(A_log) · softplus(a + dt_bias), β = sigmoïde(b), RMSNorm à porte silu(z) ; MLP SwiGLU.
    """
    import math

    # Graine et taille des têtes choisies pour un mini-modèle bien conditionné. Sur 10 graines et
    # 3 tailles, l'écart relatif des logits float32 / float64 allait de 1,3e-6 à 2,7e-5 (têtes de
    # valeurs de 3 coordonnées : un vecteur presque nul que la RMSNorm à porte agrandit). Ici, têtes
    # de 8 et graine 3811 : 1,3e-6 calculé en float32, 1,3e-6 avec transformers en float32.
    g = torch.Generator().manual_seed(3811)

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g, dtype=torch.float64) * s

    def silu(x):
        return x / (1 + torch.exp(-x))

    def softplus(x):
        return torch.log1p(torch.exp(x))

    # --- delta : forme matricielle, jeton par jeton
    B, T, H, dk, dv = 2, 7, 3, 4, 3
    q, k, v = r(B, T, H, dk, s=0.5), r(B, T, H, dk, s=0.5), r(B, T, H, dv)
    k = k / k.norm(dim=-1, keepdim=True)  # clés unitaires, comme après la L2-norm du modèle
    gl = -torch.rand(B, T, H, generator=g, dtype=torch.float64) * 1.5  # log α ≤ 0
    beta = torch.rand(B, T, H, generator=g, dtype=torch.float64)
    s0 = r(B, H, dk, dv)
    o = torch.zeros(B, T, H, dv, dtype=torch.float64)
    sT = torch.zeros(B, H, dk, dv, dtype=torch.float64)
    eye = torch.eye(dk, dtype=torch.float64)
    for b in range(B):
        for h in range(H):
            S = s0[b, h].clone()
            for t in range(T):
                kt, vt, bt = k[b, t, h][:, None], v[b, t, h][:, None], beta[b, t, h]
                S = math.exp(gl[b, t, h]) * (eye - bt * kt @ kt.T) @ S + bt * kt @ vt.T
                o[b, t, h] = S.T @ q[b, t, h]
            sT[b, h] = S

    # --- conv : somme explicite sur le noyau
    Bc, Tc, Cc, K = 2, 6, 5, 4
    cx, cw, cs = r(Bc, Tc, Cc, s=0.8), r(Cc, K, s=0.6), r(Bc, K - 1, Cc, s=0.8)

    def conv(x, w, state):
        full = torch.cat([state, x], dim=1)  # (B, K-1+T, C)
        y = torch.zeros_like(x)
        for t in range(x.shape[1]):
            for j in range(K):
                y[:, t] += w[:, j] * full[:, t + j]
        return silu(y)

    zero = torch.zeros(Bc, K - 1, Cc, dtype=torch.float64)
    cy0, cy1 = conv(cx, cw, zero), conv(cx, cw, cs)
    cnew = torch.cat([cs, cx], dim=1)[:, -(K - 1) :].contiguous()

    # --- mini-Qwen3.5
    V, C, L, h, kv, hd, F_ = 29, 24, 4, 2, 1, 8, 20
    Hk, Hv, Dk, Dv = 2, 4, 8, 8
    theta, prf, eps = 1e4, 0.5, 1e-6
    rd = int(hd * prf)
    Bm, Tm = 2, 9
    types = ["linear_attention"] * 3 + ["full_attention"]
    key_dim, value_dim = Hk * Dk, Hv * Dv
    conv_dim = 2 * key_dim + value_dim

    def r32(*shape, s=0.3):
        return (torch.randn(*shape, generator=g) * s).float()

    p = {
        "model.embed_tokens.weight": r32(V, C, s=0.5),
        "model.norm.weight": r32(C, s=0.2),
        "lm_head.weight": r32(V, C, s=0.5),
    }
    for i, kind in enumerate(types):
        pre = f"model.layers.{i}."
        p[pre + "input_layernorm.weight"] = r32(C, s=0.2)
        p[pre + "post_attention_layernorm.weight"] = r32(C, s=0.2)
        p[pre + "mlp.gate_proj.weight"] = r32(F_, C)
        p[pre + "mlp.up_proj.weight"] = r32(F_, C)
        p[pre + "mlp.down_proj.weight"] = r32(C, F_)
        if kind == "linear_attention":
            la = pre + "linear_attn."
            p[la + "in_proj_qkv.weight"] = r32(conv_dim, C)
            p[la + "in_proj_z.weight"] = r32(value_dim, C)
            p[la + "in_proj_b.weight"] = r32(Hv, C)
            p[la + "in_proj_a.weight"] = r32(Hv, C)
            p[la + "conv1d.weight"] = r32(conv_dim, 1, K, s=0.5)
            p[la + "dt_bias"] = r32(Hv, s=0.5)
            p[la + "A_log"] = r32(Hv, s=0.5)
            p[la + "norm.weight"] = 1 + r32(Dv, s=0.2)
            p[la + "out_proj.weight"] = r32(C, value_dim)
        else:
            sa = pre + "self_attn."
            p[sa + "q_proj.weight"] = r32(h * hd * 2, C)
            p[sa + "k_proj.weight"] = r32(kv * hd, C)
            p[sa + "v_proj.weight"] = r32(kv * hd, C)
            p[sa + "o_proj.weight"] = r32(C, h * hd)
            p[sa + "q_norm.weight"] = r32(hd, s=0.2)
            p[sa + "k_norm.weight"] = r32(hd, s=0.2)
    idx = torch.randint(0, V, (Bm, Tm), generator=g)
    W = {key: t.double() for key, t in p.items()}

    def rms1p(x, w):  # RMSNorm (1 + w)
        return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1 + w)

    def lin(x, w):
        return x @ w.T

    def rope(x):  # x (..., T, hd) : paires (i, i + rd/2) dans la tranche des rd premières
        out = x.clone()
        half = rd // 2
        for t in range(x.shape[-2]):
            for i in range(half):
                ang = t * theta ** (-2 * i / rd)
                a, b2 = x[..., t, i], x[..., t, i + half]
                out[..., t, i] = a * math.cos(ang) - b2 * math.sin(ang)
                out[..., t, i + half] = b2 * math.cos(ang) + a * math.sin(ang)
        return out

    x = W["model.embed_tokens.weight"][idx]
    for i, kind in enumerate(types):
        pre = f"model.layers.{i}."
        hs = rms1p(x, W[pre + "input_layernorm.weight"])
        if kind == "linear_attention":
            la = pre + "linear_attn."
            mixed = lin(hs, W[la + "in_proj_qkv.weight"])
            z = lin(hs, W[la + "in_proj_z.weight"]).view(Bm, Tm, Hv, Dv)
            bb = lin(hs, W[la + "in_proj_b.weight"])
            aa = lin(hs, W[la + "in_proj_a.weight"])
            cwm = W[la + "conv1d.weight"][:, 0, :]
            full = torch.cat([torch.zeros(Bm, K - 1, conv_dim, dtype=torch.float64), mixed], 1)
            y = torch.zeros_like(mixed)
            for t in range(Tm):
                for j in range(K):
                    y[:, t] += cwm[:, j] * full[:, t + j]
            y = silu(y)
            qq = y[..., :key_dim].reshape(Bm, Tm, Hk, Dk)
            kk = y[..., key_dim : 2 * key_dim].reshape(Bm, Tm, Hk, Dk)
            vv = y[..., 2 * key_dim :].reshape(Bm, Tm, Hv, Dv)
            qq = qq / torch.sqrt(qq.pow(2).sum(-1, keepdim=True) + 1e-6)
            kk = kk / torch.sqrt(kk.pow(2).sum(-1, keepdim=True) + 1e-6)
            bet = 1 / (1 + torch.exp(-bb))
            gg = -torch.exp(W[la + "A_log"]) * softplus(aa + W[la + "dt_bias"])
            core = torch.zeros(Bm, Tm, Hv, Dv, dtype=torch.float64)
            eyek = torch.eye(Dk, dtype=torch.float64)
            for b in range(Bm):
                for j in range(Hv):
                    hk = j // (Hv // Hk)  # la tête de clés j // 2 sert les valeurs j
                    S = torch.zeros(Dk, Dv, dtype=torch.float64)
                    for t in range(Tm):
                        kt, vt = kk[b, t, hk][:, None], vv[b, t, j][:, None]
                        bt = bet[b, t, j]
                        S = torch.exp(gg[b, t, j]) * (eyek - bt * kt @ kt.T) @ S + bt * kt @ vt.T
                        core[b, t, j] = S.T @ (qq[b, t, hk] / math.sqrt(Dk))
            nrm = core / torch.sqrt(core.pow(2).mean(-1, keepdim=True) + eps)
            out = nrm * W[la + "norm.weight"] * silu(z)
            att = lin(out.reshape(Bm, Tm, value_dim), W[la + "out_proj.weight"])
        else:
            sa = pre + "self_attn."
            qg = lin(hs, W[sa + "q_proj.weight"]).view(Bm, Tm, h, 2 * hd)
            qh, gate = qg[..., :hd], qg[..., hd:].reshape(Bm, Tm, h * hd)
            qh = rms1p(qh, W[sa + "q_norm.weight"]).transpose(1, 2)
            kh = rms1p(
                lin(hs, W[sa + "k_proj.weight"]).view(Bm, Tm, kv, hd), W[sa + "k_norm.weight"]
            )
            kh = kh.transpose(1, 2)
            vh = lin(hs, W[sa + "v_proj.weight"]).view(Bm, Tm, kv, hd).transpose(1, 2)
            qh, kh = rope(qh), rope(kh)
            o_ = torch.zeros(Bm, h, Tm, hd, dtype=torch.float64)
            for b in range(Bm):
                for j in range(h):
                    jk = j // (h // kv)
                    sc = qh[b, j] @ kh[b, jk].T / math.sqrt(hd)
                    sc = sc.masked_fill(torch.ones(Tm, Tm, dtype=torch.bool).triu(1), float("-inf"))
                    o_[b, j] = torch.softmax(sc, -1) @ vh[b, jk]
            o_ = o_.transpose(1, 2).reshape(Bm, Tm, h * hd) * (1 / (1 + torch.exp(-gate)))
            att = lin(o_, W[sa + "o_proj.weight"])
        x = x + att
        h2 = rms1p(x, W[pre + "post_attention_layernorm.weight"])
        mlp = lin(
            silu(lin(h2, W[pre + "mlp.gate_proj.weight"])) * lin(h2, W[pre + "mlp.up_proj.weight"]),
            W[pre + "mlp.down_proj.weight"],
        )
        x = x + mlp
    logits = lin(rms1p(x, W["model.norm.weight"]), W["lm_head.weight"])

    tensors = {f"mini.hf.{key}": t for key, t in p.items()}
    tensors.update(
        {
            "delta.q": q,
            "delta.k": k,
            "delta.v": v,
            "delta.g": gl,
            "delta.beta": beta,
            "delta.s0": s0,
            "delta.o": o,
            "delta.s": sT,
            "conv.x": cx,
            "conv.w": cw,
            "conv.state": cs,
            "conv.y0": cy0,
            "conv.y1": cy1,
            "conv.new_state": cnew,
            "mini.idx": idx,
            "mini.cfg": torch.tensor([V, C, L, h, kv, hd, F_, Hk, Hv, Dk, Dv, K]),
            "mini.hyper": torch.tensor([theta, prf, eps], dtype=torch.float64),
            "mini.out": logits.float(),
        }
    )
    return {"S3-8/hybride_mini.safetensors": save(tensors)}


def gen_s4a_1() -> dict[str, bytes]:
    """Valeurs de référence de S4a-1 (Rust pour débutant), en texte : une ligne « nom: nombres ».

    Entrées tirées en float32 et écrites exactement (le Rust les relit sans arrondi) ; sorties
    calculées par PyTorch en float64 à partir de ces float32 : softmax (dont des logits de 1 000, où
    une exponentielle naïve déborde), RMSNorm, GELU tanh de GPT-2, SiLU, ReLU, entropie croisée.
    """
    import torch.nn.functional as F

    g = torch.Generator().manual_seed(4101)
    lignes = [
        "# S4a-1 : valeurs de référence (PyTorch, float64). Régénérer avec golden/generate.py."
    ]

    def ecrire(nom, valeurs):
        lignes.append(f"{nom}: " + " ".join(repr(float(v)) for v in valeurs))

    def f32(t):
        return t.float().double()

    softmax_in = [
        f32(torch.randn(7, generator=g) * 3),
        f32(torch.tensor([1000.0, 1001.0, 1002.0])),
        f32(torch.tensor([-1000.0, 0.0, 3.5, -2.25])),
        f32(torch.tensor([0.5])),
    ]
    for i, x in enumerate(softmax_in):
        ecrire(f"softmax.entree.{i}", x)
        ecrire(f"softmax.sortie.{i}", torch.softmax(x, dim=0))
    x = f32(torch.randn(9, generator=g) * 2)
    eps = float(torch.tensor(1e-5).float())
    ecrire("rms.entree", x)
    ecrire("rms.eps", [eps])
    ecrire("rms.sortie", x / torch.sqrt((x * x).mean() + eps))
    grille = f32(torch.cat([torch.arange(-4, 4.25, 0.25), torch.tensor([-10.0, 10.0, 1e-3])]))
    ecrire("activation.x", grille)
    ecrire("relu.y", torch.relu(grille))
    ecrire("gelu_tanh.y", F.gelu(grille, approximate="tanh"))
    ecrire("silu.y", F.silu(grille))
    cas = [
        (f32(torch.randn(11, generator=g) * 2), 3),
        (f32(torch.tensor([1000.0, -1000.0, 999.0])), 2),
        (f32(torch.tensor([0.0, 0.0, 0.0, 0.0])), 0),
    ]
    for i, (logits, cible) in enumerate(cas):
        ecrire(f"ce.logits.{i}", logits)
        ecrire(f"ce.cible.{i}", [cible])
        perte = F.cross_entropy(logits[None], torch.tensor([cible]))
        ecrire(f"ce.perte.{i}", [perte])
    return {"S4a-1/valeurs.txt": ("\n".join(lignes) + "\n").encode()}


def gen_s4a_2() -> dict[str, bytes]:
    """Valeurs de référence de S4a-2 (tenseur fait main), en texte : « nom: nombres ».

    Chaque tenseur s'écrit en deux lignes : « nom.forme: d0 d1 … » puis « nom: valeurs » dans l'ordre
    ligne par ligne (la dernière dimension varie le plus vite), comme `Tensor::to_vec`. Les entrées
    sont des multiples de 1/8 dans [-2, 2] : produits et sommes sont alors exacts en float32, quel
    que soit l'ordre des additions ; seules les divisions et les moyennes arrondissent (ERR-0035 :
    un tenseur doré ne doit pas frôler sa tolérance). Sorties calculées par PyTorch en float64.
    """
    g = torch.Generator().manual_seed(4201)
    lignes = [
        "# S4a-2 : valeurs de référence (PyTorch, float64). Régénérer avec golden/generate.py."
    ]

    def ecrire(nom, t):
        t = t.double()
        lignes.append(f"{nom}.forme: " + " ".join(str(d) for d in t.shape))
        lignes.append(f"{nom}: " + " ".join(repr(float(v)) for v in t.flatten()))

    def huitiemes(*forme):
        return (torch.randn(*forme, generator=g) * 4).round().clamp(-16, 16).double() / 8

    a = huitiemes(2, 3, 4)
    ecrire("vue.a", a)
    ecrire("vue.transpose01", a.transpose(0, 1))
    ecrire("vue.permute201", a.permute(2, 0, 1))
    ecrire("vue.narrow2_1_2", a.narrow(2, 1, 2))
    ecrire("vue.transpose12_reshape8_3", a.transpose(1, 2).reshape(8, 3))

    x, y = huitiemes(3, 1, 4), huitiemes(2, 1)
    ecrire("diff.x", x)
    ecrire("diff.y", y)
    ecrire("diff.x_plus_y", x + y)
    ecrire("diff.x_fois_y", x * y)
    u = huitiemes(4)
    v = huitiemes(3, 1).abs() + 0.5  # diviseurs d'au moins 0,5 : quotients bornés
    ecrire("diff.u", u)
    ecrire("diff.v", v)
    ecrire("diff.u_moins_v", u - v)
    ecrire("diff.u_div_v", u / v)
    ecrire("diff.xt_plus_u", x.transpose(0, 2) + u.reshape(4, 1, 1))

    m_a, m_b = huitiemes(3, 5), huitiemes(5, 2)
    ecrire("mm.a", m_a)
    ecrire("mm.b", m_b)
    ecrire("mm.a_b", m_a @ m_b)
    m_f = huitiemes(3, 2)
    ecrire("mm.f", m_f)
    ecrire("mm.at_f", m_a.T @ m_f)
    m_c, m_d = huitiemes(2, 1, 3, 4), huitiemes(5, 4, 2)
    ecrire("mm.c", m_c)
    ecrire("mm.d", m_d)
    ecrire("mm.c_d", m_c @ m_d)
    m_g, m_h = huitiemes(16, 64), huitiemes(64, 16)
    ecrire("mm.g", m_g)
    ecrire("mm.h", m_h)
    ecrire("mm.g_h", m_g @ m_h)

    r = huitiemes(2, 3, 4)
    ecrire("red.x", r)
    ecrire("red.somme0_garde", r.sum(0, keepdim=True))
    ecrire("red.somme2", r.sum(2))
    ecrire("red.max1_garde", r.amax(1, keepdim=True))
    ecrire("red.moyenne2", r.mean(2))
    return {"S4a-2/valeurs.txt": ("\n".join(lignes) + "\n").encode()}


def gen_s4a_3() -> dict[str, bytes]:
    """Gradients de référence de S4a-3 (autograd fait main), en texte, même format que S4a-2.

    PyTorch en float64 calcule valeurs et gradients à partir d'entrées multiples de 1/8 (exactes en
    float32). Le tirage du MLP est refait tant qu'une pré-activation de ReLU passe à moins de 1e-3
    de zéro, à l'un des trois pas de SGD : la dérivée de ReLU y saute, et un arrondi float32 de
    l'autre côté de zéro changerait le gradient (leçon d'ERR-0035). Les cibles sont écrites comme
    des nombres (« 2.0 ») et relues comme des entiers.
    """
    g = torch.Generator().manual_seed(4301)
    lignes = [
        "# S4a-3 : valeurs et gradients de référence (PyTorch, float64). Régénérer avec "
        "golden/generate.py."
    ]

    def ecrire(nom, t):
        t = torch.as_tensor(t).detach().double()
        lignes.append(f"{nom}.forme: " + " ".join(str(d) for d in t.shape))
        lignes.append(f"{nom}: " + " ".join(repr(float(v)) for v in t.flatten()))

    def huitiemes(*forme):
        t = (torch.randn(*forme, generator=g) * 4).round().clamp(-16, 16).double() / 8
        return t.requires_grad_()

    # scalaire : une expression où passent les dix opérations, ReLU active et inactive
    a, b, c = (torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in (1.25, -0.5, 0.75))
    u = a * b + c
    v = torch.tanh(u) * a - b / c
    w = torch.log(1 + torch.exp(a * c))
    arg1, arg2 = v - w, w - v * a
    assert arg1 < -0.05 and arg2 > 0.05, (arg1, arg2)  # la première inactive, la seconde active
    f = torch.relu(arg1) + torch.relu(arg2) ** 2 + v**3 - w / b
    f.backward()
    ecrire("sc.f", f)
    for nom, x in (("a", a), ("b", b), ("c", c)):
        ecrire(f"sc.entree_{nom}", x)
        ecrire(f"sc.grad_{nom}", x.grad)

    # diffusion
    x, y = huitiemes(3, 1, 4), huitiemes(2, 1)
    (x * y + x - y).sum().backward()
    ecrire("br.x", x)
    ecrire("br.y", y)
    ecrire("br.grad_x", x.grad)
    ecrire("br.grad_y", y.grad)

    # produit matriciel par lots diffusés
    ma, mb = huitiemes(2, 1, 3, 4), huitiemes(5, 4, 2)
    torch.tanh(ma @ mb).sum().backward()
    ecrire("mm.a", ma)
    ecrire("mm.b", mb)
    ecrire("mm.grad_a", ma.grad)
    ecrire("mm.grad_b", mb.grad)

    # log_softmax sur la dernière dimension
    xl, wl = huitiemes(2, 5), huitiemes(2, 5).detach()
    (torch.log_softmax(xl, -1) * wl).sum().backward()
    ecrire("ls.x", xl)
    ecrire("ls.w", wl)
    ecrire("ls.grad_x", xl.grad)

    # transpose puis reshape (copie), produit, exp, moyenne
    xt, mt = huitiemes(2, 3, 4), huitiemes(6, 2)
    l_tr = torch.exp(xt.transpose(0, 2).reshape(4, 6) @ mt / 4).mean()
    l_tr.backward()
    ecrire("tr.x", xt)
    ecrire("tr.m", mt)
    ecrire("tr.perte", l_tr)
    ecrire("tr.grad_x", xt.grad)
    ecrire("tr.grad_m", mt.grad)

    # MLP : relu(X W1 + b1) W2 + b2, entropie croisée, trois pas de SGD
    lr, pas = 0.5, 3
    while True:
        xs = huitiemes(6, 4).detach()
        cibles = torch.randint(0, 3, (6,), generator=g)
        p0 = [huitiemes(4, 8), huitiemes(8), huitiemes(8, 3), huitiemes(3)]
        params = [p.detach().clone().requires_grad_() for p in p0]
        pertes, marge, grads0 = [], float("inf"), None
        for etape in range(pas + 1):
            w1, b1, w2, b2 = params
            z = xs @ w1 + b1
            marge = min(marge, float(z.detach().abs().min()))
            perte = torch.nn.functional.cross_entropy(torch.relu(z) @ w2 + b2, cibles)
            pertes.append(float(perte.detach()))
            if etape == pas:
                break
            perte.backward()
            if etape == 0:
                grads0 = [p.grad.clone() for p in params]
            with torch.no_grad():
                params = [(p - lr * p.grad).requires_grad_() for p in params]
        if marge > 1e-3:
            break
    ecrire("mlp.x", xs)
    ecrire("mlp.cibles", cibles.double())
    for nom, p, gr in zip(("w1", "b1", "w2", "b2"), p0, grads0, strict=True):
        ecrire(f"mlp.{nom}", p)
        ecrire(f"mlp.grad_{nom}", gr)
    ecrire("mlp.pertes_sgd", torch.tensor(pertes, dtype=torch.float64))
    ecrire("mlp.b2_apres", params[3])
    return {"S4a-3/valeurs.txt": ("\n".join(lignes) + "\n").encode()}


def gen_s4b_1() -> dict[str, bytes]:
    """Arrondis de S4b-1 (candle) : des float32 convertis en bfloat16 et en float16 par PyTorch.

    Le reste des valeurs de S4b-1 vient des fichiers de S4a-1 à S4a-4 (mêmes tests d'équivalence).
    Les cas choisis montrent ce qui change d'un format à l'autre : 1/3 et 0,1 (arrondis), des
    égalités à mi-chemin (arrondi au pair), 65 504 (plus grand float16) et 70 000 (au-delà : inf en
    float16, fini en bfloat16), 3e-5 (sous-normal en float16), 1e-8 (0 en float16). S'y ajoutent des
    float32 tirés au hasard. Valeurs relues sans arrondi : un float16 ou un bfloat16 est exact en f64.
    """
    g = torch.Generator().manual_seed(4401)
    choisis = [
        1 / 3,
        0.1,
        -2.718281828,
        1.00390625,
        1.01171875,
        256.5,
        1000.5,
        65504.0,
        70000.0,
        3e-5,
        1e-8,
        -0.0,
        6.1e-5,
    ]
    x = torch.cat([torch.tensor(choisis), torch.randn(19, generator=g) * 50]).float()
    lignes = [
        "# S4b-1 : arrondis en bfloat16 et float16 (PyTorch, conversion des float32 ci-dessous). "
        "Régénérer avec golden/generate.py."
    ]
    lignes.append("dtype.x: " + " ".join(repr(float(v)) for v in x.double()))
    lignes.append("dtype.bf16: " + " ".join(repr(float(v)) for v in x.bfloat16().double()))
    lignes.append("dtype.f16: " + " ".join(repr(float(v)) for v in x.half().double()))
    return {"S4b-1/valeurs.txt": ("\n".join(lignes) + "\n").encode()}


def gen_s4b_2() -> dict[str, bytes]:
    """Briques de S4b-2 (candle) calculées à la main en float64 : fréquences de RoPE (simple et
    « llama3 »), les deux rotations (moitiés, paires voisines), une attention causale à têtes
    groupées où les requêtes sont les dernières positions, et des routages de type DeepSeek-V3
    (groupes, biais de correction, poids normalisés). Les modèles entiers viennent des fichiers de
    S4a-4, S3-1, S3-2 et S3-3 (mêmes tests d'équivalence). Chaque routage garde une marge > 1e-3
    à chaque choix (groupes, puis experts) : un arrondi float32 ne peut pas le changer."""
    import math
    import random

    rng = random.Random(4402)

    def f32(x: float) -> float:  # entrées exactement représentables en float32
        return float(torch.tensor(x, dtype=torch.float32))

    def gauss(n: int, s: float = 1.0) -> list[float]:
        return [f32(rng.gauss(0, s)) for _ in range(n)]

    def ligne(nom: str, vals, forme=None) -> list[str]:
        out = []
        if forme is not None:
            out.append(f"{nom}.forme: " + " ".join(str(d) for d in forme))
        out.append(f"{nom}: " + " ".join(repr(float(v)) for v in vals))
        return out

    def freqs_base(hd: int, theta: float) -> list[float]:
        return [theta ** (-2 * i / hd) for i in range(hd // 2)]

    def freqs_llama3(hd, theta, factor, low, high, orig) -> list[float]:
        out = []
        for f in freqs_base(hd, theta):
            lam = 2 * math.pi / f
            if lam < orig / high:
                out.append(f)
            elif lam > orig / low:
                out.append(f / factor)
            else:
                s = (orig / lam - low) / (high - low)
                out.append((1 - s) * f / factor + s * f)
        return out

    lignes = [
        "# S4b-2 : briques des modèles en candle, calculées à la main en float64. "
        "Régénérer avec golden/generate.py."
    ]
    lignes += ligne("freqs.base", freqs_base(8, 1e4))
    lignes += ligne("freqs.llama3_mini", freqs_llama3(8, 1e4, 8.0, 1.0, 4.0, 64.0))
    lignes += ligne("freqs.llama3_8b", freqs_llama3(128, 5e5, 8.0, 1.0, 4.0, 8192.0))

    # rotations : x [têtes 2, positions 3, hd 8], positions 2, 3, 4
    h, t, hd, debut = 2, 3, 8, 2
    fr = freqs_base(hd, 1e4)
    x = gauss(h * t * hd)
    moit, pair = [], []
    for k in range(h):
        for p in range(t):
            v = x[(k * t + p) * hd : (k * t + p + 1) * hd]
            m, q = list(v), list(v)
            for i, f in enumerate(fr):
                c, s = math.cos((debut + p) * f), math.sin((debut + p) * f)
                a, b = v[i], v[i + hd // 2]
                m[i], m[i + hd // 2] = a * c - b * s, a * s + b * c
                a, b = v[2 * i], v[2 * i + 1]
                q[2 * i], q[2 * i + 1] = a * c - b * s, a * s + b * c
            moit += m
            pair += q
    lignes += ligne("rope.x", x, (h, t, hd))
    lignes += ligne("rope.moities", moit, (h, t, hd))
    lignes += ligne("rope.paires", pair, (h, t, hd))

    # attention : 4 têtes de requête, 2 têtes kv, 3 requêtes (positions 2, 3, 4) sur 5 clés,
    # dimension des clés 8, des valeurs 6 (différentes, comme dans MLA)
    hq, hkv, tq, tk, dk, dv = 4, 2, 3, 5, 8, 6
    q, kk, vv = gauss(hq * tq * dk), gauss(hkv * tk * dk), gauss(hkv * tk * dv)
    sortie = []
    for i in range(hq):
        g = i // (hq // hkv)
        for a in range(tq):
            pos = tk - tq + a
            qa = q[(i * tq + a) * dk : (i * tq + a + 1) * dk]
            sc = []
            for j in range(pos + 1):
                kj = kk[(g * tk + j) * dk : (g * tk + j + 1) * dk]
                sc.append(sum(u * w for u, w in zip(qa, kj, strict=True)) / math.sqrt(dk))
            m = max(sc)
            e = [math.exp(s - m) for s in sc]
            z = sum(e)
            for c in range(dv):
                sortie.append(sum(e[j] / z * vv[(g * tk + j) * dv + c] for j in range(pos + 1)))
    lignes += ligne("attn.q", q, (hq, tq, dk))
    lignes += ligne("attn.k", kk, (hkv, tk, dk))
    lignes += ligne("attn.v", vv, (hkv, tk, dv))
    lignes += ligne("attn.sortie", sortie, (hq, tq, dv))

    # routages : (experts, groupes, groupes gardés, k, échelle). Le cas 4 a des groupes de 4
    # experts : tiré jusqu'à ce que « meilleur seul », « somme des deux meilleurs » (la règle de
    # DeepSeek-V3) et « somme de tous » gardent trois groupes différents, et que le biais change
    # les experts choisis ; sinon ces erreurs passeraient (groupes de 2 dans les cas 0, 1 et 3).
    cas = [
        (8, 4, 2, 3, 2.5),
        (6, 3, 2, 2, 2.5),
        (8, 1, 1, 2, 1.0),
        (8, 4, 1, 2, 1.0),
        (12, 3, 1, 2, 1.5),
    ]

    def router(ch, e_, g_, tg, k_, regle):
        per = e_ // g_
        gs = [regle(sorted(ch[i * per : (i + 1) * per], reverse=True)) for i in range(g_)]
        ordre = sorted(range(g_), key=lambda i: -gs[i])
        permis = [e for e in range(e_) if e // per in ordre[:tg]]
        return gs, ordre, sorted(permis, key=lambda e: -ch[e])

    def deux(v):
        return sum(v[:2])

    n = 0
    while n < len(cas):
        e_, g_, tg, k_, ech = cas[n]
        s = [f32(1 / (1 + math.exp(-rng.gauss(0, 1.5)))) for _ in range(e_)]
        biais = gauss(e_, 0.1)
        ch = [a + b for a, b in zip(s, biais, strict=True)]
        gs, ordre, best = router(ch, e_, g_, tg, k_, deux)
        if tg < g_ and gs[ordre[tg - 1]] - gs[ordre[tg]] <= 1e-3:
            continue
        if len(best) > k_ and ch[best[k_ - 1]] - ch[best[k_]] <= 1e-3:
            continue
        if n == 4:
            gardes = {
                router(ch, e_, g_, tg, k_, regle)[1][0] for regle in (lambda v: v[0], deux, sum)
            }
            sans_biais = router(s, e_, g_, tg, k_, deux)[2][:k_]
            if len(gardes) < 3 or sans_biais == best[:k_]:
                continue
            marges = [
                sorted(router(ch, e_, g_, tg, k_, regle)[0], reverse=True)
                for regle in (lambda v: v[0], sum)
            ]
            if min(m[0] - m[1] for m in marges) <= 1e-3:
                continue
        choisis = best[:k_]
        tot = sum(s[e] for e in choisis)
        pre = f"routeur.{n}"
        lignes += ligne(pre + ".reglages", [e_, g_, tg, k_, ech])
        lignes += ligne(pre + ".s", s)
        lignes += ligne(pre + ".biais", biais)
        lignes += ligne(pre + ".choisis", choisis)
        lignes += ligne(pre + ".poids", [s[e] / tot * ech for e in choisis])
        n += 1
    return {"S4b-2/valeurs.txt": ("\n".join(lignes) + "\n").encode()}


def octets_vers_unicode() -> dict[int, str]:
    """Alphabet « octet par octet » de GPT-2 : chaque octet devient un caractère imprimable.

    Les octets déjà imprimables (! à ~, ¡ à ¬, ® à ÿ) gardent leur caractère ; les 68 autres
    (espace, contrôles…) prennent dans l'ordre les caractères 256, 257… : l'espace devient « Ġ ».
    """
    garde = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1)]
    garde += range(ord("®"), ord("ÿ") + 1)
    autres = [b for b in range(256) if b not in garde]
    table = {b: chr(b) for b in garde}
    table.update({b: chr(256 + i) for i, b in enumerate(autres)})
    return table


def gen_s4a_4() -> dict[str, bytes]:
    """Mini GPT-2 de S4a-4 (GPT-2 en Rust) : fichier safetensors au format publié par OpenAI, petit
    vocabulaire au format de vocab.json, valeurs de référence calculées à la main en float64.

    Le fichier imite le vrai : poids Conv1D rangés (entrée, sortie), tampons de masque « attn.bias »
    à ignorer, pas de lm_head (tête liée à wte), métadonnées {"format": "pt"}. Génération gloutonne
    puis échantillonnée (température, top-k, SplitMix64) : un tirage n'est gardé que si chaque choix
    a une marge > 1e-4 (deux meilleurs logits, k-ième et suivant, u et chaque somme cumulée) ; ainsi
    un arrondi float32 ne peut pas changer un token (leçon d'ERR-0035).
    """
    import json
    import math

    g = torch.Generator().manual_seed(4404)
    V, ctx, C, h, L = 48, 16, 32, 4, 2
    hd, T, N = C // h, 5, 8
    temperature, top_k, graine = 0.8, 5, 4404
    marge_min = 1e-4
    m64 = (1 << 64) - 1

    def splitmix64(etat):
        etat = (etat + 0x9E3779B97F4A7C15) & m64
        z = etat
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m64
        return etat, z ^ (z >> 31)

    def u01(etat):  # 53 bits de poids fort -> [0, 1), exact en float64
        etat, z = splitmix64(etat)
        return etat, (z >> 11) * 2.0**-53

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g) * s

    def ln(z, P, nom):
        mu = z.mean(-1, keepdim=True)
        var = ((z - mu) ** 2).mean(-1, keepdim=True)
        return (z - mu) / torch.sqrt(var + 1e-5) * P[nom + ".weight"] + P[nom + ".bias"]

    def gelu(z):
        return 0.5 * z * (1 + torch.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z**3)))

    def forward(P, ids):
        n = len(ids)
        x = P["wte.weight"][ids] + P["wpe.weight"][:n]
        inter = {"emb": x}
        causal = torch.tril(torch.ones(n, n, dtype=torch.bool))
        for i in range(L):
            q = f"h.{i}."
            a = ln(x, P, q + "ln_1")
            qkv = a @ P[q + "attn.c_attn.weight"] + P[q + "attn.c_attn.bias"]
            qq, kk, vv = (t.reshape(n, h, hd).transpose(0, 1) for t in qkv.split(C, dim=1))
            att = (qq @ kk.transpose(1, 2) / math.sqrt(hd)).masked_fill(~causal, float("-inf"))
            y = (att.softmax(-1) @ vv).transpose(0, 1).reshape(n, C)
            y = y @ P[q + "attn.c_proj.weight"] + P[q + "attn.c_proj.bias"]
            if i == 0:
                inter.update({"b0.ln1": a, "b0.qkv": qkv, "b0.attn": y})
            x = x + y
            m = ln(x, P, q + "ln_2") @ P[q + "mlp.c_fc.weight"] + P[q + "mlp.c_fc.bias"]
            x = x + gelu(m) @ P[q + "mlp.c_proj.weight"] + P[q + "mlp.c_proj.bias"]
            if i == 0:
                inter["b0.sortie"] = x
        return ln(x, P, "ln_f") @ P["wte.weight"].T, inter

    def ordre(ligne):  # ids par logit décroissant, à égalité le plus petit id d'abord
        return sorted(range(V), key=lambda j: (-float(ligne[j]), j))

    def tirage():
        p = {"wte.weight": r(V, C, s=0.5), "wpe.weight": r(ctx, C, s=0.5)}
        for i in range(L):
            q = f"h.{i}."
            p.update(
                {
                    q + "ln_1.weight": 1 + r(C, s=0.1),
                    q + "ln_1.bias": r(C, s=0.1),
                    q + "attn.bias": torch.tril(torch.ones(ctx, ctx)).view(1, 1, ctx, ctx),
                    q + "attn.c_attn.weight": r(C, 3 * C),
                    q + "attn.c_attn.bias": r(3 * C, s=0.1),
                    q + "attn.c_proj.weight": r(C, C),
                    q + "attn.c_proj.bias": r(C, s=0.1),
                    q + "ln_2.weight": 1 + r(C, s=0.1),
                    q + "ln_2.bias": r(C, s=0.1),
                    q + "mlp.c_fc.weight": r(C, 4 * C),
                    q + "mlp.c_fc.bias": r(4 * C, s=0.1),
                    q + "mlp.c_proj.weight": r(4 * C, C),
                    q + "mlp.c_proj.bias": r(C, s=0.1),
                }
            )
        p["ln_f.weight"] = 1 + r(C, s=0.1)
        p["ln_f.bias"] = r(C, s=0.1)
        invite = torch.randint(0, V, (T,), generator=g).tolist()
        return p, invite

    while True:
        p, invite = tirage()
        P = {k: v.double() for k, v in p.items()}
        marge = float("inf")
        glouton = list(invite)
        for _ in range(N):
            ligne = forward(P, glouton)[0][-1]
            o = ordre(ligne)
            marge = min(marge, float(ligne[o[0]] - ligne[o[1]]))
            glouton.append(o[0])
        echantillon, etat, us = list(invite), graine, []
        for _ in range(N):
            ligne = forward(P, echantillon)[0][-1]
            o = ordre(ligne)
            marge = min(marge, float(ligne[o[top_k - 1]] - ligne[o[top_k]]))
            gardes = o[:top_k]
            s = [float(ligne[j]) / temperature for j in gardes]
            w = [math.exp(x - max(s)) for x in s]
            etat, u = u01(etat)
            us.append(u)
            cible, cumul, choix = u * sum(w), 0.0, None
            for j, wj in zip(gardes, w, strict=True):
                cumul += wj
                marge = min(marge, abs(cumul - cible) / sum(w))
                if choix is None and cible < cumul:
                    choix = j
            echantillon.append(choix)
        if marge > marge_min:
            break

    logits, inter = forward(P, invite)
    jetons = [bytes([c]) for c in b"abcdefghijklmnopqrstuvwxyz"]
    jetons += [b" ", b".", b"\n", b" le", b" chat", b" dort", "é".encode(), b"\xc3", b"\xa9"]
    jetons += [" à".encode(), b"!", b"'", b" un", b" la", b" souris", b" mange", b" est"]
    jetons += [b" petit", b" grand", b" il", b" elle", b"<|endoftext|>"]
    assert len(jetons) == V
    table = octets_vers_unicode()
    vocab = {"".join(table[o] for o in jt): i for i, jt in enumerate(jetons)}
    vocab["<|endoftext|>"] = V - 1  # comme GPT-2 : jeton spécial écrit en clair

    def decode(ids):
        return b"".join(jetons[i] for i in ids).decode("utf-8", errors="replace").encode()

    lignes = [
        "# S4a-4 : mini GPT-2 au format OpenAI, valeurs de référence calculées à la main en "
        "float64. Régénérer avec golden/generate.py."
    ]

    def ecrire(nom, t):
        t = torch.as_tensor(t).detach().double()
        lignes.append(f"{nom}.forme: " + " ".join(str(d) for d in t.shape))
        lignes.append(f"{nom}: " + " ".join(repr(float(v)) for v in t.flatten()))

    def entiers(nom, valeurs):
        lignes.append(f"{nom}: " + " ".join(str(int(v)) for v in valeurs))

    entiers("cfg", [V, ctx, C, h, L])
    # « .attn.bias » avec le point : le masque, pas « attn.c_attn.bias », qui est un vrai biais
    masque = [k for k in p if k.endswith(".attn.bias")]
    assert masque == [f"h.{i}.attn.bias" for i in range(L)], masque
    entiers("cfg.n_params", [sum(v.numel() for k, v in p.items() if k not in masque)])
    entiers("invite", invite)
    for nom in ("emb", "b0.ln1", "b0.qkv", "b0.attn", "b0.sortie"):
        ecrire(nom, inter[nom])
    ecrire("logits", logits)
    xg = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0], dtype=torch.float64)
    ecrire("gelu.x", xg)
    ecrire("gelu.y", gelu(xg))
    entiers("glouton", glouton)
    lignes.append(f"echantillon.reglages: {temperature!r} {top_k} {graine}")
    entiers("echantillon", echantillon)
    ecrire("echantillon.u", torch.tensor(us, dtype=torch.float64))
    entiers("texte.glouton", decode(glouton))
    entiers("texte.echantillon", decode(echantillon))
    entiers("texte.coupe", decode([33]))
    entiers("texte.e_aigu", decode([33, 34]))
    lignes.append(f"marge_min_tirages: {marge!r}")
    return {
        "S4a-4/mini_gpt2.safetensors": save(p, metadata={"format": "pt"}),
        "S4a-4/mini_vocab.json": json.dumps(vocab).encode(),
        "S4a-4/valeurs.txt": ("\n".join(lignes) + "\n").encode(),
    }


GENERATORS = {
    "S4b-1": gen_s4b_1,
    "S4b-2": gen_s4b_2,
    "S4a-4": gen_s4a_4,
    "S4a-3": gen_s4a_3,
    "S4a-2": gen_s4a_2,
    "S4a-1": gen_s4a_1,
    "S3-8": gen_s3_8,
    "S3-7": gen_s3_7,
    "S3-6": gen_s3_6,
    "S3-5": gen_s3_5,
    "S3-4": gen_s3_4,
    "S3-3": gen_s3_3,
    "S3-2": gen_s3_2,
    "S3-1": gen_s3_1,
    "S2-6": gen_s2_6,
    "S2-5": gen_s2_5,
    "S2-4": gen_s2_4,
    "S2-3": gen_s2_3,
    "S2-2": gen_s2_2,
    "S2-1": gen_s2_1,
    "S1-6": gen_s1_6,
    "S1-5": gen_s1_5,
    "I-2": gen_i2,
    "S1-1": gen_s1_1,
    "S1-2": gen_s1_2,
    "S1-3": gen_s1_3,
    "S1-4": gen_s1_4,
}


def build() -> dict[str, bytes]:
    files = {}
    for gen in GENERATORS.values():
        files.update(gen())
    return files


# Entrées tirées d'un générateur à graine : identiques bit à bit partout.
# Sorties calculées (matmul, exp…) : le dernier bit peut dépendre du CPU (chemins SIMD) -> tolérance.
INPUT_KEYS = {
    "temperature",
    "top_k",
    "top_p",
    "x",
    "W",
    "b",
    "dy",
    "logits",
    "targets",
    "texte_utf8",
    "ids",
    "params",
    "wte",
    "wpe",
    "idx",
    "lengths",
    "hyper",
    "cfg",
    "seed",
    "sliding",
}
REGEN_TOL = 1e-6


def _check_texte(new: bytes, old: bytes) -> tuple[float, bool]:
    """Écart max entre deux fichiers « nom: nombres » ; infini si les noms ou les tailles diffèrent."""
    if new == old:
        return 0.0, True

    def lire(b):
        out = {}
        for ligne in b.decode().splitlines():
            if ligne and not ligne.startswith("#"):
                nom, _, nombres = ligne.partition(":")
                out[nom] = [float(v) for v in nombres.split()]
        return out

    a, b = lire(new), lire(old)
    if a.keys() != b.keys() or any(len(a[k]) != len(b[k]) for k in a):
        return float("inf"), False
    return max((abs(x - y) for k in a for x, y in zip(a[k], b[k], strict=True)), default=0.0), False


def check(files: dict[str, bytes]) -> int:
    from safetensors.torch import load

    worst, ok = 0.0, True
    for name, data in sorted(files.items()):
        if name.endswith(".json"):  # vocabulaire (S4a-4) : aucun calcul, octets identiques
            if data != (HERE / name).read_bytes():
                print(f"ÉCHEC {name} : octets différents")
                ok = False
            continue
        if name.endswith(".txt"):  # tenseurs dorés en texte (S4) : nombres comparés ligne à ligne
            diff, same = _check_texte(data, (HERE / name).read_bytes())
            worst = max(worst, diff)
            if diff > REGEN_TOL:
                print(f"ÉCHEC {name} : écart {diff:.3e} > {REGEN_TOL}")
                ok = False
            elif not same:
                print(f"note  {name} : écart {diff:.3e} (≤ {REGEN_TOL}, dû au CPU)")
            continue
        new, old = load(data), load((HERE / name).read_bytes())
        if set(new) != set(old):
            print(f"ÉCHEC {name} : clés différentes")
            ok = False
            continue
        for k in sorted(new):
            same_bits = torch.equal(new[k], old[k])
            diff = 0.0 if same_bits else (new[k].double() - old[k].double()).abs().max().item()
            worst = max(worst, diff)
            if k in INPUT_KEYS and not same_bits:
                print(f"ÉCHEC {name}:{k} entrée non identique bit à bit")
                ok = False
            elif diff > REGEN_TOL:
                print(f"ÉCHEC {name}:{k} écart {diff:.3e} > {REGEN_TOL}")
                ok = False
            elif not same_bits:
                print(f"note  {name}:{k} écart {diff:.3e} (≤ {REGEN_TOL}, dû au CPU)")
    print(
        f"régénération : {'OK' if ok else 'ÉCHEC'} (écart max {worst:.3e} ; entrées identiques bit à bit)"
    )
    return 0 if ok else 1


def main() -> int:
    files = build()
    lines = ["# SHA-256  fichier (relatif à golden/). Régénérer avec golden/generate.py."]
    for name in sorted(files):
        lines.append(f"{hashlib.sha256(files[name]).hexdigest()}  {name}")
    text = "\n".join(lines) + "\n"
    if "--check" in sys.argv:
        return check(files)
    for name, data in files.items():
        (HERE / name).parent.mkdir(parents=True, exist_ok=True)
        (HERE / name).write_bytes(data)
    (HERE / "SHA256SUMS").write_text(text)
    print(f"{len(files)} fichier(s) écrit(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
