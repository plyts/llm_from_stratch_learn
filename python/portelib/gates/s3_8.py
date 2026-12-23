"""Porte du bloc S3-8 (Qwen3-Next et Qwen3.5 : comptes et cache d'un hybride, convolution causale,
règle delta à porte, attention à porte, disposition groupée du fichier, MoE de Qwen3-Next).

Sa clé ouvre S3-EXAM. Réponses entières quand c'est possible ; valeurs réelles comparées par
floor(1000·x), tirages gardés seulement loin des bords (marge 0,02) ; chaque bug connu doit changer
la réponse sur les données tirées (leçon d'ERR-0014). Aucun exercice ne demande de vrais poids.
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call
from .s3_7 import ref_partial_rope

TITRE = "S3-8 Qwen3-Next et Qwen3.5 : Gated DeltaNet, attention à porte, MoE à expert partagé"

ANKI_POOL = [
    ("Blocs Gated DeltaNet pour un bloc d'attention complète dans Qwen3.5 et Qwen3-Next ?", 3),
    ("Blocs d'attention complète dans Qwen3.5-0.8B (24 blocs) ?", 6),
    ("Nombres dans la mémoire S d'une tête DeltaNet de Qwen3.5-0.8B (dk × dv) ?", 16384),
    ("Coordonnées qui tournent dans une tête de 256 de Qwen3.5 ?", 64),
    ("Noyau de la convolution causale du Gated DeltaNet ?", 4),
    ("Experts routés par bloc dans Qwen3-Next-80B ?", 512),
    ("Experts choisis par jeton dans Qwen3-Next-80B ?", 10),
    ("Têtes de valeurs du Gated DeltaNet de Qwen3-Next-80B ?", 32),
    ("Paramètres de texte de Qwen3.5-0.8B, en millions (arrondi à l'unité) ?", 752),
    ("Paramètres actifs par jeton de Qwen3-Next-80B, en millions (arrondi à l'unité) ?", 3875),
    ("La règle delta écrit-elle v ou l'écart v − prédiction ? (v/ecart)", "ecart"),
    ("Fonction appliquée à la porte de sortie de l'attention ? (sigmoide/silu)", "sigmoide"),
    ("Le routeur de Qwen3-Next : softmax ou sigmoïde ? (softmax/sigmoide)", "softmax"),
]


def _far(vals: list[float]) -> bool:
    return all(math.isfinite(v) and far_from_edge(v) for v in vals)


def _bugs_all_differ(ref, variants) -> bool:
    return all(safe_call(fn) != ref for fn in variants)


def _milli(*ts) -> list[int]:
    return [floor_milli(float(v)) for t in ts for v in torch.as_tensor(t).reshape(-1)]


def _raw(*ts) -> list[float]:
    return [float(v) for t in ts for v in torch.as_tensor(t).reshape(-1)]


# ------------------------------------------------------------------ E1 : comptes et cache


def model_answer(e: dict) -> list[int]:
    """[paramètres, actifs par jeton, octets du cache après T jetons, plus petit T où le cache KV
    atteint l'état fixe] d'un hybride de type Qwen3-Next (MoE dans chaque bloc, tête non liée)."""
    V, C, L, h, kv, hd, Hk, Hv, dk, dv, K, E, k, Fm, Fs, T = (
        e[x]
        for x in ("V", "C", "L", "h", "kv", "hd", "Hk", "Hv", "dk", "dv", "K", "E", "k", "Fm", "Fs")
        + ("T",)
    )
    conv = 2 * Hk * dk + Hv * dv
    attn = C * 2 * h * hd + 2 * C * kv * hd + h * hd * C + 2 * hd
    lin = C * conv + C * Hv * dv + 2 * C * Hv + conv * K + 2 * Hv + dv + Hv * dv * C
    mlp = E * 3 * C * Fm + E * C + 3 * C * Fs + C
    n_full = L // 4
    n_lin = L - n_full
    total = 2 * V * C + C + n_full * (attn + mlp + 2 * C) + n_lin * (lin + mlp + 2 * C)
    active = total - L * (E - k) * 3 * C * Fm
    kv_per_token = n_full * 2 * kv * hd * 2  # bfloat16 : 2 octets
    fixed = n_lin * ((K - 1) * conv + Hv * dk * dv) * 2
    return [total, active, kv_per_token * T + fixed, -(-fixed // kv_per_token)]


# ------------------------------------------------------------------ E2 : convolution causale


def ref_conv(x, w, state, *, bug: str = ""):
    """x (T, C), w (C, K), state (K − 1, C) -> (y (T, C), nouvel état (K − 1, C)) :
    y[t, c] = silu(Σ_j w[c, j] · u[t + j, c]) avec u = [state ; x]."""
    T, C = x.shape
    K = w.shape[1]
    if bug == "etat_ignore":
        state = torch.zeros_like(state)
    u = torch.cat([state, x])
    ww = w.flip(-1) if bug == "noyau_retourne" else w
    y = torch.stack([(u[t : t + K] * ww.T).sum(0) for t in range(T)])
    if bug != "sans_silu":
        y = F.silu(y)
    new = state if bug == "etat_non_mis_a_jour" else u[-(K - 1) :]
    return y, new


CONV_BUGS = ["sans_silu", "noyau_retourne", "etat_ignore", "etat_non_mis_a_jour"]


def conv_tensors(d: dict) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(d["seed"])
    T, C, K = d["T"], d["C"], d["K"]
    return (
        torch.randn(T, C, generator=g, dtype=torch.float64) * 1.5,
        torch.randn(C, K, generator=g, dtype=torch.float64),
        torch.randn(K - 1, C, generator=g, dtype=torch.float64) * 1.5,
    )


def run_conv(fn, d: dict) -> list[int]:
    with torch.no_grad():
        y, new = fn(*(t.clone() for t in conv_tensors(d)))
    y, new = torch.as_tensor(y), torch.as_tensor(new)
    if tuple(y.shape) != (d["T"], d["C"]) or tuple(new.shape) != (d["K"] - 1, d["C"]):
        raise ValueError("formes attendues : (T, C) et (K − 1, C)")
    return _milli(y, new)


# ------------------------------------------------------------------ E3 : règle delta à porte


def ref_delta(q, k, v, g, beta, S0, *, bug: str = ""):
    """Une tête : q, k (T, dk), v (T, dv), g, beta (T,), S0 (dk, dv) -> (o (T, dv), S (dk, dv)).
    S_t = α_t S_(t−1) + β_t k_t (v_t − (α_t S_(t−1))ᵀ k_t)ᵀ, α_t = exp(g_t) ; o_t = S_tᵀ q_t."""
    S = S0.clone()
    outs = []
    for t in range(q.shape[0]):
        a = 1.0 if bug == "sans_oubli" else math.exp(float(g[t]))
        if bug == "lecture_avant":
            outs.append(S.T @ q[t])
        if bug == "prediction_avant_oubli":
            pred = S.T @ k[t]
            S = a * S
        else:
            S = a * S
            pred = S.T @ k[t]
        write = v[t] if bug == "lineaire" else v[t] - pred
        S = S + beta[t] * torch.outer(k[t], write)
        if bug != "lecture_avant":
            outs.append(S.T @ q[t])
    return torch.stack(outs), S


DELTA_BUGS = ["sans_oubli", "lineaire", "lecture_avant", "prediction_avant_oubli"]


def delta_tensors(d: dict) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(d["seed"])
    T, dk, dv = d["T"], d["dk"], d["dv"]
    q = torch.randn(T, dk, generator=g, dtype=torch.float64)
    k = torch.randn(T, dk, generator=g, dtype=torch.float64)
    return (
        q / q.norm(dim=-1, keepdim=True),
        k / k.norm(dim=-1, keepdim=True),
        torch.randn(T, dv, generator=g, dtype=torch.float64) * 1.5,
        -0.05 - 0.95 * torch.rand(T, generator=g, dtype=torch.float64),
        0.1 + 0.8 * torch.rand(T, generator=g, dtype=torch.float64),
        torch.randn(dk, dv, generator=g, dtype=torch.float64),
    )


def run_delta(fn, d: dict) -> list[int]:
    with torch.no_grad():
        o, S = fn(*(t.clone() for t in delta_tensors(d)))
    o, S = torch.as_tensor(o), torch.as_tensor(S)
    if tuple(o.shape) != (d["T"], d["dv"]) or tuple(S.shape) != (d["dk"], d["dv"]):
        raise ValueError("formes attendues : (T, dv) et (dk, dv)")
    return _milli(o, S)


# ------------------------------------------------------------------ E4 : attention à porte


def ref_gated_attention(qg, k, v, wq, wk, rotary_dim, theta, eps, *, bug: str = ""):
    """qg (T, h · 2 · hd) : sortie de q_proj, rangée tête par tête [q_i | porte_i] ; k, v
    (kv, T, hd) ; wq, wk (hd,) : écarts à 1 des gains. Sortie (T, h · hd), avant o_proj."""
    T = qg.shape[0]
    kv, _, hd = k.shape
    h = qg.shape[1] // (2 * hd)
    if bug == "portes_en_bloc":
        q, gate = qg[:, : h * hd].reshape(T, h, hd), qg[:, h * hd :].reshape(T, h, hd)
    else:
        x = qg.reshape(T, h, 2 * hd)
        q, gate = x[..., :hd], x[..., hd:]
    q = q.transpose(0, 1)

    def norm(z, w):
        gain = w if bug == "gain_sans_un" else 1 + w
        return z / torch.sqrt((z * z).mean(-1, keepdim=True) + eps) * gain

    rd = hd if bug == "rope_complet" else rotary_dim

    def rope(z):
        return torch.stack([ref_partial_rope(z[i], rd, theta) for i in range(z.shape[0])])

    q, k = rope(norm(q, wq)), rope(norm(k, wk))
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    out = torch.empty(h, T, hd, dtype=torch.float64)
    for i in range(h):
        j = i // (h // kv)
        sc = (q[i] @ k[j].T * hd**-0.5).masked_fill(~mask, float("-inf"))
        out[i] = sc.softmax(-1) @ v[j]
    out = out.transpose(0, 1)
    if bug != "sans_porte":
        out = out * torch.sigmoid(gate)
    return out.reshape(T, h * hd)


ATTN_BUGS = ["portes_en_bloc", "gain_sans_un", "rope_complet", "sans_porte"]


def attn_tensors(d: dict) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(d["seed"])
    h, kv, T, hd = d["h"], d["kv"], d["T"], d["hd"]
    return (
        torch.randn(T, h * 2 * hd, generator=g, dtype=torch.float64) * 1.5,
        torch.randn(kv, T, hd, generator=g, dtype=torch.float64) * 1.5,
        torch.randn(kv, T, hd, generator=g, dtype=torch.float64),
        torch.rand(hd, generator=g, dtype=torch.float64) * 0.6 - 0.3,
        torch.rand(hd, generator=g, dtype=torch.float64) * 0.6 - 0.3,
    )


def run_attn(fn, d: dict) -> list[int]:
    ts = attn_tensors(d)
    with torch.no_grad():
        out = torch.as_tensor(fn(*(t.clone() for t in ts), d["rotary_dim"], d["theta"], d["eps"]))
    if tuple(out.shape) != (d["T"], d["h"] * d["hd"]):
        raise ValueError("forme attendue : (T, h · hd)")
    return _milli(out)


# ------------------------------------------------------------------ E5 : disposition groupée


def ref_ungroup(w_qkvz, w_ba, Hk, r, dk, dv, *, bug: str = ""):
    """Fichier de Qwen3-Next -> (in_proj_qkv, in_proj_z, in_proj_b, in_proj_a) de Qwen3.5.
    Groupe i de w_qkvz : [q_i (dk), k_i (dk), v (r · dv), z (r · dv)] ; de w_ba : [b (r), a (r)]."""
    d = w_qkvz.shape[1]
    Hv = Hk * r
    if bug == "a_plat":
        q, k, v, z = w_qkvz.split([Hk * dk, Hk * dk, Hv * dv, Hv * dv])
        b, a = w_ba.split([Hv, Hv])
        return torch.cat([q, k, v]), z, b, a
    grp = w_qkvz.reshape(Hk, 2 * dk + 2 * r * dv, d)
    q, k, v, z = grp.split([dk, dk, r * dv, r * dv], dim=1)
    if bug == "v_z_echanges":
        v, z = z, v
    b, a = w_ba.reshape(Hk, 2 * r, d).split([r, r], dim=1)
    if bug == "b_a_echanges":
        b, a = a, b
    if bug == "groupes_entrelaces":
        qkv = torch.cat([q, k, v], dim=1).reshape(-1, d)
    else:
        qkv = torch.cat([q.reshape(-1, d), k.reshape(-1, d), v.reshape(-1, d)])
    return qkv, z.reshape(-1, d), b.reshape(-1, d), a.reshape(-1, d)


UNGROUP_BUGS = ["a_plat", "v_z_echanges", "b_a_echanges", "groupes_entrelaces"]


def ungroup_tensors(d: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Valeurs (entier + 0,5) / 1000 : floor(1000·x) est stable par construction."""
    g = torch.Generator().manual_seed(d["seed"])
    Hk, r, dk, dv, n = d["Hk"], d["r"], d["dk"], d["dv"], d["d"]

    def vals(rows):
        return (torch.randint(-3000, 3000, (rows, n), generator=g).double() + 0.5) / 1000

    return vals(Hk * (2 * dk + 2 * r * dv)), vals(Hk * 2 * r)


def run_ungroup(fn, d: dict) -> list[int]:
    w1, w2 = ungroup_tensors(d)
    out = [
        torch.as_tensor(t) for t in fn(w1.clone(), w2.clone(), d["Hk"], d["r"], d["dk"], d["dv"])
    ]
    Hv = d["Hk"] * d["r"]
    shapes = [
        (2 * d["Hk"] * d["dk"] + Hv * d["dv"], d["d"]),
        (Hv * d["dv"], d["d"]),
        (Hv, d["d"]),
        (Hv, d["d"]),
    ]
    if len(out) != 4 or [tuple(t.shape) for t in out] != shapes:
        raise ValueError("formes attendues : (2·Hk·dk + Hv·dv, d), (Hv·dv, d), (Hv, d), (Hv, d)")
    return _milli(*out)


# ------------------------------------------------------------------ E6 : MoE de Qwen3-Next


def _swiglu(x, wg, wu, wd, act=F.silu):
    return (act(x @ wg.T) * (x @ wu.T)) @ wd.T


def ref_moe(x, wr, wg, wu, wd, sg, su, sd, ws, k, *, bug: str = ""):
    """x (N, C) ; routeur wr (E, C) ; experts wg, wu (E, F, C), wd (E, C, F) ; expert partagé
    sg, su (Fs, C), sd (C, Fs) ; porte ws (C,). Sortie (N, C)."""
    logits = x @ wr.T
    p = logits.sigmoid() if bug == "routeur_sigmoide" else logits.softmax(-1)
    w, idx = p.topk(k, dim=-1)
    if bug != "sans_renormalisation":
        w = w / w.sum(-1, keepdim=True)
    act = F.relu if bug == "experts_relu" else F.silu
    y = torch.zeros_like(x)
    for n in range(x.shape[0]):
        for s in range(k):
            e = int(idx[n, s])
            y[n] += w[n, s] * _swiglu(x[n], wg[e], wu[e], wd[e], act)
    shared = _swiglu(x, sg, su, sd)
    if bug != "partage_sans_porte":
        shared = torch.sigmoid(x @ ws)[:, None] * shared
    return y + shared


MOE_BUGS = ["routeur_sigmoide", "sans_renormalisation", "experts_relu", "partage_sans_porte"]


def moe_tensors(d: dict) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(d["seed"])
    N, C, E, Fm, Fs = d["N"], d["C"], d["E"], d["F"], d["Fs"]

    def r(*s, a=1.0):
        return torch.randn(*s, generator=g, dtype=torch.float64) * a

    return (
        r(N, C, a=1.5),
        r(E, C),
        r(E, Fm, C, a=0.8),
        r(E, Fm, C, a=0.8),
        r(E, C, Fm, a=0.8),
        r(Fs, C, a=0.8),
        r(Fs, C, a=0.8),
        r(C, Fs, a=0.8),
        r(C),
    )


def run_moe(fn, d: dict) -> list[int]:
    ts = moe_tensors(d)
    with torch.no_grad():
        out = torch.as_tensor(fn(*(t.clone() for t in ts), d["k"]))
    if tuple(out.shape) != (d["N"], d["C"]):
        raise ValueError("forme attendue : (N, C)")
    return _milli(out)


# ------------------------------------------------------------------- génération


def _search(rng, draw, raw, run, ref_fn, bugs):
    """Tire des données jusqu'à : sortie loin des bords de floor ET chaque bug change la réponse."""
    while True:
        d = draw()
        if d is None or not _far(raw(d)):
            continue
        ref = run(ref_fn, d)
        variants = [lambda b=b, d=d: run(lambda *a, b=b: ref_fn(*a, bug=b), d) for b in bugs]
        if _bugs_all_differ(ref, variants):
            return d


def generate(rng: random.Random) -> list[dict[str, Any]]:
    e1 = {
        "V": rng.choice([151936, 248320]),
        "C": rng.choice([1024, 2048, 3072]),
        "L": rng.choice([24, 36, 48]),
        "h": rng.choice([8, 16, 32]),
        "kv": rng.choice([2, 4]),
        "hd": 256,
        "Hk": 16,
        "Hv": rng.choice([16, 32, 48]),
        "dk": 128,
        "dv": 128,
        "K": 4,
        "E": rng.choice([128, 256, 512]),
        "k": rng.choice([8, 10]),
        "Fm": rng.choice([256, 512, 768]),
        "Fs": rng.choice([256, 512]),
        "T": rng.choice([4096, 32768, 262144]),
    }

    def draw2():
        return {
            "seed": rng.randint(1, 10**6),
            "T": rng.choice([2, 3, 5]),
            "C": rng.choice([3, 4]),
            "K": rng.choice([3, 4]),
        }

    d2 = _search(
        rng,
        draw2,
        lambda d: _raw(*ref_conv(*conv_tensors(d))),
        run_conv,
        ref_conv,
        CONV_BUGS,
    )

    def draw3():
        return {
            "seed": rng.randint(1, 10**6),
            "T": rng.choice([3, 4]),
            "dk": rng.choice([3, 4]),
            "dv": rng.choice([2, 3]),
        }

    d3 = _search(
        rng,
        draw3,
        lambda d: _raw(*ref_delta(*delta_tensors(d))),
        run_delta,
        ref_delta,
        DELTA_BUGS,
    )

    def draw4():
        return {
            "seed": rng.randint(1, 10**6),
            "h": 4,
            "kv": 2,
            "T": rng.choice([3, 4]),
            "hd": 4,
            "rotary_dim": 2,
            "theta": rng.choice([100.0, 1000.0]),
            "eps": 1e-6,
        }

    d4 = _search(
        rng,
        draw4,
        lambda d: _raw(
            ref_gated_attention(*attn_tensors(d), d["rotary_dim"], d["theta"], d["eps"])
        ),
        run_attn,
        ref_gated_attention,
        ATTN_BUGS,
    )

    def draw5():
        return {
            "seed": rng.randint(1, 10**6),
            "Hk": rng.choice([2, 3]),
            "r": rng.choice([2, 3]),
            "dk": rng.choice([2, 3]),
            "dv": 2,
            "d": 3,
        }

    d5 = _search(
        rng,
        draw5,
        lambda d: _raw(*ungroup_tensors(d)),
        run_ungroup,
        ref_ungroup,
        UNGROUP_BUGS,
    )

    def draw6():
        d = {
            "seed": rng.randint(1, 10**6),
            "N": 4,
            "C": 4,
            "E": rng.choice([4, 6]),
            "k": 2,
            "F": 3,
            "Fs": 3,
        }
        x, wr = moe_tensors(d)[:2]
        srt = (x @ wr.T).softmax(-1).sort(dim=-1, descending=True).values[:, : d["k"] + 1]
        if float((srt[:, :-1] - srt[:, 1:]).min()) < 0.01:
            return None  # ordre et frontière du choix sans égalité, même approchée
        return d

    d6 = _search(
        rng,
        draw6,
        lambda d: _raw(ref_moe(*moe_tensors(d), d["k"])),
        run_moe,
        ref_moe,
        MOE_BUGS,
    )

    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Configuration hybride et cache",
            "titre": "Paramètres, actifs, octets du cache",
            "enonce": (
                "Un hybride de type Qwen3-Next : V jetons, dimension C, L blocs (L multiple de 4). "
                "Le dernier bloc de chaque groupe de 4 a une attention complète à porte : q_proj "
                "C -> h · 2 · hd (q ET porte), k_proj et v_proj C -> kv · hd, o_proj h · hd -> C, "
                "sans biais, et deux normes de hd gains (q_norm, k_norm). Les 3 autres ont un "
                "Gated DeltaNet : Hk têtes de clés de dk, Hv têtes de valeurs de dv ; "
                "in_proj_qkv C -> 2 · Hk · dk + Hv · dv (« largeur de la conv »), in_proj_z "
                "C -> Hv · dv, in_proj_b et in_proj_a C -> Hv, une convolution par canal de "
                "noyau K sur la largeur de la conv (sans biais), dt_bias et A_log (Hv chacun), une "
                "norme de dv gains, out_proj Hv · dv -> C. Chaque bloc : deux normes de C gains et "
                "un MoE : E experts SwiGLU de largeur Fm (3 matrices), un routeur E × C, un expert "
                "partagé SwiGLU de largeur Fs et sa porte (C nombres). Norme finale ; embedding et "
                "tête non liés. k experts routés par jeton. Cache en bfloat16 (2 octets), lot de "
                "1, après T jetons : k et v des blocs d'attention, et pour chaque bloc DeltaNet "
                "les K − 1 dernières entrées de la conv et une mémoire de dk × dv par tête de "
                "valeurs. `E1 = [paramètres, actifs par jeton (sans les E − k experts non choisis "
                "de chaque bloc), octets du cache après T jetons, plus petit nombre de jetons "
                "pour lequel les octets du cache KV atteignent ceux de l'état fixe]`."
            ),
            "donnees": e1,
            "indices": [
                "L'attention : 2 · C · h · hd (q et porte) + 2 · C · kv · hd + h · hd · C + 2 · hd.",
                "La conv a K poids par canal et voit q, k ET v : (2 · Hk · dk + Hv · dv) · K.",
                "Vérifie ta formule sur Qwen3-Next-80B : 79 674 391 296 paramètres "
                "(CAP-S3-031, section 2).",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "Attention à porte",
            "titre": "gated_attention",
            "enonce": (
                "Dans `exercises/S3-8/porte_s3_8.py`, écris `gated_attention(qg, k, v, wq, wk, rotary_dim, "
                "theta, eps)` : qg (T, h · 2 · hd) est la sortie de q_proj, rangée tête par tête "
                "[q_0 (hd), porte_0 (hd), q_1, porte_1, ...] ; k et v (kv, T, hd) ; wq et wk (hd,) "
                "les écarts à 1 des gains. Pour chaque tête : RMSNorm x / sqrt(moyenne(x²) + eps) "
                "· (1 + w), PUIS RoPE partiel sur les rotary_dim premières coordonnées (convention "
                "« moitiés » de S3-7, positions 0 .. T − 1). La tête q numéro i lit la tête kv "
                "i // (h / kv) ; scores × hd^(−1/2), causal, softmax, × v ; puis chaque sortie de "
                "tête multipliée par sigmoïde(sa porte). Rends (T, h · hd), tête 0 d'abord."
            ),
            "donnees": d4,
            "indices": [
                "qg.reshape(T, h, 2 · hd) : q dans la première moitié de chaque tête, la porte "
                "dans la seconde.",
                "Les gains stockés sont des écarts : un poids nul garde la norme telle quelle.",
                "La porte agit coordonnée par coordonnée, après le mélange des valeurs.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Convolution causale",
            "titre": "causal_conv",
            "enonce": (
                "Dans le même fichier, écris `causal_conv(x, w, state)` : x (T, C), "
                "w (C, K), state (K − 1, C), en float64. Avec u = [state ; x] (K − 1 + T lignes), "
                "y[t, c] = silu(Σ_j w[c, j] · u[t + j, c]) pour j = 0 .. K − 1 : chaque canal a son "
                "propre noyau et ne voit que le passé et le présent. Rends (y (T, C), nouvel état "
                "(K − 1, C) = les K − 1 dernières lignes de u)."
            ),
            "donnees": d2,
            "indices": [
                "w[c, K − 1] multiplie l'entrée du jeton t lui-même ; w[c, 0] la plus ancienne.",
                "Si T < K − 1, le nouvel état contient encore des lignes de l'ancien.",
                "silu(z) = z · sigmoïde(z), après la somme.",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Règle delta à porte",
            "titre": "gated_delta",
            "enonce": (
                "Dans le même fichier, écris `gated_delta(q, k, v, g, beta, S0)` pour UNE tête : "
                "q et k (T, dk) déjà unitaires (aucune échelle à ajouter), v (T, dv), g (T,) "
                "négatifs, beta (T,) dans (0, 1), S0 (dk, dv), en float64. Pour t = 0 .. T − 1 : "
                "la mémoire décroît, S <- exp(g_t) · S ; elle prédit pour k_t la valeur Sᵀ k_t ; "
                "elle écrit l'écart, S <- S + beta_t · k_t (v_t − Sᵀ k_t)ᵀ ; puis o_t = Sᵀ q_t "
                "(mémoire après l'écriture). Rends (o (T, dv), S final (dk, dv))."
            ),
            "donnees": d3,
            "indices": [
                "La prédiction se lit sur la mémoire DÉJÀ décrue.",
                "Avec beta = 1 et k unitaire, relire k_t juste après donne exactement v_t.",
                "S est (dk, dv) : la lecture est Sᵀ k, l'écriture un produit extérieur k ⊗ écart.",
            ],
        },
        {
            "id": "E5",
            "type": "code",
            "etape": "Disposition groupée du fichier",
            "titre": "ungroup_qkvz",
            "enonce": (
                "Dans le même fichier, écris `ungroup_qkvz(w_qkvz, w_ba, Hk, r, dk, dv)` : le "
                "fichier de Qwen3-Next range in_proj_qkvz par groupe, un groupe par tête de clés i : "
                "[q_i (dk lignes), k_i (dk), v (r · dv), z (r · dv)], où les r têtes de valeurs "
                "du groupe sont i · r .. i · r + r − 1 ; et in_proj_ba par groupe : [b (r lignes), "
                "a (r)]. Rends (qkv, z, b, a) dans la disposition de Qwen3.5 : qkv = toutes les q "
                "(tête 0 d'abord), puis toutes les k, puis toutes les v ; z, b, a de même."
            ),
            "donnees": d5,
            "indices": [
                "w_qkvz.reshape(Hk, 2 · dk + 2 · r · dv, d) met un groupe par ligne du premier axe.",
                "Ce ne sont que des lignes déplacées : aucune valeur ne change.",
                "Qwen3.5 : q | k | v, toutes les têtes de chaque sorte à la suite.",
            ],
        },
        {
            "id": "E6",
            "type": "code",
            "etape": "MoE de Qwen3-Next",
            "titre": "moe_next",
            "enonce": (
                "Dans le même fichier, écris `moe_next(x, wr, wg, wu, wd, sg, su, sd, ws, k)` : "
                "x (N, C) ; routeur wr (E, C) ; experts SwiGLU wg, wu (E, F, C), wd (E, C, F) ; "
                "expert partagé sg, su (Fs, C), sd (C, Fs) ; porte ws (C,) ; float64. Pour chaque "
                "jeton : p = softmax(x · wrᵀ) sur les E experts, garde les k plus probables, "
                "divise leurs p par leur somme ; sortie = Σ poids · expert(x) + sigmoïde(x · ws) "
                "· partagé(x), avec expert(x) = (silu(x wgᵀ) ⊙ (x wuᵀ)) wdᵀ. Rends (N, C)."
            ),
            "donnees": d6,
            "indices": [
                "Softmax sur TOUS les experts, puis top-k : le choix ne dépend pas de la fonction "
                "croissante, les poids si.",
                "La porte de l'expert partagé est un seul nombre par jeton.",
                "Les poids des k experts choisis somment à 1 après la division.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Hybrides : ce que l'on gagne, ce que l'on perd",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) ce que Qwen3-Next et Qwen3.5 changent aux "
                "modules précédents : pourquoi trois blocs sur quatre sans attention (mémoire du "
                "cache contre longueur, CAP-S3-031 section 3), ce que fait la règle delta et ce "
                "qu'elle oublie (section 4 : récentes contre anciennes), pourquoi un calcul par "
                "blocs pour le préfixe et jeton par jeton pour la génération (section 5), à quoi "
                "sert la porte de sortie de l'attention (section 8), et le MoE (softmax, expert "
                "partagé à porte). Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. "
                'Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S3-031 section 3 : à 262 144 jetons, le cache de Qwen3.5-0.8B pèse 3 082 Mio "
                "contre 12 288 si chaque bloc avait l'attention.",
                "Section 4 : la règle delta garde les 16 dernières paires (cosinus 0,94) quel que "
                "soit N, et perd les anciennes ; l'attention linéaire brouille tout.",
                "Section 7 : sur les vrais poids, nos logits sont à 6e-7 près de transformers.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S3-8, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S3-8.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S3-8 : ton code. Lance `uv run python porte.py check S3-8`."""

import torch  # noqa: F401


def gated_attention(qg, k, v, wq, wk, rotary_dim, theta, eps):
    """E2 : (T, h · hd) : q et porte par tête, norme (1 + w), RoPE partiel, causal, × sigmoïde."""
    raise NotImplementedError


def causal_conv(x, w, state):
    """E3 : (y (T, C), nouvel état (K − 1, C)) : convolution causale par canal, puis silu."""
    raise NotImplementedError


def gated_delta(q, k, v, g, beta, S0):
    """E4 : (o (T, dv), S (dk, dv)) : décroître, prédire, écrire l'écart, lire."""
    raise NotImplementedError


def ungroup_qkvz(w_qkvz, w_ba, Hk, r, dk, dv):
    """E5 : (qkv, z, b, a) dans la disposition de Qwen3.5."""
    raise NotImplementedError


def moe_next(x, wr, wg, wu, wd, sg, su, sd, ws, k):
    """E6 : (N, C) : softmax, top-k renormalisés, experts SwiGLU, expert partagé à porte."""
    raise NotImplementedError
'''

ANSWERS_TEMPLATE = """# Porte S3-8 : réponses sans code.
# E1 = [0, 0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", 0]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s3_8.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s3_8"))
        if mod is not None:
            for ex_id, name, run in (
                ("E2", "gated_attention", run_attn),
                ("E3", "causal_conv", run_conv),
                ("E4", "gated_delta", run_delta),
                ("E5", "ungroup_qkvz", run_ungroup),
                ("E6", "moe_next", run_moe),
            ):
                if hasattr(mod, name):
                    fn = getattr(mod, name)
                    out[ex_id] = safe_call(
                        lambda fn=fn, run=run, ex_id=ex_id: run(fn, ex[ex_id]["donnees"])
                    )
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
