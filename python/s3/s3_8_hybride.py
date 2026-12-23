"""S3-8 Qwen3-Next et Qwen3.5 : architectures hybrides (Gated DeltaNet + attention à porte).

Trois blocs sur quatre n'ont plus d'attention : un « Gated DeltaNet » garde, par tête, une mémoire
S de taille fixe (dk × dv). Le quatrième garde une attention complète, avec une porte sur sa sortie.

                                                        repris de
  4.1 config : types de couches (3 + 1), comptes,       S3-7 (lecture d'une config comme un diff)
      octets du cache (KV qui grandit, état fixe)
  4.2 normes (1 + w) et à porte ; attention à porte :   S3-5 (RMSNorm 1 + w), S3-2 (QK-norm),
      q_proj donne q ET la porte, RoPE sur 25 %          S3-7 (RoPE partiel), S3-1 (GQA, cache KV)
  4.3 convolution causale par canal (noyau 4) + SiLU     -
  4.4 règle delta à porte, jeton par jeton               -
  4.5 la même règle par blocs (système triangulaire)     -
  4.6 couche Gated DeltaNet ; disposition groupée du     -
      fichier de Qwen3-Next -> projections séparées
  4.7 MoE softmax de Qwen3-Next (expert partagé à        S3-3 (experts un par un, conversion)
      porte), modèle, cache hybride, chargement, génération

Qwen3.5-0.8B (752 millions de paramètres de texte) tient sur la machine du cours : les tests le
comparent à transformers sur ses vrais poids. Qwen3-Next-80B n'y tient pas : même code, comparé à
transformers en miniature, et ses comptes et formes contre les en-têtes de son vrai fichier.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from s3.s3_1_llama import SwiGLU, repeat_kv, rope_cos_sin, rope_inv_freq
from s3.s3_5_mistral_gemma3 import GemmaRMSNorm
from s3.s3_7_glm_kimi import apply_partial_rope

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "data" / "weights" / "qwen3.5-0.8B"
LINEAR, FULL = "linear_attention", "full_attention"

# ------------------------------------------------------------------ 4.1 configuration hybride


def hybrid_layer_types(n_layers: int, interval: int = 4) -> tuple[str, ...]:
    """Un bloc sur `interval` (le dernier de chaque groupe) garde l'attention complète."""
    return tuple(FULL if (i + 1) % interval == 0 else LINEAR for i in range(n_layers))


@dataclass
class HybridConfig:
    """Valeurs par défaut : le modèle de texte de Qwen/Qwen3.5-0.8B."""

    vocab_size: int = 248320
    d_model: int = 1024
    n_layers: int = 24
    # attention complète à porte (1 bloc sur 4)
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 1e7
    # Gated DeltaNet (3 blocs sur 4)
    lin_k_heads: int = 16
    lin_v_heads: int = 16
    lin_k_dim: int = 128
    lin_v_dim: int = 128
    conv_kernel: int = 4
    # MLP dense (n_experts = 0) ou MoE de Qwen3-Next dans chaque bloc
    d_ff: int = 3584
    n_experts: int = 0
    top_k: int = 0
    moe_d_ff: int = 0
    shared_d_ff: int = 0
    norm_topk_prob: bool = True
    full_attention_interval: int = 4
    layer_types: tuple[str, ...] | None = None
    rms_eps: float = 1e-6
    tie_embeddings: bool = True
    context_length: int = 262144

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = hybrid_layer_types(self.n_layers, self.full_attention_interval)
        self.layer_types = tuple(self.layer_types)
        if len(self.layer_types) != self.n_layers:
            raise ValueError(f"{len(self.layer_types)} types pour {self.n_layers} blocs")
        unknown = set(self.layer_types) - {LINEAR, FULL}
        if unknown:
            raise ValueError(f"types de couches non construits : {sorted(unknown)}")
        if self.lin_v_heads % self.lin_k_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("têtes de valeurs (ou q) : un multiple des têtes de clés (ou kv)")

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def key_dim(self) -> int:
        return self.lin_k_heads * self.lin_k_dim

    @property
    def value_dim(self) -> int:
        return self.lin_v_heads * self.lin_v_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim  # la convolution voit q, k et v


def _refuse(why: str):
    raise ValueError(f"non construit dans S3-8 : {why}")


def config_from_hf(d: Mapping) -> HybridConfig:
    """config.json de Qwen3.5 (composite : text_config) ou de Qwen3-Next (plat) -> HybridConfig.

    Refuse ce que ce module ne construit pas, au lieu de le calculer faux : une RoPE mise à
    l'échelle, des blocs sans MoE au milieu d'un MoE, une attention sans porte, d'autres couches.
    Les sections de MRoPE de Qwen3.5 servent aux images ; pour du texte, les trois positions
    (temps, hauteur, largeur) sont égales et c'est le RoPE ordinaire : on les ignore.
    """
    t = d.get("text_config", d)
    if t.get("attn_output_gate", True) is False:
        _refuse("attention sans porte de sortie")
    if t.get("mlp_only_layers"):
        _refuse("blocs à MLP dense au milieu d'un MoE (mlp_only_layers)")
    n_experts = int(t.get("num_experts", 0) or 0)
    if n_experts and t.get("decoder_sparse_step", 1) != 1:
        _refuse("MoE un bloc sur plusieurs (decoder_sparse_step)")
    rope = dict(t.get("rope_parameters") or {})
    scaling = t.get("rope_scaling")
    for r in (rope, scaling or {}):
        if r.get("rope_type", r.get("type", "default")) != "default":
            _refuse(f"RoPE « {r.get('rope_type', r.get('type'))} »")
    n_layers = t["num_hidden_layers"]
    interval = t.get("full_attention_interval", 4)
    return HybridConfig(
        vocab_size=t["vocab_size"],
        d_model=t["hidden_size"],
        n_layers=n_layers,
        n_heads=t["num_attention_heads"],
        n_kv_heads=t["num_key_value_heads"],
        head_dim=t["head_dim"],
        partial_rotary_factor=float(
            rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0))
        ),
        rope_theta=float(rope.get("rope_theta", t.get("rope_theta", 10000.0))),
        lin_k_heads=t["linear_num_key_heads"],
        lin_v_heads=t["linear_num_value_heads"],
        lin_k_dim=t["linear_key_head_dim"],
        lin_v_dim=t["linear_value_head_dim"],
        conv_kernel=t["linear_conv_kernel_dim"],
        d_ff=t["intermediate_size"],
        n_experts=n_experts,
        top_k=int(t.get("num_experts_per_tok", 0) or 0),
        moe_d_ff=int(t.get("moe_intermediate_size", 0) or 0),
        shared_d_ff=int(t.get("shared_expert_intermediate_size", 0) or 0),
        norm_topk_prob=bool(t.get("norm_topk_prob", True)),
        full_attention_interval=interval,
        layer_types=tuple(t.get("layer_types") or hybrid_layer_types(n_layers, interval)),
        rms_eps=float(t.get("rms_norm_eps", 1e-6)),
        tie_embeddings=bool(t.get("tie_word_embeddings", d.get("tie_word_embeddings", False))),
        context_length=t.get("max_position_embeddings", 262144),
    )


def _attn_params(c: HybridConfig) -> int:
    C, q, kv = c.d_model, c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim
    return C * 2 * q + 2 * C * kv + q * C + 2 * c.head_dim  # q ET porte ; normes de q et k


def _linear_params(c: HybridConfig) -> int:
    C, Hv = c.d_model, c.lin_v_heads
    proj = C * c.conv_dim + C * c.value_dim + 2 * C * Hv  # qkv, z, b, a
    return proj + c.conv_dim * c.conv_kernel + 2 * Hv + c.lin_v_dim + c.value_dim * C


def _mlp_params(c: HybridConfig) -> int:
    C = c.d_model
    if not c.n_experts:
        return 3 * C * c.d_ff
    experts = c.n_experts * 3 * C * c.moe_d_ff
    return experts + c.n_experts * C + 3 * C * c.shared_d_ff + C  # routeur, partagé et sa porte


def count_params(c: HybridConfig) -> int:
    """Paramètres du modèle (tête liée comptée une fois) ; la couche MTP du fichier à part."""
    per = {LINEAR: _linear_params(c), FULL: _attn_params(c)}
    blocks = sum(per[t] + _mlp_params(c) + 2 * c.d_model for t in c.layer_types)
    emb = c.vocab_size * c.d_model * (1 if c.tie_embeddings else 2)
    return emb + blocks + c.d_model


def active_params(c: HybridConfig) -> int:
    """Paramètres qui servent à un jeton : tout, moins les experts qu'il ne choisit pas."""
    unused = (c.n_experts - c.top_k) * 3 * c.d_model * c.moe_d_ff if c.n_experts else 0
    return count_params(c) - c.n_layers * unused


def cache_bytes(c: HybridConfig, T: int, batch: int = 1, bytes_per: int = 2) -> dict[str, int]:
    """Mémoire du cache après T jetons : le KV des blocs d'attention grandit avec T ; l'état des
    blocs DeltaNet (les K-1 dernières entrées de la conv, une matrice dk × dv par tête) est fixe."""
    n_full, n_lin = c.layer_types.count(FULL), c.layer_types.count(LINEAR)
    kv = n_full * 2 * batch * c.n_kv_heads * T * c.head_dim * bytes_per
    conv = n_lin * batch * (c.conv_kernel - 1) * c.conv_dim * bytes_per
    delta = n_lin * batch * c.lin_v_heads * c.lin_k_dim * c.lin_v_dim * bytes_per
    return {"kv": kv, "conv": conv, "delta": delta, "total": kv + conv + delta}


# ------------------------------------------------------------------ 4.2 normes, attention à porte


class ZeroCenteredRMSNorm(GemmaRMSNorm):
    """La RMSNorm (1 + w) de S3-5 : poids stocké = écart à 1, initialisé à 0."""


class GatedRMSNorm(nn.Module):
    """y = RMSNorm(x) · w · silu(z) : la norme de la sortie du DeltaNet, multipliée par une porte
    calculée sur l'entrée du bloc. Ici le gain est direct (initialisé à 1), pas 1 + w."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x32.to(dtype) * F.silu(z.float())).to(dtype)


def hybrid_inv_freq(c: HybridConfig) -> torch.Tensor:
    """Fréquences sur les rotary_dim premières coordonnées (64 sur 256 pour Qwen3.5)."""
    return rope_inv_freq(c.rotary_dim, c.rope_theta)


def split_query_gate(x: torch.Tensor, n_heads: int, head_dim: int):
    """Sortie de q_proj (..., n_heads · 2 · head_dim) -> q et porte (..., n_heads, head_dim).

    Les deux sont rangés tête par tête : [q_0, porte_0, q_1, porte_1, ...], chacun de head_dim.
    """
    x = x.view(*x.shape[:-1], n_heads, 2 * head_dim)
    return x[..., :head_dim], x[..., head_dim:]


class GatedAttention(nn.Module):
    """Attention complète de Qwen3-Next : GQA, QK-norm (1 + w) par tête AVANT RoPE, RoPE partiel,
    puis la sortie de chaque tête multipliée par sigmoïde(porte) avant o_proj. Une porte proche de
    0 laisse le bloc « ne rien écrire » sans concentrer l'attention sur un jeton puits."""

    def __init__(self, c: HybridConfig):
        super().__init__()
        self.c = c
        q = c.n_heads * c.head_dim
        self.q_proj = nn.Linear(c.d_model, 2 * q, bias=False)
        self.k_proj = nn.Linear(c.d_model, c.n_kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.d_model, c.n_kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(q, c.d_model, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(c.head_dim, c.rms_eps)
        self.k_norm = ZeroCenteredRMSNorm(c.head_dim, c.rms_eps)

    def forward(self, x, cos, sin, cache: HybridCache | None = None, layer: int = 0):
        c = self.c
        B, T, _ = x.shape
        q, gate = split_query_gate(self.q_proj(x), c.n_heads, c.head_dim)
        q = self.q_norm(q).transpose(1, 2)  # (B, h, T, hd)
        k = self.k_norm(self.k_proj(x).view(B, T, c.n_kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        q, k = apply_partial_rope(q, cos, sin), apply_partial_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update_kv(layer, k, v)
        past = k.shape[2] - T
        rep = c.n_heads // c.n_kv_heads
        k, v = repeat_kv(k, rep), repeat_kv(v, rep)
        scores = (q @ k.transpose(-1, -2)) * c.head_dim**-0.5
        future = torch.ones(T, past + T, dtype=torch.bool, device=x.device).triu(past + 1)
        scores = scores.masked_fill(future, float("-inf"))
        out = torch.softmax(scores.float(), dim=-1).to(q.dtype) @ v
        out = out.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate.reshape(B, T, -1))
        return self.o_proj(out)


# ------------------------------------------------------------------ 4.3 convolution causale


def causal_conv1d(x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor | None = None):
    """Convolution par canal, causale, puis SiLU : y_t = silu(Σ_j w_j · x_(t-K+1+j)).

    x (B, T, C), weight (C, K), state (B, K-1, C) : les K-1 entrées précédentes (zéros si None).
    Renvoie y (B, T, C) et le nouvel état (les K-1 dernières entrées) : traiter une séquence d'un
    coup ou par morceaux donne la même chose.
    """
    B, T, C = x.shape
    K = weight.shape[-1]
    if state is None:
        state = x.new_zeros(B, K - 1, C)
    full = torch.cat([state.to(x.dtype), x], dim=1)  # (B, K-1+T, C)
    y = F.conv1d(full.transpose(1, 2), weight.to(x.dtype).unsqueeze(1), groups=C)  # longueur T
    return F.silu(y).transpose(1, 2), full[:, full.shape[1] - (K - 1) :]


# ------------------------------------------------------------------ 4.4 règle delta à porte


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """x / sqrt(Σ x² + eps) sur le dernier axe : q et k unitaires (eps sous la racine)."""
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.promote_types(x.dtype, torch.float32)  # bfloat16 -> float32 ; float64 reste


def gated_delta_rule(q, k, v, g, beta, state=None):
    """La règle, jeton par jeton. q, k (B, T, H, dk) ; v (B, T, H, dv) ; g, beta (B, T, H) ;
    état S (B, H, dk, dv), zéros si None.

        S_t = α_t (I - β_t k_t k_tᵀ) S_(t-1) + β_t k_t v_tᵀ,  α_t = exp(g_t),  o_t = S_tᵀ q_t

    Lue autrement : la mémoire décroît (α), prédit pour k_t la valeur (α S)ᵀ k_t, et n'écrit que
    l'écart β_t (v_t - prédiction) : c'est la règle delta (Widrow-Hoff) appliquée à S.
    Aucune normalisation ici : la couche passe q et k déjà normalisés, q déjà × dk^-1/2.
    """
    dt = _compute_dtype(q)
    q, k, v, g, beta = (t.to(dt) for t in (q, k, v, g, beta))
    B, T, Hh, dk = k.shape
    S = q.new_zeros(B, Hh, dk, v.shape[-1]) if state is None else state.to(dt)
    outs = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        pred = torch.einsum("bhkv,bhk->bhv", S, k[:, t])
        S = S + torch.einsum("bhk,bhv->bhkv", k[:, t], beta[:, t, :, None] * (v[:, t] - pred))
        outs.append(torch.einsum("bhkv,bhk->bhv", S, q[:, t]))
    return torch.stack(outs, dim=1), S


# ------------------------------------------------------------------ 4.5 la même règle par blocs


def gated_delta_rule_chunked(q, k, v, g, beta, state=None, chunk_size: int = 64):
    """Mêmes entrées, même sortie que gated_delta_rule, par blocs de chunk_size jetons.

    Dans un bloc, avec γ_t = Σ_(i≤t) g_i et S_0 l'état d'entrée, la valeur écrite au jeton t,
    u_t = β_t (v_t - (α_t S_(t-1))ᵀ k_t), vérifie
        u_t + β_t Σ_(j<t) e^(γ_t-γ_j) (k_tᵀ k_j) u_j = β_t v_t - β_t e^(γ_t) S_0ᵀ k_t :
    un système triangulaire inférieur (diagonale 1), le même pour tous les blocs à S_0 près.
    D'où U = U0 - W S_0 avec U0 = L⁻¹ diag(β) V et W = L⁻¹ diag(β e^γ) K, calculés pour tous les
    blocs à la fois ; seule la propagation de l'état reste séquentielle, bloc par bloc :
        O = diag(e^γ) Q S_0 + (M ∘ Q Kᵀ) U,   M_tj = e^(γ_t-γ_j) pour j ≤ t, 0 sinon
        S_fin = e^(γ_C) S_0 + (diag(e^(γ_C-γ)) K)ᵀ U
    Les jetons ajoutés pour compléter le dernier bloc ont k = v = 0, β = 0 et g = 0 : ils
    n'écrivent rien et n'oublient rien.
    """
    dt = _compute_dtype(q)
    q, k, v, g, beta = (t.to(dt) for t in (q, k, v, g, beta))
    B, T, Hh, dk = k.shape
    dv, Cn = v.shape[-1], chunk_size
    pad = (-T) % Cn
    # (B, H, N, C, d) : têtes devant, puis blocs, puis position dans le bloc
    q, k, v = (F.pad(t, (0, 0, 0, 0, 0, pad)).transpose(1, 2) for t in (q, k, v))
    g, beta = (F.pad(t, (0, 0, 0, pad)).transpose(1, 2) for t in (g, beta))
    N = (T + pad) // Cn
    q, k, v = (t.reshape(B, Hh, N, Cn, -1) for t in (q, k, v))
    g, beta = (t.reshape(B, Hh, N, Cn) for t in (g, beta))

    gamma = g.cumsum(-1)  # log du produit des α depuis le début du bloc
    diff = gamma[..., :, None] - gamma[..., None, :]  # γ_t - γ_j
    lower = torch.ones(Cn, Cn, dtype=torch.bool, device=q.device).tril()
    decay = diff.masked_fill(~lower, float("-inf")).exp()  # M : 0 au-dessus de la diagonale
    strict = decay.masked_fill(lower & ~lower.tril(-1), 0.0)  # j < t seulement
    L = torch.eye(Cn, dtype=dt, device=q.device) + beta[..., None] * strict * (
        k @ k.transpose(-1, -2)
    )
    eg = gamma.exp()[..., None]
    U0 = torch.linalg.solve_triangular(L, beta[..., None] * v, upper=False, unitriangular=True)
    Wk = torch.linalg.solve_triangular(L, beta[..., None] * eg * k, upper=False, unitriangular=True)
    attn = decay * (q @ k.transpose(-1, -2))
    k_end = (gamma[..., -1:] - gamma).exp()[..., None] * k  # clés décrues jusqu'à la fin du bloc

    S = q.new_zeros(B, Hh, dk, dv) if state is None else state.to(dt)
    outs = []
    for n in range(N):
        U = U0[:, :, n] - Wk[:, :, n] @ S
        outs.append((eg[:, :, n] * q[:, :, n]) @ S + attn[:, :, n] @ U)
        S = gamma[:, :, n, -1, None, None].exp() * S + k_end[:, :, n].transpose(-1, -2) @ U
    o = torch.stack(outs, dim=2).reshape(B, Hh, N * Cn, dv)[:, :, :T]
    return o.transpose(1, 2), S


# ------------------------------------------------------------------ 4.6 couche Gated DeltaNet


def decay_and_beta(a, b, A_log, dt_bias):
    """g = -exp(A_log) · softplus(a + dt_bias) ≤ 0 (log de la décroissance α) ; β = sigmoïde(b).

    Forme héritée de Mamba 2 : exp(A_log) > 0 est une vitesse d'oubli par tête, softplus(a + dt)
    un pas de temps qui dépend du jeton. β ∈ (0, 1) est le taux d'apprentissage de la règle delta.
    """
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    return g, torch.sigmoid(b)


class GatedDeltaNet(nn.Module):
    """Le mélangeur de jetons de 3 blocs sur 4 (noms et disposition du fichier de Qwen3.5).

    x -> q k v (in_proj_qkv) -> conv causale + SiLU -> L2-norm de q et k, q × dk^-1/2
      -> règle delta à porte (g, β calculés sur x) -> RMSNorm · silu(z) -> out_proj.
    Avec plus de têtes de valeurs que de clés (Qwen3-Next : 32 et 16), chaque tête de clés sert
    les têtes de valeurs consécutives : 0 sert 0 et 1, 1 sert 2 et 3, etc.
    """

    def __init__(self, c: HybridConfig):
        super().__init__()
        self.c = c
        Hv = c.lin_v_heads
        self.in_proj_qkv = nn.Linear(c.d_model, c.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(c.d_model, c.value_dim, bias=False)
        self.in_proj_b = nn.Linear(c.d_model, Hv, bias=False)
        self.in_proj_a = nn.Linear(c.d_model, Hv, bias=False)
        self.conv1d = nn.Conv1d(
            c.conv_dim, c.conv_dim, c.conv_kernel, groups=c.conv_dim, bias=False
        )
        self.dt_bias = nn.Parameter(torch.ones(Hv))
        self.A_log = nn.Parameter(torch.empty(Hv).uniform_(0.01, 16).log())
        self.norm = GatedRMSNorm(c.lin_v_dim, c.rms_eps)
        self.out_proj = nn.Linear(c.value_dim, c.d_model, bias=False)

    def forward(self, x, cache: HybridCache | None = None, layer: int = 0, chunk_size: int = 64):
        c = self.c
        B, T, _ = x.shape
        Hk, Hv, dk, dv = c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim
        conv_state, state = cache.linear_state(layer) if cache is not None else (None, None)
        mixed, conv_state = causal_conv1d(self.in_proj_qkv(x), self.conv1d.weight[:, 0], conv_state)
        q, k, v = mixed.split([c.key_dim, c.key_dim, c.value_dim], dim=-1)
        q = l2norm(q.reshape(B, T, Hk, dk).float()) * dk**-0.5
        k = l2norm(k.reshape(B, T, Hk, dk).float())
        v = v.reshape(B, T, Hv, dv)
        if Hv != Hk:
            q, k = q.repeat_interleave(Hv // Hk, dim=2), k.repeat_interleave(Hv // Hk, dim=2)
        g, beta = decay_and_beta(self.in_proj_a(x), self.in_proj_b(x), self.A_log, self.dt_bias)
        if T == 1:
            o, state = gated_delta_rule(q, k, v, g, beta, state)
        else:
            o, state = gated_delta_rule_chunked(q, k, v, g, beta, state, chunk_size)
        if cache is not None:
            cache.set_linear_state(layer, conv_state, state)
        z = self.in_proj_z(x).reshape(B, T, Hv, dv)
        o = self.norm(o.to(x.dtype), z).reshape(B, T, c.value_dim)
        return self.out_proj(o)


def ungroup_qkvz(w_qkvz: torch.Tensor, w_ba: torch.Tensor, c: HybridConfig) -> dict:
    """Disposition du fichier de Qwen3-Next -> projections séparées de Qwen3.5 (mêmes lignes).

    in_proj_qkvz range, pour chaque tête de clés i : q_i (dk lignes), k_i (dk), puis v et z des
    r = Hv / Hk têtes de valeurs qu'elle sert (r · dv lignes chacun) ; in_proj_ba : b puis a de
    ces r têtes. Qwen3.5 range q | k | v dans in_proj_qkv, et z, b, a à part.
    """
    Hk, dk, dv = c.lin_k_heads, c.lin_k_dim, c.lin_v_dim
    r, d = c.lin_v_heads // Hk, w_qkvz.shape[-1]
    q, k, v, z = w_qkvz.reshape(Hk, 2 * dk + 2 * r * dv, d).split([dk, dk, r * dv, r * dv], dim=1)
    b, a = w_ba.reshape(Hk, 2 * r, d).split([r, r], dim=1)
    rows = lambda t: t.reshape(-1, d)  # noqa: E731 : groupes mis bout à bout
    return {
        "in_proj_qkv": torch.cat([rows(q), rows(k), rows(v)]),
        "in_proj_z": rows(z),
        "in_proj_b": rows(b),
        "in_proj_a": rows(a),
    }


# ------------------------------------------------------------------ 4.7 MoE, modèle, cache


def route_softmax_topk(logits: torch.Tensor, top_k: int, norm_topk_prob: bool = True):
    """Routeur de Qwen3-Next : softmax sur TOUS les experts, puis les top_k plus probables,
    renormalisés pour sommer à 1 (norm_topk_prob). Poids (N, k) et indices (N, k)."""
    probs = torch.softmax(logits.float(), dim=-1)
    w, idx = probs.topk(top_k, dim=-1)
    if norm_topk_prob:
        w = w / w.sum(-1, keepdim=True)
    return w.to(logits.dtype), idx


class SparseMoE(nn.Module):
    """Experts SwiGLU un par un (comme le fichier), un expert partagé que voit chaque jeton,
    multiplié par sa porte : sigmoïde(⟨w, x⟩), un scalaire par jeton."""

    def __init__(self, c: HybridConfig):
        super().__init__()
        self.c = c
        self.gate = nn.Linear(c.d_model, c.n_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(c.d_model, c.moe_d_ff) for _ in range(c.n_experts))
        self.shared_expert = SwiGLU(c.d_model, c.shared_d_ff)
        self.shared_expert_gate = nn.Linear(c.d_model, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, self.c.d_model)
        w, idx = route_softmax_topk(self.gate(flat), self.c.top_k, self.c.norm_topk_prob)
        y = torch.zeros_like(flat)
        for e in idx.unique().tolist():  # seulement les experts choisis par au moins un jeton
            tok, slot = torch.where(idx == e)
            y = y.index_add(0, tok, self.experts[e](flat[tok]) * w[tok, slot, None])
        shared = torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
        return (y + shared).view(x.shape)


class HybridCache:
    """Cache d'un modèle hybride : k et v des blocs d'attention (grandissent avec T), et, pour
    chaque bloc DeltaNet, l'état de la convolution (K-1 entrées) et la mémoire S (taille fixe)."""

    def __init__(self, c: HybridConfig):
        self.c = c
        self.length = 0  # jetons déjà traités : position du prochain
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.conv: dict[int, torch.Tensor] = {}
        self.state: dict[int, torch.Tensor] = {}

    def update_kv(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        if layer in self.kv:
            pk, pv = self.kv[layer]
            k, v = torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2)
        self.kv[layer] = (k, v)
        return k, v

    def linear_state(self, layer: int):
        return self.conv.get(layer), self.state.get(layer)

    def set_linear_state(self, layer: int, conv: torch.Tensor, state: torch.Tensor):
        self.conv[layer], self.state[layer] = conv, state

    def nbytes(self) -> dict[str, int]:
        size = lambda t: t.numel() * t.element_size()  # noqa: E731
        kv = sum(size(k) + size(v) for k, v in self.kv.values())
        conv = sum(size(t) for t in self.conv.values())
        delta = sum(size(t) for t in self.state.values())
        return {"kv": kv, "conv": conv, "delta": delta, "total": kv + conv + delta}


class HybridBlock(nn.Module):
    def __init__(self, c: HybridConfig, layer: int):
        super().__init__()
        self.kind = c.layer_types[layer]
        self.input_layernorm = ZeroCenteredRMSNorm(c.d_model, c.rms_eps)
        if self.kind == LINEAR:
            self.linear_attn = GatedDeltaNet(c)
        else:
            self.self_attn = GatedAttention(c)
        self.post_attention_layernorm = ZeroCenteredRMSNorm(c.d_model, c.rms_eps)
        self.mlp = SparseMoE(c) if c.n_experts else SwiGLU(c.d_model, c.d_ff)

    def forward(self, x, cos, sin, cache=None, layer=0):
        h = self.input_layernorm(x)
        if self.kind == LINEAR:
            x = x + self.linear_attn(h, cache, layer)
        else:
            x = x + self.self_attn(h, cos, sin, cache, layer)
        return x + self.mlp(self.post_attention_layernorm(x))


class HybridModel(nn.Module):
    def __init__(self, cfg: HybridConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(HybridBlock(cfg, i) for i in range(cfg.n_layers))
        self.norm = ZeroCenteredRMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.register_buffer("inv_freq", hybrid_inv_freq(cfg), persistent=False)

    def forward(self, idx: torch.Tensor, cache: HybridCache | None = None) -> torch.Tensor:
        T = idx.shape[1]
        past = cache.length if cache is not None else 0
        cos, sin = rope_cos_sin(torch.arange(past, past + T, device=idx.device), self.inv_freq)
        x = self.embed_tokens(idx)
        for i, block in enumerate(self.layers):
            x = block(x, cos.to(x.dtype), sin.to(x.dtype), cache, i)
        if cache is not None:
            cache.length += T
        return self.lm_head(self.norm(x))


def convert_hf(sd: Mapping[str, torch.Tensor], c: HybridConfig) -> dict[str, torch.Tensor]:
    """Noms du fichier ou de transformers -> nos noms (ceux du fichier de Qwen3.5, sans préfixe).

    - préfixes « model.language_model. » (Qwen3.5, fichier composite) ou « model. » retirés ;
    - encodeur d'images (« model.visual. ») et couche MTP (« mtp. ») ignorés, comme transformers ;
    - Qwen3-Next : in_proj_qkvz et in_proj_ba (disposition groupée) -> projections séparées ;
    - experts empilés par transformers (gate_up_proj (E, 2F, C), down_proj (E, C, F)) -> un par un ;
    - tête liée : lm_head = embed_tokens.
    """
    out: dict[str, torch.Tensor] = {}
    for name, t in sd.items():
        if name.startswith(("mtp.", "model.visual.")) or "rotary_emb" in name:
            continue
        k = name.removeprefix("model.language_model.").removeprefix("model.")
        if k.endswith("in_proj_qkvz.weight"):
            pre = k.removesuffix("in_proj_qkvz.weight")
            ba = sd[name.replace("in_proj_qkvz", "in_proj_ba")]
            for part, w in ungroup_qkvz(t, ba, c).items():
                out[f"{pre}{part}.weight"] = w
        elif k.endswith("in_proj_ba.weight"):
            continue  # lu avec in_proj_qkvz
        elif k.endswith("experts.gate_up_proj"):
            pre, half = k.removesuffix("gate_up_proj"), t.shape[1] // 2
            for e in range(t.shape[0]):
                out[f"{pre}{e}.gate_proj.weight"] = t[e, :half]
                out[f"{pre}{e}.up_proj.weight"] = t[e, half:]
        elif k.endswith("experts.down_proj"):
            pre = k.removesuffix("down_proj")
            for e in range(t.shape[0]):
                out[f"{pre}{e}.down_proj.weight"] = t[e]
        else:
            out[k] = t
    if c.tie_embeddings:
        out.pop("lm_head.weight", None)
        if "embed_tokens.weight" in out:
            out["lm_head.weight"] = out["embed_tokens.weight"]
    return out


@torch.no_grad()
def load_hf_weights(model: HybridModel, sd: Mapping[str, torch.Tensor]) -> HybridModel:
    """Copie tout ou rien : noms et formes vérifiés avant la première copie."""
    ours = convert_hf(sd, model.cfg)
    target = model.state_dict()
    missing, extra = sorted(set(target) - set(ours)), sorted(set(ours) - set(target))
    if missing or extra:
        raise KeyError(f"clés manquantes {missing[:5]}…, clés en trop {extra[:5]}…")
    for k, t in ours.items():
        if tuple(t.shape) != tuple(target[k].shape):
            raise ValueError(f"{k} : forme {tuple(t.shape)}, {tuple(target[k].shape)} attendue")
    params = dict(model.named_parameters(remove_duplicate=False))
    for k, t in ours.items():
        params[k].copy_(t)  # avec conversion de type : bfloat16 du fichier -> float32
    return model


def from_pretrained(
    path: str | Path = DEFAULT_DIR, device: str = "cpu", dtype: torch.dtype = torch.float32
) -> HybridModel:
    """Dossier avec config.json et des fichiers .safetensors -> HybridModel en mode eval.

    Seuls les tenseurs du modèle de texte sont lus (ni l'encodeur d'images ni la couche MTP)."""
    from safetensors import safe_open

    path = Path(path)
    cfg = config_from_hf(json.loads((path / "config.json").read_text()))
    sd = {}
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(str(f), "pt") as fh:
            for k in fh.keys():
                if not k.startswith(("mtp.", "model.visual.")):
                    sd[k] = fh.get_tensor(k)
    model = HybridModel(cfg).to(dtype)
    load_hf_weights(model, sd)
    return model.to(device).eval()


def generate(
    model: HybridModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    use_cache: bool = True,
    eos_id: int | None = None,
) -> torch.Tensor:
    """Décodage glouton ; avec cache, le préfixe une fois, puis un jeton par pas : le DeltaNet
    reprend son état fixe, l'attention son cache KV."""
    model.eval()
    cache = HybridCache(model.cfg) if use_cache else None
    out, step_in = idx, idx
    for _ in range(max_new_tokens):
        logits = model(step_in, cache=cache) if use_cache else model(out)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, nxt], dim=1)
        step_in = nxt
        if eos_id is not None and bool((nxt == eos_id).all()):
            break
    return out


def load_tokenizer(path: str | Path = DEFAULT_DIR):
    """Le tokeniseur publié (BPE sur octets, 248 070 jetons)."""
    import tokenizers

    return tokenizers.Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
