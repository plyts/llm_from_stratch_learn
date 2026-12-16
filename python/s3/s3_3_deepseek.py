"""S3-3 DeepSeek-V3 : attention MLA et bloc MoE, une section du guide par pièce.

Llama (S3-1)                                  DeepSeek-V3 (ce module)
  RoPE sur toute la tête, coordonnées i, i+d/2  4.1 RoPE sur 64 coordonnées seulement, par paires voisines
  k, v : une projection par tête                4.2 MLA : un latent de 512 nombres par jeton, d'où sortent
                                                    k et v des 128 têtes ; une clé RoPE partagée
  cache : k et v de chaque tête kv              4.3 cache : le latent et la clé RoPE (576 nombres) ;
                                                    absorption de W_UK dans q, de W_UV après l'attention
  un MLP SwiGLU par bloc                        4.4 routeur : sigmoïde, biais de correction, 4 groupes
                                                    sur 8, 8 experts sur 256, poids renormalisés × 2,5
                                                4.5 experts routés + expert partagé ; 3 blocs denses
                                                4.6 équilibrage : biais mis à jour par le signe de
                                                    l'écart à la charge moyenne ; perte par séquence
                                                4.7 le modèle, comparé à transformers ; 671 milliards
                                                    de paramètres, 36,6 milliards activés par jeton

Repris de S3-1 sans changement : RMSNorm, SwiGLU, rope_inv_freq, apply_rope (convention « moitiés »,
encore utilisée quand rope_interleave est faux).

Le vrai modèle (1,37 To en FP8) ne tient sur aucune machine du cours : les tests comparent ce code à
DeepseekV3ForCausalLM de transformers sur des configurations miniatures à poids aléatoires.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from s3.s3_1_llama import RMSNorm, SwiGLU, apply_rope, rope_inv_freq

LATENT_EPS = 1e-6  # eps des deux RMSNorm de latent : fixé (défaut), pas lu dans la config


@dataclass
class DeepSeekV3Config:
    """Valeurs par défaut : config.json de deepseek-ai/DeepSeek-V3 (contexte d'origine 4 096)."""

    vocab_size: int = 129280
    d_model: int = 7168
    n_layers: int = 61
    n_heads: int = 128
    q_lora_rank: int | None = 1536  # None : q = q_proj(x) directement
    kv_lora_rank: int = 512  # taille du latent de k et v
    qk_nope_head_dim: int = 128  # partie de q et k sans position
    qk_rope_head_dim: int = 64  # partie qui tourne (RoPE)
    v_head_dim: int = 128
    d_ff: int = 18432  # MLP des blocs denses
    moe_d_ff: int = 2048  # MLP de chaque expert
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    top_k: int = 8
    n_group: int = 8
    topk_group: int = 4
    first_k_dense: int = 3
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 2.5
    rope_theta: float = 10000.0
    rope_interleave: bool = True
    rms_eps: float = 1e-6
    context_length: int = 4096
    tie_embeddings: bool = False

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim


# ------------------------------------------------------------------ 4.1 RoPE par paires voisines


def rope_angles(positions: torch.Tensor, inv_freq: torch.Tensor):
    """cos et sin de forme (T, d/2) : un angle par paire, position × fréquence."""
    a = positions.float()[:, None] * inv_freq[None, :]
    return a.cos(), a.sin()


def apply_rope_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Fait tourner chaque paire voisine (x[2i], x[2i+1]) de l'angle i ; l'ordre est conservé."""
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1).flatten(-2)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleave: bool) -> torch.Tensor:
    if interleave:
        return apply_rope_pairs(x, cos, sin)
    return apply_rope(x, torch.cat([cos, cos], -1), torch.cat([sin, sin], -1))  # S3-1


# ------------------------------------------------------------------ 4.2 attention MLA


class MLAttention(nn.Module):
    """Attention à latent multi-têtes (MLA), noms des paramètres du fichier DeepSeek-V3."""

    def __init__(self, cfg: DeepSeekV3Config):
        super().__init__()
        self.cfg = cfg
        C, h = cfg.d_model, cfg.n_heads
        nope, rp, v, r = (
            cfg.qk_nope_head_dim,
            cfg.qk_rope_head_dim,
            cfg.v_head_dim,
            cfg.kv_lora_rank,
        )
        if cfg.q_lora_rank is None:
            self.q_proj = nn.Linear(C, h * (nope + rp), bias=False)
        else:
            self.q_a_proj = nn.Linear(C, cfg.q_lora_rank, bias=False)  # compression de q
            self.q_a_layernorm = RMSNorm(cfg.q_lora_rank, LATENT_EPS)
            self.q_b_proj = nn.Linear(cfg.q_lora_rank, h * (nope + rp), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(C, r + rp, bias=False)  # latent + clé RoPE partagée
        self.kv_a_layernorm = RMSNorm(r, LATENT_EPS)
        self.kv_b_proj = nn.Linear(r, h * (nope + v), bias=False)  # latent -> k sans RoPE, v
        self.o_proj = nn.Linear(h * v, C, bias=False)
        # multiplié, comme transformers (S3-2 : 1/sqrt(d) et d ** -0.5 diffèrent en float32)
        self.scale = cfg.qk_head_dim**-0.5

    def latents(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """q_nope (B, h, T, nope), q_rot (B, h, T, rope), c_kv (B, T, r), k_rot (B, T, rope)."""
        cfg = self.cfg
        B, T, _ = x.shape
        if cfg.q_lora_rank is None:
            q = self.q_proj(x)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        q = q.view(B, T, cfg.n_heads, cfg.qk_head_dim).transpose(1, 2)
        q_nope, q_rot = q.split([cfg.qk_nope_head_dim, cfg.qk_rope_head_dim], dim=-1)
        q_rot = rope(q_rot, cos, sin, cfg.rope_interleave)
        c_kv, k_rot = self.kv_a_proj_with_mqa(x).split([cfg.kv_lora_rank, cfg.qk_rope_head_dim], -1)
        c_kv = self.kv_a_layernorm(c_kv)  # le latent est normé, la clé RoPE ne l'est pas
        k_rot = rope(k_rot, cos, sin, cfg.rope_interleave)
        return q_nope, q_rot, c_kv, k_rot

    def forward(self, x, cos, sin, cache=None, layer=0, absorb=False):
        cfg = self.cfg
        B, T, _ = x.shape
        h, nope, v = cfg.n_heads, cfg.qk_nope_head_dim, cfg.v_head_dim
        q_nope, q_rot, c_kv, k_rot = self.latents(x, cos, sin)
        if cache is not None:
            c_kv, k_rot = cache.update(layer, c_kv, k_rot)
        S = c_kv.shape[1]
        w = self.kv_b_proj.weight.view(h, nope + v, cfg.kv_lora_rank)  # tête par tête
        if absorb:
            # W_UK absorbé dans q : q_nope · (W_UK c) = (q_nope W_UK) · c, sans jamais former k
            q_lat = torch.einsum("bhtd,hdc->bhtc", q_nope, w[:, :nope])
            scores = torch.einsum("bhtc,bsc->bhts", q_lat, c_kv)
            scores = scores + torch.einsum("bhtr,bsr->bhts", q_rot, k_rot)
        else:
            kv = self.kv_b_proj(c_kv).view(B, S, h, nope + v).transpose(1, 2)
            k_nope, val = kv.split([nope, v], dim=-1)
            k = torch.cat([k_nope, k_rot[:, None].expand(B, h, S, cfg.qk_rope_head_dim)], -1)
            scores = torch.cat([q_nope, q_rot], -1) @ k.transpose(-1, -2)
        scores = scores * self.scale
        past = S - T
        future = torch.ones(T, S, dtype=torch.bool, device=x.device).triu(past + 1)
        p = scores.masked_fill(future, float("-inf")).softmax(-1, dtype=torch.float32).to(x.dtype)
        if absorb:
            o_lat = torch.einsum("bhts,bsc->bhtc", p, c_kv)  # moyenne des latents
            out = torch.einsum("bhtc,hdc->bhtd", o_lat, w[:, nope:])  # puis W_UV
        else:
            out = p @ val
        return self.o_proj(out.transpose(1, 2).reshape(B, T, h * v))


# ------------------------------------------------------------------ 4.3 cache MLA


class MLACache:
    """Pour chaque bloc : le latent normé c_kv (B, S, r) et la clé RoPE k_rot (B, S, rope)."""

    def __init__(self):
        self.layers: list[tuple[torch.Tensor, torch.Tensor]] = []

    @property
    def length(self) -> int:
        return 0 if not self.layers else self.layers[0][0].shape[1]

    def update(self, layer: int, c_kv: torch.Tensor, k_rot: torch.Tensor):
        if layer == len(self.layers):
            self.layers.append((c_kv, k_rot))
        else:
            pc, pk = self.layers[layer]
            self.layers[layer] = (torch.cat([pc, c_kv], dim=1), torch.cat([pk, k_rot], dim=1))
        return self.layers[layer]

    def nbytes(self) -> int:
        return sum(
            c.numel() * c.element_size() + k.numel() * k.element_size() for c, k in self.layers
        )


def mla_cache_bytes(cfg: DeepSeekV3Config, T: int, batch: int = 1, bytes_per: int = 2) -> int:
    """blocs × batch × T × (latent + clé RoPE) × octets : indépendant du nombre de têtes."""
    return cfg.n_layers * batch * T * (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * bytes_per


def mha_cache_bytes(cfg: DeepSeekV3Config, T: int, batch: int = 1, bytes_per: int = 2) -> int:
    """Le cache si l'on gardait k (nope + rope) et v de chaque tête, comme en S3-1."""
    per_head = cfg.qk_head_dim + cfg.v_head_dim
    return cfg.n_layers * batch * T * cfg.n_heads * per_head * bytes_per


# ------------------------------------------------------------------ 4.4 routeur


def route(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    norm_topk_prob: bool,
    scaling: float,
):
    """logits (N, E) -> poids (N, top_k), indices (N, top_k).

    Le biais sert à CHOISIR (groupes puis experts) ; les poids viennent des scores SANS biais.
    """
    scores = logits.float().sigmoid()
    choice = scores + bias.float()
    N, E = scores.shape
    per = E // n_group
    group_scores = choice.view(N, n_group, per).topk(min(2, per), dim=-1).values.sum(-1)
    kept = group_scores.topk(topk_group, dim=-1).indices
    mask = torch.zeros(N, n_group, dtype=torch.bool, device=logits.device).scatter_(1, kept, True)
    mask = mask[:, :, None].expand(N, n_group, per).reshape(N, E)
    choice = choice.masked_fill(~mask, float("-inf"))  # -inf, pas 0 : un score biaisé peut être < 0
    idx = choice.topk(top_k, dim=-1).indices
    w = scores.gather(1, idx)
    if norm_topk_prob:
        w = w / (w.sum(-1, keepdim=True) + 1e-20)
    return w * scaling, idx


class Router(nn.Module):
    """« gate » dans le fichier : une matrice (E, C) et le biais de correction (tampon, pas appris)."""

    def __init__(self, cfg: DeepSeekV3Config):
        super().__init__()
        self.cfg = cfg
        self.weight = nn.Parameter(torch.randn(cfg.n_routed_experts, cfg.d_model) * 0.02)
        self.register_buffer("e_score_correction_bias", torch.zeros(cfg.n_routed_experts))

    def forward(self, x: torch.Tensor):
        """x (..., C) -> scores sans biais (N, E), poids (N, top_k), indices (N, top_k)."""
        cfg = self.cfg
        logits = F.linear(x.reshape(-1, cfg.d_model).float(), self.weight.float())
        w, idx = route(
            logits,
            self.e_score_correction_bias,
            cfg.top_k,
            cfg.n_group,
            cfg.topk_group,
            cfg.norm_topk_prob,
            cfg.routed_scaling_factor,
        )
        return logits.sigmoid(), w, idx


# ------------------------------------------------------------------ 4.5 experts et expert partagé


class MoE(nn.Module):
    def __init__(self, cfg: DeepSeekV3Config):
        super().__init__()
        self.cfg = cfg
        self.gate = Router(cfg)
        self.experts = nn.ModuleList(
            SwiGLU(cfg.d_model, cfg.moe_d_ff) for _ in range(cfg.n_routed_experts)
        )
        self.shared_experts = SwiGLU(cfg.d_model, cfg.moe_d_ff * cfg.n_shared_experts)
        self.last_scores: torch.Tensor | None = None  # pour l'équilibrage (4.6)
        self.last_indices: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, self.cfg.d_model)
        scores, w, idx = self.gate(x)
        self.last_scores, self.last_indices = scores, idx.detach()
        y = torch.zeros_like(flat)
        for e in idx.unique().tolist():  # seulement les experts choisis par au moins un jeton
            tok, slot = torch.where(idx == e)
            out = self.experts[e](flat[tok]) * w[tok, slot, None].to(flat.dtype)
            y = y.index_add(0, tok, out)
        y = y + self.shared_experts(flat)  # l'expert partagé voit tous les jetons
        return y.view(x.shape)


# ------------------------------------------------------------------ 4.6 équilibrage de la charge


def expert_load(indices: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Nombre de jetons envoyés à chaque expert."""
    return torch.bincount(indices.flatten(), minlength=n_experts)


def update_bias(bias: torch.Tensor, load: torch.Tensor, gamma: float) -> torch.Tensor:
    """b_i + gamma · signe(charge moyenne - charge_i), comparé en entiers : total - E · charge_i."""
    E = load.numel()
    direction = torch.sign(load.sum() - load * E)
    return bias + direction.to(bias.dtype) * gamma


def sequence_balance_loss(scores: torch.Tensor, top_k: int, alpha: float) -> torch.Tensor:
    """Perte complémentaire, séquence par séquence. scores (B, T, E) : sigmoïdes sans biais.

    s' = s / somme_j s_j ; f_i = E / (K·T) · nombre de jetons dont s'_i est dans les K meilleurs ;
    P_i = moyenne sur T de s'_i ; perte = alpha · somme_i f_i · P_i, moyennée sur les séquences.
    f ne porte pas de gradient (un comptage) : seul P en porte.
    """
    B, T, E = scores.shape
    sn = scores / (scores.sum(-1, keepdim=True) + 1e-20)
    with torch.no_grad():
        idx = sn.topk(top_k, dim=-1).indices.reshape(B, -1)
        count = torch.zeros(B, E, dtype=sn.dtype, device=sn.device)
        count.scatter_add_(1, idx, torch.ones_like(idx, dtype=sn.dtype))
        f = count * E / (top_k * T)
    P = sn.mean(dim=1)
    return alpha * (f * P).sum(-1).mean()


# ------------------------------------------------------------------ 4.7 le modèle


class DeepSeekV3Block(nn.Module):
    def __init__(self, cfg: DeepSeekV3Config, layer: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.self_attn = MLAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff) if layer < cfg.first_k_dense else MoE(cfg)

    def forward(self, x, cos, sin, cache=None, layer=0, absorb=False):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, layer, absorb)
        return x + self.mlp(self.post_attention_layernorm(x))


class DeepSeekV3Model(nn.Module):
    def __init__(self, cfg: DeepSeekV3Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(DeepSeekV3Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.inv_freq = rope_inv_freq(cfg.qk_rope_head_dim, cfg.rope_theta)  # float32, pas chargé

    def moe_layers(self) -> list[MoE]:
        return [b.mlp for b in self.layers if isinstance(b.mlp, MoE)]

    def forward(self, idx: torch.Tensor, cache: MLACache | None = None, absorb: bool = False):
        T = idx.shape[1]
        past = cache.length if cache is not None else 0
        cos, sin = rope_angles(
            torch.arange(past, past + T, device=idx.device), self.inv_freq.to(idx.device)
        )
        x = self.embed_tokens(idx)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        for i, block in enumerate(self.layers):
            x = block(x, cos, sin, cache, i, absorb)
        return self.lm_head(self.norm(x))


def count_params(cfg: DeepSeekV3Config) -> int:
    C, h, r, rp = cfg.d_model, cfg.n_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim
    qk = cfg.qk_head_dim
    if cfg.q_lora_rank is None:
        q = C * h * qk
    else:
        q = C * cfg.q_lora_rank + cfg.q_lora_rank + cfg.q_lora_rank * h * qk
    attn = (
        q
        + C * (r + rp)
        + r
        + r * h * (cfg.qk_nope_head_dim + cfg.v_head_dim)
        + h * cfg.v_head_dim * C
    )
    expert = 3 * C * cfg.moe_d_ff
    moe = cfg.n_routed_experts * expert + cfg.n_shared_experts * expert + cfg.n_routed_experts * C
    n_dense = min(cfg.first_k_dense, cfg.n_layers)
    n_moe = cfg.n_layers - n_dense
    head = 0 if cfg.tie_embeddings else cfg.vocab_size * C
    layers = cfg.n_layers * (attn + 2 * C) + n_dense * 3 * C * cfg.d_ff + n_moe * moe
    return cfg.vocab_size * C + layers + C + head


def active_params(cfg: DeepSeekV3Config) -> int:
    """Paramètres utilisés par un jeton : sans la table d'embeddings (une simple lecture) ni les
    experts routés non choisis ; le routeur entier compte (il calcule les 256 scores)."""
    n_moe = cfg.n_layers - min(cfg.first_k_dense, cfg.n_layers)
    unused = n_moe * (cfg.n_routed_experts - cfg.top_k) * 3 * cfg.d_model * cfg.moe_d_ff
    embed = 0 if cfg.tie_embeddings else cfg.vocab_size * cfg.d_model
    return count_params(cfg) - embed - unused


@torch.no_grad()
def generate(
    model: DeepSeekV3Model,
    idx: torch.Tensor,
    max_new_tokens: int,
    use_cache: bool = True,
    absorb: bool = True,
    eos_id: int | None = None,
) -> torch.Tensor:
    """Décodage glouton ; avec cache, le préfixe une fois puis un jeton par pas."""
    model.eval()
    cache = MLACache() if use_cache else None
    out, step_in = idx, idx
    for _ in range(max_new_tokens):
        logits = model(step_in, cache=cache, absorb=absorb) if use_cache else model(out)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, nxt], dim=1)
        step_in = nxt
        if eos_id is not None and bool((nxt == eos_id).all()):
            break
    return out


# ------------------------------------------------------------------ config et poids de transformers


def config_from_hf(d: Mapping, ignore_rope_scaling: bool = False) -> DeepSeekV3Config:
    """config.json -> DeepSeekV3Config. Refuse ce que ce module ne calcule pas.

    ignore_rope_scaling=True laisse passer la mise à l'échelle de RoPE (yarn chez DeepSeek-V3) :
    utile pour compter paramètres et cache, faux pour calculer au-delà du contexte d'origine.
    """
    if d.get("attention_bias"):
        raise ValueError("biais d'attention non pris en charge")
    if d.get("scoring_func", "sigmoid") != "sigmoid":
        raise ValueError(f"routeur « {d['scoring_func']} » : seul « sigmoid » est implémenté")
    if d.get("topk_method", "noaux_tc") != "noaux_tc":
        raise ValueError(f"topk_method « {d['topk_method']} » : seul « noaux_tc » est implémenté")
    if d.get("moe_layer_freq", 1) != 1:
        raise ValueError("moe_layer_freq ≠ 1 : un bloc MoE sur deux n'est pas implémenté")
    if d.get("num_key_value_heads", d["num_attention_heads"]) != d["num_attention_heads"]:
        raise ValueError("MLA : autant de têtes kv que de têtes q")
    scaling = d.get("rope_scaling") or d.get("rope_parameters") or {}
    kind = scaling.get("rope_type", scaling.get("type", "default"))
    if kind != "default" and not ignore_rope_scaling:
        raise ValueError(f"mise à l'échelle RoPE « {kind} » non implémentée")
    theta = d.get("rope_theta", scaling.get("rope_theta", 10000.0))
    return DeepSeekV3Config(
        vocab_size=d["vocab_size"],
        d_model=d["hidden_size"],
        n_layers=d["num_hidden_layers"],
        n_heads=d["num_attention_heads"],
        q_lora_rank=d.get("q_lora_rank"),
        kv_lora_rank=d["kv_lora_rank"],
        qk_nope_head_dim=d["qk_nope_head_dim"],
        qk_rope_head_dim=d["qk_rope_head_dim"],
        v_head_dim=d["v_head_dim"],
        d_ff=d["intermediate_size"],
        moe_d_ff=d["moe_intermediate_size"],
        n_routed_experts=d["n_routed_experts"],
        n_shared_experts=d["n_shared_experts"],
        top_k=d["num_experts_per_tok"],
        n_group=d["n_group"],
        topk_group=d["topk_group"],
        first_k_dense=d["first_k_dense_replace"],
        norm_topk_prob=d["norm_topk_prob"],
        routed_scaling_factor=float(d["routed_scaling_factor"]),
        rope_theta=float(theta),
        rope_interleave=d.get("rope_interleave", True),
        rms_eps=d["rms_norm_eps"],
        context_length=d["max_position_embeddings"],
        tie_embeddings=d.get("tie_word_embeddings", False),
    )


def convert_hf(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Noms de transformers -> nos noms (ceux du fichier DeepSeek-V3).

    En mémoire, transformers range les experts d'un bloc dans deux tenseurs : gate_up_proj
    (E, 2F, C), porte puis « up », et down_proj (E, C, F). Le fichier les range un par un.
    """
    out: dict[str, torch.Tensor] = {}
    for name, t in sd.items():
        k = name.removeprefix("model.")
        if "rotary_emb" in k:
            continue
        if k.endswith("mlp.experts.gate_up_proj"):
            pre, half = k.removesuffix("gate_up_proj"), t.shape[1] // 2
            for e in range(t.shape[0]):
                out[f"{pre}{e}.gate_proj.weight"] = t[e, :half]
                out[f"{pre}{e}.up_proj.weight"] = t[e, half:]
        elif k.endswith("mlp.experts.down_proj"):
            pre = k.removesuffix("down_proj")
            for e in range(t.shape[0]):
                out[f"{pre}{e}.down_proj.weight"] = t[e]
        else:
            out[k] = t
    return out


@torch.no_grad()
def load_hf_weights(model: DeepSeekV3Model, sd: Mapping[str, torch.Tensor]) -> DeepSeekV3Model:
    """Copie tout ou rien (nos noms) : noms et formes vérifiés avant la première copie."""
    target = model.state_dict()  # paramètres ET tampons (biais de correction du routeur)
    missing = sorted(set(target) - set(sd))
    extra = sorted(set(sd) - set(target))
    if missing or extra:
        raise KeyError(f"clés manquantes {missing}, clés en trop {extra}")
    for k, t in sd.items():
        if tuple(t.shape) != tuple(target[k].shape):
            raise ValueError(f"{k} : forme {tuple(t.shape)}, {tuple(target[k].shape)} attendue")
    for k, t in sd.items():
        target[k].copy_(t)  # state_dict partage la mémoire du modèle
    return model
