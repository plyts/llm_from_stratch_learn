"""S3-5 Mistral et Gemma 3 : deux façons de rendre l'attention locale, et tout ce que Gemma change.

Llama (S3-1), OLMo 3 (S3-4)                   Mistral 7B, puis Gemma 3 (ce module)
  fenêtre sur 3 couches sur 4 (OLMo 3)         4.1 Mistral : le Llama de S3-1, fenêtre sur TOUTES
                                                   les couches ; champ réceptif 32 × 4 095
  cache à fenêtre : copie à chaque pas         4.2 cache circulaire : W - 1 cases fixes, la position
                                                   p écrite dans la case p mod (W - 1), jamais déplacée
  RMSNorm : gain w, initialisé à 1             4.3 RMSNorm de Gemma : gain 1 + w (w initialisé à 0) ;
  norme à l'entrée (Llama) ou à la sortie          normes « sandwich » : avant ET après chaque branche
  (OLMo) de chaque branche
  embedding brut, MLP SwiGLU                   4.4 embedding × √d, MLP GeGLU (gelu tanh) ;
                                                   tête liée à la matrice brute (sans √d)
  QK-norm tête par tête (Qwen3), 1/√hd         4.5 attention de Gemma 3 : QK-norm par tête, échelle
                                                   query_pre_attn_scalar^(-1/2) ; plafond tanh
                                                   optionnel des logits finaux (pas des scores)
  3 glissantes pour 1 globale (OLMo 3)         4.6 cinq locales pour une globale, un RoPE par type
                                                   (10 000 local, 1 000 000 global, linéaire possible)
                                               4.7 modèles complets, configurations, chargement

Repris de S3-1 sans changement : RMSNorm de Llama, RoPE, SwiGLU, repeat_kv. Repris de S3-2 :
convert_hf. Repris de S3-4 : window_mask (la règle de fenêtre de transformers, positions absolues).

Pas de vrais poids ici : Mistral 7B pèse 14,5 Go en bfloat16 (sa configuration et son nombre de
paramètres sont vérifiés, ses logits le sont sur des miniatures) ; les poids de Gemma 3 demandent
d'accepter une licence sur le Hub. Les deux modèles sont comparés à leurs classes transformers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from s3.s3_1_llama import RMSNorm, SwiGLU, apply_rope, repeat_kv, rope_cos_sin, rope_inv_freq
from s3.s3_2_qwen3 import convert_hf
from s3.s3_4_olmo import window_mask

__all__ = ["convert_hf", "window_mask"]  # repris de S3-2 et S3-4, réexportés

SLIDING, FULL = "sliding_attention", "full_attention"  # les noms de transformers (layer_types)


def _check_types(layer_types, n_layers, window, n_heads, n_kv_heads):
    if len(layer_types) != n_layers:
        raise ValueError(f"{len(layer_types)} types pour {n_layers} couches")
    if set(layer_types) - {SLIDING, FULL}:
        raise ValueError(f"type de couche inconnu : {set(layer_types) - {SLIDING, FULL}}")
    if SLIDING in layer_types and not (window and window >= 1):
        raise ValueError("couche glissante sans largeur de fenêtre (sliding_window)")
    if n_heads % n_kv_heads:
        raise ValueError(f"{n_heads} têtes q ne se groupent pas en {n_kv_heads} têtes kv")


# ------------------------------------------------------------------ 4.1 Mistral


@dataclass
class MistralConfig:
    """Valeurs par défaut : celles de Mistral-7B-v0.1 (config.json, révision 27d67f1)."""

    vocab_size: int = 32000
    d_model: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int = 8
    hidden_dim: int = 14336
    rope_theta: float = 10_000.0
    rms_eps: float = 1e-5
    context_length: int = 32768
    tie_embeddings: bool = False
    sliding_window: int | None = 4096  # W clés par requête, elle comprise ; None : pas de fenêtre
    head_dim: int | None = None  # None -> d_model // n_heads (128 pour Mistral 7B)

    def __post_init__(self):
        if self.head_dim is None:
            if self.d_model % self.n_heads:
                raise ValueError("d_model ne se divise pas en n_heads têtes : donner head_dim")
            self.head_dim = self.d_model // self.n_heads
        _check_types(
            self.layer_types, self.n_layers, self.sliding_window, self.n_heads, self.n_kv_heads
        )

    @property
    def layer_types(self) -> tuple[str, ...]:
        """Mistral : la même fenêtre sur toutes les couches (ou sur aucune)."""
        return ((SLIDING if self.sliding_window else FULL),) * self.n_layers


class MistralBlock(nn.Module):
    """Le bloc de Llama (S3-1) : x + Attn(Norm(x)), puis x + MLP(Norm(x)). Seule l'attention a
    une fenêtre."""

    def __init__(self, cfg: MistralConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.self_attn = Attention(cfg, layer_idx)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.hidden_dim)

    def forward(self, x, cos, sin, pos, cache=None, layer=0):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, pos, cache, layer)
        return x + self.mlp(self.post_attention_layernorm(x))


def receptive_field(cfg: MistralConfig | Gemma3Config) -> float:
    """Combien de positions en arrière la dernière couche peut atteindre, couche après couche.

    Une couche glissante recule d'au plus W - 1 positions ; L couches, de L × (W - 1) : 131 040
    pour Mistral 7B (32 × 4 095), plus que ses 32 768 positions d'entraînement. Une couche
    globale voit tout : champ infini (borné par le début du texte).
    """
    if FULL in cfg.layer_types:
        return math.inf
    return cfg.n_layers * (cfg.sliding_window - 1)


# ------------------------------------------------------------------ 4.2 le cache circulaire


class RingKVCache:
    """Cache KV dont les couches glissantes ont une taille FIXE : W - 1 cases, allouées une fois.

    La position p va dans la case p mod (W - 1) et écrase la position p - (W - 1), qu'aucune
    requête future ne verra plus. Rien ne se déplace, rien ne se réalloue : le même tableau du
    premier au dernier jeton. Chaque case garde sa position absolue (-1 : case encore vide), si
    bien que l'ordre des cases n'a aucune importance : le masque lit les positions, pas les
    indices. Une couche globale, elle, garde tout et grandit d'un jeton par pas.
    """

    def __init__(self):
        self.layers: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.caps: list[int | None] = []  # W - 1 par couche glissante, None pour une globale
        self.seen: list[int] = []

    @property
    def length(self) -> int:
        """Jetons déjà vus (pas jetons gardés : une couche glissante en oublie)."""
        return self.seen[0] if self.seen else 0

    def positions(self, layer: int) -> torch.Tensor:
        """Position absolue gardée dans chaque case (-1 : vide), dans l'ordre des cases."""
        return self.layers[layer][2]

    def _new_layer(self, k, v, pos, window):
        B, kv, _, hd = k.shape
        if window is None:
            self.layers.append((k[:, :, :0], v[:, :, :0], pos[:0]))
            self.caps.append(None)
        else:
            cap = window - 1
            empty = torch.full((cap,), -1, dtype=torch.long, device=pos.device)
            self.layers.append((k.new_zeros(B, kv, cap, hd), v.new_zeros(B, kv, cap, hd), empty))
            self.caps.append(cap)
        self.seen.append(0)

    def update(
        self,
        layer: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos: torch.Tensor,
        window: int | None = None,
    ):
        """Ajoute k, v (B, kv, T, hd) aux positions pos (T,) ; rend tout ce que voit ce pas.

        Lire d'abord (les cases pleines, puis les T nouveaux), écrire ensuite : un morceau plus
        long que la fenêtre voit tous ses jetons, et seuls ses W - 1 derniers restent en cache.
        """
        if layer == len(self.layers):
            self._new_layer(k, v, pos, window)
        pk, pv, pp = self.layers[layer]
        cap = self.caps[layer]
        self.seen[layer] += k.shape[2]
        if cap is None:  # couche globale : on garde tout
            ks, vs, ps = torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2), torch.cat([pp, pos])
            self.layers[layer] = (ks, vs, ps)
            return ks, vs, ps
        if self.seen[layer] - k.shape[2] >= cap:  # anneau plein : aucune case vide, tout est lu
            ks, vs, ps = torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2), torch.cat([pp, pos])
        else:  # pas encore plein : une case vide n'est jamais rendue
            full = pp >= 0
            ks = torch.cat([pk[:, :, full], k], dim=2)
            vs = torch.cat([pv[:, :, full], v], dim=2)
            ps = torch.cat([pp[full], pos])
        # torch.cat copie : ce qui est rendu est lu AVANT l'écriture ci-dessous
        n = min(k.shape[2], cap)
        if n:  # écriture en place : le tableau ne bouge jamais (même data_ptr)
            slots = pos[-n:] % cap
            pk.index_copy_(2, slots, k[:, :, -n:])
            pv.index_copy_(2, slots, v[:, :, -n:])
            pp.index_copy_(0, slots, pos[-n:])
        return ks, vs, ps

    def nbytes(self) -> int:
        return sum(
            k.numel() * k.element_size() + v.numel() * v.element_size() for k, v, _ in self.layers
        )


def kv_cache_bytes(
    cfg: MistralConfig | Gemma3Config, T: int, batch: int = 1, bytes_per: int = 2
) -> int:
    """Octets du cache circulaire après T jetons : T par couche globale, W - 1 par couche
    glissante dès le premier jeton (l'anneau est alloué entier, une fois)."""
    per_token = 2 * batch * cfg.n_kv_heads * cfg.head_dim * bytes_per  # k et v, une couche
    ring = cfg.sliding_window - 1 if cfg.sliding_window else 0
    kept = sum(T if t == FULL else (ring if T else 0) for t in cfg.layer_types)
    return per_token * kept


# ------------------------------------------------------------------ 4.3 RMSNorm (1 + w)


class GemmaRMSNorm(nn.Module):
    """y = x / sqrt(mean(x²) + eps) × (1 + w), w initialisé à 0 : au départ, gain 1.

    Même fonction que la RMSNorm de Llama de gain 1 + w ; ce qui change, c'est le paramètre
    stocké (l'écart à 1, que la perte L2 ramène vers 0 et non vers une norme nulle) et l'ordre
    des arrondis : tout en float32, un seul arrondi au type d'entrée à la fin.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)


# ------------------------------------------------------------------ 4.4 √d et GeGLU


class ScaledEmbedding(nn.Embedding):
    """Ligne de la table × √d. Le facteur est arrondi au type des poids avant le produit, comme
    dans transformers : en bfloat16, √2304 = 48 tombe juste, √640 = 25,298… devient 25,25."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__(num_embeddings, embedding_dim)
        self.scale = embedding_dim**0.5

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        w = self.weight
        return super().forward(idx) * torch.tensor(self.scale, dtype=w.dtype, device=w.device)


class GeGLU(nn.Module):
    """down(gelu_tanh(gate(x)) * up(x)) : SwiGLU avec GELU (approximation tanh) à la place de
    SiLU. Mêmes trois matrices, mêmes noms."""

    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


# ------------------------------------------------------------------ 4.5 attention


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    """cap × tanh(x / cap) : identité près de 0, jamais au-delà de ±cap.

    Gemma 3 ne s'en sert que sur les logits finaux, et seulement si final_logit_softcapping est
    donné. Le plafond des SCORES d'attention (attn_logit_softcapping) existe dans la classe de
    configuration de transformers 5.27, mais Gemma3Attention ne le transmet jamais à la fonction
    d'attention : vérifié, des logits identiques au bit avec 2,0 ou None. config_from_hf refuse
    donc une valeur non nulle plutôt que de choisir un sens en silence.
    """
    return torch.tanh(x / cap) * cap


class Attention(nn.Module):
    """GQA de S3-1, fenêtre glissante si la couche glisse. Options de Gemma 3 (qk_norm=True) :
    une RMSNorm (1 + w) par tête sur q et k avant RoPE, et l'échelle query_pre_attn_scalar^(-1/2).
    head_dim est découplé de d_model : n_heads × head_dim peut différer de d_model."""

    def __init__(self, cfg: MistralConfig | Gemma3Config, layer_idx: int, qk_norm: bool = False):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.window = cfg.sliding_window if cfg.layer_types[layer_idx] == SLIDING else None
        hd = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * hd, cfg.d_model, bias=False)
        self.q_norm = GemmaRMSNorm(hd, cfg.rms_eps) if qk_norm else None  # hd gains partagés
        self.k_norm = GemmaRMSNorm(hd, cfg.rms_eps) if qk_norm else None  # par toutes les têtes
        self.scaling = getattr(cfg, "query_pre_attn_scalar", hd) ** -0.5

    def qkv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """q (B, h, T, hd), k et v (B, kv, T, hd) : découpés en têtes, normés tête par tête,
        puis tournés (v n'est ni normé ni tourné)."""
        B, T, _ = x.shape
        hd = self.head_dim
        q = self.q_proj(x).view(B, T, self.n_heads, hd)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, hd)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, hd).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos: torch.Tensor,
        cache: RingKVCache | None = None,
        layer: int = 0,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q, k, v = self.qkv(x, cos, sin)
        k_pos = pos
        if cache is not None:
            k, v, k_pos = cache.update(layer, k, v, pos, self.window)
        n_rep = self.n_heads // self.n_kv_heads
        k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
        scores = (q @ k.transpose(-2, -1)) * self.scaling  # (B, h, T, S)
        scores = scores.masked_fill(~window_mask(pos, k_pos, self.window), float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = (weights @ v).transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out)


# ------------------------------------------------------------------ 4.3 le bloc sandwich


class Gemma3Block(nn.Module):
    """h = x + Norm(Attn(Norm(x))) ; sortie = h + Norm(MLP(Norm(h))).

    Pré-norme (Llama) ET post-norme (OLMo 2) : la branche lit une entrée normée, quelle que soit
    l'échelle du flux résiduel, et lui ajoute une sortie de taille fixée par le gain 1 + w.
    """

    def __init__(self, cfg: Gemma3Config, layer_idx: int):
        super().__init__()
        C, eps = cfg.d_model, cfg.rms_eps
        self.input_layernorm = GemmaRMSNorm(C, eps)
        self.self_attn = Attention(cfg, layer_idx, qk_norm=True)
        self.post_attention_layernorm = GemmaRMSNorm(C, eps)
        self.pre_feedforward_layernorm = GemmaRMSNorm(C, eps)
        self.mlp = GeGLU(C, cfg.hidden_dim)
        self.post_feedforward_layernorm = GemmaRMSNorm(C, eps)

    def forward(self, x, cos, sin, pos, cache=None, layer=0):
        a = self.self_attn(self.input_layernorm(x), cos, sin, pos, cache, layer)
        h = x + self.post_attention_layernorm(a)
        return h + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h)))


# ------------------------------------------------------------------ 4.6 local / global, RoPE


def gemma3_layer_types(n_layers: int, pattern: int = 6) -> tuple[str, ...]:
    """Le motif de Gemma 3 : cinq couches locales, puis une globale (la 6e, la 12e…)."""
    return tuple(SLIDING if (i + 1) % pattern else FULL for i in range(n_layers))


def gemma_inv_freq(head_dim: int, theta: float, scaling: Mapping | None = None) -> torch.Tensor:
    """Fréquences RoPE ; mise à l'échelle « linéaire » : toutes divisées par factor, ce qui
    revient à lire la position p comme p / factor. Transformers ne l'applique qu'aux couches
    globales. Les config.json de Google sont protégés : la valeur de factor des modèles publiés n'a
    pas été lue ici. YaRN n'est pas pris en charge ici (S3-6)."""
    inv = rope_inv_freq(head_dim, theta)
    kind = (scaling or {}).get("rope_type", "default")
    if kind == "default":
        return inv
    if kind == "linear":
        return inv / float(scaling["factor"])
    raise ValueError(f"RoPE « {kind} » non prise en charge ici (YaRN : S3-6)")


# ------------------------------------------------------------------ 4.7 les modèles complets


@dataclass
class Gemma3Config:
    """Valeurs par défaut : celles de Gemma3TextConfig dans transformers 5.27 (une configuration
    de la classe, pas celle d'un modèle publié : les config.json de Gemma 3 sont derrière une
    licence à accepter)."""

    vocab_size: int = 262208
    d_model: int = 2304
    n_layers: int = 26
    n_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 256
    hidden_dim: int = 9216
    rope_theta: float = 1_000_000.0  # couches globales
    rope_theta_local: float = 10_000.0  # couches locales (glissantes)
    rms_eps: float = 1e-6
    context_length: int = 131072
    tie_embeddings: bool = True
    sliding_window: int | None = 4096
    layer_types: tuple[str, ...] = ()  # vide -> cinq locales, une globale
    query_pre_attn_scalar: float = 256
    rope_scaling: dict | None = None  # couches globales seulement ({"rope_type": "linear", ...})
    final_softcap: float | None = None  # cap × tanh(logits / cap) ; None : pas de plafond

    def __post_init__(self):
        self.layer_types = tuple(self.layer_types) or gemma3_layer_types(self.n_layers)
        _check_types(
            self.layer_types, self.n_layers, self.sliding_window, self.n_heads, self.n_kv_heads
        )


class _Decoder(nn.Module):
    """Ce que Mistral et Gemma 3 partagent : positions, un RoPE par type de couche, la pile."""

    final_softcap: float | None = None

    def forward(self, idx: torch.Tensor, cache: RingKVCache | None = None) -> torch.Tensor:
        B, T = idx.shape
        past = cache.length if cache is not None else 0
        pos = torch.arange(past, past + T, device=idx.device)
        x = self.embed_tokens(idx)
        rope = {}
        for kind, inv in self.inv_freq.items():
            cos, sin = rope_cos_sin(pos, inv.to(idx.device))
            rope[kind] = (cos.to(x.dtype), sin.to(x.dtype))
        for i, block in enumerate(self.layers):
            x = block(x, *rope[self.cfg.layer_types[i]], pos, cache, i)
        logits = self.lm_head(self.norm(x))
        if self.final_softcap is not None:
            logits = softcap(logits, self.final_softcap)
        return logits


class MistralModel(_Decoder):
    def __init__(self, cfg: MistralConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(MistralBlock(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        inv = rope_inv_freq(cfg.head_dim, cfg.rope_theta)  # un seul RoPE : une seule sorte
        self.inv_freq = {SLIDING: inv, FULL: inv}  # pas un tampon : jamais arrondi, jamais chargé


class Gemma3Model(_Decoder):
    def __init__(self, cfg: Gemma3Config):
        super().__init__()
        self.cfg = cfg
        self.final_softcap = cfg.final_softcap
        self.embed_tokens = ScaledEmbedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(Gemma3Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = GemmaRMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:  # la matrice brute : le facteur √d n'est que dans embed_tokens
            self.lm_head.weight = self.embed_tokens.weight
        self.inv_freq = {
            SLIDING: rope_inv_freq(cfg.head_dim, cfg.rope_theta_local),
            FULL: gemma_inv_freq(cfg.head_dim, cfg.rope_theta, cfg.rope_scaling),
        }


def count_params(cfg: MistralConfig | Gemma3Config) -> int:
    C, hd, H = cfg.d_model, cfg.head_dim, cfg.hidden_dim
    attn = C * cfg.n_heads * hd * 2 + C * cfg.n_kv_heads * hd * 2  # q, o puis k, v
    if isinstance(cfg, Gemma3Config):
        block = attn + 2 * hd + 3 * C * H + 4 * C  # q_norm, k_norm ; GeGLU ; 4 normes sandwich
    else:
        block = attn + 3 * C * H + 2 * C  # SwiGLU ; 2 normes
    head = 0 if cfg.tie_embeddings else cfg.vocab_size * C
    return cfg.vocab_size * C + cfg.n_layers * block + C + head


def _refuse(d: Mapping, key: str, why: str):
    if d.get(key):
        raise ValueError(f"{key} = {d[key]!r} : {why}")


def _mistral_from_hf(d: Mapping) -> MistralConfig:
    _refuse(d, "attention_bias", "Mistral n'a pas de biais q, k, v, o")
    if d.get("hidden_act", "silu") != "silu":
        raise ValueError(f"hidden_act = {d['hidden_act']!r} : Mistral utilise SwiGLU (silu)")
    rp = d.get("rope_parameters") or {}
    if rp.get("rope_type", "default") != "default" or d.get("rope_scaling"):
        raise ValueError(f"mise à l'échelle RoPE non prise en charge pour Mistral : {rp}")
    n_heads = d["num_attention_heads"]
    return MistralConfig(
        vocab_size=d["vocab_size"],
        d_model=d["hidden_size"],
        n_layers=d["num_hidden_layers"],
        n_heads=n_heads,
        n_kv_heads=d.get("num_key_value_heads") or n_heads,
        hidden_dim=d["intermediate_size"],
        rope_theta=float(rp.get("rope_theta", d.get("rope_theta", 10_000.0))),
        rms_eps=float(d.get("rms_norm_eps", 1e-6)),
        context_length=d.get("max_position_embeddings", 4096 * 32),
        tie_embeddings=bool(d.get("tie_word_embeddings", False)),
        sliding_window=d.get(
            "sliding_window", 4096
        ),  # absent : 4096 (transformers) ; null : aucune
        head_dim=d.get("head_dim"),
    )


def _gemma3_from_hf(d: Mapping) -> Gemma3Config:
    _refuse(d, "attention_bias", "Gemma 3 n'a pas de biais q, k, v, o")
    _refuse(d, "use_bidirectional_attention", "attention non causale (encodeur), hors sujet ici")
    _refuse(
        d,
        "attn_logit_softcapping",
        "lu mais jamais appliqué par Gemma3Attention (transformers 5.27) : sens ambigu, refusé",
    )
    if d.get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        raise ValueError(f"hidden_activation = {d['hidden_activation']!r} : GeGLU attend gelu tanh")
    n_layers = d["num_hidden_layers"]
    pattern = d.get("sliding_window_pattern") or d.get("_sliding_window_pattern") or 6
    types = tuple(d.get("layer_types") or gemma3_layer_types(n_layers, pattern))
    rp = d.get("rope_parameters") or {}
    if FULL in rp or SLIDING in rp:  # format récent : un jeu de paramètres par type de couche
        full, local = dict(rp.get(FULL) or {}), dict(rp.get(SLIDING) or {})
    else:  # format ancien : rope_theta, rope_local_base_freq, rope_scaling (globales seulement)
        full = {**rp, **(d.get("rope_scaling") or {})}
        local = {}
    theta = float(full.get("rope_theta", d.get("rope_theta", 1_000_000.0)))
    theta_local = float(local.get("rope_theta", d.get("rope_local_base_freq", 10_000.0)))
    if local.get("rope_type", local.get("type", "default")) != "default":
        raise ValueError(f"RoPE des couches locales non prise en charge : {local}")
    kind = full.get("rope_type", full.get("type", "default"))
    if kind not in ("default", "linear"):
        raise ValueError(f"RoPE « {kind} » des couches globales non prise en charge (YaRN : S3-6)")
    scaling = {"rope_type": "linear", "factor": float(full["factor"])} if kind == "linear" else None
    return Gemma3Config(
        vocab_size=d["vocab_size"],
        d_model=d["hidden_size"],
        n_layers=n_layers,
        n_heads=d["num_attention_heads"],
        n_kv_heads=d.get("num_key_value_heads") or d["num_attention_heads"],
        head_dim=d.get("head_dim", 256),
        hidden_dim=d["intermediate_size"],
        rope_theta=theta,
        rope_theta_local=theta_local,
        rms_eps=float(d.get("rms_norm_eps", 1e-6)),
        context_length=d.get("max_position_embeddings", 131072),
        tie_embeddings=bool(d.get("tie_word_embeddings", True)),
        sliding_window=d.get("sliding_window", 4096),
        layer_types=types,
        query_pre_attn_scalar=d.get("query_pre_attn_scalar", 256),
        rope_scaling=scaling,
        final_softcap=d.get("final_logit_softcapping"),
    )


def config_from_hf(d: Mapping) -> MistralConfig | Gemma3Config:
    """config.json de transformers -> notre configuration, selon model_type.

    « gemma3 » (multimodal) : la partie texte est dans text_config. Les anciennes clés de Gemma 3
    (rope_local_base_freq, sliding_window_pattern, rope_scaling) sont lues comme transformers les
    lit. Refuse ce que le code ne sait pas calculer (biais, attention bidirectionnelle, YaRN) et
    ce dont le sens est ambigu (attn_logit_softcapping, lu mais ignoré par transformers 5.27).
    """
    kind = d.get("model_type")
    if kind == "gemma3":
        d, kind = d["text_config"], "gemma3_text"
    if kind == "mistral":
        return _mistral_from_hf(d)
    if kind == "gemma3_text":
        return _gemma3_from_hf(d)
    raise ValueError(f"model_type « {kind} » : ni mistral, ni gemma3_text, ni gemma3")


@torch.no_grad()
def load_hf_weights(
    model: MistralModel | Gemma3Model, sd: Mapping[str, torch.Tensor]
) -> MistralModel | Gemma3Model:
    """Copie tout ou rien : noms et formes vérifiés avant la première copie. Tête liée : le
    lm_head du fichier, s'il existe, doit être égal à embed_tokens (convert_hf de S3-2)."""
    ours = convert_hf(sd, model.cfg.tie_embeddings)
    target = model.state_dict()
    missing = sorted(set(target) - set(ours))
    extra = sorted(set(ours) - set(target))
    if missing or extra:
        raise KeyError(f"clés manquantes {missing}, clés en trop {extra}")
    for k, t in ours.items():
        if tuple(t.shape) != tuple(target[k].shape):
            raise ValueError(
                f"{k} : forme {tuple(t.shape)} dans le fichier, {tuple(target[k].shape)} attendue"
            )
    params = dict(model.named_parameters(remove_duplicate=False))
    for k, t in ours.items():
        params[k].copy_(t)
    return model


@torch.no_grad()
def generate(
    model: MistralModel | Gemma3Model,
    idx: torch.Tensor,
    max_new_tokens: int,
    use_cache: bool = True,
    eos_id: int | None = None,
) -> torch.Tensor:
    """Décodage glouton. Avec cache circulaire : le préfixe une fois, puis un jeton par pas, et
    une mémoire qui cesse de grandir sur les couches glissantes."""
    model.eval()
    cache = RingKVCache() if use_cache else None
    out, step_in = idx, idx
    for _ in range(max_new_tokens):
        logits = model(step_in, cache=cache) if use_cache else model(out)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, nxt], dim=1)
        step_in = nxt
        if eos_id is not None and bool((nxt == eos_id).all()):
            break
    return out
