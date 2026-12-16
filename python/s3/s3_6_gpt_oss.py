"""S3-6 GPT-OSS : puits d'attention, alternance fenêtre / globale, YaRN, routeur top-k, MXFP4.

Llama 3 (S3-1), DeepSeek V3 (S3-3), S3-4, S3-5      gpt-oss-20b (ce module)
  q, k, v, o sans biais ; softmax ordinaire          4.1 biais sur q, k, v, o ; un « puits » appris
                                                         par tête : une colonne de plus dans le
                                                         softmax, qui absorbe une part de l'attention
  3 glissantes pour 1 globale (OLMo 3), 5 pour 1      4.2 une glissante (128 jetons), une globale, en
  (Gemma 3), cache circulaire (S3-5)                     alternance ; même cache circulaire
  RoPE « llama3 » (S3-1), linéaire (Gemma 3)          4.3 YaRN : hautes fréquences gardées, basses
                                                         divisées par 32, rampe entre les deux ;
                                                         cos et sin multipliés par 0,1 ln 32 + 1
  routeur sigmoïde, biais hors gradient, expert       4.4 routeur linéaire AVEC biais ; top-4 sur les
  partagé (DeepSeek V3, S3-3)                            logits, softmax sur ces 4 seuls ; perte
                                                         d'équilibrage de Switch (coefficient 0,9)
  experts SwiGLU sans biais                           4.5 32 experts SwiGLU bornés : porte ≤ 7,
                                                         |up| ≤ 7, sortie (up + 1) · g · σ(1,702 g),
                                                         biais ; porte et up entrelacées
  poids en bfloat16                                   4.6 experts en MXFP4 : 4 bits par nombre, un
                                                         exposant commun par bloc de 32 (4,25 bits)
                                                      4.7 le modèle complet, sa configuration, le
                                                         chargement avec décodage, la génération

Repris de S3-1 : apply_rope, repeat_kv, rope_inv_freq, rope_cos_sin. Repris de S3-4 : OlmoRMSNorm
(le gain appliqué en float32, comme GptOssRMSNorm) et window_mask. Repris de S3-5 : RingKVCache,
kv_cache_bytes (même règle : W - 1 cases par couche glissante) et generate.

Les vrais poids des blocs 0 et 1 de gpt-oss-20b (Apache-2.0) sont lus par
scripts/telecharger_gptoss.py (environ 1 Go par requêtes Range) : le modèle complet compte
20,9 milliards de paramètres, 84 Go en float32, il ne tient pas en mémoire.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from s3.s3_1_llama import apply_rope, repeat_kv, rope_cos_sin, rope_inv_freq
from s3.s3_4_olmo import OlmoRMSNorm, window_mask
from s3.s3_5_mistral_gemma3 import FULL, SLIDING, RingKVCache, generate, kv_cache_bytes

__all__ = ["RingKVCache", "generate", "kv_cache_bytes", "window_mask"]  # repris, réexportés

YARN_20B = {  # rope_scaling du config.json de openai/gpt-oss-20b
    "rope_type": "yarn",
    "factor": 32.0,
    "original_max_position_embeddings": 4096,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "truncate": False,
}


# ------------------------------------------------------------------ 4.2 le motif des couches


def gpt_oss_layer_types(n_layers: int) -> tuple[str, ...]:
    """Glissante, globale, glissante, globale… : la couche paire glisse (la règle de transformers
    quand config.json ne donne pas layer_types ; celui de gpt-oss-20b l'écrit en entier)."""
    return tuple(SLIDING if i % 2 == 0 else FULL for i in range(n_layers))


@dataclass
class GptOssConfig:
    """Valeurs par défaut : celles de gpt-oss-20b (config.json, révision 6cee5e8)."""

    vocab_size: int = 201088
    d_model: int = 2880
    n_layers: int = 24
    n_heads: int = 64
    n_kv_heads: int = 8
    head_dim: int = 64
    hidden_dim: int = 2880  # largeur intermédiaire d'UN expert
    n_experts: int = 32
    top_k: int = 4
    sliding_window: int = 128
    rope_theta: float = 150000.0
    rope_scaling: Mapping | None = field(default_factory=lambda: dict(YARN_20B))
    rms_eps: float = 1e-5
    context_length: int = 131072
    swiglu_alpha: float = 1.702
    swiglu_limit: float = 7.0
    attention_bias: bool = True
    aux_loss_coef: float = 0.9
    layer_types: tuple[str, ...] | None = None

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = gpt_oss_layer_types(self.n_layers)
        self.layer_types = tuple(self.layer_types)
        if len(self.layer_types) != self.n_layers:
            raise ValueError(
                f"layer_types : {len(self.layer_types)} entrées pour {self.n_layers} couches"
            )
        if not set(self.layer_types) <= {SLIDING, FULL}:
            raise ValueError(f"type de couche inconnu dans {set(self.layer_types)}")
        if SLIDING in self.layer_types and (not self.sliding_window or self.sliding_window < 1):
            raise ValueError("une couche glissante demande sliding_window ≥ 1")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads doit être un multiple de n_kv_heads")
        if not 1 <= self.top_k <= self.n_experts:
            raise ValueError(f"top_k = {self.top_k} hors de [1, {self.n_experts}]")
        if self.rope_scaling is not None:
            self.rope_scaling = dict(self.rope_scaling)  # une copie : jamais partagée
            if self.rope_scaling.get("rope_type") != "yarn":
                raise ValueError(f"RoPE « {self.rope_scaling.get('rope_type')} » : seul yarn ici")


# ------------------------------------------------------------------ 4.1 attention à puits


def sink_softmax(scores: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """Softmax sur les clés PLUS une colonne « puits » par tête, puis la colonne jetée.

    scores (B, h, T, S), sinks (h,). La ligne ne somme plus à 1 : il manque
    exp(s) / (exp(s) + Σ exp(scores)), la part absorbée par le puits, qui n'apporte aucune valeur.
    Une tête peut ainsi « ne rien regarder » sans devoir écraser sa masse sur un jeton (le premier,
    d'ordinaire). Calcul en float32, max de la ligne soustrait (puits compris) : stable.
    """
    col = sinks.to(scores.dtype).view(1, -1, 1, 1).expand(*scores.shape[:-1], 1)
    logits = torch.cat([scores, col], dim=-1).float()
    logits = logits - logits.amax(dim=-1, keepdim=True)
    return logits.softmax(dim=-1)[..., :-1].to(scores.dtype)


class Attention(nn.Module):
    """GQA de S3-1 avec biais sur les quatre projections, un puits par tête, une fenêtre de W
    jetons si la couche glisse. Échelle 1/√head_dim ; head_dim découplé de d_model (64 × 64 = 4 096
    pour un d_model de 2 880 dans gpt-oss-20b)."""

    def __init__(self, cfg: GptOssConfig, layer_idx: int):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        hd, bias = cfg.head_dim, cfg.attention_bias
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * hd, bias=bias)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=bias)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=bias)
        self.o_proj = nn.Linear(cfg.n_heads * hd, cfg.d_model, bias=bias)
        self.sinks = nn.Parameter(torch.zeros(cfg.n_heads))  # un logit appris par tête
        self.window = cfg.sliding_window if cfg.layer_types[layer_idx] == SLIDING else None
        self.scaling = hd**-0.5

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
        hd = self.head_dim
        q = self.q_proj(x).view(B, T, self.n_heads, hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k_pos = pos
        if cache is not None:
            k, v, k_pos = cache.update(layer, k, v, pos, self.window)
        n_rep = self.n_heads // self.n_kv_heads
        k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
        scores = (q @ k.transpose(-2, -1)) * self.scaling  # (B, h, T, S)
        scores = scores.masked_fill(~window_mask(pos, k_pos, self.window), float("-inf"))
        weights = sink_softmax(scores, self.sinks).to(v.dtype)
        out = (weights @ v).transpose(1, 2).reshape(B, T, self.n_heads * hd)
        return self.o_proj(out)


# ------------------------------------------------------------------ 4.3 YaRN


def yarn_inv_freq(
    head_dim: int,
    theta: float,
    factor: float,
    original_max: int,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    truncate: bool = True,
) -> tuple[torch.Tensor, float]:
    """Fréquences YaRN (float32) et facteur d'attention, dans l'ordre d'opérations de transformers.

    Une paire de coordonnées i tourne à la fréquence θ^(-2i/d). Pendant l'entraînement (original_max
    positions), elle fait original_max · f / 2π tours. Plus de beta_fast tours : elle a tout vu,
    on la garde (extrapolation). Moins de beta_slow tours : elle n'a jamais bouclé, on la divise par
    le facteur (interpolation, comme une interpolation linéaire de positions). Entre les deux : une
    rampe linéaire en i. Le facteur d'attention 0,1 ln(facteur) + 1 multiplie cos et sin, donc
    chaque score q·k par son carré : il compense l'entropie qui monte avec la longueur.
    """
    dim = head_dim
    pos_freqs = theta ** (torch.arange(0, dim, 2).float() / dim)
    inv_extra = 1.0 / pos_freqs  # gardée
    inv_inter = 1.0 / (factor * pos_freqs)  # divisée par le facteur

    def correction_dim(rotations: float) -> float:
        """L'indice (réel) de la paire qui fait `rotations` tours en original_max positions."""
        return dim * math.log(original_max / (rotations * 2 * math.pi)) / (2 * math.log(theta))

    low, high = correction_dim(beta_fast), correction_dim(beta_slow)
    if truncate:
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    if low == high:
        high += 0.001  # évite une division par zéro
    ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
    keep = 1 - ramp  # 1 : extrapolation (gardée), 0 : interpolation (divisée)
    inv = inv_inter * (1 - keep) + inv_extra * keep
    af = 1.0 if factor <= 1 else 0.1 * math.log(factor) + 1.0
    return inv, af


def rope_tables(cfg: GptOssConfig) -> tuple[torch.Tensor, float]:
    """(fréquences, facteur d'attention) : YaRN si la configuration le demande, sinon RoPE de S3-1."""
    s = cfg.rope_scaling
    if s is None:
        return rope_inv_freq(cfg.head_dim, cfg.rope_theta), 1.0
    return yarn_inv_freq(
        cfg.head_dim,
        cfg.rope_theta,
        s["factor"],
        s["original_max_position_embeddings"],
        s.get("beta_fast") or 32.0,
        s.get("beta_slow") or 1.0,
        s.get("truncate", True),
    )


def rope_cos_sin_scaled(
    pos: torch.Tensor, inv: torch.Tensor, af: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos et sin de S3-1 (moitiés dupliquées), multipliés par le facteur d'attention de YaRN."""
    cos, sin = rope_cos_sin(pos, inv)
    return cos * af, sin * af


# ------------------------------------------------------------------ 4.4 routeur top-k


class Router(nn.Module):
    """logits = W x + b ; les k plus grands logits choisissent les experts ; leurs poids sont un
    softmax sur ces k SEULS (= le softmax sur tous, restreint aux k, renormalisé)."""

    def __init__(self, cfg: GptOssConfig):
        super().__init__()
        self.top_k = cfg.top_k
        self.weight = nn.Parameter(torch.empty(cfg.n_experts, cfg.d_model).normal_(0, 0.02))
        self.bias = nn.Parameter(torch.zeros(cfg.n_experts))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x (N, d_model) -> logits (N, E), poids (N, k) de somme 1, indices (N, k)."""
        logits = F.linear(x, self.weight, self.bias)
        top, idx = torch.topk(logits, self.top_k, dim=-1)
        return logits, top.softmax(dim=-1), idx


def load_balancing_loss(router_logits: list[torch.Tensor], n_experts: int, top_k: int):
    """Perte d'équilibrage de Switch Transformer, toutes couches mises en commun :
    E · Σ_i f_i · P_i, f_i = part des choix (top-k) qui vont à l'expert i, rapportée au nombre de
    lignes (Σ f_i = k), P_i = probabilité moyenne (softmax sur tous les experts) de l'expert i.
    Minimale quand le routeur répartit ; vaut exactement k si P est uniforme, quel que soit f."""
    logits = torch.cat([t.float() for t in router_logits], dim=0)
    probs = logits.softmax(dim=-1)
    chosen = probs.topk(top_k, dim=-1).indices
    f = F.one_hot(chosen, n_experts).float().sum(dim=(0, 1)) / logits.shape[0]
    return n_experts * (f * probs.mean(dim=0)).sum()


# ------------------------------------------------------------------ 4.5 experts : SwiGLU borné


def clamped_swiglu(gate_up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    """Colonnes paires : porte g ; impaires : u. g ≤ limit, |u| ≤ limit ;
    sortie (u + 1) · g · σ(alpha · g). Les bornes empêchent une activation énorme (une seule suffit
    à ruiner l'échelle des blocs MXFP4 ou de bfloat16) ; « + 1 » laisse passer g quand u ≈ 0."""
    g, u = gate_up[..., 0::2], gate_up[..., 1::2]
    g = g.clamp(max=limit)
    u = u.clamp(min=-limit, max=limit)
    return (u + 1) * (g * torch.sigmoid(alpha * g))


class Experts(nn.Module):
    """E experts rangés dans trois tenseurs (les noms et formes de transformers) :
    gate_up_proj (E, d_model, 2H) et son biais (E, 2H), down_proj (E, H, d_model) et son biais."""

    def __init__(self, cfg: GptOssConfig):
        super().__init__()
        E, C, H = cfg.n_experts, cfg.d_model, cfg.hidden_dim
        self.gate_up_proj = nn.Parameter(torch.empty(E, C, 2 * H).normal_(0, 0.02))
        self.gate_up_proj_bias = nn.Parameter(torch.zeros(E, 2 * H))
        self.down_proj = nn.Parameter(torch.empty(E, H, C).normal_(0, 0.02))
        self.down_proj_bias = nn.Parameter(torch.zeros(E, C))
        self.alpha, self.limit = cfg.swiglu_alpha, cfg.swiglu_limit

    def forward(self, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """x (N, d_model), idx et w (N, k) : chaque expert choisi traite SES jetons, une fois ;
        un expert que personne n'a choisi ne calcule rien."""
        out = torch.zeros_like(x)
        for e in idx.unique().tolist():
            slot, tok = torch.where(idx.T == e)  # ordre de transformers : rang, puis jeton
            h = x[tok] @ self.gate_up_proj[e] + self.gate_up_proj_bias[e]
            y = clamped_swiglu(h, self.alpha, self.limit) @ self.down_proj[e]
            y = y + self.down_proj_bias[e]
            out.index_add_(0, tok, (y * w[tok, slot, None]).to(x.dtype))
        return out


class MoE(nn.Module):
    """Routeur puis experts ; rend aussi les logits du routeur (pour la perte d'équilibrage)."""

    def __init__(self, cfg: GptOssConfig):
        super().__init__()
        self.router = Router(cfg)
        self.experts = Experts(cfg)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        flat = x.reshape(-1, C)
        logits, w, idx = self.router(flat)
        return self.experts(flat, idx, w).reshape(B, T, C), logits


# ------------------------------------------------------------------ 4.6 MXFP4

# E2M1 : 1 bit de signe, 2 d'exposant, 1 de mantisse ; le code 8 est « -0 »
FP4_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)  # fmt: skip
_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)  # milieux entre deux magnitudes FP4 voisines
_ROWS = 1 << 16  # lignes de 16 octets décodées à la fois : la mémoire de travail reste petite


def mxfp4_decode(blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """blocks (..., G, 16) uint8, scales (..., G) uint8 -> float32 (..., G · 32).

    Chaque octet porte deux nombres : quartet bas d'abord (position paire), puis quartet haut.
    Chaque bloc de 32 nombres partage un exposant : valeur = FP4[code] · 2^(scale - 127).
    Les lignes du fichier sont gardées (pas de transposition : voir convert_hf).
    """
    *prefix, G, nbytes = blocks.shape
    lut = torch.tensor(FP4_VALUES, dtype=torch.float32, device=blocks.device)
    rows = blocks.reshape(-1, nbytes)
    exps = scales.reshape(-1, 1).to(torch.int32) - 127
    out = torch.empty(rows.shape[0], 2 * nbytes, dtype=torch.float32, device=blocks.device)
    for a in range(0, rows.shape[0], _ROWS):
        blk, sub = rows[a : a + _ROWS], out[a : a + _ROWS]
        sub[:, 0::2] = lut[(blk & 0x0F).long()]
        sub[:, 1::2] = lut[(blk >> 4).long()]
        torch.ldexp(sub, exps[a : a + _ROWS], out=sub)
    return out.view(*prefix, G * 2 * nbytes)


def mxfp4_encode(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """float (..., N), N multiple de 32 -> (blocks (..., N/32, 16), scales (..., N/32)) uint8.

    Exposant du bloc : le plus petit e tel que max|w| / 2^e ≤ 6 (la plus grande valeur FP4), lu
    exactement sur la mantisse (frexp) ; puis chaque nombre arrondi au plus proche de la grille
    (à égalité, la plus petite magnitude). max|w| / 2^e tombe dans ]3, 6] : l'erreur (un demi-pas,
    au plus 1 · 2^e) reste sous max|w| / 3. Le signe est gardé même quand la magnitude arrondit à 0
    (code 8, « -0 »), comme dans le fichier de gpt-oss-20b.
    """
    *prefix, N = w.shape
    if N % 32:
        raise ValueError(f"dernière dimension {N} : pas un multiple de 32")
    x = w.float().reshape(*prefix, N // 32, 32)
    amax = x.abs().amax(dim=-1)
    mant, ex = torch.frexp(amax)  # amax = mant · 2^ex, mant dans [0,5 ; 1)
    e = torch.where(mant <= 0.75, ex - 3, ex - 2)
    e = torch.where(amax > 0, e, torch.full_like(e, -127)).clamp(-127, 128)
    s = torch.ldexp(x, -e[..., None])  # exact : une puissance de 2
    mids = torch.tensor(_MIDS, dtype=torch.float32, device=w.device)
    code = torch.bucketize(s.abs(), mids)  # 0..7 ; sur un milieu : la plus petite magnitude
    code = torch.where(torch.signbit(s), code + 8, code).to(torch.uint8)
    blocks = code[..., 0::2] | (code[..., 1::2] << 4)
    return blocks, (e + 127).to(torch.uint8)


def checkpoint_bytes(cfg: GptOssConfig) -> int:
    """Octets des tenseurs du fichier (total_size de model.safetensors.index.json) : les matrices
    des experts en MXFP4 (16 octets par bloc de 32, plus 1 octet d'exposant), tout le reste en
    bfloat16 (biais des experts compris)."""
    C, H, E = cfg.d_model, cfg.hidden_dim, cfg.n_experts
    if C % 32 or H % 32:
        raise ValueError("MXFP4 : d_model et hidden_dim doivent être des multiples de 32")
    matrices = cfg.n_layers * E * (C * 2 * H + H * C)
    packed = matrices // 2 + matrices // 32  # 4 bits par nombre + un octet par bloc de 32
    return 2 * (count_params(cfg) - matrices) + packed


# ------------------------------------------------------------------ 4.7 le modèle complet


class GptOssBlock(nn.Module):
    """Pré-norme comme Llama : x + attention(norme(x)), puis x + MoE(norme(x))."""

    def __init__(self, cfg: GptOssConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = OlmoRMSNorm(cfg.d_model, cfg.rms_eps)
        self.self_attn = Attention(cfg, layer_idx)
        self.post_attention_layernorm = OlmoRMSNorm(cfg.d_model, cfg.rms_eps)
        self.mlp = MoE(cfg)

    def forward(self, x, cos, sin, pos, cache=None, layer=0):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, pos, cache, layer)
        out, router_logits = self.mlp(self.post_attention_layernorm(x))
        return x + out, router_logits


class GptOssModel(nn.Module):
    """Embedding, blocs alternés, norme finale, tête NON liée. Un seul RoPE (YaRN) pour toutes les
    couches ; les noms d'état sont ceux de transformers sans « model. »."""

    def __init__(self, cfg: GptOssConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(GptOssBlock(cfg, i) for i in range(cfg.n_layers))
        self.norm = OlmoRMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        inv, af = rope_tables(cfg)
        self.register_buffer("inv_freq", inv, persistent=False)  # recalculé, jamais lu du fichier
        self.attention_scaling = af

    def trunk(
        self, idx: torch.Tensor, cache: RingKVCache | None = None
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """État caché normé (B, T, d_model) et logits du routeur de chaque couche (B·T, E)."""
        B, T = idx.shape
        past = cache.length if cache is not None else 0
        pos = torch.arange(past, past + T, device=idx.device)
        x = self.embed_tokens(idx)
        cos, sin = rope_cos_sin_scaled(pos, self.inv_freq, self.attention_scaling)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        router_logits = []
        for i, block in enumerate(self.layers):
            x, logits = block(x, cos, sin, pos, cache, i)
            router_logits.append(logits)
        return self.norm(x), router_logits

    def forward(self, idx: torch.Tensor, cache: RingKVCache | None = None) -> torch.Tensor:
        return self.lm_head(self.trunk(idx, cache)[0])


def _per_expert(cfg: GptOssConfig) -> int:
    C, H = cfg.d_model, cfg.hidden_dim
    return C * 2 * H + 2 * H + H * C + C


def count_params(cfg: GptOssConfig) -> int:
    """Paramètres, compte exact (biais, puits et routeur compris)."""
    C, h, kv, hd, E = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.n_experts
    b = 1 if cfg.attention_bias else 0
    attn = C * h * hd + 2 * C * kv * hd + h * hd * C + b * (h * hd + 2 * kv * hd + C) + h
    layer = 2 * C + attn + E * C + E + E * _per_expert(cfg)
    return 2 * cfg.vocab_size * C + C + cfg.n_layers * layer


def active_params(cfg: GptOssConfig) -> int:
    """Paramètres lus pour UN jeton : les E - k experts non choisis de chaque couche en moins.
    (L'embedding compte entier : une seule ligne est lue, mais c'est la convention habituelle.)"""
    return count_params(cfg) - cfg.n_layers * (cfg.n_experts - cfg.top_k) * _per_expert(cfg)


def config_from_hf(d: Mapping) -> GptOssConfig:
    """config.json de transformers -> GptOssConfig. Accepte l'ancien format (rope_theta et
    rope_scaling, celui de gpt-oss-20b) et le nouveau (rope_parameters, transformers 5). Refuse ce
    que ce module ne calcule pas ; quantization_config est ignoré (convert_hf décode)."""
    if d.get("model_type", "gpt_oss") != "gpt_oss":
        raise ValueError(f"model_type « {d.get('model_type')} » : pas gpt_oss")
    if d.get("tie_word_embeddings", False):
        raise ValueError("tête liée : gpt-oss ne lie pas lm_head à embed_tokens")
    s = dict(d.get("rope_parameters") or d.get("rope_scaling") or {})
    theta = s.pop("rope_theta", d.get("rope_theta", 150000.0))
    kind = s.get("rope_type", s.get("type", "default"))
    if kind == "default":
        scaling = None
    elif kind == "yarn":
        for key in ("attention_factor", "mscale", "mscale_all_dim"):
            if s.get(key) is not None:
                raise ValueError(f"YaRN avec « {key} » : non pris en charge ici")
        scaling = {
            "rope_type": "yarn",
            "factor": float(s["factor"]),
            "original_max_position_embeddings": int(s["original_max_position_embeddings"]),
            "beta_fast": float(s.get("beta_fast") or 32.0),
            "beta_slow": float(s.get("beta_slow") or 1.0),
            "truncate": bool(s.get("truncate", True)),
        }
    else:
        raise ValueError(f"RoPE « {kind} » : seuls default et yarn ici")
    C, h = d["hidden_size"], d["num_attention_heads"]
    types = d.get("layer_types")
    return GptOssConfig(
        vocab_size=d["vocab_size"],
        d_model=C,
        n_layers=d["num_hidden_layers"],
        n_heads=h,
        n_kv_heads=d.get("num_key_value_heads", h),
        head_dim=d.get("head_dim") or C // h,
        hidden_dim=d["intermediate_size"],
        n_experts=d["num_local_experts"],
        top_k=d.get("num_experts_per_tok", d.get("experts_per_token")),
        sliding_window=d["sliding_window"],
        rope_theta=theta,
        rope_scaling=scaling,
        rms_eps=d.get("rms_norm_eps", 1e-5),
        context_length=d["max_position_embeddings"],
        swiglu_alpha=d.get("swiglu_alpha", 1.702),
        swiglu_limit=d.get("swiglu_limit", 7.0),
        attention_bias=d.get("attention_bias", True),
        aux_loss_coef=d.get("router_aux_loss_coef", 0.001),
        layer_types=tuple(types) if types is not None else None,
    )


def _entries(sd: Mapping[str, torch.Tensor]) -> dict[str, tuple[tuple[int, ...], object]]:
    """Nos noms -> (forme une fois converti, source) sans rien décoder. Source : un tenseur, ou
    le couple (blocks, scales) d'une matrice d'experts en MXFP4."""
    out: dict[str, tuple[tuple[int, ...], object]] = {}
    for name, t in sd.items():
        k = name.removeprefix("model.")
        if k.endswith("rotary_emb.inv_freq") or k.endswith("_scales"):
            continue
        if k.endswith("_blocks"):
            scales_name = name.removesuffix("_blocks") + "_scales"
            if scales_name not in sd:
                raise KeyError(f"{scales_name} manquant pour {name}")
            E, R, G, nbytes = t.shape  # lignes du fichier : (E, sorties, blocs, 16)
            out[k.removesuffix("_blocks")] = ((E, G * 2 * nbytes, R), (t, sd[scales_name]))
        else:
            out[k] = (tuple(t.shape), t)
    for name in sd:
        if name.endswith("_scales") and name.removesuffix("_scales") + "_blocks" not in sd:
            raise KeyError(f"{name} sans ses blocs")
    return out


def convert_hf(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Noms de transformers -> nos noms, tout en float32. Les experts en MXFP4 (_blocks, _scales)
    sont décodés puis transposés : le fichier range les lignes (E, sorties, entrées), le calcul
    x @ W veut (E, entrées, sorties). Rend une vue transposée (aucune copie de plus)."""
    out = {}
    for k, (_, src) in _entries(sd).items():
        if isinstance(src, tuple):
            out[k] = mxfp4_decode(*src).transpose(1, 2)
        else:
            out[k] = src.float()
    return out


@torch.no_grad()
def load_hf_weights(model: GptOssModel, sd: Mapping[str, torch.Tensor]) -> GptOssModel:
    """Copie tout ou rien : noms et formes vérifiés avant la première copie. Experts en MXFP4
    décodés expert par expert, directement dans nos paramètres : jamais une matrice entière de
    plus en mémoire (2 Gio par couche de gpt-oss-20b pour gate_up_proj en float32)."""
    plan = _entries(sd)
    params = dict(model.named_parameters())
    missing, extra = sorted(set(params) - set(plan)), sorted(set(plan) - set(params))
    if missing or extra:
        raise KeyError(f"clés manquantes {missing}, clés en trop {extra}")
    for k, (shape, _) in plan.items():
        if tuple(shape) != tuple(params[k].shape):
            raise ValueError(
                f"{k} : forme {tuple(shape)} dans le fichier, {tuple(params[k].shape)}"
            )
    for k, (_, src) in plan.items():
        if isinstance(src, tuple):
            blocks, scales = src
            for e in range(blocks.shape[0]):
                params[k][e].copy_(mxfp4_decode(blocks[e], scales[e]).T)
        else:
            params[k].copy_(src)
    return model
