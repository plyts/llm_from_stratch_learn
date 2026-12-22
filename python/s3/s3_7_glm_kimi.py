"""S3-7 GLM-4.5 et Kimi K2 : deux MoE lus comme des diffs de configuration.

Ni l'un ni l'autre n'invente de pièce : chacun recombine des pièces déjà construites.

GLM-4.5 (Zhipu)                                  repris de
  4.1 config : 46 blocs (Air) ou 92, 1 MTP         -
  4.2 RoPE partiel : 64 coordonnées sur 128        S3-1 (rope_inv_freq, apply_rope sur la tranche)
  4.3 attention : 96 têtes q de 128, 8 kv,         S3-1 (GQA, cache KV), S3-2 (QK-norm par tête)
      biais q k v, QK-norm (GLM-4.5 seulement)
  4.4 routeur sigmoïde en UN groupe, partagé       S3-3 (biais de correction, expert partagé)
Kimi K2 (Moonshot) : DeepSeek-V3 (S3-3) avec un autre config.json
  4.1 384 experts, 64 têtes, 1 bloc dense, 1 groupe
  4.5 YaRN de MLA : marche (beta 1 / 1), softmax × mscale², cos et sin × 1
  4.6 fichier FP8 e4m3 : une échelle float32 par bloc de 128 × 128
  4.7 les deux modèles, comparés à transformers ; comptes contre les vrais index

Les vrais modèles (GLM-4.5-Air : 107 milliards de paramètres ; Kimi K2 : 1 026 milliards) ne
tiennent sur aucune machine du cours : les tests comparent ce code à transformers sur des modèles
miniatures, puis sur les VRAIS blocs 0 (et le routeur du bloc 1 de GLM-4.5-Air), lus par morceaux.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from s3 import s3_3_deepseek as DS
from s3.s3_1_llama import (
    KVCache,
    RMSNorm,
    SwiGLU,
    apply_rope,
    repeat_kv,
    rope_cos_sin,
    rope_inv_freq,
)

# ------------------------------------------------------------------ 4.1 configurations comme des diffs


def config_diff(a: Mapping, b: Mapping) -> dict[str, tuple]:
    """Clés dont la valeur change de a à b, en ordre alphabétique : {clé: (avant, après)}.

    Une clé absente d'un côté vaut None de ce côté. C'est la lecture d'une nouvelle architecture
    proposée dans ce module : partir d'un modèle connu et ne regarder que ce qui change.
    """
    keys = sorted(set(a) | set(b))
    return {k: (a.get(k), b.get(k)) for k in keys if a.get(k) != b.get(k)}


@dataclass
class GlmConfig:
    """Valeurs par défaut : config.json de zai-org/GLM-4.5-Air."""

    vocab_size: int = 151552
    d_model: int = 4096
    n_layers: int = 46
    n_heads: int = 96
    n_kv_heads: int = 8
    head_dim: int = 128  # 96 × 128 = 12 288 > 4 096 : q plus large que le flux résiduel
    d_ff: int = 10944  # MLP du bloc dense
    moe_d_ff: int = 1408  # MLP de chaque expert
    n_routed_experts: int = 128
    n_shared_experts: int = 1
    top_k: int = 8
    n_group: int = 1  # un seul groupe : le choix par groupes de S3-3 disparaît
    topk_group: int = 1
    first_k_dense: int = 1
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0
    partial_rotary_factor: float = 0.5
    rope_theta: float = 1_000_000.0
    attention_bias: bool = True  # biais sur q, k, v (pas sur o)
    use_qk_norm: bool = False  # GLM-4.5 : True ; GLM-4.5-Air : False
    rms_eps: float = 1e-5
    context_length: int = 131072
    n_mtp_layers: int = 1  # couche de prédiction multi-jetons du fichier, ignorée à l'inférence

    @property
    def rotary_dim(self) -> int:
        """Coordonnées de chaque tête qui tournent : les premières ; les autres ne bougent pas."""
        return int(self.head_dim * self.partial_rotary_factor)


def _rope_params(d: Mapping) -> dict:
    """Paramètres de RoPE aux deux formats de config.json : à plat (ancien) ou rope_parameters."""
    return dict(d.get("rope_parameters") or d.get("rope_scaling") or {})


def glm_config_from_hf(d: Mapping) -> GlmConfig:
    """config.json de GLM-4.5 ou GLM-4.5-Air -> GlmConfig. Refuse ce que ce module ne calcule pas."""
    if d.get("tie_word_embeddings", False):
        raise ValueError("tête liée à l'embedding : GLM-4.5 ne la lie pas")
    if d.get("hidden_act", "silu") != "silu":
        raise ValueError(f"activation « {d['hidden_act']} » : seule « silu » est implémentée")
    rp = _rope_params(d)
    kind = rp.get("rope_type", rp.get("type", "default"))
    if kind != "default":
        raise ValueError(f"mise à l'échelle RoPE « {kind} » non implémentée pour GLM")
    return GlmConfig(
        vocab_size=d["vocab_size"],
        d_model=d["hidden_size"],
        n_layers=d["num_hidden_layers"],
        n_heads=d["num_attention_heads"],
        n_kv_heads=d["num_key_value_heads"],
        head_dim=d["head_dim"],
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
        partial_rotary_factor=float(
            d.get("partial_rotary_factor", rp.get("partial_rotary_factor", 1.0))
        ),
        rope_theta=float(d.get("rope_theta", rp.get("rope_theta", 10000.0))),
        attention_bias=d.get("attention_bias", False),
        use_qk_norm=d.get("use_qk_norm", False),
        rms_eps=d["rms_norm_eps"],
        context_length=d["max_position_embeddings"],
        n_mtp_layers=d.get("num_nextn_predict_layers", 0),
    )


def _glm_attn_params(c: GlmConfig) -> int:
    C, hd = c.d_model, c.head_dim
    n = C * c.n_heads * hd * 2 + C * c.n_kv_heads * hd * 2  # q, o puis k, v
    if c.attention_bias:
        n += c.n_heads * hd + 2 * c.n_kv_heads * hd  # biais q, k, v
    if c.use_qk_norm:
        n += 2 * hd  # une norme q et une norme k, partagées par les têtes
    return n


def _glm_moe_params(c: GlmConfig) -> int:
    expert = 3 * c.d_model * c.moe_d_ff
    shared = 3 * c.d_model * c.moe_d_ff * c.n_shared_experts
    return c.n_routed_experts * expert + shared + c.n_routed_experts * c.d_model  # + routeur


def glm_count_params(c: GlmConfig) -> int:
    """Paramètres de transformers (Glm4MoeForCausalLM) : sans la couche MTP, sans les biais de
    correction du routeur (des tampons, pas des paramètres)."""
    C = c.d_model
    n_dense = min(c.first_k_dense, c.n_layers)
    n_moe = c.n_layers - n_dense
    layers = c.n_layers * (_glm_attn_params(c) + 2 * C)
    layers += n_dense * 3 * C * c.d_ff + n_moe * _glm_moe_params(c)
    return c.vocab_size * C + layers + C + c.vocab_size * C


def glm_checkpoint_numel(c: GlmConfig) -> int:
    """Nombres rangés dans le fichier : les paramètres, les biais de correction, et chaque couche
    MTP (un bloc MoE complet, une copie de l'embedding et de la tête, eh_proj qui mélange 2C -> C,
    et trois normes : enorm, hnorm, celle de la tête)."""
    C, V, E = c.d_model, c.vocab_size, c.n_routed_experts
    n_moe = c.n_layers - min(c.first_k_dense, c.n_layers)
    mtp = _glm_attn_params(c) + _glm_moe_params(c) + E + 2 * C
    mtp += V * C + V * C + 2 * C * C + 3 * C
    return glm_count_params(c) + E * n_moe + c.n_mtp_layers * mtp


def glm_active_params(c: GlmConfig) -> int:
    """Utilisés par un jeton : sans la table d'embeddings ni les experts routés non choisis."""
    n_moe = c.n_layers - min(c.first_k_dense, c.n_layers)
    unused = n_moe * (c.n_routed_experts - c.top_k) * 3 * c.d_model * c.moe_d_ff
    return glm_count_params(c) - c.vocab_size * c.d_model - unused


@dataclass
class KimiConfig(DS.DeepSeekV3Config):
    """Valeurs par défaut : config.json de moonshotai/Kimi-K2-Base. Kimi K2 EST un DeepSeek-V3 :
    seuls les nombres changent, et rope_scaling (YaRN) que S3-3 refusait."""

    vocab_size: int = 163840
    n_heads: int = 64
    n_routed_experts: int = 384
    n_group: int = 1
    topk_group: int = 1
    first_k_dense: int = 1
    routed_scaling_factor: float = 2.827
    rope_theta: float = 50000.0
    context_length: int = 131072
    rope_scaling: dict | None = field(
        default_factory=lambda: {
            "rope_type": "yarn",
            "factor": 32.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 1.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        }
    )


def kimi_config_from_hf(d: Mapping) -> KimiConfig:
    """config.json de Kimi K2 -> KimiConfig : la lecture de S3-3, plus rope_scaling (yarn)."""
    base = DS.config_from_hf(d, ignore_rope_scaling=True)
    rp = _rope_params(d)
    kind = rp.pop("rope_type", rp.pop("type", "default"))
    rp.pop("rope_theta", None)  # déjà lu par S3-3
    if kind not in ("default", "yarn"):
        raise ValueError(f"mise à l'échelle RoPE « {kind} » non implémentée")
    scaling = None if kind == "default" else {"rope_type": "yarn", **rp}
    return KimiConfig(**base.__dict__, rope_scaling=scaling)


def fp8_checkpoint_bytes(c: DS.DeepSeekV3Config) -> int:
    """Octets du fichier FP8 de Kimi K2 (et de DeepSeek-V3) : chaque matrice des blocs en e4m3
    (1 octet par poids) avec une échelle float32 par bloc de 128 × 128 entamé ; embedding, tête,
    normes et routeur en bfloat16 ; biais de correction en float32."""

    def fp8(rows: int, cols: int) -> int:
        return rows * cols + math.ceil(rows / 128) * math.ceil(cols / 128) * 4

    C, h, r, rp = c.d_model, c.n_heads, c.kv_lora_rank, c.qk_rope_head_dim
    if c.q_lora_rank is None:
        attn = fp8(h * c.qk_head_dim, C)
    else:
        attn = fp8(c.q_lora_rank, C) + fp8(h * c.qk_head_dim, c.q_lora_rank) + 2 * c.q_lora_rank
    attn += fp8(r + rp, C) + fp8(h * (c.qk_nope_head_dim + c.v_head_dim), r) + 2 * r
    attn += fp8(C, h * c.v_head_dim)

    def swiglu(hidden: int) -> int:
        return 2 * fp8(hidden, C) + fp8(C, hidden)

    E = c.n_routed_experts
    moe = E * swiglu(c.moe_d_ff) + swiglu(c.moe_d_ff * c.n_shared_experts) + 2 * E * C + 4 * E
    n_dense = min(c.first_k_dense, c.n_layers)
    n_moe = c.n_layers - n_dense
    layers = c.n_layers * (attn + 2 * C * 2) + n_dense * swiglu(c.d_ff) + n_moe * moe
    head = 0 if c.tie_embeddings else c.vocab_size * C * 2
    return c.vocab_size * C * 2 + layers + C * 2 + head


# ------------------------------------------------------------------ 4.2 RoPE partiel


def glm_inv_freq(c: GlmConfig) -> torch.Tensor:
    """θ^(-2i / rotary_dim) : les fréquences se répartissent sur les coordonnées qui tournent,
    pas sur toute la tête (float32, comme transformers)."""
    return rope_inv_freq(c.rotary_dim, c.rope_theta)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Fait tourner les rotary_dim premières coordonnées (convention « moitiés » de S3-1, à
    l'intérieur de la tranche) ; les suivantes passent sans changement : aucune position."""
    rd = cos.shape[-1]
    return torch.cat([apply_rope(x[..., :rd], cos, sin), x[..., rd:]], dim=-1)


# ------------------------------------------------------------------ 4.3 attention GLM


class GlmAttention(nn.Module):
    """GQA de S3-1 avec biais sur q, k, v, QK-norm par tête (option) et RoPE partiel."""

    def __init__(self, c: GlmConfig):
        super().__init__()
        if c.n_heads % c.n_kv_heads:
            raise ValueError(f"{c.n_heads} têtes q ne se répartissent pas en {c.n_kv_heads}")
        self.c = c
        hd, b = c.head_dim, c.attention_bias
        self.q_proj = nn.Linear(c.d_model, c.n_heads * hd, bias=b)
        self.k_proj = nn.Linear(c.d_model, c.n_kv_heads * hd, bias=b)
        self.v_proj = nn.Linear(c.d_model, c.n_kv_heads * hd, bias=b)
        self.o_proj = nn.Linear(c.n_heads * hd, c.d_model, bias=False)
        if c.use_qk_norm:
            self.q_norm = RMSNorm(hd, c.rms_eps)  # sur les hd nombres de chaque tête
            self.k_norm = RMSNorm(hd, c.rms_eps)
        self.scale = hd**-0.5  # multiplié, comme transformers

    def qkv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """q (B, h, T, hd), k et v (B, kv, T, hd) : projections, QK-norm PUIS RoPE partiel."""
        c = self.c
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, c.n_heads, c.head_dim)
        k = self.k_proj(x).view(B, T, c.n_kv_heads, c.head_dim)
        v = self.v_proj(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        if c.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        return apply_partial_rope(q, cos, sin), apply_partial_rope(k, cos, sin), v

    def forward(self, x, cos, sin, cache: KVCache | None = None, layer: int = 0):
        c = self.c
        B, T, _ = x.shape
        q, k, v = self.qkv(x, cos, sin)
        if cache is not None:
            k, v = cache.update(layer, k, v)
        n_rep = c.n_heads // c.n_kv_heads
        k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
        S = k.shape[2]
        scores = (q @ k.transpose(-2, -1)) * self.scale
        future = torch.ones(T, S, dtype=torch.bool, device=x.device).triu(S - T + 1)
        p = scores.masked_fill(future, float("-inf")).softmax(-1, dtype=torch.float32)
        out = (p.to(q.dtype) @ v).transpose(1, 2).reshape(B, T, c.n_heads * c.head_dim)
        return self.o_proj(out)


# ------------------------------------------------------------------ 4.4 routeur à un groupe


def route_ungrouped(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool,
    scaling: float,
):
    """Le routeur de S3-3 quand n_group = 1 : plus de groupes, un top-k ordinaire.

    Le biais de correction CHOISIT les experts ; les poids viennent des sigmoïdes SANS biais,
    renormalisées sur les k choisis puis multipliées par routed_scaling_factor.
    """
    scores = logits.float().sigmoid()
    idx = (scores + bias.float()).topk(top_k, dim=-1).indices
    w = scores.gather(1, idx)
    if norm_topk_prob:
        w = w / (w.sum(-1, keepdim=True) + 1e-20)
    return w * scaling, idx


class Router(DS.Router):
    """Mêmes noms que S3-3 (« gate » : weight et e_score_correction_bias) ; un seul groupe ->
    route_ungrouped, sinon le routage par groupes de S3-3."""

    def forward(self, x: torch.Tensor):
        c = self.cfg
        logits = F.linear(x.reshape(-1, c.d_model).float(), self.weight.float())
        bias = self.e_score_correction_bias
        if c.n_group == 1:
            w, idx = route_ungrouped(
                logits, bias, c.top_k, c.norm_topk_prob, c.routed_scaling_factor
            )
        else:
            w, idx = DS.route(
                logits,
                bias,
                c.top_k,
                c.n_group,
                c.topk_group,
                c.norm_topk_prob,
                c.routed_scaling_factor,
            )
        return logits.sigmoid(), w, idx


class MoE(DS.MoE):
    """Experts routés + expert partagé de S3-3 ; seul le routeur change."""

    def __init__(self, c):
        super().__init__(c)
        self.gate = Router(c)


def expert_usage(indices: torch.Tensor, n_experts: int) -> dict:
    """Charge de chaque expert, experts jamais choisis, et charge maximale / charge moyenne."""
    load = DS.expert_load(indices, n_experts)
    mean = load.sum().item() / n_experts
    return {
        "charge": load,
        "inutilises": int((load == 0).sum()),
        "max_sur_moyenne": load.max().item() / mean,
    }


# ------------------------------------------------------------------ 4.5 YaRN de MLA


def yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    """0,1 · mscale · ln(scale) + 1 (article YaRN) ; 1 sans allongement du contexte."""
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def mla_rope_tables(c: DS.DeepSeekV3Config) -> tuple[torch.Tensor, float, float]:
    """Fréquences (qk_rope_head_dim / 2, float32), facteur de cos et sin, échelle du softmax.

    YaRN découpe les paires selon leur nombre de tours sur le contexte d'origine :
      d(n) = dim · ln(N / (2π n)) / (2 ln θ) : indice de la paire qui fait n tours ;
      paires avant floor(d(beta_fast)) : gardées (beaucoup de tours, détails locaux) ;
      paires après ceil(d(beta_slow)) : fréquence divisée par factor (positions lointaines) ;
      entre les deux : rampe linéaire. Kimi K2 (beta 1 / 1) : floor(19,2) = 19, ceil = 20 -> une
      marche. MLA porte l'échelle sur le softmax (× mscale(factor, mscale_all_dim)²) et ne garde
      sur cos et sin que le rapport mscale / mscale_all_dim (1 chez Kimi K2).
    """
    dim = c.qk_rope_head_dim
    scale = c.qk_head_dim**-0.5
    s = getattr(c, "rope_scaling", None)
    if not s:
        return rope_inv_freq(dim, c.rope_theta), 1.0, scale
    base, factor = c.rope_theta, float(s["factor"])
    n_orig = s["original_max_position_embeddings"]
    beta_fast, beta_slow = s.get("beta_fast") or 32, s.get("beta_slow") or 1

    def turns_to_dim(n):
        return dim * math.log(n_orig / (n * 2 * math.pi)) / (2 * math.log(base))

    low = max(math.floor(turns_to_dim(beta_fast)), 0)
    high = min(math.ceil(turns_to_dim(beta_slow)), dim - 1)
    if low == high:
        high += 0.001  # pas de division par zéro
    pos_freqs = base ** (torch.arange(0, dim, 2).float() / dim)
    keep, divided = 1.0 / pos_freqs, 1.0 / (factor * pos_freqs)
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    keep_part = 1 - ramp  # même ordre d'opérations que transformers : égal bit à bit
    inv = divided * (1 - keep_part) + keep * keep_part
    m, m_all = s.get("mscale"), s.get("mscale_all_dim")
    if m and m_all:
        af = float(yarn_get_mscale(factor, m) / yarn_get_mscale(factor, m_all))
    else:
        af = yarn_get_mscale(factor)
    if m_all:
        ms = yarn_get_mscale(factor, m_all)
        scale = scale * ms * ms
    return inv, af, scale


class KimiModel(DS.DeepSeekV3Model):
    """DeepSeek-V3 de S3-3 avec les tables YaRN de MLA : fréquences, facteur de cos et sin,
    échelle du softmax de chaque bloc."""

    def __init__(self, c: KimiConfig):
        super().__init__(c)
        self.inv_freq, self.attention_factor, scale = mla_rope_tables(c)
        for b in self.layers:
            b.self_attn.scale = scale

    def trunk(self, idx: torch.Tensor, cache=None, absorb: bool = False, final_norm: bool = True):
        T = idx.shape[1]
        past = cache.length if cache is not None else 0
        cos, sin = DS.rope_angles(
            torch.arange(past, past + T, device=idx.device), self.inv_freq.to(idx.device)
        )
        x = self.embed_tokens(idx)
        af = self.attention_factor
        cos, sin = (cos * af).to(x.dtype), (sin * af).to(x.dtype)
        for i, block in enumerate(self.layers):
            x = block(x, cos, sin, cache, i, absorb)
        return self.norm(x) if final_norm else x

    def forward(self, idx: torch.Tensor, cache=None, absorb: bool = False):
        return self.lm_head(self.trunk(idx, cache, absorb))


# ------------------------------------------------------------------ 4.6 FP8 e4m3 par blocs

E4M3_MAX = 448.0  # 1,75 × 2^8 : le code 0x7E ; 0x7F est NaN (format « fn » : pas d'infini)
FP8_BLOCK = 128


def e4m3_to_float(byte: int) -> float:
    """Un octet e4m3fn -> sa valeur : 1 bit de signe, 4 d'exposant (biais 7), 3 de mantisse.

    Exposant 0 : sous-normal, (m / 8) · 2^-6. Exposant 15 et mantisse 7 : NaN.
    """
    sign = -1.0 if byte & 0x80 else 1.0
    exp, man = (byte >> 3) & 0xF, byte & 0x7
    if exp == 0xF and man == 0x7:
        return math.nan
    if exp == 0:
        return sign * (man / 8) * 2.0**-6
    return sign * (1 + man / 8) * 2.0 ** (exp - 7)


def _expand_scales(s: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Une échelle par bloc (ceil(R/128), ceil(K/128)) -> une par poids (R, K)."""
    return s.repeat_interleave(FP8_BLOCK, 0)[:rows].repeat_interleave(FP8_BLOCK, 1)[:, :cols]


def fp8_dequant(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """poids réel = code e4m3 × échelle de son bloc (« weight_scale_inv » dans le fichier), float32."""
    rows, cols = w.shape
    return w.float() * _expand_scales(s.float(), rows, cols)


def fp8_quant(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encodeur : échelle = max |w| du bloc / 448, code = w / échelle arrondi au plus proche e4m3.

    Le plus grand poids de chaque bloc devient ±448 : tout l'intervalle du format sert. Un bloc
    nul garde une échelle 0 et des codes 0 (pas de 0 / 0).
    """
    w = w.float()
    rows, cols = w.shape
    nr, nc = math.ceil(rows / FP8_BLOCK), math.ceil(cols / FP8_BLOCK)
    pad = torch.zeros(nr * FP8_BLOCK, nc * FP8_BLOCK)
    pad[:rows, :cols] = w.abs()
    s = pad.view(nr, FP8_BLOCK, nc, FP8_BLOCK).amax((1, 3)) / E4M3_MAX
    full = _expand_scales(s, rows, cols)
    q = torch.where(full > 0, w / torch.where(full > 0, full, 1.0), 0.0)
    return q.to(torch.float8_e4m3fn), s


def convert_fp8_checkpoint(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Tenseurs du fichier -> float32. Chaque poids e4m3 « x.weight » est multiplié par son
    « x.weight_scale_inv » (absente : KeyError) ; les tampons rotary_emb.inv_freq sont écartés."""
    out: dict[str, torch.Tensor] = {}
    for name, t in sd.items():
        if name.endswith("_scale_inv") or "rotary_emb.inv_freq" in name:
            continue
        if t.dtype == torch.float8_e4m3fn:
            out[name] = fp8_dequant(t, sd[name + "_scale_inv"])
        else:
            out[name] = t.float()
    return out


# ------------------------------------------------------------------ 4.7 le modèle GLM


class GlmBlock(nn.Module):
    def __init__(self, c: GlmConfig, layer: int):
        super().__init__()
        self.input_layernorm = RMSNorm(c.d_model, c.rms_eps)
        self.self_attn = GlmAttention(c)
        self.post_attention_layernorm = RMSNorm(c.d_model, c.rms_eps)
        self.mlp = SwiGLU(c.d_model, c.d_ff) if layer < c.first_k_dense else MoE(c)

    def forward(self, x, cos, sin, cache=None, layer=0):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, layer)
        return x + self.mlp(self.post_attention_layernorm(x))


class GlmModel(nn.Module):
    def __init__(self, c: GlmConfig):
        super().__init__()
        self.cfg = c
        self.embed_tokens = nn.Embedding(c.vocab_size, c.d_model)
        self.layers = nn.ModuleList(GlmBlock(c, i) for i in range(c.n_layers))
        self.norm = RMSNorm(c.d_model, c.rms_eps)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.inv_freq = glm_inv_freq(c)  # float32, pas un tampon, jamais chargé

    def trunk(self, idx: torch.Tensor, cache: KVCache | None = None, final_norm: bool = True):
        T = idx.shape[1]
        past = cache.length if cache is not None else 0
        positions = torch.arange(past, past + T, device=idx.device)
        cos, sin = rope_cos_sin(positions, self.inv_freq.to(idx.device))  # (T, rotary_dim)
        x = self.embed_tokens(idx)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        for i, block in enumerate(self.layers):
            x = block(x, cos, sin, cache, i)
        return self.norm(x) if final_norm else x

    def forward(self, idx: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        return self.lm_head(self.trunk(idx, cache))


@torch.no_grad()
def glm_load_hf_weights(model: GlmModel, sd: Mapping[str, torch.Tensor]) -> GlmModel:
    """Noms de transformers ou du fichier -> GlmModel, tout ou rien (contrôles de S3-3). Les
    couches MTP du fichier (indices n_layers et suivants) sont écartées : l'inférence ne les lit
    pas."""
    c = model.cfg
    mtp = tuple(f"model.layers.{i}." for i in range(c.n_layers, c.n_layers + c.n_mtp_layers))
    kept = {k: v for k, v in sd.items() if not k.startswith(mtp)} if mtp else dict(sd)
    return DS.load_hf_weights(model, DS.convert_hf(kept))


@torch.no_grad()
def generate(
    model: GlmModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    use_cache: bool = True,
    eos_id: int | None = None,
) -> torch.Tensor:
    """Décodage glouton ; avec cache (KVCache de S3-1), le préfixe une fois puis un jeton par pas."""
    model.eval()
    cache = KVCache() if use_cache else None
    out, step_in = idx, idx
    for _ in range(max_new_tokens):
        logits = model(step_in, cache=cache) if use_cache else model(out)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, nxt], dim=1)
        step_in = nxt
        if eos_id is not None and bool((nxt == eos_id).all()):
            break
    return out
