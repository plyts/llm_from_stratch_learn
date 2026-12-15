"""S3-1 De GPT-2 à Llama 3 : cinq changements, un par section du guide.

GPT-2 (S1-6)                         Llama 3 (ce module)
  LayerNorm (moyenne, variance, biais)   4.1 RMSNorm : divise par la racine carrée moyenne, pas de biais
  positions apprises (wpe)               4.2 RoPE : tourne q et k d'un angle proportionnel à la position
  MLP GELU 4×, avec biais                4.3 SwiGLU : silu(gate(x)) * up(x), puis down ; aucun biais
  autant de têtes k, v que de têtes q    4.4 GQA : n_kv_heads < n_heads, chaque tête kv sert un groupe
  tout recalculer à chaque jeton         4.5 cache KV : garder k et v des jetons déjà vus
                                         4.6 modèle complet, noms des paramètres de transformers
                                         4.7 charger un vrai checkpoint (SmolLM2-135M) et générer

Les noms des paramètres sont ceux de transformers sans le préfixe « model. » : un fichier publié
se charge par simple renommage (pas de transposition, contrairement aux Conv1D de GPT-2).

    from s3.s3_1_llama import from_pretrained, generate
    model = from_pretrained("data/weights/smollm2-135M")   # 134 515 008 paramètres
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "data" / "weights" / "smollm2-135M"


@dataclass
class LlamaConfig:
    vocab_size: int = 49152
    d_model: int = 576
    n_layers: int = 30
    n_heads: int = 9
    n_kv_heads: int = 3  # GQA : 9 têtes q en 3 groupes ; = n_heads -> MHA ; = 1 -> MQA
    hidden_dim: int = 1536  # largeur cachée de SwiGLU
    rope_theta: float = 100000.0
    rms_eps: float = 1e-5
    context_length: int = 8192  # RoPE n'a pas de table : c'est une limite d'entraînement
    tie_embeddings: bool = True  # lm_head.weight est embed_tokens.weight
    rope_scaling: dict | None = None  # {"rope_type": "llama3", "factor": 8.0, ...} ou None

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


# ------------------------------------------------------------------ 4.1 RMSNorm


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x²) + eps) * weight. Pas de moyenne retirée, pas de biais.

    Calcul en float32 même pour une entrée bfloat16 (la somme des carrés déborde vite en 16 bits),
    puis retour au type d'entrée avant le gain, dans le même ordre que transformers.
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(dtype)


# ------------------------------------------------------------------ 4.2 RoPE


def _llama3_scale(inv_freq: torch.Tensor, s: Mapping) -> torch.Tensor:
    """Mise à l'échelle de Llama 3.1 : allonger le contexte sans toucher aux hautes fréquences.

    Longueur d'onde λ = 2π / fréquence, comparée au contexte d'origine N :
      λ < N / high_freq_factor  -> inchangée (détails locaux, déjà bien appris) ;
      λ > N / low_freq_factor   -> fréquence divisée par factor (positions lointaines) ;
      entre les deux            -> mélange linéaire en N/λ entre les deux règles.
    """
    factor, low, high = (
        float(s["factor"]),
        float(s["low_freq_factor"]),
        float(s["high_freq_factor"]),
    )
    n_orig = float(s["original_max_position_embeddings"])
    wavelen = 2 * math.pi / inv_freq
    scaled = torch.where(wavelen > n_orig / low, inv_freq / factor, inv_freq)
    smooth = (n_orig / wavelen - low) / (high - low)
    mixed = (1 - smooth) * scaled / factor + smooth * scaled
    medium = (wavelen >= n_orig / high) & (wavelen <= n_orig / low)
    return torch.where(medium, mixed, scaled)


def rope_inv_freq(
    head_dim: int, theta: float = 10000.0, scaling: Mapping | None = None
) -> torch.Tensor:
    """Fréquences θ^(-2i/d) pour i = 0 .. d/2 - 1 : une par paire de coordonnées (float32)."""
    exponents = torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim
    inv_freq = 1.0 / (theta**exponents)
    if scaling is None or scaling.get("rope_type", "default") == "default":
        return inv_freq
    if scaling["rope_type"] != "llama3":
        raise ValueError(f"mise à l'échelle RoPE non prise en charge : {scaling['rope_type']}")
    return _llama3_scale(inv_freq, scaling)


def rope_cos_sin(positions: torch.Tensor, inv_freq: torch.Tensor):
    """cos et sin de forme (T, head_dim) : angle position × fréquence, moitiés dupliquées."""
    angles = positions.float()[:, None] * inv_freq[None, :]  # (T, d/2)
    emb = torch.cat([angles, angles], dim=-1)  # (T, d) : convention « rotate_half »
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """(x1, x2) -> (-x2, x1) sur les deux moitiés du dernier axe : la coordonnée i tourne avec i + d/2."""
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (B, h, T, d) tourné position par position ; cos, sin (T, d) diffusés sur B et h."""
    return x * cos + rotate_half(x) * sin


# ------------------------------------------------------------------ 4.3 SwiGLU


class SwiGLU(nn.Module):
    """down(silu(gate(x)) * up(x)) : une porte apprise module la branche « up »."""

    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ------------------------------------------------------------------ 4.4 attention à requêtes groupées


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """(B, n_kv, T, d) -> (B, n_kv * n_rep, T, d) : la tête q numéro i lit la tête kv i // n_rep."""
    if n_rep == 1:
        return x
    B, n_kv, T, d = x.shape
    return x[:, :, None].expand(B, n_kv, n_rep, T, d).reshape(B, n_kv * n_rep, T, d)


class GQAttention(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        if cfg.n_heads % cfg.n_kv_heads:
            raise ValueError(
                f"{cfg.n_heads} têtes q ne se répartissent pas en {cfg.n_kv_heads} groupes"
            )
        self.n_heads, self.n_kv_heads, self.head_dim = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        hd = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * hd, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: KVCache | None = None,
        layer: int = 0,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        hd = self.head_dim
        q = self.q_proj(x).view(B, T, self.n_heads, hd).transpose(1, 2)  # (B, h, T, hd)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, hd).transpose(1, 2)  # (B, kv, T, hd)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)  # v ne tourne pas
        if cache is not None:
            k, v = cache.update(layer, k, v)  # k, v de tous les jetons vus : (B, kv, past+T, hd)
        n_rep = self.n_heads // self.n_kv_heads
        k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
        S = k.shape[2]  # jetons visibles (passé + présents)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)  # (B, h, T, S)
        # la requête t (position absolue S - T + t) voit les clés 0 .. S - T + t
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = (weights @ v).transpose(1, 2).reshape(B, T, self.n_heads * hd)
        return self.o_proj(out)


# ------------------------------------------------------------------ 4.5 cache KV


class KVCache:
    """Pour chaque bloc, k et v des jetons déjà traités (après RoPE, avant repeat_kv).

    Au jeton suivant, on ne calcule que q, k, v de ce jeton et on concatène : le travail par jeton
    ne dépend plus de la longueur du préfixe pour les projections et le MLP.
    """

    def __init__(self):
        self.layers: list[tuple[torch.Tensor, torch.Tensor]] = []

    @property
    def length(self) -> int:
        return 0 if not self.layers else self.layers[0][0].shape[2]

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        if layer == len(self.layers):
            self.layers.append((k, v))
        else:
            pk, pv = self.layers[layer]
            self.layers[layer] = (torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2))
        return self.layers[layer]

    def nbytes(self) -> int:
        return sum(
            k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in self.layers
        )


def kv_cache_bytes(cfg: LlamaConfig, T: int, batch: int = 1, bytes_per: int = 2) -> int:
    """2 (k et v) × blocs × batch × têtes kv × T × head_dim × octets : n_kv_heads, pas n_heads."""
    return 2 * cfg.n_layers * batch * cfg.n_kv_heads * T * cfg.head_dim * bytes_per


# ------------------------------------------------------------------ 4.6 le modèle complet


class LlamaBlock(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.self_attn = GQAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.hidden_dim)

    def forward(self, x, cos, sin, cache=None, layer=0):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, layer)  # pré-norme
        return x + self.mlp(self.post_attention_layernorm(x))


class LlamaModel(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)  # pas de wpe : RoPE
        self.layers = nn.ModuleList(LlamaBlock(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        # Pas un tampon : .to(bfloat16) arrondirait les fréquences. Toujours float32, jamais chargé.
        self.inv_freq = rope_inv_freq(cfg.head_dim, cfg.rope_theta, cfg.rope_scaling)

    def forward(self, idx: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        B, T = idx.shape
        past = cache.length if cache is not None else 0
        positions = torch.arange(past, past + T, device=idx.device)
        cos, sin = rope_cos_sin(positions, self.inv_freq.to(idx.device))
        x = self.embed_tokens(idx)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        for i, block in enumerate(self.layers):
            x = block(x, cos, sin, cache, i)
        return self.lm_head(self.norm(x))


def count_params(cfg: LlamaConfig) -> int:
    C, hd, H = cfg.d_model, cfg.head_dim, cfg.hidden_dim
    attn = C * cfg.n_heads * hd * 2 + C * cfg.n_kv_heads * hd * 2  # q, o puis k, v
    block = attn + 3 * C * H + 2 * C  # SwiGLU : trois matrices ; deux RMSNorm
    head = 0 if cfg.tie_embeddings else cfg.vocab_size * C
    return cfg.vocab_size * C + cfg.n_layers * block + C + head


@torch.no_grad()
def generate(
    model: LlamaModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    use_cache: bool = True,
    eos_id: int | None = None,
) -> torch.Tensor:
    """Décodage glouton. Avec cache : le préfixe une fois, puis un seul jeton par pas."""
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


# ------------------------------------------------------------------ 4.7 charger des poids Llama


def config_from_hf(d: Mapping) -> LlamaConfig:
    """config.json de transformers -> LlamaConfig. Accepte rope_scaling ou rope_parameters."""
    rope = d.get("rope_parameters") or d.get("rope_scaling")
    theta = d.get("rope_theta", (rope or {}).get("rope_theta", 10000.0))
    scaling = None
    if rope and rope.get("rope_type", rope.get("type", "default")) != "default":
        scaling = {k: v for k, v in rope.items() if k != "rope_theta"}
    return LlamaConfig(
        vocab_size=d["vocab_size"],
        d_model=d["hidden_size"],
        n_layers=d["num_hidden_layers"],
        n_heads=d["num_attention_heads"],
        n_kv_heads=d.get("num_key_value_heads") or d["num_attention_heads"],
        hidden_dim=d["intermediate_size"],
        rope_theta=float(theta),
        rms_eps=float(d.get("rms_norm_eps", 1e-5)),
        context_length=d.get("max_position_embeddings", 2048),
        tie_embeddings=bool(d.get("tie_word_embeddings", False)),
        rope_scaling=scaling,
    )


def convert_hf(sd: Mapping[str, torch.Tensor], tie: bool) -> dict[str, torch.Tensor]:
    """Noms de transformers -> nos noms : retirer « model. », ignorer les tampons RoPE.

    Tête liée : le fichier publié n'a souvent pas de lm_head (SmolLM2) -> lm_head = embed_tokens.
    """
    out = {}
    for name, t in sd.items():
        k = name.removeprefix("model.")
        if k.endswith("rotary_emb.inv_freq"):
            continue
        if tie and k == "lm_head.weight":
            continue  # la même matrice que embed_tokens : on ne la charge qu'une fois
        out[k] = t
    if tie and "embed_tokens.weight" in out:
        out["lm_head.weight"] = out["embed_tokens.weight"]
    return out


@torch.no_grad()
def load_hf_weights(model: LlamaModel, sd: Mapping[str, torch.Tensor]) -> LlamaModel:
    """Copie tout ou rien : noms et formes vérifiés avant la première copie."""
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
        params[k].copy_(t)  # copie avec conversion de type : bfloat16 du fichier -> float32
    return model


def from_pretrained(
    path: str | Path = DEFAULT_DIR, device: str = "cpu", dtype: torch.dtype = torch.float32
) -> LlamaModel:
    """Dossier avec config.json et model.safetensors -> LlamaModel en mode eval."""
    from safetensors.torch import load_file

    path = Path(path)
    cfg = config_from_hf(json.loads((path / "config.json").read_text()))
    model = LlamaModel(cfg).to(dtype)
    load_hf_weights(model, load_file(str(path / "model.safetensors")))
    return model.to(device).eval()
