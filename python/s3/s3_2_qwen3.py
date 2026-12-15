"""S3-2 Qwen3 : ce qui change par rapport au Llama de S3-1, une section du guide par changement.

Llama (S3-1)                                 Qwen3 (ce module)
  q, k tels quels avant RoPE                   4.1 QK-norm : une RMSNorm sur q et sur k, tête par tête
  scores proportionnels à |W_q| · |W_k|        4.2 scores bornés, invariants à l'échelle de W_q, W_k
  head_dim = d_model / n_heads                 4.3 head_dim fixé par la config (128 pour 1024 / 16)
  theta 1e5 (SmolLM2), eps 1e-5                4.4 theta 1e6, eps 1e-6, aucun biais (Qwen2 en avait)
  cache KV                                     4.5 le même cache, avec la taille de tête de la config
                                               4.6 vrais poids : Qwen3-0.6B (tête stockée deux fois)
                                               4.7 gabarit de conversation, mode réflexion <think>

Tout le reste vient de S3-1 sans changement : RMSNorm, RoPE, SwiGLU, repeat_kv, KVCache, generate.

    from s3.s3_2_qwen3 import from_pretrained, chat_prompt, load_tokenizer, generate
    model = from_pretrained("data/weights/qwen3-0.6B")   # 596 049 920 paramètres
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from s3.s3_1_llama import (
    KVCache,
    RMSNorm,
    SwiGLU,
    apply_rope,
    generate,
    kv_cache_bytes,
    repeat_kv,
    rope_cos_sin,
    rope_inv_freq,
)

__all__ = ["KVCache", "generate", "kv_cache_bytes"]  # repris de S3-1, réexportés

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "data" / "weights" / "qwen3-0.6B"


@dataclass
class Qwen3Config:
    """Valeurs par défaut : celles de Qwen3-0.6B (config.json, révision c1899de)."""

    vocab_size: int = 151936
    d_model: int = 1024
    n_layers: int = 28
    n_heads: int = 16
    n_kv_heads: int = 8
    head_dim: int = 128  # un champ, plus une propriété : 16 × 128 = 2048 ≠ 1024
    hidden_dim: int = 3072
    rope_theta: float = 1_000_000.0
    rms_eps: float = 1e-6
    context_length: int = 40960
    tie_embeddings: bool = True


# ------------------------------------------------------------------ 4.1 QK-norm


class QKNormAttention(nn.Module):
    """Attention à requêtes groupées de S3-1, plus une RMSNorm sur q et sur k avant RoPE.

    Chaque tête de q (et de k) est normée sur ses head_dim coordonnées, avec un gain de taille
    head_dim partagé par toutes les têtes : q_norm.weight et k_norm.weight ont head_dim valeurs.
    """

    def __init__(self, cfg: Qwen3Config):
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
        self.q_norm = RMSNorm(hd, cfg.rms_eps)
        self.k_norm = RMSNorm(hd, cfg.rms_eps)

    def qkv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """q (B, h, T, hd) et k (B, kv, T, hd) normés puis tournés ; v (B, kv, T, hd) tel quel."""
        B, T, _ = x.shape
        hd = self.head_dim
        q = self.q_norm(self.q_proj(x).view(B, T, self.n_heads, hd))  # norme sur le dernier axe :
        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv_heads, hd))  # une tête à la fois
        v = self.v_proj(x).view(B, T, self.n_kv_heads, hd)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v  # RoPE après la norme

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: KVCache | None = None,
        layer: int = 0,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q, k, v = self.qkv(x, cos, sin)
        if cache is not None:
            k, v = cache.update(layer, k, v)  # k déjà normé et tourné : rien à refaire ensuite
        n_rep = self.n_heads // self.n_kv_heads
        k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
        S = k.shape[2]
        # / sqrt(128) : transformers multiplie par 128 ** -0.5, qui n'est pas le même float32
        # (pour 64, si : 0,125 exact). Même calcul, arrondis différents : écart ~1e-5 (CAP-S3-007).
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, h, T, S)
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = (weights @ v).transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out)


# ------------------------------------------------------------------ 4.2 des scores bornés


def qk_score_bound(attn: QKNormAttention) -> float:
    """Borne de |q·k| / sqrt(hd) quelle que soit l'entrée : max|g_q| · max|g_k| · sqrt(hd).

    Après la RMSNorm, chaque coordonnée de q vaut g_i · u_i avec sum(u_i²) <= hd, donc
    |q| <= max|g_q| · sqrt(hd) ; RoPE ne change pas la norme ; Cauchy-Schwarz donne
    |q·k| <= |q| · |k| <= max|g_q| · max|g_k| · hd, que l'on divise par sqrt(hd).
    Ni W_q, ni W_k, ni l'échelle de x n'y figurent.
    """
    gq = float(attn.q_norm.weight.detach().abs().max())
    gk = float(attn.k_norm.weight.detach().abs().max())
    return gq * gk * math.sqrt(attn.head_dim)


# ------------------------------------------------------------------ 4.3 à 4.6 le modèle complet


class Qwen3Block(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.self_attn = QKNormAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.hidden_dim)

    def forward(self, x, cos, sin, cache=None, layer=0):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, layer)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3Model(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(Qwen3Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.inv_freq = rope_inv_freq(cfg.head_dim, cfg.rope_theta)  # float32, jamais chargé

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


def count_params(cfg: Qwen3Config) -> int:
    C, hd, H = cfg.d_model, cfg.head_dim, cfg.hidden_dim
    attn = C * cfg.n_heads * hd * 2 + C * cfg.n_kv_heads * hd * 2  # q, o puis k, v
    attn += 2 * hd  # q_norm et k_norm : head_dim gains chacune, partagés par les têtes
    block = attn + 3 * C * H + 2 * C
    head = 0 if cfg.tie_embeddings else cfg.vocab_size * C
    return cfg.vocab_size * C + cfg.n_layers * block + C + head


# ------------------------------------------------------------------ 4.4 réglages, 4.6 vrais poids


def config_from_hf(d: Mapping) -> Qwen3Config:
    """config.json de transformers -> Qwen3Config. Refuse les biais d'attention (Qwen2)."""
    if d.get("attention_bias", False):
        raise ValueError("attention_bias = true : Qwen3 n'a pas de biais q, k, v (Qwen2 en avait)")
    rope = d.get("rope_parameters") or d.get("rope_scaling") or {}
    if rope.get("rope_type", rope.get("type", "default")) != "default":
        raise ValueError(f"mise à l'échelle RoPE non prise en charge : {rope}")
    theta = d.get("rope_theta", rope.get("rope_theta", 10000.0))
    n_heads = d["num_attention_heads"]
    return Qwen3Config(
        vocab_size=d["vocab_size"],
        d_model=d["hidden_size"],
        n_layers=d["num_hidden_layers"],
        n_heads=n_heads,
        n_kv_heads=d.get("num_key_value_heads") or n_heads,
        head_dim=d.get("head_dim") or d["hidden_size"] // n_heads,
        hidden_dim=d["intermediate_size"],
        rope_theta=float(theta),
        rms_eps=float(d.get("rms_norm_eps", 1e-6)),
        context_length=d.get("max_position_embeddings", 32768),
        tie_embeddings=bool(d.get("tie_word_embeddings", False)),
    )


def convert_hf(sd: Mapping[str, torch.Tensor], tie: bool) -> dict[str, torch.Tensor]:
    """Noms de transformers -> nos noms (retirer « model. ») ; tête liée gardée une seule fois.

    Qwen3-0.6B stocke lm_head.weight ET embed_tokens.weight, identiques : on vérifie l'égalité
    avant de jeter le doublon, pour ne jamais lier en silence deux matrices différentes.
    """
    out = {}
    for name, t in sd.items():
        k = name.removeprefix("model.")
        if k.endswith("rotary_emb.inv_freq"):
            continue
        out[k] = t
    if tie and "embed_tokens.weight" in out:
        stored = out.pop("lm_head.weight", None)
        if stored is not None and not torch.equal(stored, out["embed_tokens.weight"]):
            raise ValueError("tête liée dans la config, mais lm_head ≠ embed_tokens (fichier)")
        out["lm_head.weight"] = out["embed_tokens.weight"]
    return out


@torch.no_grad()
def load_hf_weights(model: Qwen3Model, sd: Mapping[str, torch.Tensor]) -> Qwen3Model:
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
        params[k].copy_(t)
    return model


def from_pretrained(
    path: str | Path = DEFAULT_DIR, device: str = "cpu", dtype: torch.dtype = torch.float32
) -> Qwen3Model:
    """Dossier avec config.json et model.safetensors -> Qwen3Model en mode eval."""
    from safetensors.torch import load_file

    path = Path(path)
    cfg = config_from_hf(json.loads((path / "config.json").read_text()))
    model = Qwen3Model(cfg).to(dtype)
    load_hf_weights(model, load_file(str(path / "model.safetensors")))
    return model.to(device).eval()


# ------------------------------------------------------------------ 4.7 gabarit de conversation

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_OFF = "<think>\n\n</think>\n\n"  # bloc de réflexion vide : le modèle répond directement


def chat_prompt(
    messages: Sequence[Mapping[str, str]],
    add_generation_prompt: bool = True,
    enable_thinking: bool = True,
) -> str:
    """Le texte que voit Qwen3 pour une conversation (sans outils), comme le gabarit Jinja publié.

    Chaque tour : <|im_start|>rôle\\ncontenu<|im_end|>\\n. Les réponses passées de l'assistant
    perdent leur bloc <think>…</think> : le raisonnement d'un tour n'est pas renvoyé au suivant.
    Périmètre : rôles system, user, assistant ; la conversation finit par un message user.
    """
    if not messages:
        raise ValueError("conversation vide")
    if messages[-1]["role"] != "user":
        raise ValueError("le dernier message doit venir de l'utilisateur (hors périmètre sinon)")
    parts = []
    for m in messages:
        role, content = m["role"], m["content"]
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"rôle non pris en charge : {role}")
        if role == "assistant" and "</think>" in content:
            content = content.split("</think>")[-1].lstrip("\n")
        parts.append(f"{IM_START}{role}\n{content}{IM_END}\n")
    if add_generation_prompt:
        parts.append(f"{IM_START}assistant\n")
        if not enable_thinking:
            parts.append(THINK_OFF)
    return "".join(parts)


def load_tokenizer(path: str | Path = DEFAULT_DIR):
    """Le tokeniseur publié (BPE sur octets, 151 643 jetons appris + jetons spéciaux)."""
    import tokenizers

    return tokenizers.Tokenizer.from_file(str(Path(path) / "tokenizer.json"))


def chat(
    model: Qwen3Model,
    tok,
    messages: Sequence[Mapping[str, str]],
    max_new_tokens: int = 64,
    enable_thinking: bool = False,
) -> str:
    """Réponse gloutonne (pour vérifier, pas pour bien écrire), arrêtée à <|im_end|>."""
    ids = tok.encode(chat_prompt(messages, enable_thinking=enable_thinking)).ids
    idx = torch.tensor([ids], device=next(model.parameters()).device)
    out = generate(model, idx, max_new_tokens, use_cache=True, eos_id=tok.token_to_id(IM_END))
    return tok.decode(out[0, len(ids) :].tolist(), skip_special_tokens=True)
