"""S3-4 OLMo 2 → OLMo 3 : ce qui change par rapport au Llama de S3-1, une section par changement.

Llama (S3-1), Qwen3 (S3-2)                   OLMo 2, puis OLMo 3 (ce module)
  x + f(RMSNorm(x)) : norme à l'entrée         4.1 x + RMSNorm(f(x)) : norme à la SORTIE de la branche
  QK-norm tête par tête (Qwen3)                4.2 QK-norm sur toutes les têtes d'un coup, avant le
                                                   découpage ; gain appliqué avant l'arrondi bfloat16
  head_dim, GQA, tête liée ou non              4.3 le modèle OLMo 2 : noms, paramètres, plusieurs
                                                   fichiers de poids
  toutes les couches voient tout le passé      4.4 OLMo 3 : fenêtre glissante, W clés par requête
                                               4.5 trois couches glissantes pour une globale,
                                                   champ réceptif, RoPE par type de couche
  cache KV complet                             4.6 cache à fenêtre : W - 1 jetons par couche glissante
                                               4.7 vrais poids : OLMo-2-0425-1B (1,48 milliard)

Repris de S3-1 sans changement : RoPE (rope_inv_freq, rope_cos_sin, apply_rope), SwiGLU, repeat_kv.
Repris de S3-2 : convert_hf (noms de transformers -> nos noms). YaRN (OLMo 3 7B, couches globales)
n'est pas pris en charge ici : la configuration se lit, le modèle refuse de se construire (S3-6).

    from s3.s3_4_olmo import from_pretrained, load_tokenizer, generate
    model = from_pretrained("data/weights/olmo2-1B")   # 1 484 916 736 paramètres
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from s3.s3_1_llama import SwiGLU, apply_rope, repeat_kv, rope_cos_sin, rope_inv_freq
from s3.s3_2_qwen3 import convert_hf

__all__ = ["convert_hf"]  # repris de S3-2, réexporté

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "data" / "weights" / "olmo2-1B"
SLIDING, FULL = "sliding_attention", "full_attention"  # les noms de transformers (layer_types)


@dataclass
class OlmoConfig:
    """Valeurs par défaut : celles d'OLMo-2-0425-1B (config.json, révision a1847df)."""

    vocab_size: int = 100352
    d_model: int = 2048
    n_layers: int = 16
    n_heads: int = 16
    n_kv_heads: int = 16
    hidden_dim: int = 8192
    rope_theta: float = 500_000.0  # couches globales (et toutes celles d'OLMo 2)
    rms_eps: float = 1e-6
    context_length: int = 4096
    tie_embeddings: bool = False
    sliding_window: int | None = None  # W : nombre de clés vues par requête, elle comprise
    layer_types: tuple[str, ...] = ()  # vide -> toutes globales (OLMo 2)
    rope_theta_sliding: float | None = None  # None -> le même theta que les couches globales
    rope_scaling: dict | None = None  # couches globales seulement (YaRN d'OLMo 3 : lu, refusé)

    def __post_init__(self):
        self.layer_types = tuple(self.layer_types) or (FULL,) * self.n_layers
        if len(self.layer_types) != self.n_layers:
            raise ValueError(f"{len(self.layer_types)} types pour {self.n_layers} couches")
        if set(self.layer_types) - {SLIDING, FULL}:
            raise ValueError(f"type de couche inconnu : {set(self.layer_types) - {SLIDING, FULL}}")
        if SLIDING in self.layer_types and not (self.sliding_window and self.sliding_window >= 1):
            raise ValueError("couche glissante sans largeur de fenêtre (sliding_window)")
        if self.d_model % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("d_model, n_heads et n_kv_heads ne se divisent pas")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads  # OLMo n'a pas de head_dim découplé (Qwen3 si)


def olmo3_layer_types(n_layers: int) -> tuple[str, ...]:
    """Le motif d'OLMo 3 : trois couches glissantes, puis une globale (la 4e, la 8e…)."""
    return tuple(SLIDING if (i + 1) % 4 else FULL for i in range(n_layers))


# ------------------------------------------------------------------ 4.2 RMSNorm et QK-norm


class OlmoRMSNorm(nn.Module):
    """y = weight * x / sqrt(mean(x²) + eps), le gain appliqué en float32 AVANT l'arrondi.

    Même formule que la RMSNorm de S3-1 ; seul l'ordre change : Llama arrondit x normé au type
    d'entrée puis multiplie (deux arrondis en bfloat16), OLMo multiplie en float32 puis arrondit
    une seule fois. En float32 les deux coïncident ; en bfloat16, pas toujours.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x32).to(dtype)


# ------------------------------------------------------------------ 4.4 fenêtre glissante


def window_mask(q_pos: torch.Tensor, k_pos: torch.Tensor, window: int | None) -> torch.Tensor:
    """(T, S) booléen, True = la requête de position q voit la clé de position k.

    Causal : k <= q. Fenêtre de W : en plus q - k < W, soit k > q - W (la règle de transformers).
    La requête se compte : W = 3 voit elle-même et les 2 positions précédentes. Positions
    absolues, pour que le masque reste juste quand le cache a oublié les plus anciennes clés.
    """
    diff = q_pos[:, None] - k_pos[None, :]
    ok = diff >= 0
    if window is not None:
        ok &= diff < window
    return ok


# ------------------------------------------------------------------ 4.6 cache à fenêtre


class WindowKVCache:
    """Pour chaque couche : k, v (après RoPE, avant repeat_kv) et leurs positions absolues.

    Une couche globale garde tout. Une couche glissante de fenêtre W ne garde que les W - 1
    derniers jetons : le prochain jeton (position t) ne verra que t - W + 1 .. t, et t lui-même
    arrive avec ses propres k, v. Le nombre de jetons vus est compté à part (length), puisque
    les couches glissantes n'en gardent qu'une partie.
    """

    def __init__(self):
        self.layers: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.seen: list[int] = []

    @property
    def length(self) -> int:
        return self.seen[0] if self.seen else 0

    def update(
        self,
        layer: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos: torch.Tensor,
        window: int | None = None,
    ):
        """Ajoute k, v (B, kv, T, hd) aux positions pos (T,) ; rend TOUT ce que voit ce pas."""
        if layer == len(self.layers):
            ks, vs, ps = k, v, pos
            self.layers.append((k, v, pos))
            self.seen.append(0)
        else:
            pk, pv, pp = self.layers[layer]
            ks, vs, ps = torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2), torch.cat([pp, pos])
        self.seen[layer] += k.shape[2]
        keep = ks.shape[2] if window is None else min(window - 1, ks.shape[2])
        start = ks.shape[2] - keep
        if start:  # clone : ne pas retenir en mémoire le tenseur complet dont on prend la fin
            self.layers[layer] = (ks[:, :, start:].clone(), vs[:, :, start:].clone(), ps[start:])
        else:
            self.layers[layer] = (ks, vs, ps)
        return ks, vs, ps

    def nbytes(self) -> int:
        return sum(
            k.numel() * k.element_size() + v.numel() * v.element_size() for k, v, _ in self.layers
        )


def kv_cache_bytes(cfg: OlmoConfig, T: int, batch: int = 1, bytes_per: int = 2) -> int:
    """Octets du cache après T jetons : T par couche globale, min(T, W - 1) par couche glissante."""
    per_token = 2 * batch * cfg.n_kv_heads * cfg.head_dim * bytes_per  # k et v, une couche
    kept = sum(T if t == FULL else min(T, cfg.sliding_window - 1) for t in cfg.layer_types)
    return per_token * kept


# ------------------------------------------------------------------ 4.2 à 4.4 attention


class OlmoAttention(nn.Module):
    """GQA de S3-1 avec QK-norm sur toute la largeur et, si la couche glisse, une fenêtre."""

    def __init__(self, cfg: OlmoConfig, layer_idx: int):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.window = cfg.sliding_window if cfg.layer_types[layer_idx] == SLIDING else None
        hd = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * hd, cfg.d_model, bias=False)
        # une RMSNorm sur la largeur ENTIÈRE : n_heads × hd gains, une seule moyenne des carrés
        self.q_norm = OlmoRMSNorm(cfg.n_heads * hd, cfg.rms_eps)
        self.k_norm = OlmoRMSNorm(cfg.n_kv_heads * hd, cfg.rms_eps)
        self.scaling = hd**-0.5  # comme transformers (un produit, pas une division)

    def qkv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """q (B, h, T, hd) et k (B, kv, T, hd) normés PUIS découpés en têtes, puis tournés."""
        B, T, _ = x.shape
        hd = self.head_dim
        q = self.q_norm(self.q_proj(x)).view(B, T, self.n_heads, hd).transpose(1, 2)
        k = self.k_norm(self.k_proj(x)).view(B, T, self.n_kv_heads, hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, hd).transpose(1, 2)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos: torch.Tensor,
        cache: WindowKVCache | None = None,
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


# ------------------------------------------------------------------ 4.1 le bloc OLMo 2


class OlmoBlock(nn.Module):
    """h = x + Norm(Attn(x)) ; sortie = h + Norm(MLP(h)). Aucune norme à l'entrée des branches.

    Le flux résiduel x n'est jamais normé ; chaque branche lit x tel quel et lui ajoute un vecteur
    dont la racine carrée moyenne vaut celle du gain, quelle que soit l'échelle de x.
    """

    def __init__(self, cfg: OlmoConfig, layer_idx: int):
        super().__init__()
        self.self_attn = OlmoAttention(cfg, layer_idx)
        self.post_attention_layernorm = OlmoRMSNorm(cfg.d_model, cfg.rms_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.hidden_dim)
        self.post_feedforward_layernorm = OlmoRMSNorm(cfg.d_model, cfg.rms_eps)

    def forward(self, x, cos, sin, pos, cache=None, layer=0):
        h = x + self.post_attention_layernorm(self.self_attn(x, cos, sin, pos, cache, layer))
        return h + self.post_feedforward_layernorm(self.mlp(h))


# ------------------------------------------------------------------ 4.3 le modèle


class OlmoModel(nn.Module):
    def __init__(self, cfg: OlmoConfig):
        super().__init__()
        if cfg.rope_scaling and cfg.rope_scaling.get("rope_type", "default") != "default":
            raise ValueError(
                f"RoPE « {cfg.rope_scaling.get('rope_type')} » (YaRN d'OLMo 3 7B) non pris en "
                "charge ici : la configuration se lit, le calcul est vu en S3-6"
            )
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(OlmoBlock(cfg, i) for i in range(cfg.n_layers))
        self.norm = OlmoRMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        local = cfg.rope_theta if cfg.rope_theta_sliding is None else cfg.rope_theta_sliding
        with torch.device("cpu"):  # jamais sur « meta » (from_pretrained) : calculé, pas chargé
            self.inv_freq = {
                FULL: rope_inv_freq(cfg.head_dim, cfg.rope_theta),
                SLIDING: rope_inv_freq(cfg.head_dim, local),
            }

    def forward(self, idx: torch.Tensor, cache: WindowKVCache | None = None) -> torch.Tensor:
        B, T = idx.shape
        past = cache.length if cache is not None else 0
        pos = torch.arange(past, past + T, device=idx.device)
        x = self.embed_tokens(idx)
        rope = {}
        for kind, inv in self.inv_freq.items():  # 4.5 : un jeu (cos, sin) par type de couche
            cos, sin = rope_cos_sin(pos, inv.to(idx.device))
            rope[kind] = (cos.to(x.dtype), sin.to(x.dtype))
        for i, block in enumerate(self.layers):
            x = block(x, *rope[self.cfg.layer_types[i]], pos, cache, i)
        return self.lm_head(self.norm(x))


def count_params(cfg: OlmoConfig) -> int:
    C, hd, H = cfg.d_model, cfg.head_dim, cfg.hidden_dim
    attn = C * cfg.n_heads * hd * 2 + C * cfg.n_kv_heads * hd * 2  # q, o puis k, v
    attn += cfg.n_heads * hd + cfg.n_kv_heads * hd  # q_norm, k_norm : un gain par coordonnée
    block = attn + 3 * C * H + 2 * C  # SwiGLU ; les deux normes de sortie
    head = 0 if cfg.tie_embeddings else cfg.vocab_size * C
    return cfg.vocab_size * C + cfg.n_layers * block + C + head


# ------------------------------------------------------------------ 4.5 types de couches


def receptive_field(cfg: OlmoConfig) -> float:
    """Combien de positions en arrière la dernière couche peut atteindre, couche après couche.

    Une couche glissante recule d'au plus W - 1 positions ; L couches, de L × (W - 1).
    Une seule couche globale suffit à tout voir : champ infini (borné par le début du texte).
    """
    if FULL in cfg.layer_types:
        return math.inf
    return cfg.n_layers * (cfg.sliding_window - 1)


# ------------------------------------------------------------------ 4.3 et 4.7 charger des poids


def config_from_hf(d: Mapping) -> OlmoConfig:
    """config.json d'Olmo2 ou d'Olmo3 -> OlmoConfig. Refuse les biais d'attention."""
    if d.get("attention_bias", False):
        raise ValueError("attention_bias = true : OLMo n'a pas de biais q, k, v, o")
    n_layers = d["num_hidden_layers"]
    olmo3 = d.get("model_type") == "olmo3"
    types = tuple(d.get("layer_types") or (olmo3_layer_types(n_layers) if olmo3 else ()))
    rp = d.get("rope_parameters") or {}
    if FULL in rp or SLIDING in rp:  # format récent : un jeu de paramètres par type de couche
        full, local = dict(rp.get(FULL) or {}), dict(rp.get(SLIDING) or {})
    else:  # format ancien : rope_theta à part, rope_scaling pour les couches globales
        full = {**rp, **(d.get("rope_scaling") or {})}
        local = dict(rp)
    default_theta = 500_000.0 if olmo3 else 10_000.0
    theta = float(full.get("rope_theta", d.get("rope_theta", default_theta)))
    theta_local = float(local.get("rope_theta", d.get("rope_theta", theta)))
    if local.get("rope_type", local.get("type", "default")) != "default":
        raise ValueError(f"RoPE des couches glissantes non prise en charge : {local}")
    scaling = None
    if full.get("rope_type", full.get("type", "default")) != "default":
        scaling = {k: v for k, v in full.items() if k != "rope_theta"}
    n_heads = d["num_attention_heads"]
    return OlmoConfig(
        vocab_size=d["vocab_size"],
        d_model=d["hidden_size"],
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=d.get("num_key_value_heads") or n_heads,
        hidden_dim=d["intermediate_size"],
        rope_theta=theta,
        rms_eps=float(d.get("rms_norm_eps", 1e-5)),
        context_length=d.get("max_position_embeddings", 2048),
        tie_embeddings=bool(d.get("tie_word_embeddings", False)),
        sliding_window=d.get("sliding_window") if SLIDING in types else None,
        layer_types=types,
        rope_theta_sliding=None if theta_local == theta else theta_local,
        rope_scaling=scaling,
    )


@torch.no_grad()
def load_hf_weights(
    model: OlmoModel, sd: Mapping[str, torch.Tensor], assign: bool = False
) -> OlmoModel:
    """Tout ou rien : noms et formes vérifiés avant la première copie.

    assign=True : les tenseurs du fichier deviennent les paramètres (aucune copie) ; c'est ce que
    fait from_pretrained sur un modèle « meta » (des formes, aucune mémoire).
    """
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
    if assign:
        model.load_state_dict(ours, strict=True, assign=True)
        if model.cfg.tie_embeddings:
            model.lm_head.weight = model.embed_tokens.weight
        return model
    params = dict(model.named_parameters(remove_duplicate=False))
    for k, t in ours.items():
        params[k].copy_(t)
    return model


def weight_files(path: str | Path) -> list[Path]:
    """Les fichiers de poids d'un dossier : ceux que liste l'index, sinon model.safetensors."""
    path = Path(path)
    index = path / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        names = ["model.safetensors"]
    files = [path / n for n in names]
    absent = [str(f) for f in files if not f.exists()]
    if absent:
        raise FileNotFoundError(f"fichiers de poids absents : {absent}")
    return files


def from_pretrained(
    path: str | Path = DEFAULT_DIR, device: str = "cpu", dtype: torch.dtype = torch.float32
) -> OlmoModel:
    """Dossier transformers (config.json, un ou plusieurs .safetensors) -> OlmoModel en mode eval.

    Mémoire : le modèle est d'abord construit sur « meta » (aucune allocation), puis chaque
    tenseur lu du fichier devient directement un paramètre. Une seule copie des poids en RAM
    (5,9 Go pour OLMo 2 1B en float32), jamais deux.
    """
    from safetensors import safe_open

    path = Path(path)
    cfg = config_from_hf(json.loads((path / "config.json").read_text()))
    files = weight_files(path)
    with torch.device("meta"):
        model = OlmoModel(cfg)
    sd = {}
    for f in files:
        with safe_open(str(f), framework="pt") as fh:
            for name in fh.keys():  # noqa: SIM118 (safe_open n'est pas un dict)
                sd[name] = fh.get_tensor(name).to(dtype)
    load_hf_weights(model, sd, assign=True)
    return model.to(device).eval()


@torch.no_grad()
def generate(
    model: OlmoModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    use_cache: bool = True,
    eos_id: int | None = None,
) -> torch.Tensor:
    """Décodage glouton. Avec cache : le préfixe une fois, puis un seul jeton par pas."""
    model.eval()
    cache = WindowKVCache() if use_cache else None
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
    """Le tokeniseur publié (BPE sur octets, 100 278 jetons ; la table du modèle en a 100 352)."""
    import tokenizers

    return tokenizers.Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
