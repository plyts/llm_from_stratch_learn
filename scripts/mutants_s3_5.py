"""Tests de mutation de S3-5 : chaque version fausse du module doit faire échouer la suite.

    uv run python scripts/mutants_s3_5.py

Crée chaque mutant dans un dossier temporaire, lance tests/test_s3_5_mistral_gemma3.py dessus
(IMPL=...), et affiche le bilan pytest et les tests qui le tuent. Code de retour 1 si un mutant
passe toute la suite. Compter environ 10 s par mutant (CPU).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "s3" / "s3_5_mistral_gemma3.py"
MUTANTS = {
    # 4.1 Mistral
    "Mistral : fenêtre sur aucune couche": (
        "        return ((SLIDING if self.sliding_window else FULL),) * self.n_layers\n",
        "        return (FULL,) * self.n_layers\n",
    ),
    "champ réceptif L × W (sans le - 1)": (
        "    return cfg.n_layers * (cfg.sliding_window - 1)\n",
        "    return cfg.n_layers * cfg.sliding_window\n",
    ),
    # 4.2 le cache circulaire
    "anneau de W cases au lieu de W - 1": (
        "            cap = window - 1\n",
        "            cap = window\n",
    ),
    "cases permutées : position p hors de sa case p mod (W - 1)": (
        "            slots = pos[-n:] % cap\n",
        "            slots = (pos[-n:] % cap).flip(0)\n",
    ),
    "cases vides rendues (positions -1)": (
        "        if self.seen[layer] - k.shape[2] >= cap:  # anneau plein : aucune case vide, tout est lu\n",
        "        if True:\n",
    ),
    "écrire avant de lire": [
        (
            "        n = min(k.shape[2], cap)\n",
            "        n = 0\n",
        ),
        (
            "        if self.seen[layer] - k.shape[2] >= cap:",
            "        m = min(k.shape[2], cap)\n"
            "        if m:\n"
            "            pk.index_copy_(2, pos[-m:] % cap, k[:, :, -m:])\n"
            "            pv.index_copy_(2, pos[-m:] % cap, v[:, :, -m:])\n"
            "            pp.index_copy_(0, pos[-m:] % cap, pos[-m:])\n"
            "        if self.seen[layer] - k.shape[2] >= cap:",
        ),
    ],
    "anneau réalloué à chaque pas (cat)": (
        "            pk.index_copy_(2, slots, k[:, :, -n:])\n",
        "            pk = pk.index_copy(2, slots, k[:, :, -n:])\n"
        "            self.layers[layer] = (pk, pv, pp)\n",
    ),
    "kv_cache_bytes : min(T, W - 1) (anneau non alloué entier)": (
        "    kept = sum(T if t == FULL else (ring if T else 0) for t in cfg.layer_types)\n",
        "    kept = sum(T if t == FULL else min(T, ring) for t in cfg.layer_types)\n",
    ),
    # 4.3 RMSNorm (1 + w), sandwich
    "RMSNorm Gemma : gain w au lieu de 1 + w": (
        "        return (out * (1.0 + self.weight.float())).type_as(x)\n",
        "        return (out * self.weight.float()).type_as(x)\n",
    ),
    "RMSNorm Gemma : arrondi avant le gain (ordre Llama)": (
        "        return (out * (1.0 + self.weight.float())).type_as(x)\n",
        "        return out.type_as(x) * (1.0 + self.weight).type_as(x)\n",
    ),
    "sans norme après l'attention": (
        "        h = x + self.post_attention_layernorm(a)\n",
        "        h = x + a\n",
    ),
    "sans norme avant le MLP": (
        "        return h + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h)))\n",
        "        return h + self.post_feedforward_layernorm(self.mlp(h))\n",
    ),
    "norme après l'addition (post-norme d'origine)": (
        "        h = x + self.post_attention_layernorm(a)\n",
        "        h = self.post_attention_layernorm(x + a)\n",
    ),
    # 4.4 √d et GeGLU
    "embedding sans × √d": (
        "        return super().forward(idx) * torch.tensor(self.scale, dtype=w.dtype, device=w.device)\n",
        "        return super().forward(idx)\n",
    ),
    "facteur √d exact, non arrondi au type des poids": (
        "        return super().forward(idx) * torch.tensor(self.scale, dtype=w.dtype, device=w.device)\n",
        "        return (super().forward(idx).float() * self.scale).to(w.dtype)\n",
    ),
    "tête liée × √d": (
        "            self.lm_head.weight = self.embed_tokens.weight\n        self.inv_freq = {\n",
        "            self.lm_head.weight = self.embed_tokens.weight\n"
        "            self.lm_head.forward = lambda h: torch.nn.functional.linear(\n"
        "                h, self.embed_tokens.weight * self.embed_tokens.scale\n"
        "            )\n"
        "        self.inv_freq = {\n",
    ),
    "GeGLU avec gelu exacte (erf)": (
        '        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))\n',
        "        return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))\n",
    ),
    "SwiGLU (silu) dans Gemma": (
        '        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))\n',
        "        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))\n",
    ),
    # 4.5 attention
    "QK-norm sur toute la largeur (OLMo)": [
        (
            "        self.q_norm = GemmaRMSNorm(hd, cfg.rms_eps) if qk_norm else None",
            "        self.q_norm = GemmaRMSNorm(cfg.n_heads * hd, cfg.rms_eps) if qk_norm else None",
        ),
        (
            "            q, k = self.q_norm(q), self.k_norm(k)\n",
            "            q = self.q_norm(q.reshape(B, T, -1)).view(B, T, self.n_heads, hd)\n"
            "            k = self.k_norm(k)\n",
        ),
    ],
    "QK-norm après RoPE": [
        (
            "            q, k = self.q_norm(q), self.k_norm(k)\n",
            "            pass\n",
        ),
        (
            "        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v\n",
            "        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)\n"
            "        if self.q_norm is not None:\n"
            "            q, k = self.q_norm(q), self.k_norm(k)\n"
            "        return q, k, v\n",
        ),
    ],
    "échelle 1/√head_dim au lieu de query_pre_attn_scalar": (
        '        self.scaling = getattr(cfg, "query_pre_attn_scalar", hd) ** -0.5\n',
        "        self.scaling = hd**-0.5\n",
    ),
    "fenêtre de W + 1 clés (k ≥ q - W)": (
        '        scores = scores.masked_fill(~window_mask(pos, k_pos, self.window), float("-inf"))\n',
        "        w = None if self.window is None else self.window + 1\n"
        '        scores = scores.masked_fill(~window_mask(pos, k_pos, w), float("-inf"))\n',
    ),
    # 4.6 local / global, RoPE
    "motif : la globale en premier (i % 6)": (
        "    return tuple(SLIDING if (i + 1) % pattern else FULL for i in range(n_layers))\n",
        "    return tuple(SLIDING if i % pattern else FULL for i in range(n_layers))\n",
    ),
    "RoPE : theta global sur les couches locales": (
        "            SLIDING: rope_inv_freq(cfg.head_dim, cfg.rope_theta_local),\n",
        "            SLIDING: rope_inv_freq(cfg.head_dim, cfg.rope_theta),\n",
    ),
    "RoPE linéaire aussi sur les couches locales": (
        "            SLIDING: rope_inv_freq(cfg.head_dim, cfg.rope_theta_local),\n",
        "            SLIDING: gemma_inv_freq(cfg.head_dim, cfg.rope_theta_local, cfg.rope_scaling),\n",
    ),
    "RoPE linéaire : × factor au lieu de / factor": (
        '        return inv / float(scaling["factor"])\n',
        '        return inv * float(scaling["factor"])\n',
    ),
    # 4.7 modèles, configuration, chargement
    "plafond final ignoré": (
        "        if self.final_softcap is not None:\n            logits = softcap(",
        "        if False:\n            logits = softcap(",
    ),
    "ancien format : rope_scaling ignoré": (
        '        full = {**rp, **(d.get("rope_scaling") or {})}\n',
        "        full = dict(rp)\n",
    ),
    "ancien format : motif de 4 couches": (
        '    pattern = d.get("sliding_window_pattern") or d.get("_sliding_window_pattern") or 6\n',
        "    pattern = 4\n",
    ),
    "attn_logit_softcapping accepté en silence": (
        '        "attn_logit_softcapping",\n',
        '        "attn_logit_softcapping_jamais_present",\n',
    ),
    "count_params Gemma sans q_norm / k_norm": (
        "        block = attn + 2 * hd + 3 * C * H + 4 * C",
        "        block = attn + 3 * C * H + 4 * C",
    ),
    "chargement sans vérification des formes": (
        "        if tuple(t.shape) != tuple(target[k].shape):\n",
        "        if False:\n",
    ),
}


def main() -> int:
    code = SRC.read_text(encoding="utf-8")
    survivants = 0
    with tempfile.TemporaryDirectory() as tmp:
        for nom, pairs in MUTANTS.items():
            mutant = code
            for old, new in pairs if isinstance(pairs, list) else [pairs]:
                assert mutant.count(old) == 1, f"motif introuvable : {old}"
                mutant = mutant.replace(old, new)
            path = Path(tmp) / "mutant.py"
            path.write_text(mutant, encoding="utf-8")
            r = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-rf",
                    "-p",
                    "no:cacheprovider",
                    "tests/test_s3_5_mistral_gemma3.py",
                ],
                cwd=ROOT,
                env=dict(os.environ, IMPL=str(path)),
                capture_output=True,
                text=True,
            )
            bilan = r.stdout.strip().splitlines()[-1]
            tue = r.returncode != 0
            survivants += not tue
            print(f"{'tué    ' if tue else 'SURVIT '} {nom:56s} {bilan}", flush=True)
            tests = [
                ln.split("::")[1].split(" ")[0]
                for ln in r.stdout.splitlines()
                if ln.startswith("FAILED ")
            ]
            print(f"        tué par : {', '.join(tests) or '-'}", flush=True)
    print(f"{len(MUTANTS) - survivants}/{len(MUTANTS)} mutants tués")
    return 1 if survivants else 0


if __name__ == "__main__":
    sys.exit(main())
