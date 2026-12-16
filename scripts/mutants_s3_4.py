"""Tests de mutation de S3-4 : chaque version fausse du module doit faire échouer la suite.

    uv run python scripts/mutants_s3_4.py

Crée chaque mutant dans un dossier temporaire, lance tests/test_s3_4_olmo.py dessus (IMPL=...),
et affiche le bilan pytest et les tests qui le tuent. Code de retour 1 si un mutant passe toute la suite.
Les tests « poids » (OLMo-2-0425-1B, 5,9 Go) sont lancés aussi s'ils sont présents : compter ~25 s
par mutant.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "s3" / "s3_4_olmo.py"
ATTN_CALL = "self.self_attn(x, cos, sin, pos, cache, layer)"
MUTANTS = {
    "norme à l'entrée de la branche (pré-norme Llama)": (
        f"        h = x + self.post_attention_layernorm({ATTN_CALL})\n",
        "        h = x + self.self_attn(self.post_attention_layernorm(x), cos, sin, pos, cache, layer)\n",
    ),
    "norme après l'addition (post-norme d'origine)": (
        f"        h = x + self.post_attention_layernorm({ATTN_CALL})\n",
        f"        h = self.post_attention_layernorm(x + {ATTN_CALL})\n",
    ),
    "MLP sans sa norme de sortie": (
        "        return h + self.post_feedforward_layernorm(self.mlp(h))\n",
        "        return h + self.mlp(h)\n",
    ),
    "QK-norm tête par tête (Qwen3)": [
        (
            "        self.q_norm = OlmoRMSNorm(cfg.n_heads * hd, cfg.rms_eps)\n",
            "        self.q_norm = OlmoRMSNorm(hd, cfg.rms_eps)\n",
        ),
        (
            "        q = self.q_norm(self.q_proj(x)).view(B, T, self.n_heads, hd).transpose(1, 2)\n",
            "        q = self.q_norm(self.q_proj(x).view(B, T, self.n_heads, hd)).transpose(1, 2)\n",
        ),
    ],
    "k non normé": (
        "        k = self.k_norm(self.k_proj(x)).view(B, T, self.n_kv_heads, hd).transpose(1, 2)\n",
        "        k = self.k_proj(x).view(B, T, self.n_kv_heads, hd).transpose(1, 2)\n",
    ),
    "RMSNorm : arrondi avant le gain (ordre Llama)": (
        "        return (self.weight * x32).to(dtype)\n",
        "        return self.weight * x32.to(dtype)\n",
    ),
    "RMSNorm sans eps": (
        "        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)\n",
        "        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True))\n",
    ),
    "échelle 1 / head_dim au lieu de 1 / sqrt(head_dim)": (
        "        self.scaling = hd**-0.5",
        "        self.scaling = hd**-1.0",
    ),
    "fenêtre d'une clé de trop (q - k <= W)": (
        "        ok &= diff < window\n",
        "        ok &= diff <= window\n",
    ),
    "fenêtre d'une clé de moins (q - k < W - 1)": (
        "        ok &= diff < window\n",
        "        ok &= diff < window - 1\n",
    ),
    "masque non causal": (
        "    ok = diff >= 0\n",
        "    ok = torch.ones_like(diff, dtype=torch.bool)\n",
    ),
    "fenêtre sur toutes les couches (types ignorés)": (
        "        self.window = cfg.sliding_window if cfg.layer_types[layer_idx] == SLIDING else None\n",
        "        self.window = cfg.sliding_window\n",
    ),
    "motif décalé (la globale en premier)": (
        "    return tuple(SLIDING if (i + 1) % 4 else FULL for i in range(n_layers))\n",
        "    return tuple(SLIDING if i % 4 else FULL for i in range(n_layers))\n",
    ),
    "couches glissantes avec le theta global": (
        "                SLIDING: rope_inv_freq(cfg.head_dim, local),\n",
        "                SLIDING: rope_inv_freq(cfg.head_dim, cfg.rope_theta),\n",
    ),
    "un seul RoPE pour tous les types de couches": (
        "            x = block(x, *rope[self.cfg.layer_types[i]], pos, cache, i)\n",
        "            x = block(x, *rope[FULL], pos, cache, i)\n",
    ),
    "cache glissant de W jetons (un de trop, sans effet sur les logits)": (
        "        keep = ks.shape[2] if window is None else min(window - 1, ks.shape[2])\n",
        "        keep = ks.shape[2] if window is None else min(window, ks.shape[2])\n",
    ),
    "cache glissant de W - 2 jetons (un de moins)": (
        "        keep = ks.shape[2] if window is None else min(window - 1, ks.shape[2])\n",
        "        keep = ks.shape[2] if window is None else min(max(window - 2, 0), ks.shape[2])\n",
    ),
    "positions des clés en cache oubliées (repartent de 0)": (
        "            self.layers[layer] = (ks[:, :, start:].clone(), vs[:, :, start:].clone(), ps[start:])\n",
        "            self.layers[layer] = (ks[:, :, start:].clone(), vs[:, :, start:].clone(), ps[: ks.shape[2] - start])\n",
    ),
    "longueur lue sur les clés gardées": (
        "        return self.seen[0] if self.seen else 0\n",
        "        return self.layers[0][0].shape[2] if self.layers else 0\n",
    ),
    "kv_cache_bytes sans la fenêtre": (
        "    kept = sum(T if t == FULL else min(T, cfg.sliding_window - 1) for t in cfg.layer_types)\n",
        "    kept = T * cfg.n_layers\n",
    ),
    "champ réceptif L × W": (
        "    return cfg.n_layers * (cfg.sliding_window - 1)\n",
        "    return cfg.n_layers * cfg.sliding_window\n",
    ),
    "paramètres sans q_norm ni k_norm": (
        "    attn += cfg.n_heads * hd + cfg.n_kv_heads * hd  # q_norm, k_norm : un gain par coordonnée\n",
        "",
    ),
    "config : theta global lu pour les couches glissantes": (
        '    theta_local = float(local.get("rope_theta", d.get("rope_theta", theta)))\n',
        "    theta_local = theta\n",
    ),
    "config : layer_types ignorés (OLMo 3 lu comme OLMo 2)": (
        '    types = tuple(d.get("layer_types") or (olmo3_layer_types(n_layers) if olmo3 else ()))\n',
        "    types = ()\n",
    ),
    "config : YaRN oublié": (
        '        scaling = {k: v for k, v in full.items() if k != "rope_theta"}\n',
        "        scaling = None\n",
    ),
    "YaRN accepté sans être calculé": (
        '        if cfg.rope_scaling and cfg.rope_scaling.get("rope_type", "default") != "default":\n',
        "        if False:\n",
    ),
    "from_pretrained : un seul fichier de poids": (
        "    files = [path / n for n in names]\n",
        "    files = [path / names[0]]\n",
    ),
    "from_pretrained : tête liée non rétablie": (
        "        if model.cfg.tie_embeddings:\n            model.lm_head.weight = model.embed_tokens.weight\n        return model\n",
        "        return model\n",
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
                    "tests/test_s3_4_olmo.py",
                ],
                cwd=ROOT,
                env=dict(os.environ, IMPL=str(path)),
                capture_output=True,
                text=True,
            )
            bilan = r.stdout.strip().splitlines()[-1]
            tue = r.returncode != 0
            survivants += not tue
            print(f"{'tué    ' if tue else 'SURVIT '} {nom:52s} {bilan}", flush=True)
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
