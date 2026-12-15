"""Tests de mutation de S3-2 : chaque version fausse du module doit faire échouer la suite.

    uv run python scripts/mutants_s3_2.py

Crée chaque mutant dans un dossier temporaire, lance tests/test_s3_2_qwen3.py dessus (IMPL=...),
et affiche le bilan pytest et les tests qui le tuent. Code de retour 1 si un mutant passe toute la suite.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "s3" / "s3_2_qwen3.py"
MUTANTS = {
    "QK-norm après RoPE": [
        (
            "        q = self.q_norm(self.q_proj(x).view(B, T, self.n_heads, hd))  # norme sur le dernier axe :\n",
            "        q = self.q_proj(x).view(B, T, self.n_heads, hd)\n",
        ),
        (
            "        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv_heads, hd))  # une tête à la fois\n",
            "        k = self.k_proj(x).view(B, T, self.n_kv_heads, hd)\n",
        ),
        (
            "        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v  # RoPE après la norme\n",
            "        return self.q_norm(apply_rope(q, cos, sin)), self.k_norm(apply_rope(k, cos, sin)), v\n",
        ),
    ],
    "pas de QK-norm (attention de Llama)": [
        (
            "        q = self.q_norm(self.q_proj(x).view(B, T, self.n_heads, hd))  # norme sur le dernier axe :\n",
            "        q = self.q_proj(x).view(B, T, self.n_heads, hd)\n",
        ),
        (
            "        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv_heads, hd))  # une tête à la fois\n",
            "        k = self.k_proj(x).view(B, T, self.n_kv_heads, hd)\n",
        ),
    ],
    "QK-norm sur q seulement": [
        (
            "        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv_heads, hd))  # une tête à la fois\n",
            "        k = self.k_proj(x).view(B, T, self.n_kv_heads, hd)\n",
        ),
    ],
    "QK-norm sur toute la largeur, pas tête par tête": [
        (
            "        q = self.q_norm(self.q_proj(x).view(B, T, self.n_heads, hd))  # norme sur le dernier axe :\n",
            "        q = self.q_proj(x); q = (q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6)).view(B, T, self.n_heads, hd) * self.q_norm.weight\n",
        ),
    ],
    "k normé avec le gain de q": [
        (
            "        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv_heads, hd))  # une tête à la fois\n",
            "        k = self.q_norm(self.k_proj(x).view(B, T, self.n_kv_heads, hd))  # une tête à la fois\n",
        ),
    ],
    "eps de QK-norm à 1e-5 (défaut de RMSNorm)": [
        ("        self.q_norm = RMSNorm(hd, cfg.rms_eps)\n", "        self.q_norm = RMSNorm(hd)\n"),
    ],
    "head_dim déduit de d_model / n_heads": [
        (
            "self.n_heads, self.n_kv_heads, self.head_dim = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim",
            "self.n_heads, self.n_kv_heads, self.head_dim = cfg.n_heads, cfg.n_kv_heads, cfg.d_model // cfg.n_heads",
        ),
        (
            "        hd = cfg.head_dim\n        self.q_proj",
            "        hd = cfg.d_model // cfg.n_heads\n        self.q_proj",
        ),
    ],
    "échelle 1/sqrt(n_heads·head_dim)": [
        (
            "/ math.sqrt(self.head_dim)  # (B, h, T, S)",
            "/ math.sqrt(self.n_heads * self.head_dim)  # (B, h, T, S)",
        ),
    ],
    "masque causal qui ignore le cache": [
        ("tril(diagonal=S - T)", "tril(diagonal=0)"),
    ],
    "positions qui repartent de 0 avec le cache": [
        (
            "positions = torch.arange(past, past + T, device=idx.device)",
            "positions = torch.arange(0, T, device=idx.device)",
        ),
    ],
    "tête non liée malgré la config": [
        (
            "        if cfg.tie_embeddings:\n            self.lm_head.weight",
            "        if False:\n            self.lm_head.weight",
        ),
    ],
    "theta par défaut 1e4": [
        ("rope_theta: float = 1_000_000.0", "rope_theta: float = 10_000.0"),
    ],
    "count_params sans q_norm ni k_norm": [
        ("    attn += 2 * hd  #", "    attn += 0 * hd  #"),
    ],
    "count_params : un gain par tête": [
        ("    attn += 2 * hd  #", "    attn += (cfg.n_heads + cfg.n_kv_heads) * hd  #"),
    ],
    "config_from_hf : head_dim ignoré": [
        (
            'head_dim=d.get("head_dim") or d["hidden_size"] // n_heads',
            'head_dim=d["hidden_size"] // n_heads',
        ),
    ],
    "config_from_hf : biais d'attention acceptés": [
        ('    if d.get("attention_bias", False):\n', "    if False:\n"),
    ],
    "config_from_hf : theta de rope_parameters ignoré": [
        (
            'theta = d.get("rope_theta", rope.get("rope_theta", 10000.0))',
            'theta = d.get("rope_theta", 10000.0)',
        ),
    ],
    "convert_hf : lie sans vérifier lm_head": [
        ("if stored is not None and not torch.equal(", "if False and not torch.equal("),
    ],
    "chargement : formes non vérifiées": [
        ("        if tuple(t.shape) != tuple(target[k].shape):\n", "        if False:\n"),
    ],
    "gabarit : <think> vide même en réflexion permise": [
        ("        if not enable_thinking:\n", "        if True:\n"),
    ],
    "gabarit : <think> vide au mauvais réglage": [
        ("        if not enable_thinking:\n", "        if enable_thinking:\n"),
    ],
    "gabarit : raisonnement des tours passés gardé": [
        ('        if role == "assistant" and "</think>" in content:\n', "        if False:\n"),
    ],
    "gabarit : lstrip oublié après </think>": [
        ('content.split("</think>")[-1].lstrip("\\n")', 'content.split("</think>")[-1]'),
    ],
    "gabarit : pas de saut de ligne après <|im_end|>": [
        (
            'parts.append(f"{IM_START}{role}\\n{content}{IM_END}\\n")',
            'parts.append(f"{IM_START}{role}\\n{content}{IM_END}")',
        ),
    ],
    "gabarit : fin par l'assistant acceptée": [
        ('    if messages[-1]["role"] != "user":\n', "    if False:\n"),
    ],
    "chat : sans arrêt à <|im_end|>": [
        ("use_cache=True, eos_id=tok.token_to_id(IM_END))", "use_cache=True, eos_id=None)"),
    ],
    "chat : réflexion permise par défaut": [
        (
            '    enable_thinking: bool = False,\n) -> str:\n    """Réponse gloutonne',
            '    enable_thinking: bool = True,\n) -> str:\n    """Réponse gloutonne',
        ),
    ],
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
                    "tests/test_s3_2_qwen3.py",
                ],
                cwd=ROOT,
                env=dict(os.environ, IMPL=str(path)),
                capture_output=True,
                text=True,
            )
            bilan = r.stdout.strip().splitlines()[-1]
            tue = r.returncode != 0
            survivants += not tue
            print(f"{'tué    ' if tue else 'SURVIT '} {nom:48s} {bilan}")
            tests = [
                ln.split("::")[1].split(" ")[0]
                for ln in r.stdout.splitlines()
                if ln.startswith("FAILED ")
            ]
            print(f"        tué par : {', '.join(tests) or '-'}")
    print(f"{len(MUTANTS) - survivants}/{len(MUTANTS)} mutants tués")
    return 1 if survivants else 0


if __name__ == "__main__":
    sys.exit(main())
