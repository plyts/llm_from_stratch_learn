"""Tests de mutation de S3-1 : chaque version fausse du module doit faire échouer la suite.

    uv run python scripts/mutants_s3_1.py

Crée chaque mutant dans un dossier temporaire, lance tests/test_s3_1_llama.py dessus (IMPL=...),
et affiche le bilan pytest et les tests qui le tuent. Code de retour 1 si un mutant passe toute la suite.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "s3" / "s3_1_llama.py"
MUTANTS = {
    "RMSNorm qui retire la moyenne (LayerNorm)": (
        "        x32 = x.float()\n",
        "        x32 = x.float()\n        x32 = x32 - x32.mean(-1, keepdim=True)\n",
    ),
    "RMSNorm : somme au lieu de moyenne": ("x32.pow(2).mean(-1", "x32.pow(2).sum(-1"),
    "RMSNorm calculée en bfloat16": ("        x32 = x.float()\n", "        x32 = x\n"),
    "RoPE : exposant i/d au lieu de 2i/d": (
        "torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim",
        "torch.arange(0, head_dim // 2, dtype=torch.int64).float() / head_dim",
    ),
    "RoPE : paires entrelacées (0,1), (2,3)…": (
        "return torch.cat([-x[..., half:], x[..., :half]], dim=-1)",
        "return torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).flatten(-2)",
    ),
    "RoPE : rotation dans le mauvais sens": (
        "return torch.cat([-x[..., half:], x[..., :half]], dim=-1)",
        "return torch.cat([x[..., half:], -x[..., :half]], dim=-1)",
    ),
    "RoPE appliquée aussi à v": (
        "q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)  # v ne tourne pas",
        "q, k, v = apply_rope(q, cos, sin), apply_rope(k, cos, sin), apply_rope(v, cos, sin)",
    ),
    "positions qui repartent de 0 avec le cache": (
        "positions = torch.arange(past, past + T, device=idx.device)",
        "positions = torch.arange(0, T, device=idx.device)",
    ),
    "llama3 : basses fréquences non divisées": (
        "torch.where(wavelen > n_orig / low, inv_freq / factor, inv_freq)",
        "torch.where(wavelen > n_orig / low, inv_freq, inv_freq)",
    ),
    "llama3 : mélange inversé": (
        "mixed = (1 - smooth) * scaled / factor + smooth * scaled",
        "mixed = smooth * scaled / factor + (1 - smooth) * scaled",
    ),
    "SwiGLU : silu sur up au lieu de gate": (
        "F.silu(self.gate_proj(x)) * self.up_proj(x)",
        "self.gate_proj(x) * F.silu(self.up_proj(x))",
    ),
    "SwiGLU avec GELU": ("F.silu(self.gate_proj(x))", "F.gelu(self.gate_proj(x))"),
    "repeat_kv qui répète en bloc (tile)": (
        "x[:, :, None].expand(B, n_kv, n_rep, T, d)",
        "x[:, None].expand(B, n_rep, n_kv, T, d)",
    ),
    "échelle 1/sqrt(d_model) au lieu de 1/sqrt(head_dim)": (
        "scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)",
        "scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.n_heads * hd)",
    ),
    "masque causal sans décalage du cache": (
        ".tril(diagonal=S - T)",
        ".tril()",
    ),
    "softmax sur le mauvais axe": (
        "torch.softmax(scores.float(), dim=-1)",
        "torch.softmax(scores.float(), dim=-2)",
    ),
    "cache qui écrase au lieu d'ajouter": (
        "self.layers[layer] = (torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2))",
        "self.layers[layer] = (k, v)",
    ),
    "génération avec cache qui renvoie toute la suite": (
        "        step_in = nxt\n",
        "        step_in = out\n",
    ),
    "RMSNorm finale oubliée": ("return self.lm_head(self.norm(x))", "return self.lm_head(x)"),
    "count_params compte la tête liée deux fois": (
        "head = 0 if cfg.tie_embeddings else cfg.vocab_size * C",
        "head = cfg.vocab_size * C",
    ),
    "taille du cache avec n_heads": ("cfg.n_kv_heads * T", "cfg.n_heads * T"),
    "num_key_value_heads absent -> 1 (MQA)": (
        'or d["num_attention_heads"],',
        "or 1,",
    ),
    "tête liée non reconstruite": (
        'out["lm_head.weight"] = out["embed_tokens.weight"]',
        "pass",
    ),
    "formes non vérifiées avant la copie": (
        '            raise ValueError(\n                f"{k} : forme',
        '            if False:\n                print(f"{k} : forme',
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
                    "tests/test_s3_1_llama.py",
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
