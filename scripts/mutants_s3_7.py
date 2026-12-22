"""Tests de mutation de S3-7 : chaque version fausse du module doit faire échouer la suite.

    uv run python scripts/mutants_s3_6.py

Crée chaque mutant dans un dossier temporaire, lance tests/test_s3_7_glm_kimi.py dessus (IMPL=...),
et affiche le bilan pytest et les tests qui le tuent. Code de retour 1 si un mutant passe toute la
suite. Les tests « poids » (vrais blocs de GLM-4.5-Air et de Kimi K2) sont lancés aussi s'ils sont
présents : compter environ 30 secondes par mutant (CPU).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "s3" / "s3_7_glm_kimi.py"
MUTANTS = {
    # 4.1 configurations comme des diffs
    "config_diff : clés absentes d'un côté oubliées": (
        "    keys = sorted(set(a) | set(b))\n",
        "    keys = sorted(set(a) & set(b))\n",
    ),
    "glm_config_from_hf : tête liée acceptée": (
        '    if d.get("tie_word_embeddings", False):\n',
        '    if False and d.get("tie_word_embeddings", False):\n',
    ),
    "glm_config_from_hf : YaRN accepté": (
        '    if kind != "default":\n        raise ValueError(f"mise à l\'échelle RoPE « {kind} » non implémentée pour GLM")\n',
        '    if False:\n        raise ValueError(f"mise à l\'échelle RoPE « {kind} » non implémentée pour GLM")\n',
    ),
    "glm_config_from_hf : MTP ignorée": (
        '        n_mtp_layers=d.get("num_nextn_predict_layers", 0),\n',
        "        n_mtp_layers=0,\n",
    ),
    "comptes : biais q k v oubliés": (
        "        n += c.n_heads * hd + 2 * c.n_kv_heads * hd  # biais q, k, v\n",
        "        n += 0  # biais q, k, v\n",
    ),
    "comptes : une norme QK au lieu de deux": (
        "        n += 2 * hd  # une norme q",
        "        n += hd  # une norme q",
    ),
    "comptes : routeur oublié": (
        "shared + c.n_routed_experts * c.d_model  # + routeur",
        "shared  # + routeur",
    ),
    "fichier GLM : biais de correction oubliés": (
        "    return glm_count_params(c) + E * n_moe + c.n_mtp_layers * mtp\n",
        "    return glm_count_params(c) + c.n_mtp_layers * mtp\n",
    ),
    "fichier GLM : MTP sans eh_proj": (
        "    mtp += V * C + V * C + 2 * C * C + 3 * C\n",
        "    mtp += V * C + V * C + 3 * C\n",
    ),
    "actifs : experts partagés retirés aussi": (
        "    unused = n_moe * (c.n_routed_experts - c.top_k) * 3",
        "    unused = n_moe * (c.n_routed_experts - c.top_k + 1) * 3",
    ),
    "octets FP8 : échelles non comptées": (
        "        return rows * cols + math.ceil(rows / 128) * math.ceil(cols / 128) * 4\n",
        "        return rows * cols\n",
    ),
    "octets FP8 : biais de correction en bfloat16": (
        "+ 2 * E * C + 4 * E\n",
        "+ 2 * E * C + 2 * E\n",
    ),
    "kimi_config_from_hf : YaRN perdu": (
        '    scaling = None if kind == "default" else {"rope_type": "yarn", **rp}\n',
        "    scaling = None\n",
    ),
    # 4.2 RoPE partiel
    "fréquences sur head_dim au lieu de rotary_dim": (
        "    return rope_inv_freq(c.rotary_dim, c.rope_theta)\n",
        "    return rope_inv_freq(c.head_dim, c.rope_theta)[: c.rotary_dim // 2]\n",
    ),
    "RoPE partiel : la fin tourne aussi": (
        "    return torch.cat([apply_rope(x[..., :rd], cos, sin), x[..., rd:]], dim=-1)\n",
        "    return apply_rope(x, torch.cat([cos, cos], -1), torch.cat([sin, sin], -1))\n",
    ),
    "RoPE partiel : tourne la FIN de la tête": (
        "    return torch.cat([apply_rope(x[..., :rd], cos, sin), x[..., rd:]], dim=-1)\n",
        "    return torch.cat([x[..., :-rd], apply_rope(x[..., -rd:], cos, sin)], dim=-1)\n",
    ),
    # 4.3 attention GLM
    "k_proj sans biais": (
        "        self.k_proj = nn.Linear(c.d_model, c.n_kv_heads * hd, bias=b)\n",
        "        self.k_proj = nn.Linear(c.d_model, c.n_kv_heads * hd, bias=False)\n",
    ),
    "o_proj avec biais": (
        "        self.o_proj = nn.Linear(c.n_heads * hd, c.d_model, bias=False)\n",
        "        self.o_proj = nn.Linear(c.n_heads * hd, c.d_model, bias=b)\n",
    ),
    "QK-norm APRÈS RoPE": (
        "        if c.use_qk_norm:\n            q, k = self.q_norm(q), self.k_norm(k)\n"
        "        q, k = q.transpose(1, 2), k.transpose(1, 2)\n"
        "        return apply_partial_rope(q, cos, sin), apply_partial_rope(k, cos, sin), v\n",
        "        q, k = q.transpose(1, 2), k.transpose(1, 2)\n"
        "        q, k = apply_partial_rope(q, cos, sin), apply_partial_rope(k, cos, sin)\n"
        "        if c.use_qk_norm:\n            q, k = self.q_norm(q), self.k_norm(k)\n"
        "        return q, k, v\n",
    ),
    "norme q appliquée à k": (
        "            q, k = self.q_norm(q), self.k_norm(k)\n",
        "            q, k = self.q_norm(q), self.q_norm(k)\n",
    ),
    "échelle 1/head_dim": (
        "        self.scale = hd**-0.5  # multiplié",
        "        self.scale = hd**-1.0  # multiplié",
    ),
    "masque décalé d'un cran (voit le jeton suivant)": (
        ".triu(S - T + 1)\n",
        ".triu(S - T + 2)\n",
    ),
    "têtes kv lues dans le mauvais ordre": (
        "        k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)\n",
        "        k, v = k.repeat(1, n_rep, 1, 1), v.repeat(1, n_rep, 1, 1)\n",
    ),
    # 4.4 routeur à un groupe
    "routeur : poids pris AVEC le biais": (
        "    idx = (scores + bias.float()).topk(top_k, dim=-1).indices\n    w = scores.gather(1, idx)\n",
        "    idx = (scores + bias.float()).topk(top_k, dim=-1).indices\n"
        "    w = (scores + bias.float()).gather(1, idx)\n",
    ),
    "routeur : choix SANS le biais": (
        "    idx = (scores + bias.float()).topk(top_k, dim=-1).indices\n",
        "    idx = scores.topk(top_k, dim=-1).indices\n",
    ),
    "routeur : softmax au lieu de sigmoïde": (
        "    scores = logits.float().sigmoid()\n    idx = (scores",
        "    scores = logits.float().softmax(-1)\n    idx = (scores",
    ),
    "routeur : échelle oubliée": (
        "    return w * scaling, idx\n",
        "    return w, idx\n",
    ),
    "routeur : normalisation toujours faite": (
        "    if norm_topk_prob:\n        w = w / (w.sum(-1, keepdim=True) + 1e-20)\n    return w * scaling",
        "    w = w / (w.sum(-1, keepdim=True) + 1e-20)\n    return w * scaling",
    ),
    "Router : groupes ignorés quand n_group > 1": (
        "        if c.n_group == 1:\n",
        "        if True:\n",
    ),
    "usage : moyenne sur les experts utilisés seulement": (
        "    mean = load.sum().item() / n_experts\n",
        "    mean = load.sum().item() / int((load > 0).sum())\n",
    ),
    # 4.5 YaRN de MLA
    "mscale : log10 au lieu de ln": (
        "    return 0.1 * mscale * math.log(scale) + 1.0\n",
        "    return 0.1 * mscale * math.log10(scale) + 1.0\n",
    ),
    "YaRN : floor et ceil inversés": (
        "    low = max(math.floor(turns_to_dim(beta_fast)), 0)\n"
        "    high = min(math.ceil(turns_to_dim(beta_slow)), dim - 1)\n",
        "    low = max(math.ceil(turns_to_dim(beta_fast)), 0)\n"
        "    high = min(math.floor(turns_to_dim(beta_slow)), dim - 1)\n",
    ),
    "YaRN : gardées et divisées échangées": (
        "    inv = divided * (1 - keep_part) + keep * keep_part\n",
        "    inv = keep * (1 - keep_part) + divided * keep_part\n",
    ),
    "YaRN : échelle × mscale (pas au carré)": (
        "        scale = scale * ms * ms\n",
        "        scale = scale * ms\n",
    ),
    "YaRN : échelle sur head v au lieu de qk": (
        "    scale = c.qk_head_dim**-0.5\n",
        "    scale = c.v_head_dim**-0.5\n",
    ),
    "Kimi : facteur de cos et sin oublié": (
        "        cos, sin = (cos * af).to(x.dtype), (sin * af).to(x.dtype)\n",
        "        cos, sin = cos.to(x.dtype), sin.to(x.dtype)\n",
    ),
    "Kimi : échelle non posée sur les blocs": (
        "        for b in self.layers:\n            b.self_attn.scale = scale\n",
        "        for b in self.layers[:1]:\n            b.self_attn.scale = scale\n",
    ),
    # 4.6 FP8
    "e4m3 : biais d'exposant 8": (
        "    return sign * (1 + man / 8) * 2.0 ** (exp - 7)\n",
        "    return sign * (1 + man / 8) * 2.0 ** (exp - 8)\n",
    ),
    "e4m3 : sous-normaux comme normaux": (
        "    if exp == 0:\n        return sign * (man / 8) * 2.0**-6\n",
        "    if exp == 0 and man == 0:\n        return sign * 0.0\n",
    ),
    "e4m3 : 0x7E pris pour NaN (pas de format fn)": (
        "    if exp == 0xF and man == 0x7:\n",
        "    if exp == 0xF and man >= 0x6:\n",
    ),
    "déquantification : échelle divisée": (
        "    return w.float() * _expand_scales(s.float(), rows, cols)\n",
        "    return w.float() / _expand_scales(s.float(), rows, cols)\n",
    ),
    "déquantification : blocs transposés": (
        "    return s.repeat_interleave(FP8_BLOCK, 0)[:rows].repeat_interleave(FP8_BLOCK, 1)[:, :cols]\n",
        "    return s.T.repeat_interleave(FP8_BLOCK, 0)[:rows].repeat_interleave(FP8_BLOCK, 1)[:, :cols]\n",
    ),
    "quantification : échelle sur 240 (format e4m3fnuz)": (
        "E4M3_MAX = 448.0",
        "E4M3_MAX = 240.0",
    ),
    "quantification : max d'un bloc sans valeur absolue": (
        "    pad[:rows, :cols] = w.abs()\n",
        "    pad[:rows, :cols] = w\n",
    ),
    "conversion : échelle manquante tolérée": (
        '            out[name] = fp8_dequant(t, sd[name + "_scale_inv"])\n',
        '            out[name] = fp8_dequant(t, sd.get(name + "_scale_inv", torch.ones(1, 1)))\n',
    ),
    # 4.7 le modèle GLM
    "GLM : tous les blocs denses": (
        "        self.mlp = SwiGLU(c.d_model, c.d_ff) if layer < c.first_k_dense else MoE(c)\n",
        "        self.mlp = SwiGLU(c.d_model, c.d_ff)\n",
    ),
    "GLM : norme finale oubliée": (
        "        return self.norm(x) if final_norm else x\n\n    def forward(self, idx: torch.Tensor, cache: KVCache",
        "        return x\n\n    def forward(self, idx: torch.Tensor, cache: KVCache",
    ),
    "GLM : positions qui ne suivent pas le cache": (
        "        positions = torch.arange(past, past + T, device=idx.device)\n",
        "        positions = torch.arange(0, T, device=idx.device)\n",
    ),
    "chargement : couches MTP gardées": (
        "    kept = {k: v for k, v in sd.items() if not k.startswith(mtp)} if mtp else dict(sd)\n",
        "    kept = dict(sd)\n",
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
                    "tests/test_s3_7_glm_kimi.py",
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
