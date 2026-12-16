"""Tests de mutation de S3-6 : chaque version fausse du module doit faire échouer la suite.

    uv run python scripts/mutants_s3_6.py

Crée chaque mutant dans un dossier temporaire, lance tests/test_s3_6_gpt_oss.py dessus (IMPL=...),
et affiche le bilan pytest et les tests qui le tuent. Code de retour 1 si un mutant passe toute la
suite. Les tests « poids » (blocs 0 et 1 de gpt-oss-20b) sont lancés aussi s'ils sont présents :
compter environ une minute par mutant (CPU).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "s3" / "s3_6_gpt_oss.py"
MUTANTS = {
    # 4.1 attention à puits
    "puits ignoré : softmax ordinaire": (
        "        weights = sink_softmax(scores, self.sinks).to(v.dtype)\n",
        "        weights = torch.softmax(scores.float(), dim=-1).to(v.dtype)\n",
    ),
    "un seul puits pour toutes les têtes": (
        "    col = sinks.to(scores.dtype).view(1, -1, 1, 1)",
        "    col = sinks[:1].to(scores.dtype).view(1, 1, 1, 1)",
    ),
    "q_proj sans biais": (
        "        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * hd, bias=bias)\n",
        "        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * hd, bias=False)\n",
    ),
    "échelle 1/head_dim au lieu de 1/√head_dim": (
        "        self.scaling = hd**-0.5\n",
        "        self.scaling = hd**-1.0\n",
    ),
    # 4.2 alternance fenêtre / globale
    "globale en premier": (
        "    return tuple(SLIDING if i % 2 == 0 else FULL for i in range(n_layers))\n",
        "    return tuple(FULL if i % 2 == 0 else SLIDING for i in range(n_layers))\n",
    ),
    "fenêtre sur toutes les couches": (
        "        self.window = cfg.sliding_window if cfg.layer_types[layer_idx] == SLIDING else None\n",
        "        self.window = cfg.sliding_window\n",
    ),
    "fenêtre de W + 1 jetons": (
        "        self.window = cfg.sliding_window if cfg.layer_types[layer_idx] == SLIDING else None\n",
        "        self.window = cfg.sliding_window + 1 if cfg.layer_types[layer_idx] == SLIDING else None\n",
    ),
    "positions qui repartent de 0 à chaque morceau": (
        "        past = cache.length if cache is not None else 0\n",
        "        past = 0\n",
    ),
    # 4.3 YaRN
    "facteur d'attention oublié": (
        "    return cos * af, sin * af\n",
        "    return cos, sin\n",
    ),
    "facteur d'attention sur cos seulement": (
        "    return cos * af, sin * af\n",
        "    return cos * af, sin\n",
    ),
    "rampe inversée": (
        "    keep = 1 - ramp  #",
        "    keep = ramp  #",
    ),
    "troncature ignorée": (
        "    if truncate:\n",
        "    if False:\n",
    ),
    "basses fréquences non divisées": (
        "    inv_inter = 1.0 / (factor * pos_freqs)  #",
        "    inv_inter = 1.0 / pos_freqs  #",
    ),
    "facteur d'attention ln(facteur) + 1 (sans 0,1)": (
        "0.1 * math.log(factor) + 1.0\n",
        "math.log(factor) + 1.0\n",
    ),
    "beta_fast et beta_slow échangés": (
        "    low, high = correction_dim(beta_fast), correction_dim(beta_slow)\n",
        "    low, high = correction_dim(beta_slow), correction_dim(beta_fast)\n",
    ),
    # 4.4 routeur top-k
    "softmax sur tous les experts, k gardés sans renormaliser": (
        "        return logits, top.softmax(dim=-1), idx\n",
        "        return logits, logits.softmax(dim=-1).gather(-1, idx), idx\n",
    ),
    "biais du routeur ignoré": (
        "        logits = F.linear(x, self.weight, self.bias)\n",
        "        logits = F.linear(x, self.weight)\n",
    ),
    "perte : dernière couche seulement": (
        "    logits = torch.cat([t.float() for t in router_logits], dim=0)\n",
        "    logits = router_logits[-1].float()\n",
    ),
    "perte sans le facteur E": (
        "    return n_experts * (f * probs.mean(dim=0)).sum()\n",
        "    return (f * probs.mean(dim=0)).sum()\n",
    ),
    "perte : f divisé par k (somme 1)": (
        "/ logits.shape[0]\n",
        "/ (logits.shape[0] * top_k)\n",
    ),
    # 4.5 experts : SwiGLU borné
    "porte et up en deux moitiés (pas entrelacées)": (
        "    g, u = gate_up[..., 0::2], gate_up[..., 1::2]\n",
        "    g, u = gate_up.chunk(2, dim=-1)\n",
    ),
    "sans le + 1": (
        "    return (u + 1) * (g * torch.sigmoid(alpha * g))\n",
        "    return u * (g * torch.sigmoid(alpha * g))\n",
    ),
    "porte bornée des deux côtés": (
        "    g = g.clamp(max=limit)\n",
        "    g = g.clamp(min=-limit, max=limit)\n",
    ),
    "alpha oublié (SiLU)": (
        "    return (u + 1) * (g * torch.sigmoid(alpha * g))\n",
        "    return (u + 1) * (g * torch.sigmoid(g))\n",
    ),
    "poids du routeur oubliés": (
        "(y * w[tok, slot, None]).to(x.dtype)",
        "y.to(x.dtype)",
    ),
    "biais de down_proj oublié": (
        "            y = y + self.down_proj_bias[e]\n",
        "            y = y + 0\n",
    ),
    # 4.6 MXFP4
    "quartet haut d'abord": [
        (
            "        sub[:, 0::2] = lut[(blk & 0x0F).long()]\n",
            "        sub[:, 0::2] = lut[(blk >> 4).long()]\n",
        ),
        (
            "        sub[:, 1::2] = lut[(blk >> 4).long()]\n",
            "        sub[:, 1::2] = lut[(blk & 0x0F).long()]\n",
        ),
    ],
    "exposant décalé de 128 au lieu de 127": (
        "    exps = scales.reshape(-1, 1).to(torch.int32) - 127\n",
        "    exps = scales.reshape(-1, 1).to(torch.int32) - 128\n",
    ),
    "encodage : arrondi vers zéro": (
        "    code = torch.bucketize(s.abs(), mids)",
        "    code = torch.bucketize(s.abs(), torch.tensor(FP4_VALUES[1:8]), right=True)",
    ),
    "encodage : exposant trop grand d'un cran": (
        "    e = torch.where(mant <= 0.75, ex - 3, ex - 2)\n",
        "    e = torch.where(mant <= 0.75, ex - 2, ex - 1)\n",
    ),
    "octets du fichier sans les exposants": (
        "    packed = matrices // 2 + matrices // 32  #",
        "    packed = matrices // 2  #",
    ),
    "convert_hf : experts non transposés": (
        "            out[k] = mxfp4_decode(*src).transpose(1, 2)\n",
        "            out[k] = mxfp4_decode(*src)\n",
    ),
    "chargement : experts remis en forme sans transposer": (
        "                params[k][e].copy_(mxfp4_decode(blocks[e], scales[e]).T)\n",
        "                params[k][e].copy_(mxfp4_decode(blocks[e], scales[e]).reshape("
        "params[k][e].shape))\n",
    ),
    # 4.7 le modèle complet
    "norme finale oubliée": (
        "        return self.norm(x), router_logits\n",
        "        return x, router_logits\n",
    ),
    "pas de résiduelle autour du MoE": (
        "        return x + out, router_logits\n",
        "        return out, router_logits\n",
    ),
    "config_from_hf : YaRN ignoré": (
        "        scaling = {\n",
        "        scaling = None and {\n",
    ),
    "count_params : biais de o_proj oublié": (
        "b * (h * hd + 2 * kv * hd + C)",
        "b * (h * hd + 2 * kv * hd)",
    ),
    "chargement : formes non vérifiées avant la copie": (
        "        if tuple(shape) != tuple(params[k].shape):\n",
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
                    "tests/test_s3_6_gpt_oss.py",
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
