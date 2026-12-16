"""Tests de mutation de S3-3 : chaque version fausse du module doit faire échouer la suite.

    uv run python scripts/mutants_s3_3.py

Crée chaque mutant dans un dossier temporaire, lance tests/test_s3_3_deepseek.py dessus (IMPL=...),
et affiche le bilan pytest et les tests qui le tuent. Code de retour 1 si un mutant passe toute la suite.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "s3" / "s3_3_deepseek.py"
MUTANTS = {
    "RoPE par moitiés au lieu de paires voisines": (
        "    if interleave:\n        return apply_rope_pairs(x, cos, sin)\n",
        "    if not interleave:\n        return apply_rope_pairs(x, cos, sin)\n",
    ),
    "paires tournées dans l'autre sens": (
        "[x0 * cos - x1 * sin, x1 * cos + x0 * sin]",
        "[x0 * cos + x1 * sin, x1 * cos - x0 * sin]",
    ),
    "RoPE oublié sur q": (
        "        q_rot = rope(q_rot, cos, sin, cfg.rope_interleave)\n",
        "",
    ),
    "q compressé sans sa RMSNorm": (
        "            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))\n",
        "            q = self.q_b_proj(self.q_a_proj(x))\n",
    ),
    "latent kv non normé": (
        "        c_kv = self.kv_a_layernorm(c_kv)  # le latent est normé, la clé RoPE ne l'est pas\n",
        "",
    ),
    "échelle 1/sqrt(nope) au lieu de 1/sqrt(nope + rope)": (
        "        self.scale = cfg.qk_head_dim**-0.5\n",
        "        self.scale = cfg.qk_nope_head_dim**-0.5\n",
    ),
    "absorption : W_UK pris dans les lignes de v": (
        'q_lat = torch.einsum("bhtd,hdc->bhtc", q_nope, w[:, :nope])',
        'q_lat = torch.einsum("bhtd,hdc->bhtc", q_nope, w[:, -nope:])',
    ),
    "absorption : partie RoPE des scores oubliée": (
        '            scores = scores + torch.einsum("bhtr,bsr->bhts", q_rot, k_rot)\n',
        "",
    ),
    "absorption : W_UV pris dans les lignes de k": (
        'out = torch.einsum("bhtc,hdc->bhtd", o_lat, w[:, nope:])',
        'out = torch.einsum("bhtc,hdc->bhtd", o_lat, w[:, :v])',
    ),
    "masque causal qui ignore le cache": (
        ".triu(past + 1)",
        ".triu(1)",
    ),
    "cache qui ne garde que le dernier jeton": (
        "            self.layers[layer] = (torch.cat([pc, c_kv], dim=1), torch.cat([pk, k_rot], dim=1))\n",
        "            self.layers[layer] = (c_kv, k_rot)\n",
    ),
    "positions qui repartent de 0 avec le cache": (
        "        past = cache.length if cache is not None else 0\n",
        "        past = 0\n",
    ),
    "routeur softmax au lieu de sigmoïde": (
        "    scores = logits.float().sigmoid()\n",
        "    scores = logits.float().softmax(-1)\n",
    ),
    "biais compté dans les poids": (
        "    w = scores.gather(1, idx)\n",
        "    w = (scores + bias.float()).gather(1, idx)\n",
    ),
    "aucune limite de groupes": (
        '    choice = choice.masked_fill(~mask, float("-inf"))  # -inf, pas 0 : un score biaisé peut être < 0\n',
        "    choice = choice\n",
    ),
    "groupes écartés masqués par 0": (
        'choice.masked_fill(~mask, float("-inf"))',
        "choice.masked_fill(~mask, 0.0)",
    ),
    "score de groupe = maximum du groupe": (
        ".topk(min(2, per), dim=-1).values.sum(-1)",
        ".max(dim=-1).values",
    ),
    "score de groupe = somme de tout le groupe": (
        ".topk(min(2, per), dim=-1).values.sum(-1)",
        ".sum(-1)",
    ),
    "poids non renormalisés": (
        "    if norm_topk_prob:\n",
        "    if False:\n",
    ),
    "facteur 2,5 oublié": (
        "    return w * scaling, idx\n",
        "    return w, idx\n",
    ),
    "expert partagé oublié": (
        "        y = y + self.shared_experts(flat)  # l'expert partagé voit tous les jetons\n",
        "",
    ),
    "poids de routage ignorés (somme simple)": (
        "* w[tok, slot, None].to(flat.dtype)",
        "* 1.0",
    ),
    "toujours le même expert": (
        "self.experts[e](flat[tok])",
        "self.experts[0](flat[tok])",
    ),
    "premiers blocs en MoE aussi": (
        "if layer < cfg.first_k_dense else MoE(cfg)",
        "if layer < 0 else MoE(cfg)",
    ),
    "biais : signe inversé": (
        "    direction = torch.sign(load.sum() - load * E)\n",
        "    direction = torch.sign(load * E - load.sum())\n",
    ),
    "biais : pas proportionnel à l'écart au lieu du signe": (
        "    return bias + direction.to(bias.dtype) * gamma\n",
        "    return bias + (load.sum() / E - load).to(bias.dtype) * gamma\n",
    ),
    "perte : f sans le facteur E / (K·T)": (
        "        f = count * E / (top_k * T)\n",
        "        f = count\n",
    ),
    "perte : s au lieu de s' normalisé": (
        "    sn = scores / (scores.sum(-1, keepdim=True) + 1e-20)\n",
        "    sn = scores\n",
    ),
    "perte : calculée sur tout le lot, pas par séquence": [
        ("    P = sn.mean(dim=1)\n", "    P = sn.mean(dim=(0, 1)).expand(B, E)\n"),
        (
            "        f = count * E / (top_k * T)\n",
            "        f = (count.sum(0) * E / (top_k * T * B)).expand(B, E)\n",
        ),
    ],
    "count_params : routeur oublié": (
        " + cfg.n_routed_experts * C\n",
        "\n",
    ),
    "active_params : expert partagé compté comme inutilisé": (
        "    unused = n_moe * (cfg.n_routed_experts - cfg.top_k) * 3",
        "    unused = n_moe * (cfg.n_routed_experts - cfg.top_k + cfg.n_shared_experts) * 3",
    ),
    "config_from_hf : valeurs par défaut au lieu du fichier": (
        '    return DeepSeekV3Config(\n        vocab_size=d["vocab_size"],',
        '    return DeepSeekV3Config(context_length=d["max_position_embeddings"], q_lora_rank=d.get("q_lora_rank"))\n    return DeepSeekV3Config(\n        vocab_size=d["vocab_size"],',
    ),
    "config_from_hf : yarn accepté sans le dire": (
        '    if kind != "default" and not ignore_rope_scaling:\n',
        "    if False:\n",
    ),
    "convert_hf : porte et « up » inversés": [
        (
            'out[f"{pre}{e}.gate_proj.weight"] = t[e, :half]',
            'out[f"{pre}{e}.gate_proj.weight"] = t[e, half:]',
        ),
        (
            'out[f"{pre}{e}.up_proj.weight"] = t[e, half:]',
            'out[f"{pre}{e}.up_proj.weight"] = t[e, :half]',
        ),
    ],
    "chargement : biais de routage non chargés": (
        "    target = model.state_dict()  # paramètres ET tampons (biais de correction du routeur)\n",
        "    target = {k: v for k, v in model.state_dict().items() if 'bias' not in k}\n    sd = {k: v for k, v in sd.items() if 'bias' not in k}\n",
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
                    "tests/test_s3_3_deepseek.py",
                ],
                cwd=ROOT,
                env=dict(os.environ, IMPL=str(path)),
                capture_output=True,
                text=True,
            )
            bilan = r.stdout.strip().splitlines()[-1]
            tue = r.returncode != 0
            survivants += not tue
            print(f"{'tué    ' if tue else 'SURVIT '} {nom:52s} {bilan}")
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
