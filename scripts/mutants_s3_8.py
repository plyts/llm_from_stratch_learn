"""Tests de mutation de S3-8 : chaque version fausse du module doit faire échouer la suite.

    uv run python scripts/mutants_s3_8.py

Crée chaque mutant dans un dossier temporaire, lance tests/test_s3_8_hybride.py dessus (IMPL=...),
et affiche le bilan pytest et les tests qui le tuent. Code de retour 1 si un mutant passe toute la
suite. Les tests « poids » (Qwen3.5-0.8B, en-têtes de Qwen3-Next-80B) sont lancés aussi s'ils sont
présents : compter environ 45 secondes par mutant (CPU).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "s3" / "s3_8_hybride.py"
MUTANTS = {
    # 4.1 configuration hybride
    "types de couches : l'attention en premier de chaque groupe": (
        "    return tuple(FULL if (i + 1) % interval == 0 else LINEAR for i in range(n_layers))\n",
        "    return tuple(FULL if i % interval == 0 else LINEAR for i in range(n_layers))\n",
    ),
    "config_from_hf : attention sans porte acceptée": (
        '    if t.get("attn_output_gate", True) is False:\n',
        '    if False and t.get("attn_output_gate", True) is False:\n',
    ),
    "config_from_hf : RoPE mise à l'échelle acceptée": (
        '        if r.get("rope_type", r.get("type", "default")) != "default":\n',
        '        if False and r.get("rope_type", r.get("type", "default")) != "default":\n',
    ),
    "config_from_hf : RoPE partiel lu à 100 %": (
        '            rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0))\n',
        "            1.0\n",
    ),
    "comptes : la porte de q oubliée": (
        "    return C * 2 * q + 2 * C * kv + q * C + 2 * c.head_dim",
        "    return C * q + 2 * C * kv + q * C + 2 * c.head_dim",
    ),
    "comptes : conv sur v seulement": (
        "    return proj + c.conv_dim * c.conv_kernel + 2 * Hv",
        "    return proj + c.value_dim * c.conv_kernel + 2 * Hv",
    ),
    "comptes : porte de l'expert partagé oubliée": (
        "+ 3 * C * c.shared_d_ff + C  # routeur",
        "+ 3 * C * c.shared_d_ff  # routeur",
    ),
    "actifs : expert partagé retiré aussi": (
        "    unused = (c.n_experts - c.top_k) * 3",
        "    unused = (c.n_experts - c.top_k + 1) * 3",
    ),
    "octets du cache : état de la conv sur K entrées": (
        "    conv = n_lin * batch * (c.conv_kernel - 1) * c.conv_dim * bytes_per\n",
        "    conv = n_lin * batch * c.conv_kernel * c.conv_dim * bytes_per\n",
    ),
    "octets du cache : état compté par tête de clés": (
        "    delta = n_lin * batch * c.lin_v_heads * c.lin_k_dim",
        "    delta = n_lin * batch * c.lin_k_heads * c.lin_k_dim",
    ),
    # 4.2 normes et attention à porte
    "norme à porte : silu remplacée par sigmoïde": (
        "        return (self.weight * x32.to(dtype) * F.silu(z.float())).to(dtype)\n",
        "        return (self.weight * x32.to(dtype) * torch.sigmoid(z.float())).to(dtype)\n",
    ),
    "q et porte : toutes les q puis toutes les portes": (
        "    x = x.view(*x.shape[:-1], n_heads, 2 * head_dim)\n"
        "    return x[..., :head_dim], x[..., head_dim:]\n",
        "    q, gate = x.chunk(2, dim=-1)\n"
        "    shape = (*x.shape[:-1], n_heads, head_dim)\n"
        "    return q.reshape(shape), gate.reshape(shape)\n",
    ),
    "attention : porte oubliée": (
        "        out = out.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate.reshape(B, T, -1))\n",
        "        out = out.transpose(1, 2).reshape(B, T, -1)\n",
    ),
    "attention : QK-norm après RoPE": (
        "        q = self.q_norm(q).transpose(1, 2)  # (B, h, T, hd)\n"
        "        k = self.k_norm(self.k_proj(x).view(B, T, c.n_kv_heads, c.head_dim)).transpose(1, 2)\n",
        "        q = q.transpose(1, 2)  # (B, h, T, hd)\n"
        "        k = self.k_proj(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)\n",
    ),
    "RoPE : fréquences calculées sur head_dim": (
        "    return rope_inv_freq(c.rotary_dim, c.rope_theta)\n",
        "    return rope_inv_freq(c.head_dim, c.rope_theta)[: c.rotary_dim // 2]\n",
    ),
    # 4.3 convolution causale
    "conv : SiLU oubliée": (
        "    return F.silu(y).transpose(1, 2), full[:, full.shape[1] - (K - 1) :]\n",
        "    return y.transpose(1, 2), full[:, full.shape[1] - (K - 1) :]\n",
    ),
    "conv : état d'entrée ignoré": (
        "    if state is None:\n        state = x.new_zeros(B, K - 1, C)\n",
        "    state = x.new_zeros(B, K - 1, C)\n",
    ),
    "conv : noyau retourné": (
        "    y = F.conv1d(full.transpose(1, 2), weight.to(x.dtype).unsqueeze(1), groups=C)",
        "    y = F.conv1d(full.transpose(1, 2), weight.flip(-1).to(x.dtype).unsqueeze(1), groups=C)",
    ),
    # 4.4 règle delta
    "l2norm : eps hors de la racine": (
        "    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)\n",
        "    return x / (x.pow(2).sum(-1, keepdim=True).sqrt() + eps)\n",
    ),
    "règle delta : pas d'oubli": (
        "        S = S * g[:, t].exp()[..., None, None]\n",
        "        S = S\n",
    ),
    "règle delta : attention linéaire (écrit v, pas l'écart)": (
        "beta[:, t, :, None] * (v[:, t] - pred))\n",
        "beta[:, t, :, None] * v[:, t])\n",
    ),
    "règle delta : sortie lue avant l'écriture": (
        '        pred = torch.einsum("bhkv,bhk->bhv", S, k[:, t])\n',
        '        pred = torch.einsum("bhkv,bhk->bhv", S, k[:, t])\n'
        '        outs.append(torch.einsum("bhkv,bhk->bhv", S, q[:, t]))\n',
    ),
    # 4.5 par blocs
    # « diagonale gardée dans L » seule est un mutant ÉQUIVALENT : solve_triangular(...,
    # unitriangular=True) ne lit jamais la diagonale (premier passage : il survivait). Le mutant
    # ci-dessous la fait vraiment lire.
    "par blocs : diagonale de L lue (1 + β ‖k‖² au lieu de 1)": [
        (
            "    strict = decay.masked_fill(lower & ~lower.tril(-1), 0.0)  # j < t seulement\n",
            "    strict = decay  # j < t seulement\n",
        ),
        (
            "beta[..., None] * v, upper=False, unitriangular=True)",
            "beta[..., None] * v, upper=False, unitriangular=False)",
        ),
        (
            "beta[..., None] * eg * k, upper=False, unitriangular=True)",
            "beta[..., None] * eg * k, upper=False, unitriangular=False)",
        ),
    ],
    "par blocs : état d'entrée non décru dans la sortie": (
        "        outs.append((eg[:, :, n] * q[:, :, n]) @ S + attn[:, :, n] @ U)\n",
        "        outs.append(q[:, :, n] @ S + attn[:, :, n] @ U)\n",
    ),
    "par blocs : clés non décrues jusqu'à la fin du bloc": (
        "    k_end = (gamma[..., -1:] - gamma).exp()[..., None] * k",
        "    k_end = k",
    ),
    # 4.6 couche Gated DeltaNet
    "décroissance : signe perdu (g > 0)": (
        "    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())\n",
        "    g = A_log.float().exp() * F.softplus(a.float() + dt_bias.float())\n",
    ),
    "décroissance : dt_bias oublié": (
        "    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())\n",
        "    g = -A_log.float().exp() * F.softplus(a.float())\n",
    ),
    "DeltaNet : q non mis à l'échelle": (
        "        q = l2norm(q.reshape(B, T, Hk, dk).float()) * dk**-0.5\n",
        "        q = l2norm(q.reshape(B, T, Hk, dk).float())\n",
    ),
    "DeltaNet : têtes de clés répétées en bloc (repeat) au lieu d'entrelacées": (
        "            q, k = q.repeat_interleave(Hv // Hk, dim=2), k.repeat_interleave(Hv // Hk, dim=2)\n",
        "            q, k = q.repeat(1, 1, Hv // Hk, 1), k.repeat(1, 1, Hv // Hk, 1)\n",
    ),
    "DeltaNet : état non rangé dans le cache": (
        "        if cache is not None:\n            cache.set_linear_state(layer, conv_state, state)\n",
        "",
    ),
    "disposition groupée : v et z échangés": (
        "    q, k, v, z = w_qkvz.reshape(Hk, 2 * dk + 2 * r * dv, d)",
        "    q, k, z, v = w_qkvz.reshape(Hk, 2 * dk + 2 * r * dv, d)",
    ),
    "disposition groupée : b et a échangés": (
        "    b, a = w_ba.reshape(Hk, 2 * r, d).split([r, r], dim=1)\n",
        "    a, b = w_ba.reshape(Hk, 2 * r, d).split([r, r], dim=1)\n",
    ),
    # 4.7 MoE, modèle, chargement
    "routeur : top-k non renormalisés": (
        "    if norm_topk_prob:\n        w = w / w.sum(-1, keepdim=True)\n",
        "    if False:\n        w = w / w.sum(-1, keepdim=True)\n",
    ),
    "routeur : softmax sur les k choisis seulement": (
        "    probs = torch.softmax(logits.float(), dim=-1)\n    w, idx = probs.topk(top_k, dim=-1)\n",
        "    w, idx = logits.float().topk(top_k, dim=-1)\n    w = torch.softmax(w, dim=-1)\n",
    ),
    "expert partagé sans porte": (
        "        shared = torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)\n",
        "        shared = self.shared_expert(flat)\n",
    ),
    "modèle : positions qui ne suivent pas le cache": (
        "        if cache is not None:\n            cache.length += T\n",
        "",
    ),
    "modèle : norme finale oubliée": (
        "        return self.lm_head(self.norm(x))\n",
        "        return self.lm_head(x)\n",
    ),
    "conversion : couche MTP gardée": (
        '        if name.startswith(("mtp.", "model.visual.")) or "rotary_emb" in name:\n',
        '        if name.startswith("model.visual.") or "rotary_emb" in name:\n',
    ),
    "conversion : experts empilés, gate et up échangés": (
        '                out[f"{pre}{e}.gate_proj.weight"] = t[e, :half]\n'
        '                out[f"{pre}{e}.up_proj.weight"] = t[e, half:]\n',
        '                out[f"{pre}{e}.gate_proj.weight"] = t[e, half:]\n'
        '                out[f"{pre}{e}.up_proj.weight"] = t[e, :half]\n',
    ),
    "chargement : clés manquantes tolérées": (
        "    if missing or extra:\n",
        "    if extra:\n",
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
                    "-m",
                    "not gpu",
                    "tests/test_s3_8_hybride.py",
                ],
                cwd=ROOT,
                env=dict(os.environ, IMPL=str(path)),
                capture_output=True,
                text=True,
            )
            bilan = r.stdout.strip().splitlines()[-1]
            tue = r.returncode != 0
            survivants += not tue
            print(f"{'tué    ' if tue else 'SURVIT '} {nom:62s} {bilan}", flush=True)
            tests = [
                ln.split("::")[1].split(" ")[0]
                for ln in r.stdout.splitlines()
                if ln.startswith("FAILED ")
            ]
            print(f"        tué par : {', '.join(tests[:6]) or '-'}", flush=True)
    print(f"{len(MUTANTS) - survivants}/{len(MUTANTS)} mutants tués")
    return 1 if survivants else 0


if __name__ == "__main__":
    sys.exit(main())
