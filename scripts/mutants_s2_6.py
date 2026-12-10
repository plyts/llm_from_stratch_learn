"""Tests de mutation de S2-6 : chaque version fausse du module doit faire échouer la suite.

    uv run python scripts/mutants_s2_6.py

Crée chaque mutant dans un dossier temporaire, lance les deux fichiers de tests de S2-6 dessus (IMPL=...),
et affiche le bilan pytest et les tests qui le tuent. Code de retour 1 si un mutant passe toute la suite.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "s2" / "s2_6_distant.py"
MUTANTS = {
    # ---------------------------------------------------- partie 1 : ne rien perdre
    "GPU absent : repli muet sur le CPU": (
        "            raise RuntimeError(\n",
        '            return "cpu"\n            raise RuntimeError(\n',
    ),
    "moments d'AdamW comptés sur tous les paramètres": ("adam = t * 8", "adam = n_params * 8"),
    "Go au lieu de Gio": ('"fits": total <= vram_gib * 2**30', '"fits": total <= vram_gib * 1e9'),
    "écriture directe, non atomique": (
        "        torch.save(payload, tmp)\n        os.replace(tmp, path)\n",
        "        torch.save(payload, path)\n",
    ),
    "générateurs aléatoires non restaurés": ('    set_rng_state(payload["rng"])\n', "    pass\n"),
    "optimiseur non restauré": (
        '        opt.load_state_dict(payload["optimizer"])\n',
        "        pass\n",
    ),
    "format du fichier non vérifié": (
        'if not isinstance(payload, dict) or payload.get("format") != FORMAT:',
        "if not isinstance(payload, dict):",
    ),
    "historique des pertes perdu à la reprise": (
        'step, losses = info["step"], list(info["extra"].get("losses", []))',
        'step, losses = info["step"], []',
    ),
    "aucun point de contrôle régulier": (
        "        if step % ckpt_every == 0:\n",
        "        if False:\n",
    ),
    "budget de temps ignoré": (
        '            stopped = "temps"\n            break\n        x, y = batch_fn(step)\n',
        "            pass\n        x, y = batch_fn(step)\n",
    ),
    "rien de sauvé à l'arrêt": (
        '    if saved_at != step:\n        save_checkpoint(ckpt_path, model, opt, step, {"losses"',
        '    if False:\n        save_checkpoint(ckpt_path, model, opt, step, {"losses"',
    ),
    "carnet qui lance uv sync": (
        '"!pip install -q tiktoken safetensors pytest pyarrow"',
        '"!uv sync && pip install -q tiktoken safetensors pytest pyarrow"',
    ),
    "scan : chemins Windows oubliés": (
        r'"chemin_prive": re.compile(r"/home/[^/\s]+/|/Users/[^/\s]+/|[A-Za-z]:\\Users\\[^\\\s]+"),',
        r'"chemin_prive": re.compile(r"/home/[^/\s]+/|/Users/[^/\s]+/"),',
    ),
    # ---------------------------------------------------- partie 2 : la reproduction
    "accumulation qui ne tombe pas juste acceptée": (
        "    if p.tokens_per_step % per:\n",
        "    if False:\n",
    ),
    "intégrité : SHA-256 ignoré": ("return h.hexdigest() == sha256", "return True"),
    "documents sans <|endoftext|> en tête": (
        "    if buf:\n        yield from ([EOT, *ids] for ids",
        "    if buf:\n        yield from (ids for ids",
    ),
    "encodage qui interprète « <|endoftext|> » écrit": (
        "    if buf:\n        yield from ([EOT, *ids] for ids in enc.encode_ordinary_batch(buf))",
        '    if buf:\n        yield from ([EOT, *ids] for ids in enc.encode_batch(buf, allowed_special="all"))',
    ),
    "train écrit avant val": (
        '(("val.bin", n_val), ("train.bin", n_train))',
        '(("train.bin", n_train), ("val.bin", n_val))',
    ),
    "tokens relus en int16": (
        "np.fromfile(path, dtype=np.uint16)",
        "np.fromfile(path, dtype=np.int16)",
    ),
    "lot : micro-lot ignoré": (
        "w = (step * accum + micro) % n_windows",
        "w = (step * accum) % n_windows",
    ),
    "lot : accumulation oubliée": (
        "w = (step * accum + micro) % n_windows",
        "w = (step + micro) % n_windows",
    ),
    "lot : cibles non décalées": (
        "return buf[:-1].view(B, T), buf[1:].view(B, T)",
        "return buf[:-1].view(B, T), buf[:-1].view(B, T)",
    ),
    "lot : dernière fenêtre sans cible": (
        "n_windows = (len(tokens) - 1) // span",
        "n_windows = len(tokens) // span",
    ),
    "attention fusionnée non causale": ("is_causal=True", "is_causal=False"),
    "attention jamais fusionnée": (
        "            mod.__class__ = FusedCausalSelfAttention\n",
        "            pass\n",
    ),
    "weight decay sur les biais et LayerNorm": (
        "if p.requires_grad and p.dim() >= 2]",
        "if p.requires_grad]",
    ),
    "betas d'Adam par défaut": ("betas=(0.9, 0.95)", "betas=(0.9, 0.999)"),
    "graine oubliée": ("    torch.manual_seed(p.seed)\n", ""),
    "historique perdu à la reprise (reproduction)": (
        'step, hist = info["step"], info["extra"]["history"]',
        'step = info["step"]',
    ),
    "budget de temps ignoré (reproduction)": (
        '            stopped = "temps"\n            break\n        tic = time.perf_counter()\n',
        "            pass\n        tic = time.perf_counter()\n",
    ),
    "lr calculée mais jamais appliquée": ('            group["lr"] = lr\n', "            pass\n"),
    "gradients remis à zéro à chaque micro-lot": (
        "        for micro in range(accum):\n",
        "        for micro in range(accum):\n            opt.zero_grad(set_to_none=True)\n",
    ),
    "perte non divisée par l'accumulation": (
        "/ accum  # moyenne sur le pas",
        "# moyenne oubliée",
    ),
    "rognage à 5 au lieu de 1": (
        "clip_grad_norm_(model.parameters(), 1.0)",
        "clip_grad_norm_(model.parameters(), 5.0)",
    ),
    "pas d'évaluation au dernier pas": (
        "if step % p.eval_every == 0 or step == p.max_steps:",
        "if step % p.eval_every == 0:",
    ),
    "aucun point de contrôle régulier (reproduction)": (
        "        if step % p.ckpt_every == 0:\n",
        "        if False:\n",
    ),
    "rien de sauvé à l'arrêt (reproduction)": (
        "    if saved_at != step:\n        save()\n",
        "    if False:\n        save()\n",
    ),
    "journal : pas refaits comptés deux fois": (
        "if r and int(r[0]) < first_step]",
        "if r]",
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
                    "tests/test_s2_6_distant.py",
                    "tests/test_s2_6_reproduction.py",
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
