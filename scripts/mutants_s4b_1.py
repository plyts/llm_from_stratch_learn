"""Tests de mutation de S4b-1 (candle) : chaque version fausse doit faire échouer la suite.

    uv run python scripts/mutants_s4b_1.py

Même mécanique que pour S4a : chaque mutant est assemblé dans un dossier temporaire (src/ modifié +
tests/ de référence) et passé à `cargo test` (portelib.rust). Un mutant qui ne compile plus arrête
le script en erreur. Code de retour 1 si un mutant passe toute la suite.

Mutants exclus, parce qu'équivalents sur les données des tests (sur CPU) :
- `S4B_APPAREIL` absent lu comme « auto » au lieu de « cpu » : sans CUDA, auto rend le CPU ;
- `transpose(b, a)` au lieu de `transpose(a, b)` : la même vue ;
- `Tensor::stride()` au lieu de `layout().stride()` : candle rend les mêmes strides ;
- RMSNorm sans epsilon : 1e-5 ajouté à une moyenne des carrés proche de 4 change la sortie de
  moins de 2e-6 en relatif, sous la tolérance de 1e-5 ;
- log-softmax de `log_softmax_pondere` sans retirer le maximum : les entrées sont des multiples de
  1/8 entre −2 et 2, loin de tout débordement (le test de l'entropie croisée, lui, a des logits de
  1 000 et tue ce mutant dans `ops::log_softmax`).
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from portelib import rust  # noqa: E402

CRATE = ROOT / "rust" / "s4b-1-candle"
MUTANTS = {
    # appareil
    "appareil : cpu refusé": ('"cpu" => Ok(Device::Cpu),', '"processeur" => Ok(Device::Cpu),'),
    "appareil : message CUDA sans la commande": (
        "relance avec `--features cuda` (GPU NVIDIA",
        "recompile autrement (GPU NVIDIA",
    ),
    "appareil : nom refusé non nommé": (
        '"appareil inconnu « {autre} » : cpu, cuda ou auto"',
        '"appareil inconnu : cpu, cuda ou auto"',
    ),
    "appareil : auto exige CUDA": (
        '"auto" => Device::cuda_if_available(0),',
        '"auto" => choisir("cuda"),',
    ),
    # formats
    "formats : pas de conversion": (
        "Tensor::new(x, dev)?\n            .to_dtype(dt)?\n",
        "Tensor::new(x, dev)?\n",
    ),
    "formats : 4 octets par paramètre": ("n * dt.size_in_bytes()", "n * 4"),
    # vues
    "vues : transpose sans effet": (
        "Vue::Transpose(a, b) => t.transpose(*a, *b)?,",
        "Vue::Transpose(a, _b) => t.transpose(*a, *a)?,",
    ),
    "vues : narrow depuis 0": (
        "} => t.narrow(*dim, *debut, *longueur)?,",
        "} => t.narrow(*dim, 0, *longueur)?,",
    ),
    "vues : permute ignoré": (
        "Vue::Permute(ordre) => t.permute(ordre.as_slice())?,",
        "Vue::Permute(_) => t.clone(),",
    ),
    "vues : strides recalculés comme contigus": (
        "strides: l.stride().to_vec(),",
        "strides: t.contiguous().map(|c| c.stride().to_vec()).unwrap_or_default(),",
    ),
    "vues : décalage oublié": ("decalage: l.start_offset(),", "decalage: 0,"),
    "vues : toujours contigu": ("contigu: t.is_contiguous(),", "contigu: true,"),
    "position : décalage oublié": ("        d.decalage\n            + indice", "        indice"),
    "position : strides inversés": (".zip(&d.strides)", ".zip(d.strides.iter().rev())"),
    # ops
    "produit : sans diffusion des lots": ("a.broadcast_matmul(b)", "a.matmul(b)"),
    "softmax : maximum non retiré": (
        "let e = x.broadcast_sub(&x.max_keepdim(dim)?)?.exp()?;",
        "let e = x.exp()?;",
    ),
    "softmax : somme sur la dimension 0": (
        "e.broadcast_div(&e.sum_keepdim(dim)?)",
        "e.broadcast_div(&e.sum_keepdim(0)?)",
    ),
    "log_softmax : log oublié": (
        "z.broadcast_sub(&z.exp()?.sum_keepdim(dim)?.log()?)",
        "z.broadcast_sub(&z.exp()?.sum_keepdim(dim)?)",
    ),
    "log_softmax : maximum non retiré": (
        "let z = x.broadcast_sub(&x.max_keepdim(dim)?)?;",
        "let z = x.clone();",
    ),
    "entropie croisée : somme au lieu de moyenne": (
        ".neg()?.mean_all()",
        ".neg()?.sum_all()",
    ),
    "entropie croisée : signe oublié": (".neg()?.mean_all()", ".mean_all()"),
    "entropie croisée : softmax sur le lot": (
        "let ls = log_softmax(logits, 1)?;",
        "let ls = log_softmax(logits, 0)?;",
    ),
    "rms_norm : |x| au lieu de x²": (
        "let moyenne = x.sqr()?.mean_keepdim(D::Minus1)?;",
        "let moyenne = x.abs()?.mean_keepdim(D::Minus1)?;",
    ),
    "gelu : coefficient 0,0447": ("(cube * 0.044715)", "(cube * 0.0447)"),
    "gelu : sans le facteur 1/2": ("(x * 0.5)? * (interieur", "(x * 1.0)? * (interieur"),
    "gelu : 2/π sans racine": (
        "let c = (2.0 / std::f64::consts::PI).sqrt();",
        "let c = 2.0 / std::f64::consts::PI;",
    ),
    "layer_norm : variance non biaisée": (
        "let var = centre.sqr()?.mean_keepdim(D::Minus1)?;",
        "let var = (centre.sqr()?.sum_keepdim(D::Minus1)? / (x.dim(D::Minus1)? as f64 - 1.0))?;",
    ),
    "layer_norm : sans epsilon": (
        ".broadcast_div(&(var + eps)?.sqrt()?)?",
        ".broadcast_div(&(var + 0.0 * eps)?.sqrt()?)?",
    ),
    "layer_norm : biais oublié": (".broadcast_add(beta)", ".broadcast_add(&beta.zeros_like()?)"),
    # calculs
    "expression : premier relu oublié": (
        "let premier = (&v - &w)?.relu()?;",
        "let premier = (&v - &w)?;",
    ),
    "expression : carré oublié": (
        "let second = (&w - (&v * a)?)?.relu()?.sqr()?;",
        "let second = (&w - (&v * a)?)?.relu()?;",
    ),
    "expression : ln(exp(a·c)) sans le 1": (
        "let w = ((a * c)?.exp()? + 1.0)?.log()?;",
        "let w = ((a * c)?.exp()? + 0.0)?.log()?;",
    ),
    "diffusion : + x oublié": (
        "x.broadcast_mul(y)?\n            .broadcast_add(x)?\n",
        "x.broadcast_mul(y)?\n",
    ),
    "produit par lots : tanh oublié": (
        "ops::produit(a.as_tensor(), b.as_tensor())?\n            .tanh()?\n",
        "ops::produit(a.as_tensor(), b.as_tensor())?\n",
    ),
    "log_softmax pondéré : sur la dimension 0": (
        "(ops::log_softmax(x, x.rank() - 1)? * w)",
        "(ops::log_softmax(x, 0)? * w)",
    ),
    "transpose_produit : transpose(0, 1)": (
        "let xt = x.as_tensor().transpose(0, 2)?",
        "let xt = x.as_tensor().transpose(0, 1)?",
    ),
    "transpose_produit : divisé par 2": ("/ 4.0)?.exp()?.mean_all()", "/ 2.0)?.exp()?.mean_all()"),
    "MLP : relu oublié": (
        "let h = x.matmul(&self.w1)?.broadcast_add(&self.b1)?.relu()?;",
        "let h = x.matmul(&self.w1)?.broadcast_add(&self.b1)?;",
    ),
    "MLP : b2 oublié": (
        "let logits = h.matmul(&self.w2)?.broadcast_add(&self.b2)?;",
        "let logits = h.matmul(&self.w2)?;",
    ),
    "MLP : b2 absent des variables": (
        "                self.w2.clone(),\n                self.b2.clone(),\n",
        "                self.w2.clone(),\n",
    ),
    "SGD : dernière perte oubliée": (
        "        pertes.push(mlp.perte(x, cibles)?.to_scalar::<f32>()?);\n        Ok(pertes)",
        "        Ok(pertes)",
    ),
    # gpt2
    "gpt2 : c_attn.bias pris pour un masque": (
        'nom.ends_with(".attn.bias")',
        'nom.ends_with("attn.bias")',
    ),
    "gpt2 : têtes non vérifiées": ("if n_head == 0 || d % n_head != 0 {", "if n_head == 0 {"),
    "gpt2 : blocs comptés depuis 1": ("let n_layer = (0..)", "let n_layer = (1..)"),
    "gpt2 : conv1d sans biais": ("x.matmul(w)?.broadcast_add(b)", "x.matmul(w)"),
    "gpt2 : Linear sans transposer": ("w.t()?.contiguous()?,", "w.contiguous()?,"),
    "gpt2 : positions décalées": (
        "?.narrow(0, 0, ids.len())?)",
        "?.narrow(0, 1, ids.len())?)",
    ),
    "attention : échelle 1/√d": ("/ (hd as f64).sqrt())?;", "/ (d as f64).sqrt())?;"),
    "attention : sans masque": ("u8::from(j <= i)", "u8::from(j <= t)"),
    "attention : têtes mélangées": (
        ".reshape((t, n_head, hd))?\n                .transpose(0, 1)?",
        ".reshape((n_head, t, hd))?",
    ),
    "attention : q et k inversés": (
        "let (q, k, v) = (tetes(0)?, tetes(1)?, tetes(2)?);",
        "let (q, k, v) = (tetes(1)?, tetes(0)?, tetes(2)?);",
    ),
    "bloc : résidu de l'attention oublié": ("let x = (x + &attn)?;", "let x = attn.clone();"),
    "bloc : ln_1 au lieu de ln_2": ('&ln(&x, "ln_2")?', '&ln(&x, "ln_1")?'),
    "bloc : GELU oubliée": ("&ops::gelu_tanh(&m)?,", "&m,"),
}


def main() -> int:
    source = (CRATE / "src" / "lib.rs").read_text(encoding="utf-8")
    survivants = 0
    with tempfile.TemporaryDirectory() as tmp:
        for nom, (old, new) in MUTANTS.items():
            assert source.count(old) == 1, f"motif introuvable ou ambigu : {old!r}"
            src = Path(tmp) / "src"
            shutil.rmtree(src, ignore_errors=True)
            src.mkdir()
            (src / "lib.rs").write_text(source.replace(old, new), encoding="utf-8")
            r = rust.cargo_test(rust.assembler(src, CRATE / "tests", Path(tmp) / "crate"))
            if not r.compile:
                print(f"ERREUR  {nom} : le mutant ne compile pas\n{r.sortie[-1500:]}")
                return 2
            tue = r.code != 0
            survivants += not tue
            bilan = f"{r.reussis} réussi(s), {len(r.echecs)} échoué(s)"
            print(f"{'tué    ' if tue else 'SURVIT '} {nom:62s} {bilan}", flush=True)
            print(f"        tué par : {', '.join(r.echecs[:6]) or '-'}", flush=True)
    print(f"{len(MUTANTS) - survivants}/{len(MUTANTS)} mutants tués")
    return 1 if survivants else 0


if __name__ == "__main__":
    sys.exit(main())
