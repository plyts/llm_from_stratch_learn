"""Tests de mutation de S4b-2 (GPT-2, Llama 3, Qwen3, MoE en candle) : chaque version fausse doit
faire échouer la suite.

    uv run python scripts/mutants_s4b_2.py

Même mécanique que pour S4a et S4b-1 : chaque mutant est assemblé dans un dossier temporaire (src/
modifié + tests/ de référence) et passé à `cargo test` (portelib.rust). Un mutant qui ne compile plus
arrête le script en erreur. Code de retour 1 si un mutant passe toute la suite.

Mutants exclus, parce qu'équivalents sur les données des tests :
- RMSNorm sans epsilon : 1e-5 (ou 1e-6) ajouté à une moyenne des carrés de l'ordre de 1 change la
  sortie de moins de 1e-5 en relatif ;
- `debut + t > ctx` (RoPE) ou `debut + ids.len() > ctx` (vérification) relâchés de un : la position
  de trop fait échouer `narrow` de candle, qui rend aussi une erreur, avant le cache ;
- `hq` non multiple de `hkv` accepté par `attention` : `reshape` refuse alors le nombre d'éléments ;
- id égal au vocabulaire accepté : `index_select` de candle refuse l'indice hors limites.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from portelib import rust  # noqa: E402

CRATE = ROOT / "rust" / "s4b-2-modeles"
MUTANTS = {
    # commun : chargement et poids
    "charger : bf16 gardé tel quel": (
        "matches!(t.dtype(), DType::BF16 | DType::F16)",
        "matches!(t.dtype(), DType::F16)",
    ),
    "tenseur : erreur sans le nom": (
        'format!("poids absent : {nom}")',
        '"poids absent".to_string()',
    ),
    "tenseur_forme : forme non vérifiée": ("if t.dims() != forme {", "if t.dims().is_empty() {"),
    "lineaire : sans transposition": ("x.broadcast_matmul(&w.t()?)", "x.broadcast_matmul(w)"),
    # normes et MLP
    "rms_norm : sans racine": (
        "x.broadcast_div(&(ms + eps)?.sqrt()?)?.broadcast_mul(gain)",
        "x.broadcast_div(&(ms + eps)?)?.broadcast_mul(gain)",
    ),
    "rms_norm : moyenne sur les positions": (
        "let ms = x.sqr()?.mean_keepdim(D::Minus1)?;",
        "let ms = x.sqr()?.mean_keepdim(0)?;",
    ),
    "layer_norm : sans centrer": (
        "c.broadcast_div(&(var + eps)?.sqrt()?)?",
        "x.broadcast_div(&(var + eps)?.sqrt()?)?",
    ),
    "swiglu : sans silu": ("&(a.silu()? * u)?,", "&(a * u)?,"),
    # RoPE
    "fréquences : exposant sans le 2": (
        "theta.powf(-2.0 * i as f64 / dim as f64)",
        "theta.powf(-(i as f64) / dim as f64)",
    ),
    "llama3 : seuil haut pris pour le bas": (
        "if onde < contexte / haut {",
        "if onde < contexte / bas {",
    ),
    "llama3 : ondes longues non divisées": (
        "} else if onde > contexte / bas {\n                    f / facteur",
        "} else if onde > contexte / bas {\n                    f",
    ),
    "llama3 : lissage sans le facteur": (
        "(1.0 - s) * f / facteur + s * f",
        "(1.0 - s) * f + s * f",
    ),
    "rope : angles décalés d'une position": ("p as f64 * f", "(p + 1) as f64 * f"),
    "rope : tranche depuis 0": (
        "Ok((self.cos.narrow(0, debut, t)?, self.sin.narrow(0, debut, t)?))",
        "Ok((self.cos.narrow(0, 0, t)?, self.sin.narrow(0, 0, t)?))",
    ),
    "moitiés : signe du sinus": (
        "let b = x.narrow(2, dim / 2, dim / 2)?;\n"
        "            let ra = (a.broadcast_mul(&c)? - b.broadcast_mul(&s)?)?;",
        "let b = x.narrow(2, dim / 2, dim / 2)?;\n"
        "            let ra = (a.broadcast_mul(&c)? + b.broadcast_mul(&s)?)?;",
    ),
    "paires : pair et impair échangés": (
        "let a = x4.narrow(3, 0, 1)?.squeeze(3)?;\n"
        "            let b = x4.narrow(3, 1, 1)?.squeeze(3)?;",
        "let a = x4.narrow(3, 1, 1)?.squeeze(3)?;\n"
        "            let b = x4.narrow(3, 0, 1)?.squeeze(3)?;",
    ),
    "paires : remises par moitiés": (
        "Tensor::stack(&[ra, rb], 3)?.reshape((h, t, dim))",
        "Tensor::cat(&[ra, rb], 2)?.reshape((h, t, dim))",
    ),
    # attention
    "attention : sans échelle": (
        "let scores = (q.matmul(&k.t()?)? / (dk as f64).sqrt())?;",
        "let scores = q.matmul(&k.t()?)?;",
    ),
    "attention : masque aligné au début": ("u8::from(j <= tk - tq + a)", "u8::from(j <= a)"),
    "attention : sans masque": ("u8::from(j <= tk - tq + a)", "u8::from(j < tk)"),
    "attention : têtes kv réparties en alternance": (
        "x.unsqueeze(1)?\n                .broadcast_as((hkv, g, tk, d))?",
        "x.unsqueeze(0)?\n                .broadcast_as((g, hkv, tk, d))?",
    ),
    # cache et génération
    "cache : remplace au lieu d'ajouter": (
        "Some((k0, v0)) => (Tensor::cat(&[&k0, k], 1)?, Tensor::cat(&[&v0, v], 1)?),",
        "Some(_) => (k.clone(), v.clone()),",
    ),
    "cache : nouvelles positions en tête": (
        "Some((k0, v0)) => (Tensor::cat(&[&k0, k], 1)?, Tensor::cat(&[&v0, v], 1)?),",
        "Some((k0, v0)) => (Tensor::cat(&[k, &k0], 1)?, Tensor::cat(&[v, &v0], 1)?),",
    ),
    "cache : longueur = nombre de têtes": (
        "Some(Some((k, _))) => k.dims()[1],",
        "Some(Some((k, _))) => k.dims()[0],",
    ),
    "glouton : toute la suite rejouée": ("entree = vec![suivant];", "entree.push(suivant);"),
    "vérifier : liste vide acceptée": ("if ids.is_empty() {", "if ids.len() > usize::MAX / 2 {"),
    # GPT-2
    "gpt2 : n_head non vérifié": (
        "if n_head == 0 || !d.is_multiple_of(n_head) {",
        "if n_head == 0 {",
    ),
    "gpt2 : masques comptés": (
        ".filter(|(nom, _)| !est_un_masque(nom))",
        ".filter(|(nom, _)| !nom.is_empty())",
    ),
    "gpt2 : positions depuis 0 avec cache": (
        '.add(&self.w("wpe.weight")?.narrow(0, debut, t)?)?;',
        '.add(&self.w("wpe.weight")?.narrow(0, 0, t)?)?;',
    ),
    "gpt2 : q et k échangés": (
        "let (k, v) = cache.ajouter(i, &tetes(1)?, &tetes(2)?)?;\n"
        "                let a = commun::attention(&tetes(0)?, &k, &v)?",
        "let (k, v) = cache.ajouter(i, &tetes(0)?, &tetes(2)?)?;\n"
        "                let a = commun::attention(&tetes(1)?, &k, &v)?",
    ),
    "gpt2 : ln_1 au lieu de ln_2": (
        '&self.ln(&x, &format!("{p}.ln_2"))?,',
        '&self.ln(&x, &format!("{p}.ln_1"))?,',
    ),
    "gpt2 : relu au lieu de gelu": ("&h.gelu()?", "&h.relu()?"),
    # Llama 3 et Qwen3
    "llama : têtes kv non vérifiées": (
        "if c.n_kv == 0 || !c.n_head.is_multiple_of(c.n_kv) {",
        "if c.n_kv == 0 {",
    ),
    "llama : forme de k_proj non vérifiée": (
        'commun::tenseur_forme(&poids, &format!("{a}k_proj.weight"), &[c.n_kv * hd, c.d])?;',
        'commun::tenseur(&poids, &format!("{a}k_proj.weight"))?;',
    ),
    "llama : présence de q_norm non vérifiée": (
        'commun::tenseur_forme(&poids, &format!("{a}q_norm.weight"), &[hd])?;',
        "",
    ),
    "llama : mise à l'échelle llama3 ignorée": (
        "Some([facteur, bas, haut, orig]) => {\n"
        "                    commun::frequences_llama3(hd, c.theta, facteur, bas, haut, orig)\n"
        "                }",
        "Some(_) => commun::frequences(hd, c.theta),",
    ),
    "qwen3 : QK-norm oubliée sur q": (
        'q = commun::rms_norm(&q, &self.w(&format!("{a}q_norm.weight"))?, c.eps)?;',
        "q = q.clone();",
    ),
    "llama : RoPE oubliée sur k": ("let k = self.rope.moities(&k, debut)?;", "let k = k.clone();"),
    "llama : RoPE depuis 0 avec cache": (
        "let q = self.rope.moities(&q, debut)?;",
        "let q = self.rope.moities(&q, 0)?;",
    ),
    "llama : résidu de l'attention oublié": (
        'x = (x + commun::lineaire(&o, &self.w(&format!("{a}o_proj.weight"))?)?)?;',
        'x = commun::lineaire(&o, &self.w(&format!("{a}o_proj.weight"))?)?;',
    ),
    "llama : norme finale oubliée": (
        'let x = commun::rms_norm(&x, &self.w("model.norm.weight")?, c.eps)?;',
        "let x = x.clone();",
    ),
    # routeur de DeepSeek-V3
    "routeur : choix sans le biais": (
        ".map(|(&a, &b)| f64::from(a) + f64::from(b))",
        ".map(|(&a, &b)| f64::from(a) + 0.0 * f64::from(b))",
    ),
    "routeur : groupe noté par son meilleur seul": (
        "v.iter().take(2).sum()",
        "v.iter().take(1).sum()",
    ),
    "routeur : groupe noté par la somme de tous": ("v.iter().take(2).sum()", "v.iter().sum()"),
    "routeur : groupes non filtrés": (
        ".filter(|e| gardes.contains(&(e / par)))",
        ".filter(|_| true)",
    ),
    "routeur : experts triés à l'envers": (
        "permis.sort_by(|&a, &b| ch[b].total_cmp(&ch[a]));",
        "permis.sort_by(|&a, &b| ch[a].total_cmp(&ch[b]));",
    ),
    "routeur : poids avec le biais": (
        "(e, (f64::from(s[e]) / total * echelle) as f32)",
        "(e, (ch[e] / total * echelle) as f32)",
    ),
    "routeur : sans l'échelle": (
        "(e, (f64::from(s[e]) / total * echelle) as f32)",
        "(e, (f64::from(s[e]) / total) as f32)",
    ),
    # MoE et MLA
    "moe : softmax au lieu de sigmoïde": (
        "let s = candle_nn::ops::sigmoid(&commun::lineaire(",
        "let s = candle_nn::ops::softmax_last_dim(&commun::lineaire(",
    ),
    "moe : expert partagé oublié": (
        'let mut y = commun::swiglu(z, &self.poids, &format!("{m}shared_experts."))?;',
        "let mut y = z.zeros_like()?;",
    ),
    "moe : sorties des experts non pondérées": (
        ")?\n                .broadcast_mul(&p)?;",
        ")?\n                .broadcast_mul(&p.ones_like()?)?;",
    ),
    "deepseek : bloc dense traité en MoE": (
        "let y = if i < c.denses {",
        "let y = if i < c.denses - 1 {",
    ),
    "deepseek : groupes non vérifiés": (
        "|| !c.experts.is_multiple_of(c.groupes)",
        "|| c.experts == 0",
    ),
    "mla : latent kv sans norme": (
        'let lat =\n                commun::rms_norm(&ckv.narrow(1, 0, c.kv_rang)?, &w("kv_a_layernorm")?, c.eps)?;',
        "let lat = ckv.narrow(1, 0, c.kv_rang)?;",
    ),
    "mla : partie tournée de q en tête": (
        "let q = Tensor::cat(&[&q.narrow(2, 0, c.nope)?, &q_rot], 2)?;",
        "let q = Tensor::cat(&[&q_rot, &q.narrow(2, 0, c.nope)?], 2)?;",
    ),
    "mla : RoPE de q depuis 0 avec cache": (
        ".paires(&q.narrow(2, c.nope, c.rope)?.contiguous()?, debut)?;",
        ".paires(&q.narrow(2, c.nope, c.rope)?.contiguous()?, 0)?;",
    ),
    "mla : valeurs prises au début": (
        "let v = kv.narrow(2, c.nope, c.v)?.contiguous()?;",
        "let v = kv.narrow(2, 0, c.v)?.contiguous()?;",
    ),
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
