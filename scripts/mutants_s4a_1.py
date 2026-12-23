"""Tests de mutation de S4a-1 (Rust) : chaque version fausse de la crate doit faire échouer la suite.

    uv run python scripts/mutants_s4a_1.py

Crée chaque mutant dans un dossier temporaire (src/ modifié + tests/ de référence), lance
`cargo test` dessus (portelib.rust), affiche le bilan et les tests qui le tuent. Un mutant qui ne
compile plus ne compte pas : le script s'arrête en erreur, car un tel mutant ne prouve rien sur
la suite. Code de retour 1 si un mutant passe toute la suite.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from portelib import rust  # noqa: E402

CRATE = ROOT / "rust" / "s4a-1-debutant"
MUTANTS = {
    # 1. emprunts
    "mean : tranche vide -> Some(0)": (
        "    if xs.is_empty() {\n        return None;\n    }\n    Some(xs.iter().sum::<f32>()",
        "    if xs.is_empty() {\n        return Some(0.0);\n    }\n    Some(xs.iter().sum::<f32>()",
    ),
    "mean : divise par len - 1": (
        "/ xs.len() as f32)\n}",
        "/ (xs.len() as f32 - 1.0).max(1.0))\n}",
    ),
    "argmax : dernier en cas d'égalité (>=)": (
        "if best.is_none_or(|b| x > xs[b])",
        "if best.is_none_or(|b| x >= xs[b])",
    ),
    "argmax : cherche le minimum": (
        "if best.is_none_or(|b| x > xs[b])",
        "if best.is_none_or(|b| x < xs[b])",
    ),
    "softmax : sans retirer le maximum (déborde)": (
        "let exps: Vec<f32> = xs.iter().map(|&x| (x - max).exp()).collect();",
        "let exps: Vec<f32> = xs.iter().map(|&x| x.exp()).collect();\n    let _ = max;",
    ),
    "softmax : oublie de normaliser": (
        "exps.into_iter().map(|e| e / total).collect()",
        "let _ = total;\n    exps",
    ),
    "rms_norm : eps hors de la racine": (
        "let inv = 1.0 / (mean_sq + eps).sqrt();",
        "let inv = 1.0 / (mean_sq.sqrt() + eps);",
    ),
    "rms_norm : somme au lieu de moyenne": (
        "let mean_sq = xs.iter().map(|x| x * x).sum::<f32>() / xs.len() as f32;",
        "let mean_sq = xs.iter().map(|x| x * x).sum::<f32>();",
    ),
    "rms_norm : sans eps": (
        "let inv = 1.0 / (mean_sq + eps).sqrt();",
        "let inv = 1.0 / mean_sq.sqrt();\n    let _ = eps;",
    ),
    # 2. propriété
    "Vector::norm : somme des carrés sans racine": (
        "self.data.iter().map(|x| x * x).sum::<f32>().sqrt()",
        "self.data.iter().map(|x| x * x).sum::<f32>()",
    ),
    "Vector::scale : additionne": (
        "        for x in &mut self.data {\n            *x *= a;",
        "        for x in &mut self.data {\n            *x += a;",
    ),
    "Vector::is_empty : toujours faux": (
        "        self.data.is_empty()",
        "        false",
    ),
    "Display : une seule décimale": ('write!(f, "{x:.2}")?;', 'write!(f, "{x:.1}")?;'),
    "Display : séparateur sans espace": ('write!(f, ", ")?;', 'write!(f, ",")?;'),
    # 3. traits
    "ReLU : valeur absolue": ("        x.max(0.0)", "        x.abs()"),
    "GELU : erf remplacée par tanh(x)": (
        "0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())",
        "0.5 * x * (1.0 + x.tanh())",
    ),
    "GELU : coefficient 0,044715 oublié": (
        "(c * (x + 0.044_715 * x * x * x)).tanh()",
        "(c * x).tanh()",
    ),
    "SiLU : sigmoïde seule": ("x / (1.0 + (-x).exp())", "1.0 / (1.0 + (-x).exp())"),
    "nom de GELU : gelu_tanh": ('        "gelu"\n    }', '        "gelu_tanh"\n    }'),
    "activation_by_name : silu rend GELU": (
        '"silu" => Some(Box::new(Silu)),',
        '"silu" => Some(Box::new(GeluTanh)),',
    ),
    "activation_by_name : insensible à la casse": (
        "    match name {",
        "    match name.to_lowercase().as_str() {",
    ),
    # 4. erreurs
    "dot : tranches vides -> Ok(0)": (
        "    if a.is_empty() {\n        return Err(NumError::Empty);\n    }\n    Ok(a.iter().zip(b).map(|(x, y)| x * y).sum())",
        "    Ok(a.iter().zip(b).map(|(x, y)| x * y).sum())",
    ),
    "dot : tailles différentes acceptées (zip tronque)": (
        "pub fn dot(a: &[f32], b: &[f32]) -> Result<f32, NumError> {\n    if a.len() != b.len() {",
        "pub fn dot(a: &[f32], b: &[f32]) -> Result<f32, NumError> {\n    if false {",
    ),
    "dot : left et right inversés": (
        "-> Result<f32, NumError> {\n    if a.len() != b.len() {\n"
        "        return Err(NumError::LengthMismatch {\n            left: a.len(),\n"
        "            right: b.len(),",
        "-> Result<f32, NumError> {\n    if a.len() != b.len() {\n"
        "        return Err(NumError::LengthMismatch {\n            left: b.len(),\n"
        "            right: a.len(),",
    ),
    "add : soustrait": (
        "Ok(a.iter().zip(b).map(|(x, y)| x + y).collect())",
        "Ok(a.iter().zip(b).map(|(x, y)| x - y).collect())",
    ),
    "add : tailles différentes acceptées": (
        "pub fn add(a: &[f32], b: &[f32]) -> Result<Vec<f32>, NumError> {\n    if a.len() != b.len() {",
        "pub fn add(a: &[f32], b: &[f32]) -> Result<Vec<f32>, NumError> {\n    if false {",
    ),
    "cross_entropy : cible > taille au lieu de >=": (
        "    if target >= logits.len() {",
        "    if target > logits.len() {",
    ),
    "cross_entropy : forme naïve, sans le maximum": (
        "    Ok(sum.ln() - (logits[target] - max))",
        "    let _ = sum;\n    Ok(logits.iter().map(|x| x.exp()).sum::<f32>().ln() - logits[target])",
    ),
    "cross_entropy : forme max + ln Σ − x (précision perdue, ERR-0036)": (
        "    Ok(sum.ln() - (logits[target] - max))",
        "    Ok(max + sum.ln() - logits[target])",
    ),
    "cross_entropy : signe opposé": (
        "    Ok(sum.ln() - (logits[target] - max))",
        "    Ok((logits[target] - max) - sum.ln())",
    ),
    "parse_vector : indice compté à partir de 1": (
        "NumError::Parse {\n                index,\n",
        "NumError::Parse {\n                index: index + 1,\n",
    ),
    "parse_vector : sans trim des éléments": (
        "            let item = item.trim();\n",
        "",
    ),
    "parse_vector : texte blanc lu comme élément vide": (
        "    if text.trim().is_empty() {",
        "    if text.is_empty() {",
    ),
    "Display de NumError : sans les tailles": (
        'write!(f, "tailles différentes : {left} et {right}")',
        'write!(f, "tailles différentes")',
    ),
}


def main() -> int:
    code = (CRATE / "src" / "lib.rs").read_text(encoding="utf-8")
    survivants = 0
    with tempfile.TemporaryDirectory() as tmp:
        for nom, (old, new) in MUTANTS.items():
            assert code.count(old) == 1, f"motif introuvable ou ambigu : {old!r}"
            src = Path(tmp) / "src"
            shutil.rmtree(src, ignore_errors=True)
            src.mkdir()
            (src / "lib.rs").write_text(code.replace(old, new), encoding="utf-8")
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
