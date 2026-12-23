"""Tests de mutation de S4a-3 (autograd fait main) : chaque version fausse doit faire échouer la suite.

    uv run python scripts/mutants_s4a_3.py

Crée chaque mutant dans un dossier temporaire (src/ modifié + tests/ de référence), lance
`cargo test` dessus (portelib.rust), affiche le bilan et les tests qui le tuent. Un mutant qui ne
compile plus arrête le script en erreur (il ne prouverait rien). Code de retour 1 si un mutant
passe toute la suite.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from portelib import rust  # noqa: E402

CRATE = ROOT / "rust" / "s4a-3-autograd"
MUTANTS = {
    # ordre topologique
    "topo : nœud partagé parcouru plusieurs fois": (
        "        if !vus.insert(id(&n)) {\n            continue;\n        }",
        "        vus.insert(id(&n));",
    ),
    "topo : nœud rangé avant ses parents (préfixe)": (
        "        pile.push((n.clone(), true));",
        "        ordre.push(n.clone());",
    ),
    # libération sans récursion (tests/profondeur.rs)
    "Drop scalaire récursif": (
        "let mut pile: Vec<Value> = self.parents.drain(..).map(|(p, _)| p).collect();",
        "let mut pile: Vec<Value> = Vec::new();",
    ),
    "Drop tenseur récursif": (
        "let mut pile = std::mem::replace(&mut self.op, Op::Leaf).into_parents();",
        "let mut pile: Vec<Var> = Vec::new();",
    ),
    # scalaire : dérivées locales
    "Value add : dérivée du second nulle": (
        "vec![(self.clone(), 1.0), (other.clone(), 1.0)]",
        "vec![(self.clone(), 1.0), (other.clone(), 0.0)]",
    ),
    "Value sub : signe du second oublié": (
        "(other.clone(), -1.0)",
        "(other.clone(), 1.0)",
    ),
    "Value mul : dérivées non croisées": (
        "vec![(self.clone(), b), (other.clone(), a)]",
        "vec![(self.clone(), a), (other.clone(), b)]",
    ),
    "Value div : dérivée du numérateur b au lieu de 1/b": (
        "(self.clone(), 1.0 / b)",
        "(self.clone(), b)",
    ),
    "Value div : dérivée du dénominateur sans signe": (
        "(other.clone(), -a / (b * b))",
        "(other.clone(), a / (b * b))",
    ),
    "Value powf : exposant non diminué": (
        "p * a.powf(p - 1.0)",
        "p * a.powf(p)",
    ),
    "Value exp : dérivée 1": (
        "Value::noeud(e, vec![(self.clone(), e)])",
        "Value::noeud(e, vec![(self.clone(), 1.0)])",
    ),
    "Value ln : dérivée a au lieu de 1/a": (
        "(self.clone(), 1.0 / a)",
        "(self.clone(), a)",
    ),
    "Value tanh : 1 − t au lieu de 1 − t²": (
        "(self.clone(), 1.0 - t * t)",
        "(self.clone(), 1.0 - t)",
    ),
    "Value relu : dérivée 1 en zéro": (
        "let d = if a > 0.0 { 1.0 } else { 0.0 };",
        "let d = if a >= 0.0 { 1.0 } else { 0.0 };",
    ),
    # scalaire : backward
    "Value backward : gradient de feuille remplacé": (
        "n.0.borrow_mut().grad += g;",
        "n.0.borrow_mut().grad = g;",
    ),
    "Value backward : contributions écrasées": (
        "*grads.entry(p.id()).or_insert(0.0) += g * d;",
        "grads.insert(p.id(), g * d);",
    ),
    "Value backward : nœuds intérieurs gardent leur gradient": (
        "            if n.is_leaf() {\n                n.0.borrow_mut().grad += g;",
        "            n.0.borrow_mut().grad += g;\n            if n.is_leaf() {",
    ),
    "Value zero_grad sans effet": (
        "self.0.borrow_mut().grad = 0.0;",
        "self.0.borrow_mut().grad *= 1.0;",
    ),
    # tenseurs : unbroadcast
    "unbroadcast : max au lieu de somme (dimensions ajoutées)": (
        "        g = g.sum_dim(0, false)?;",
        "        g = g.max_dim(0, false)?;",
    ),
    "unbroadcast : dimensions ajoutées retirées à droite": (
        "        g = g.sum_dim(0, false)?;",
        "        g = g.sum_dim(g.ndim() - 1, false)?;",
    ),
    "unbroadcast : première tranche au lieu de la somme (taille 1)": (
        "        g = g.sum_dim(k, true)?;",
        "        g = g.narrow(k, 0, 1)?;",
    ),
    "unbroadcast : taille différente de 1 acceptée": (
        "        if d != 1 {\n            return Err(refus());",
        "        if d == 0 {\n            return Err(refus());",
    ),
    # tenseurs : produits vecteur-jacobienne
    "Var add : gradient du second non réduit": (
        "(b.clone(), unbroadcast(g, val(b).shape())?)",
        "(b.clone(), g.clone())",
    ),
    "Var sub : signe du second oublié": (
        "unbroadcast(&g.map(|x| -x), val(b).shape())",
        "unbroadcast(g, val(b).shape())",
    ),
    "Var mul : gradient non croisé": (
        "(a.clone(), unbroadcast(&g.mul(&val(b))?, val(a).shape())?)",
        "(a.clone(), unbroadcast(&g.mul(&val(a))?, val(a).shape())?)",
    ),
    "Var scale : gradient non mis à l'échelle": (
        "Op::Scale(a, k) => vec![(a.clone(), g.map(|x| x * k))],",
        "Op::Scale(a, _) => vec![(a.clone(), g.clone())],",
    ),
    "matmul : dA sans somme des lots diffusés": (
        "(a.clone(), unbroadcast(&g.matmul(&bt)?, va.shape())?)",
        "(a.clone(), g.matmul(&bt)?)",
    ),
    "matmul : dB ne compte que le premier lot": (
        "(b.clone(), unbroadcast(&at.matmul(g)?, vb.shape())?)",
        "(b.clone(), unbroadcast(&at.matmul(g)?.narrow(0, 0, 1)?, vb.shape())?)",
    ),
    "Var relu : gradient passe en zéro": (
        "|g, x| if x > 0.0 { g } else { 0.0 }",
        "|g, x| if x >= 0.0 { g } else { 0.0 }",
    ),
    "Var tanh : 1 − t au lieu de 1 − t²": (
        "g * (1.0 - t * t)",
        "g * (1.0 - t)",
    ),
    "Var exp : multiplié par l'entrée au lieu de la sortie": (
        "Op::Exp(a) => vec![(a.clone(), g.mul(y)?)],",
        "Op::Exp(a) => vec![(a.clone(), g.mul(&val(a))?)],",
    ),
    "mean_all : valeur = somme": (
        "let m = v.sum_all() / v.numel() as f32;",
        "let m = v.sum_all();",
    ),
    "mean_all : gradient non divisé par n": (
        "g.map(|x| x / n).expand(va.shape())",
        "g.expand(va.shape())",
    ),
    "transpose : gradient remis en forme sans retransposer": (
        "Op::Transpose(a, d0, d1) => vec![(a.clone(), g.transpose(*d0, *d1)?)],",
        "Op::Transpose(a, _, _) => vec![(a.clone(), g.reshape(val(a).shape())?)],",
    ),
    "log_softmax : Σ g oublié": (
        "            let somme = g.sum_dim(d, true)?;",
        "            let somme = g.clone();",
    ),
    "log_softmax : ln Σ exp non retranché": (
        "    decale.sub(&lse)",
        "    let _ = lse;\n    Ok(decale)",
    ),
    "cross_entropy : un-chaud non retranché": (
        "p[i * c + t] -= 1.0;",
        "p[i * c + t] -= 0.0;",
    ),
    "cross_entropy : gradient non divisé par N": (
        "let echelle = g.to_vec()[0] / n as f32;",
        "let echelle = g.to_vec()[0];",
    ),
    "cross_entropy : cible égale au nombre de classes acceptée": (
        ".find(|&(_, &t)| t >= c)",
        ".find(|&(_, &t)| t > c)",
    ),
    # tenseurs : backward, zero_grad, SGD
    "Var backward : gradient de feuille remplacé": (
        "Some(ancien) => ancien.add(&g)?,",
        "Some(_) => g,",
    ),
    "Var backward : contributions d'un nœud partagé écrasées": (
        "Some(deja) => deja.add(&gp)?,",
        "Some(_) => gp,",
    ),
    "Var backward : scalaire non exigé": (
        "if self.value().numel() != 1 {",
        "if self.value().numel() == 0 {",
    ),
    "Var zero_grad sans effet": (
        "self.0.borrow_mut().grad = None;",
        "let _ = self.0.borrow_mut().grad.as_mut();",
    ),
    "sgd : pas dans le sens du gradient": (
        "Some(g) => n.value.sub(&g.map(|x| x * lr))?,",
        "Some(g) => n.value.add(&g.map(|x| x * lr))?,",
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
