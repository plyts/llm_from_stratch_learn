"""Solutions de référence de la porte S4a-4 (verrou d'honneur : ne pas lire avant d'avoir réussi).

Les réponses de référence sont calculées en Python ; le code Rust ci-dessous est celui qu'écrirait
l'élève. `tests/test_portes.py` le compile avec le harnais et vérifie qu'il ouvre chaque fragment ;
`tests/test_s4a_4_porte.py` vérifie que les références Python et Rust donnent les mêmes réponses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s4a_4 as g

ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

REFERENCE_RS = (
    """//! Porte S4a-4 : solution de référence.

/// E3 : y = x · W + b, W rangée (n_in, n_out) ; pour chaque k, x[i][k] fois la ligne k de W.
pub fn conv1d(x: &[f32], w: &[f32], b: &[f32], n_in: usize) -> Vec<f32> {
    let n_out = b.len();
    let mut y = Vec::with_capacity(x.len() / n_in * n_out);
    for ligne in x.chunks_exact(n_in) {
        let debut = y.len();
        y.extend_from_slice(b);
        for (k, &xk) in ligne.iter().enumerate() {
            for j in 0..n_out {
                y[debut + j] += xk * w[k * n_out + j];
            }
        }
    }
    y
}

/// E4 : tête h = colonnes h·hd..(h+1)·hd ; scores / √hd ; la position i voit 0..=i.
pub fn causal_attention(qkv: &[f32], t: usize, d: usize, n_head: usize) -> Vec<f32> {
    let hd = d / n_head;
    let echelle = 1.0 / (hd as f32).sqrt();
    let q = |i: usize, c: usize| qkv[i * 3 * d + c];
    let k = |j: usize, c: usize| qkv[j * 3 * d + d + c];
    let v = |j: usize, c: usize| qkv[j * 3 * d + 2 * d + c];
    let mut out = vec![0.0f32; t * d];
    for h in 0..n_head {
        let cols = h * hd..(h + 1) * hd;
        for i in 0..t {
            let scores: Vec<f32> = (0..=i)
                .map(|j| cols.clone().map(|c| q(i, c) * k(j, c)).sum::<f32>() * echelle)
                .collect();
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
            let z: f32 = e.iter().sum();
            for c in cols.clone() {
                out[i * d + c] = (0..=i).map(|j| e[j] / z * v(j, c)).sum();
            }
        }
    }
    out
}

/// E5 : tri (logit décroissant, puis id croissant), top-k, poids f64, somme cumulée.
pub fn sample(logits: &[f32], temperature: f64, top_k: usize, u: f64) -> usize {
    let mut ordre: Vec<usize> = (0..logits.len()).collect();
    ordre.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    ordre.truncate(top_k);
    let max = f64::from(logits[ordre[0]]);
    let poids: Vec<f64> = ordre
        .iter()
        .map(|&i| ((f64::from(logits[i]) - max) / temperature).exp())
        .collect();
    let cible = u * poids.iter().sum::<f64>();
    let mut cumul = 0.0;
    for (&i, p) in ordre.iter().zip(&poids) {
        cumul += p;
        if cible < cumul {
            return i;
        }
    }
    ordre[ordre.len() - 1]
}

/// E6 : `out` mutable, et la LayerNorm juste.
"""
    + g.LN_CORRECT
)


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    return {
        "E1": g.e1_answer(ex["E1"]["donnees"]),
        "E2": g.e2_answer(ex["E2"]["donnees"]),
        "E3": g.e3_answer(ex["E3"]["donnees"]),
        "E4": g.e4_answer(ex["E4"]["donnees"]),
        "E5": g.e5_answer(ex["E5"]["donnees"]),
        "E6": g.e6_answer(ex["E6"]["donnees"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte" / "src").mkdir(parents=True, exist_ok=True)
    (dest / "porte" / "Cargo.toml").write_text(g.CARGO_TOML, encoding="utf-8")
    (dest / "porte" / "src" / "lib.rs").write_text(REFERENCE_RS, encoding="utf-8")
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E2", "E7", "E8")) + "\n",
        encoding="utf-8",
    )
