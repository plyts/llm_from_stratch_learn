"""Solutions de référence de la porte S4a-2 (verrou d'honneur : ne pas lire avant d'avoir réussi).

Les réponses de référence sont calculées en Python ; le code Rust ci-dessous est celui qu'écrirait
l'élève. `tests/test_portes.py` le compile avec le harnais et vérifie qu'il ouvre chaque fragment ;
`tests/test_s4a_2_porte.py` vérifie que les références Python et Rust donnent les mêmes réponses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s4a_2 as g

ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

REFERENCE_RS = (
    """//! Porte S4a-2 : solution de référence.

/// Les n-uplets d'indices de `shape`, ligne par ligne (la dernière dimension varie le plus vite).
fn indices(shape: &[usize]) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    if shape.contains(&0) {
        return out;
    }
    let mut idx = vec![0; shape.len()];
    loop {
        out.push(idx.clone());
        let mut k = shape.len();
        loop {
            if k == 0 {
                return out;
            }
            k -= 1;
            idx[k] += 1;
            if idx[k] < shape[k] {
                break;
            }
            idx[k] = 0;
        }
    }
}

/// E3 : position = décalage + Σ indice × stride.
pub fn gather(data: &[f32], shape: &[usize], strides: &[usize], offset: usize) -> Vec<f32> {
    indices(shape)
        .iter()
        .map(|idx| data[offset + idx.iter().zip(strides).map(|(i, s)| i * s).sum::<usize>()])
        .collect()
}

/// E4 : un tenseur contigu se lit comme [outer, n, inner] ; un maximum par fibre.
pub fn softmax_dim(data: &[f32], shape: &[usize], dim: usize) -> Vec<f32> {
    let outer: usize = shape[..dim].iter().product();
    let n = shape[dim];
    let inner: usize = shape[dim + 1..].iter().product();
    let mut out = vec![0.0f32; data.len()];
    for o in 0..outer {
        for i in 0..inner {
            let pos = |k: usize| (o * n + k) * inner + i;
            let max = (0..n).map(|k| data[pos(k)]).fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = (0..n).map(|k| (data[pos(k)] - max).exp()).sum();
            for k in 0..n {
                out[pos(k)] = (data[pos(k)] - max).exp() / total;
            }
        }
    }
    out
}

/// E5 : lots alignés à droite ; une taille 1 a un pas nul.
pub fn matmul_broadcast(
    a: &[f32],
    a_shape: &[usize],
    b: &[f32],
    b_shape: &[usize],
) -> Option<(Vec<usize>, Vec<f32>)> {
    let (na, nb) = (a_shape.len(), b_shape.len());
    if na < 2 || nb < 2 || a_shape[na - 1] != b_shape[nb - 2] {
        return None;
    }
    let (m, k, n) = (a_shape[na - 2], a_shape[na - 1], b_shape[nb - 1]);
    let (la, lb) = (&a_shape[..na - 2], &b_shape[..nb - 2]);
    let r = la.len().max(lb.len());
    // taille de la dimension de lot d (sur r) d'un facteur, 1 si elle manque à gauche
    let taille = |l: &[usize], d: usize| if d + l.len() >= r { l[d + l.len() - r] } else { 1 };
    let mut lot = Vec::with_capacity(r + 2);
    for d in 0..r {
        let (x, y) = (taille(la, d), taille(lb, d));
        lot.push(if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            return None;
        });
    }
    let pas = |l: &[usize], bloc: usize| {
        let (mut p, mut acc) = (vec![0; r], bloc);
        for d in (0..r).rev() {
            let t = taille(l, d);
            p[d] = if t == 1 { 0 } else { acc };
            acc *= t;
        }
        p
    };
    let (pa, pb) = (pas(la, m * k), pas(lb, k * n));
    let mut out = Vec::new();
    for idx in indices(&lot) {
        let ba: usize = idx.iter().zip(&pa).map(|(i, p)| i * p).sum();
        let bb: usize = idx.iter().zip(&pb).map(|(i, p)| i * p).sum();
        for i in 0..m {
            for j in 0..n {
                out.push((0..k).map(|p| a[ba + i * k + p] * b[bb + p * n + j]).sum());
            }
        }
    }
    lot.extend([m, n]);
    Some((lot, out))
}

/// E6 : `out` mutable, et la fonction juste.
"""
    + g.SOMME_CORRECTE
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
