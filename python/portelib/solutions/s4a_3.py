"""Solutions de référence de la porte S4a-3 (verrou d'honneur : ne pas lire avant d'avoir réussi).

Les réponses de référence sont calculées en Python ; le code Rust ci-dessous est celui qu'écrirait
l'élève. `tests/test_portes.py` le compile avec le harnais et vérifie qu'il ouvre chaque fragment ;
`tests/test_s4a_3_porte.py` vérifie que les références Python et Rust donnent les mêmes réponses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s4a_3 as g

ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

REFERENCE_RS = (
    """//! Porte S4a-3 : solution de référence.

/// E3 : calcul avant dans l'ordre de la bande, backward à l'envers, gradients additionnés.
pub fn grad_tape(leaves: &[f32], ops: &[(&str, usize, usize)]) -> Vec<f32> {
    let nf = leaves.len();
    let mut vals = leaves.to_vec();
    for &(kind, i, j) in ops {
        let (x, y) = (vals[i], vals[j]);
        vals.push(match kind {
            "add" => x + y,
            "sub" => x - y,
            "mul" => x * y,
            "div" => x / y,
            "tanh" => x.tanh(),
            "exp" => x.exp(),
            "relu" => x.max(0.0),
            _ => panic!("opération inconnue : {kind}"),
        });
    }
    let mut grads = vec![0.0f32; vals.len()];
    grads[vals.len() - 1] = 1.0;
    for (t, &(kind, i, j)) in ops.iter().enumerate().rev() {
        let (g, x, y, s) = (grads[nf + t], vals[i], vals[j], vals[nf + t]);
        match kind {
            "add" => {
                grads[i] += g;
                grads[j] += g;
            }
            "sub" => {
                grads[i] += g;
                grads[j] -= g;
            }
            "mul" => {
                grads[i] += g * y;
                grads[j] += g * x;
            }
            "div" => {
                grads[i] += g / y;
                grads[j] -= g * x / (y * y);
            }
            "tanh" => grads[i] += g * (1.0 - s * s),
            "exp" => grads[i] += g * s,
            "relu" => {
                if x > 0.0 {
                    grads[i] += g;
                }
            }
            _ => unreachable!(),
        }
    }
    grads.truncate(nf);
    grads
}

/// E4 : dA = G Bᵀ pour chaque lot ; dB = Σ_lots Aᵀ G (B a servi à tous les lots).
pub fn matmul_backward(a: &[f32], b: &[f32], g: &[f32], dims: [usize; 4]) -> (Vec<f32>, Vec<f32>) {
    let [nb, m, k, n] = dims;
    let mut da = vec![0.0f32; nb * m * k];
    let mut db = vec![0.0f32; k * n];
    for t in 0..nb {
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    let gij = g[(t * m + i) * n + j];
                    da[(t * m + i) * k + p] += gij * b[p * n + j];
                    db[p * n + j] += a[(t * m + i) * k + p] * gij;
                }
            }
        }
    }
    (da, db)
}

/// E5 : log_softmax stable (max retiré), perte moyenne, gradient (softmax − un-chaud) / n.
pub fn cross_entropy(logits: &[f32], n: usize, c: usize, targets: &[usize]) -> (f32, Vec<f32>) {
    let mut perte = 0.0f32;
    let mut grad = Vec::with_capacity(n * c);
    for (ligne, &t) in logits.chunks(c).zip(targets) {
        let max = ligne.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = ligne.iter().map(|x| (x - max).exp()).collect();
        let s: f32 = e.iter().sum();
        perte -= ligne[t] - max - s.ln();
        for (j, ej) in e.iter().enumerate() {
            let un_chaud = if j == t { 1.0 } else { 0.0 };
            grad.push((ej / s - un_chaud) / n as f32);
        }
    }
    (perte / n as f32, grad)
}

/// E6 : `w` mutable, et la descente juste.
"""
    + g.SGD_CORRECT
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
