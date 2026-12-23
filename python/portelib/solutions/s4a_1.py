"""Solutions de référence de la porte S4a-1 (verrou d'honneur : ne pas lire avant d'avoir réussi).

Les réponses de référence sont calculées en Python (float64) ; le code Rust ci-dessous est celui
qu'écrirait l'élève. `tests/test_portes.py` le compile avec le harnais et vérifie qu'il ouvre
chaque fragment : la référence Rust et la référence Python donnent les mêmes réponses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s4a_1 as g

ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]

REFERENCE_RS = (
    """//! Porte S4a-1 : solution de référence.

/// E2 : on retire le maximum de chaque xᵢ ET dans la somme.
pub fn log_softmax(xs: &[f32]) -> Vec<f32> {
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = xs.iter().map(|&x| (x - max).exp()).sum::<f32>().ln();
    xs.iter().map(|&x| x - max - lse).collect()
}

/// E3
pub trait Schedule {
    fn lr(&self, step: usize) -> f32;
}

pub struct WarmupCosine {
    pub base: f32,
    pub min_lr: f32,
    pub warmup: usize,
    pub total: usize,
}

impl Schedule for WarmupCosine {
    fn lr(&self, step: usize) -> f32 {
        if step < self.warmup {
            return self.base * (step + 1) as f32 / self.warmup as f32;
        }
        let span = (self.total - self.warmup).max(1) as f32;
        let p = ((step - self.warmup) as f32 / span).min(1.0);
        self.min_lr + 0.5 * (self.base - self.min_lr) * (1.0 + (std::f32::consts::PI * p).cos())
    }
}

/// E4
#[derive(Debug, Clone, PartialEq)]
pub enum TopKError {
    Empty,
    KTooLarge { k: usize, n: usize },
    NotFinite { index: usize },
}

pub fn top_k(logits: &[f32], k: usize) -> Result<Vec<usize>, TopKError> {
    let n = logits.len();
    if n == 0 {
        return Err(TopKError::Empty);
    }
    if k > n {
        return Err(TopKError::KTooLarge { k, n });
    }
    if let Some(index) = logits.iter().position(|x| !x.is_finite()) {
        return Err(TopKError::NotFinite { index });
    }
    let mut idx: Vec<usize> = (0..n).collect();
    // tri stable : à valeur égale, l'ordre des indices est gardé
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(k);
    Ok(idx)
}

/// E5 : chaque ligne est empruntée seule (row.iter_mut()), variance divisée par cols.
"""
    + g.LN_CORRECT
)


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    return {
        "E1": [g.EXTRAITS[i][1] for i in ex["E1"]["donnees"]["idx"]],
        "E2": g.e2_answer(ex["E2"]["donnees"]),
        "E3": g.e3_answer(ex["E3"]["donnees"]),
        "E4": g.e4_answer(ex["E4"]["donnees"]),
        "E5": g.e5_answer(ex["E5"]["donnees"]),
        "E6": jeton_tuteur(gate["porte"], "E6", ex["E6"]["donnees"]["sel_tuteur"]),
        "E7": [g.ANKI_POOL[i][1] for i in ex["E7"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte" / "src").mkdir(parents=True, exist_ok=True)
    (dest / "porte" / "Cargo.toml").write_text(g.CARGO_TOML, encoding="utf-8")
    (dest / "porte" / "src" / "lib.rs").write_text(REFERENCE_RS, encoding="utf-8")
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E6", "E7")) + "\n",
        encoding="utf-8",
    )
