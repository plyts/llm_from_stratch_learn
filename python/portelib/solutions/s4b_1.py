"""Solutions de référence de la porte S4b-1 (verrou d'honneur : ne pas lire avant d'avoir réussi).

Les réponses de référence sont calculées en Python ; le code Rust ci-dessous, avec candle, est celui
qu'écrirait l'élève. `tests/test_portes.py` le compile avec le harnais et vérifie qu'il ouvre chaque
fragment ; `tests/test_s4b_1_porte.py` vérifie que les références Python et Rust donnent les mêmes
réponses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s4b_1 as g

ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

REFERENCE_RS = (
    """//! Porte S4b-1 : solution de référence.

use candle_core::{D, DType, Device, Result, Tensor, Var};

/// E3 : candle arrondit au plus proche (égalités vers le pair), comme la crate half.
pub fn arrondis(xs: &[f32]) -> Result<Vec<f32>> {
    let t = Tensor::from_slice(xs, xs.len(), &Device::Cpu)?;
    let mut out = t.to_dtype(DType::BF16)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    out.extend(t.to_dtype(DType::F16)?.to_dtype(DType::F32)?.to_vec1::<f32>()?);
    Ok(out)
}

/// E4 : log-softmax stable (maximum de chaque ligne retiré), gather, moyenne.
pub fn entropie_croisee(logits: &[f32], n: usize, c: usize, cibles: &[u32]) -> Result<f32> {
    let dev = Device::Cpu;
    let x = Tensor::from_slice(logits, (n, c), &dev)?;
    let y = Tensor::from_slice(cibles, n, &dev)?;
    let z = x.broadcast_sub(&x.max_keepdim(1)?)?;
    let ls = z.broadcast_sub(&z.exp()?.sum_keepdim(1)?.log()?)?;
    ls.gather(&y.unsqueeze(1)?, 1)?
        .neg()?
        .mean_all()?
        .to_scalar::<f32>()
}

/// E5 : W est une Var ; backward rend tous les gradients, on lit celui de W.
pub fn gradient(x: &[f32], n: usize, d: usize, w: &[f32], k: usize) -> Result<Vec<f32>> {
    let dev = Device::Cpu;
    let x = Tensor::from_slice(x, (n, d), &dev)?;
    let w = Var::from_slice(w, (d, k), &dev)?;
    let perte = x.matmul(w.as_tensor())?.tanh()?.sqr()?.mean_all()?;
    let grads = perte.backward()?;
    let g = grads
        .get(&w)
        .ok_or_else(|| candle_core::Error::Msg("pas de gradient pour W".into()))?;
    g.flatten_all()?.to_vec1::<f32>()
}

/// E6 : les `?` qui manquaient, et la fonction juste.
"""
    + g.ATTENTION_CORRECTE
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
