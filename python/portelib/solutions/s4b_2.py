"""Solutions de référence de la porte S4b-2 (verrou d'honneur : ne pas lire avant d'avoir réussi).

Les réponses de référence sont calculées en Python ; le code Rust ci-dessous, avec candle, est celui
qu'écrirait l'élève. `tests/test_portes.py` le compile avec le harnais et vérifie qu'il ouvre chaque
fragment ; `tests/test_s4b_2_porte.py` vérifie que les références Python et Rust donnent les mêmes
réponses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s4b_2 as g

ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

REFERENCE_RS = (
    """//! Porte S4b-2 : solution de référence.

use candle_core::{D, DType, Device, Result, Tensor};

/// E3 : fréquences de Llama 3.1 en f64, tables cos et sin, rotation par moitiés.
pub fn rope_llama3(
    x: &[f32],
    h: usize,
    t: usize,
    dim: usize,
    debut: usize,
    theta: f64,
    reglages: [f64; 4],
) -> Result<Vec<f32>> {
    let dev = Device::Cpu;
    let [facteur, bas, haut, contexte] = reglages;
    let freqs: Vec<f64> = (0..dim / 2)
        .map(|i| {
            let f = theta.powf(-2.0 * i as f64 / dim as f64);
            let onde = 2.0 * std::f64::consts::PI / f;
            if onde < contexte / haut {
                f
            } else if onde > contexte / bas {
                f / facteur
            } else {
                let s = (contexte / onde - bas) / (haut - bas);
                (1.0 - s) * f / facteur + s * f
            }
        })
        .collect();
    let angles: Vec<f64> = (0..t)
        .flat_map(|p| freqs.iter().map(move |f| (debut + p) as f64 * f))
        .collect();
    let table = |g: fn(f64) -> f64| -> Result<Tensor> {
        let v: Vec<f32> = angles.iter().map(|&a| g(a) as f32).collect();
        Tensor::from_vec(v, (t, dim / 2), &dev)
    };
    let (c, s) = (table(f64::cos)?, table(f64::sin)?);
    let x = Tensor::from_slice(x, (h, t, dim), &dev)?;
    let a = x.narrow(2, 0, dim / 2)?;
    let b = x.narrow(2, dim / 2, dim / 2)?;
    let ra = (a.broadcast_mul(&c)? - b.broadcast_mul(&s)?)?;
    let rb = (a.broadcast_mul(&s)? + b.broadcast_mul(&c)?)?;
    Tensor::cat(&[ra, rb], 2)?.flatten_all()?.to_vec1::<f32>()
}

/// E4 : têtes kv répétées à la suite, masque décalé de tk − tq, échelle 1/√d.
#[allow(clippy::too_many_arguments)]
pub fn attention_gqa(
    q: &[f32],
    hq: usize,
    tq: usize,
    k: &[f32],
    v: &[f32],
    hkv: usize,
    tk: usize,
    d: usize,
) -> Result<Vec<f32>> {
    let dev = Device::Cpu;
    let g = hq / hkv;
    let q = Tensor::from_slice(q, (hq, tq, d), &dev)?;
    let etendre = |x: &[f32]| -> Result<Tensor> {
        Tensor::from_slice(x, (hkv, tk, d), &dev)?
            .unsqueeze(1)?
            .broadcast_as((hkv, g, tk, d))?
            .reshape((hq, tk, d))
    };
    let (k, v) = (etendre(k)?, etendre(v)?);
    let scores = (q.matmul(&k.t()?)? / (d as f64).sqrt())?;
    let masque: Vec<u8> = (0..tq)
        .flat_map(|a| (0..tk).map(move |j| u8::from(j <= tk - tq + a)))
        .collect();
    let masque = Tensor::from_vec(masque, (tq, tk), &dev)?.broadcast_as(scores.shape())?;
    let moins_inf = Tensor::new(f32::NEG_INFINITY, &dev)?.broadcast_as(scores.shape())?;
    let poids = candle_nn::ops::softmax(&masque.where_cond(&scores, &moins_inf)?, D::Minus1)?;
    poids.matmul(&v)?.flatten_all()?.to_vec1::<f32>()
}

/// E5 : le biais choisit (groupes, puis experts), les poids viennent de s seul.
pub fn router(
    s: &[f32],
    biais: &[f32],
    groupes: usize,
    gardes: usize,
    k: usize,
    echelle: f64,
) -> Vec<(usize, f32)> {
    let ch: Vec<f64> = s
        .iter()
        .zip(biais)
        .map(|(&a, &b)| f64::from(a) + f64::from(b))
        .collect();
    let par = ch.len() / groupes;
    let note = |g: usize| -> f64 {
        let mut v = ch[g * par..(g + 1) * par].to_vec();
        v.sort_by(|a, b| b.total_cmp(a));
        v.iter().take(2).sum()
    };
    let mut ordre: Vec<usize> = (0..groupes).collect();
    ordre.sort_by(|&a, &b| note(b).total_cmp(&note(a)));
    let gardes = &ordre[..gardes];
    let mut permis: Vec<usize> = (0..ch.len())
        .filter(|e| gardes.contains(&(e / par)))
        .collect();
    permis.sort_by(|&a, &b| ch[b].total_cmp(&ch[a]));
    let choisis = &permis[..k];
    let total: f64 = choisis.iter().map(|&e| f64::from(s[e])).sum();
    choisis
        .iter()
        .map(|&e| (e, (f64::from(s[e]) / total * echelle) as f32))
        .collect()
}

/// E6 : le `?` qui manquait, et la fonction juste.
#[allow(clippy::too_many_arguments)]
"""
    + g.MLP_CORRECT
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
