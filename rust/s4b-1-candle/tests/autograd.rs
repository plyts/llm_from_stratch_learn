//! Les calculs de S4a-3 construits avec candle : candle rend les gradients, comparés à PyTorch.

mod common;

use candle_core::{DType, Tensor, Var};
use common::{dev, forme, lire, proches, tenseur, valeurs};
use s4b1::calculs::{self, Mlp};

fn var(nom: &str) -> Var {
    Var::from_tensor(&tenseur("S4a-3", nom)).unwrap()
}

fn grad(g: &candle_core::backprop::GradStore, v: &Var, nom: &str) {
    let t = g.get(v).unwrap_or_else(|| panic!("{nom} : aucun gradient"));
    assert_eq!(t.dims(), forme("S4a-3", nom).as_slice(), "{nom} : forme");
    proches(&lire(t), &valeurs("S4a-3", nom), nom);
}

#[test]
fn expression_scalaire() {
    let s = |n: &str| Var::new(valeurs("S4a-3", n)[0] as f32, &dev()).unwrap();
    let (a, b, c) = (s("sc.entree_a"), s("sc.entree_b"), s("sc.entree_c"));
    let f = calculs::expression(&a, &b, &c).unwrap();
    proches(&lire(&f), &valeurs("S4a-3", "sc.f"), "f");
    let g = f.backward().unwrap();
    grad(&g, &a, "sc.grad_a");
    grad(&g, &b, "sc.grad_b");
    grad(&g, &c, "sc.grad_c");
}

#[test]
fn diffusion() {
    let (x, y) = (var("br.x"), var("br.y"));
    let g = calculs::diffusion(&x, &y).unwrap().backward().unwrap();
    grad(&g, &x, "br.grad_x");
    grad(&g, &y, "br.grad_y");
}

#[test]
fn produit_par_lots() {
    let (a, b) = (var("mm.a"), var("mm.b"));
    let g = calculs::produit_lots(&a, &b).unwrap().backward().unwrap();
    grad(&g, &a, "mm.grad_a");
    grad(&g, &b, "mm.grad_b");
}

#[test]
fn log_softmax_pondere() {
    let x = var("ls.x");
    let w = tenseur("S4a-3", "ls.w");
    let g = calculs::log_softmax_pondere(&x, &w)
        .unwrap()
        .backward()
        .unwrap();
    grad(&g, &x, "ls.grad_x");
}

#[test]
fn transpose_reshape_produit() {
    let (x, m) = (var("tr.x"), var("tr.m"));
    let perte = calculs::transpose_produit(&x, &m).unwrap();
    proches(&lire(&perte), &valeurs("S4a-3", "tr.perte"), "tr.perte");
    let g = perte.backward().unwrap();
    grad(&g, &x, "tr.grad_x");
    grad(&g, &m, "tr.grad_m");
}

fn mlp() -> (Mlp, Tensor, Tensor) {
    let m = Mlp {
        w1: var("mlp.w1"),
        b1: var("mlp.b1"),
        w2: var("mlp.w2"),
        b2: var("mlp.b2"),
    };
    let x = tenseur("S4a-3", "mlp.x");
    let cibles = tenseur("S4a-3", "mlp.cibles").to_dtype(DType::U32).unwrap();
    (m, x, cibles)
}

#[test]
fn gradients_du_mlp() {
    let (m, x, cibles) = mlp();
    let perte = m.perte(&x, &cibles).unwrap();
    proches(
        &lire(&perte),
        &valeurs("S4a-3", "mlp.pertes_sgd")[..1],
        "perte initiale",
    );
    let g = perte.backward().unwrap();
    grad(&g, &m.w1, "mlp.grad_w1");
    grad(&g, &m.b1, "mlp.grad_b1");
    grad(&g, &m.w2, "mlp.grad_w2");
    grad(&g, &m.b2, "mlp.grad_b2");
}

#[test]
fn trois_pas_de_sgd() {
    let (m, x, cibles) = mlp();
    let pertes = calculs::sgd(&m, &x, &cibles, 0.5, 3).unwrap();
    let pertes: Vec<f64> = pertes.iter().map(|&p| f64::from(p)).collect();
    proches(&pertes, &valeurs("S4a-3", "mlp.pertes_sgd"), "pertes");
    proches(
        &lire(m.b2.as_tensor()),
        &valeurs("S4a-3", "mlp.b2_apres"),
        "b2 après trois pas",
    );
}
