//! Softmax, entropie croisée, normes et GELU écrites avec les opérations de base de candle,
//! contre les valeurs de S4a-1 (PyTorch, float64) et contre `candle_nn`.

mod common;

use candle_core::{D, DType, Tensor};
use common::{dev, lire, proches, valeurs, vecteur};
use s4b1::ops;

#[test]
fn softmax_stable_comme_pytorch() {
    for i in 0..4 {
        let x = vecteur("S4a-1", &format!("softmax.entree.{i}"));
        let s = ops::softmax(&x, 0).unwrap();
        proches(
            &lire(&s),
            &valeurs("S4a-1", &format!("softmax.sortie.{i}")),
            &format!("softmax {i}"),
        );
    }
}

#[test]
fn softmax_sur_la_derniere_dimension_comme_candle_nn() {
    let x = Tensor::arange(0f32, 24., &dev())
        .unwrap()
        .reshape((2, 3, 4))
        .unwrap()
        .affine(0.75, -6.0)
        .unwrap();
    let attendu = lire(&candle_nn::ops::softmax_last_dim(&x).unwrap());
    proches(
        &lire(&ops::softmax(&x, 2).unwrap()),
        &attendu,
        "softmax dim 2",
    );
    let attendu1 = lire(&candle_nn::ops::softmax(&x, 1).unwrap());
    proches(
        &lire(&ops::softmax(&x, 1).unwrap()),
        &attendu1,
        "softmax dim 1",
    );
    let ls = lire(&candle_nn::ops::log_softmax(&x, D::Minus1).unwrap());
    proches(&lire(&ops::log_softmax(&x, 2).unwrap()), &ls, "log_softmax");
}

#[test]
fn entropie_croisee_comme_pytorch() {
    for i in 0..3 {
        let logits = vecteur("S4a-1", &format!("ce.logits.{i}"))
            .unsqueeze(0)
            .unwrap();
        let c = valeurs("S4a-1", &format!("ce.cible.{i}"))[0] as u32;
        let cibles = Tensor::new(&[c], &dev()).unwrap();
        let perte = ops::entropie_croisee(&logits, &cibles).unwrap();
        assert_eq!(perte.dims(), &[] as &[usize], "la perte est un scalaire");
        proches(
            &lire(&perte),
            &valeurs("S4a-1", &format!("ce.perte.{i}")),
            &format!("entropie croisée {i}"),
        );
    }
}

#[test]
fn entropie_croisee_moyenne_sur_le_lot_comme_candle_nn() {
    let logits = Tensor::new(
        &[
            [2.0f32, -1.0, 0.5],
            [0.0, 0.0, 3.0],
            [-2.0, 4.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        &dev(),
    )
    .unwrap();
    let cibles = Tensor::new(&[0u32, 2, 0, 1], &dev()).unwrap();
    let attendu = lire(&candle_nn::loss::cross_entropy(&logits, &cibles).unwrap());
    let perte = ops::entropie_croisee(&logits, &cibles).unwrap();
    proches(&lire(&perte), &attendu, "entropie croisée sur 4 lignes");
}

#[test]
fn rms_norm_comme_pytorch() {
    let x = vecteur("S4a-1", "rms.entree");
    let eps = valeurs("S4a-1", "rms.eps")[0];
    proches(
        &lire(&ops::rms_norm(&x, eps).unwrap()),
        &valeurs("S4a-1", "rms.sortie"),
        "rms_norm",
    );
}

#[test]
fn gelu_tanh_comme_pytorch() {
    let x = vecteur("S4a-1", "activation.x");
    proches(
        &lire(&ops::gelu_tanh(&x).unwrap()),
        &valeurs("S4a-1", "gelu_tanh.y"),
        "gelu_tanh",
    );
}

#[test]
fn layer_norm_comme_candle_nn() {
    let x = Tensor::new(
        &[
            [1.0f32, 2.0, 4.0, 8.0],
            [-3.0, 0.5, 0.25, 7.0],
            [5.0, 5.0, 5.0, 5.5],
        ],
        &dev(),
    )
    .unwrap();
    let gamma = Tensor::new(&[1.5f32, -0.5, 2.0, 0.25], &dev()).unwrap();
    let beta = Tensor::new(&[0.1f32, 0.2, -0.3, 0.0], &dev()).unwrap();
    let ln = candle_nn::LayerNorm::new(gamma.clone(), beta.clone(), 1e-5);
    let attendu = lire(&candle_core::Module::forward(&ln, &x).unwrap());
    let calcule = ops::layer_norm(&x, &gamma, &beta, 1e-5).unwrap();
    assert_eq!(calcule.dtype(), DType::F32);
    proches(&lire(&calcule), &attendu, "layer_norm");
}
