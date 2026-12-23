//! 4.7 : un petit MLP, entropie croisée, trois pas de SGD, comparés à PyTorch.

mod common;

use common::{assert_grad, assert_proche, cibles, dore, var};
use s4a2::Tensor;
use s4a3::{AutogradError, Var, sgd_step};

struct Mlp {
    w1: Var,
    b1: Var,
    w2: Var,
    b2: Var,
}

impl Mlp {
    fn dore() -> Mlp {
        Mlp {
            w1: var("mlp.w1"),
            b1: var("mlp.b1"),
            w2: var("mlp.w2"),
            b2: var("mlp.b2"),
        }
    }

    fn params(&self) -> [Var; 4] {
        [
            self.w1.clone(),
            self.b1.clone(),
            self.w2.clone(),
            self.b2.clone(),
        ]
    }

    fn perte(&self, x: &Var, y: &[usize]) -> Result<Var, AutogradError> {
        let h = x.matmul(&self.w1)?.add(&self.b1)?.relu();
        h.matmul(&self.w2)?.add(&self.b2)?.cross_entropy(y)
    }
}

#[test]
fn perte_et_gradients_contre_pytorch() {
    let (mlp, x, y) = (Mlp::dore(), var("mlp.x"), cibles("mlp.cibles"));
    let l = mlp.perte(&x, &y).unwrap();
    assert_proche(&l.value().to_vec(), &dore("mlp.pertes_sgd").1[..1], "perte");
    l.backward().unwrap();
    assert_grad(&mlp.w1, "mlp.grad_w1");
    assert_grad(&mlp.b1, "mlp.grad_b1");
    assert_grad(&mlp.w2, "mlp.grad_w2");
    assert_grad(&mlp.b2, "mlp.grad_b2");
}

#[test]
fn trois_pas_de_sgd() {
    let (mlp, x, y) = (Mlp::dore(), var("mlp.x"), cibles("mlp.cibles"));
    let mut pertes = Vec::new();
    for _ in 0..3 {
        for p in mlp.params() {
            p.zero_grad();
        }
        let l = mlp.perte(&x, &y).unwrap();
        pertes.push(l.value().to_vec()[0]);
        l.backward().unwrap();
        sgd_step(&mlp.params(), 0.5).unwrap();
    }
    pertes.push(mlp.perte(&x, &y).unwrap().value().to_vec()[0]);
    assert_proche(&pertes, &dore("mlp.pertes_sgd").1, "pertes");
    assert_proche(
        &mlp.b2.value().to_vec(),
        &dore("mlp.b2_apres").1,
        "b2 après 3 pas",
    );
}

#[test]
fn sgd_sans_gradient_ne_change_rien() {
    let p = Var::new(Tensor::from_vec(vec![1.0, 2.0], &[2]).unwrap());
    sgd_step(std::slice::from_ref(&p), 0.5).unwrap();
    assert_eq!(p.value().to_vec(), vec![1.0, 2.0]);
}

#[test]
fn entropie_croisee_erreurs() {
    let logits = Var::new(Tensor::zeros(&[6, 3]));
    assert_eq!(
        logits.cross_entropy(&[0, 1, 2, 0, 1]).unwrap_err(),
        AutogradError::TargetCount {
            expected: 6,
            got: 5
        }
    );
    assert_eq!(
        logits.cross_entropy(&[0, 1, 3, 0, 1, 2]).unwrap_err(),
        AutogradError::TargetOutOfRange {
            index: 2,
            target: 3,
            classes: 3
        }
    );
    let vecteur = Var::new(Tensor::zeros(&[6]));
    assert_eq!(
        vecteur.cross_entropy(&[0; 6]).unwrap_err(),
        AutogradError::NotMatrix(vec![6])
    );
    assert_eq!(
        AutogradError::TargetCount {
            expected: 6,
            got: 5
        }
        .to_string(),
        "5 cibles pour 6 lignes de logits"
    );
    assert_eq!(
        AutogradError::TargetOutOfRange {
            index: 2,
            target: 3,
            classes: 3
        }
        .to_string(),
        "cible 3 (ligne 2) hors des 3 classes"
    );
    assert_eq!(
        AutogradError::NotMatrix(vec![6]).to_string(),
        "entropie croisée : logits de forme [6], il faut [N, C]"
    );
}

#[test]
fn entropie_croisee_de_logits_uniformes() {
    // logits tous égaux : perte ln(C), gradient (1/C − 1 sur la cible) / N
    let logits = Var::new(Tensor::zeros(&[2, 4]));
    let l = logits.cross_entropy(&[1, 3]).unwrap();
    assert_proche(&l.value().to_vec(), &[4f32.ln()], "ln 4");
    l.backward().unwrap();
    let g = logits.grad().unwrap().to_vec();
    let (a, b) = (0.25 / 2.0, (0.25 - 1.0) / 2.0);
    assert_proche(&g, &[a, b, a, a, a, a, a, b], "gradient");
}
