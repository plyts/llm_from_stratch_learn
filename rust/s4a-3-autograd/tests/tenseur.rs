//! 4.4 à 4.6 : autograd sur des tenseurs (diffusion, produit par lots, log_softmax, vues).

mod common;

use common::{assert_grad, assert_proche, scalaire, tenseur, var};
use s4a2::{Tensor, TensorError};
use s4a3::{AutogradError, Var, unbroadcast};

fn t(v: Vec<f32>, forme: &[usize]) -> Tensor {
    Tensor::from_vec(v, forme).unwrap()
}

#[test]
fn unbroadcast_somme_les_dimensions_diffusees() {
    let g = t(vec![1.0; 24], &[3, 2, 4]);
    let r = unbroadcast(&g, &[3, 1, 4]).unwrap();
    assert_eq!((r.shape(), r.to_vec()), (&[3, 1, 4][..], vec![2.0; 12]));
    let r = unbroadcast(&g, &[4]).unwrap();
    assert_eq!((r.shape(), r.to_vec()), (&[4][..], vec![6.0; 4]));
    let r = unbroadcast(&g, &[2, 1]).unwrap();
    assert_eq!((r.shape(), r.to_vec()), (&[2, 1][..], vec![12.0; 2]));
    let r = unbroadcast(&g, &[]).unwrap();
    assert_eq!((r.shape(), r.to_vec()), (&[][..], vec![24.0]));
    let r = unbroadcast(&g, &[3, 2, 4]).unwrap();
    assert_eq!(r.to_vec(), g.to_vec());
    assert!(unbroadcast(&g, &[5]).is_err());
}

#[test]
fn diffusion_contre_pytorch() {
    let (x, y) = (var("br.x"), var("br.y"));
    let l = x
        .mul(&y)
        .unwrap()
        .add(&x)
        .unwrap()
        .sub(&y)
        .unwrap()
        .sum_all();
    l.backward().unwrap();
    assert_grad(&x, "br.grad_x");
    assert_grad(&y, "br.grad_y");
}

#[test]
fn produit_par_lots_contre_pytorch() {
    let (a, b) = (var("mm.a"), var("mm.b"));
    let l = a.matmul(&b).unwrap().tanh().sum_all();
    assert_eq!(l.value().shape(), &[] as &[usize]);
    l.backward().unwrap();
    assert_grad(&a, "mm.grad_a");
    assert_grad(&b, "mm.grad_b");
}

#[test]
fn log_softmax_contre_pytorch() {
    let (x, w) = (var("ls.x"), var("ls.w"));
    let l = x.log_softmax().unwrap().mul(&w).unwrap().sum_all();
    l.backward().unwrap();
    assert_grad(&x, "ls.grad_x");
    // chaque ligne de exp(log_softmax) somme à 1
    let p = x.log_softmax().unwrap().exp().value();
    let sommes = p.sum_dim(1, false).unwrap().to_vec();
    assert_proche(&sommes, &[1.0, 1.0], "Σ softmax");
}

#[test]
fn transpose_reshape_contre_pytorch() {
    let (x, m) = (var("tr.x"), var("tr.m"));
    let l = x
        .transpose(0, 2)
        .unwrap()
        .reshape(&[4, 6])
        .unwrap()
        .matmul(&m)
        .unwrap()
        .scale(0.25)
        .exp()
        .mean_all();
    assert_proche(&l.value().to_vec(), &[scalaire("tr.perte")], "perte");
    l.backward().unwrap();
    assert_grad(&x, "tr.grad_x");
    assert_grad(&m, "tr.grad_m");
}

#[test]
fn accumulation_et_zero_grad() {
    let x0 = tenseur("br.x");
    let x = Var::new(x0.clone());
    // L = Σ (x² + x) : x sert trois fois, dL/dx = 2x + 1
    let l = x.mul(&x).unwrap().add(&x).unwrap().sum_all();
    l.backward().unwrap();
    let attendu: Vec<f32> = x0.to_vec().iter().map(|v| 2.0 * v + 1.0).collect();
    assert_eq!(x.grad().unwrap().to_vec(), attendu);
    l.backward().unwrap();
    let double: Vec<f32> = attendu.iter().map(|v| 2.0 * v).collect();
    assert_eq!(x.grad().unwrap().to_vec(), double);
    x.zero_grad();
    assert!(x.grad().is_none());
}

#[test]
fn seules_les_feuilles_gardent_leur_gradient() {
    let x = var("ls.x");
    let y = x.exp();
    let l = y.sum_all();
    l.backward().unwrap();
    assert!(x.is_leaf() && !y.is_leaf());
    assert!(y.grad().is_none());
    assert_eq!(x.grad().unwrap().to_vec(), x.value().map(f32::exp).to_vec());
}

#[test]
fn relu_et_derivee_nulle_en_zero() {
    let x = Var::new(t(vec![-1.0, 0.0, 2.0], &[3]));
    let y = x.relu();
    assert_eq!(y.value().to_vec(), vec![0.0, 0.0, 2.0]);
    y.sum_all().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![0.0, 0.0, 1.0]);
}

#[test]
fn backward_exige_un_scalaire() {
    let x = var("ls.x");
    assert_eq!(x.backward(), Err(AutogradError::NotScalar(vec![2, 5])));
    assert_eq!(
        AutogradError::NotScalar(vec![2, 5]).to_string(),
        "backward demande un scalaire, pas un tenseur de forme [2, 5]"
    );
}

#[test]
fn erreur_de_tenseur_convertie() {
    let (x, y) = (Var::new(Tensor::zeros(&[3])), Var::new(Tensor::zeros(&[4])));
    let attendu = TensorError::Broadcast {
        left: vec![3],
        right: vec![4],
    };
    assert_eq!(
        x.add(&y).unwrap_err(),
        AutogradError::Tensor(attendu.clone())
    );
    assert_eq!(
        AutogradError::from(attendu.clone()).to_string(),
        attendu.to_string()
    );
    let z = Var::new(Tensor::scalar(1.0));
    assert!(matches!(z.log_softmax(), Err(AutogradError::Tensor(_))));
}
