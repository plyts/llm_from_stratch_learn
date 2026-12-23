//! 4.6 : diffusion (broadcasting) des opérations élément par élément.

mod common;

use common::{assert_dore, tenseur};
use s4a2::{Tensor, TensorError, broadcast_shapes};

#[test]
fn formes_diffusees() {
    assert_eq!(
        broadcast_shapes(&[3, 1, 4], &[2, 1]).unwrap(),
        vec![3, 2, 4]
    );
    assert_eq!(broadcast_shapes(&[], &[2, 3]).unwrap(), vec![2, 3]);
    assert_eq!(broadcast_shapes(&[5, 1], &[1, 0]).unwrap(), vec![5, 0]);
    assert_eq!(
        broadcast_shapes(&[3], &[4]).unwrap_err(),
        TensorError::Broadcast {
            left: vec![3],
            right: vec![4]
        }
    );
    assert_eq!(
        TensorError::Broadcast {
            left: vec![3],
            right: vec![4]
        }
        .to_string(),
        "formes [3] et [4] non diffusables"
    );
}

#[test]
fn addition_et_produit_diffuses() {
    let (x, y) = (tenseur("diff.x"), tenseur("diff.y"));
    assert_dore(&x.add(&y).unwrap(), "diff.x_plus_y");
    assert_dore(&x.mul(&y).unwrap(), "diff.x_fois_y");
    // la diffusion est symétrique
    assert_dore(&y.add(&x).unwrap(), "diff.x_plus_y");
}

#[test]
fn soustraction_et_division_diffusees() {
    let (u, v) = (tenseur("diff.u"), tenseur("diff.v"));
    assert_dore(&u.sub(&v).unwrap(), "diff.u_moins_v");
    assert_dore(&u.div(&v).unwrap(), "diff.u_div_v");
}

#[test]
fn diffusion_sur_une_vue() {
    let x = tenseur("diff.x").transpose(0, 2).unwrap(); // [4, 1, 3], non contigu
    let u = tenseur("diff.u").reshape(&[4, 1, 1]).unwrap();
    assert_dore(&x.add(&u).unwrap(), "diff.xt_plus_u");
}

#[test]
fn le_resultat_est_neuf_et_contigu() {
    let (x, y) = (tenseur("diff.x"), tenseur("diff.y"));
    let s = x.add(&y).unwrap();
    assert!(s.is_contiguous() && !s.shares_storage(&x));
}

#[test]
fn scalaire_et_map() {
    let x = tenseur("diff.x");
    let deux = Tensor::scalar(2.0);
    let fois_deux = x.mul(&deux).unwrap();
    assert_eq!(fois_deux.to_vec(), x.map(|v| 2.0 * v).to_vec());
    assert_eq!(
        x.add(&tenseur("vue.a")).unwrap_err(),
        TensorError::Broadcast {
            left: vec![3, 1, 4],
            right: vec![2, 3, 4]
        }
    );
}
