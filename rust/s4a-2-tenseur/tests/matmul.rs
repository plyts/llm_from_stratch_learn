//! 4.7 : réductions et produit matriciel (lots diffusés).

mod common;

use common::{assert_dore, tenseur};
use s4a2::{Tensor, TensorError};

#[test]
fn produit_de_deux_matrices() {
    let c = tenseur("mm.a").matmul(&tenseur("mm.b")).unwrap();
    assert_dore(&c, "mm.a_b");
}

#[test]
fn produit_avec_une_vue_transposee() {
    let at = tenseur("mm.a").transpose(0, 1).unwrap();
    assert_dore(&at.matmul(&tenseur("mm.f")).unwrap(), "mm.at_f");
}

#[test]
fn produit_par_lots_diffuses() {
    // [2, 1, 3, 4] @ [5, 4, 2] -> [2, 5, 3, 2]
    assert_dore(&tenseur("mm.c").matmul(&tenseur("mm.d")).unwrap(), "mm.c_d");
}

#[test]
fn produit_plus_grand() {
    assert_dore(&tenseur("mm.g").matmul(&tenseur("mm.h")).unwrap(), "mm.g_h");
}

#[test]
fn produit_d_une_tranche() {
    // lignes 4 à 6 de g : une vue avec un décalage ; résultat = lignes 4 à 6 de g @ h
    let g = tenseur("mm.g").narrow(0, 4, 3).unwrap();
    let attendu = tenseur("mm.g_h").narrow(0, 4, 3).unwrap();
    common::assert_close(
        &g.matmul(&tenseur("mm.h")).unwrap().to_vec(),
        &attendu.to_vec(),
        "g[4..7] @ h",
    );
    // et une tranche de colonnes de h : décalage dans le second facteur
    let h = tenseur("mm.h").narrow(1, 5, 4).unwrap();
    let attendu = tenseur("mm.g_h").narrow(1, 5, 4).unwrap();
    common::assert_close(
        &tenseur("mm.g").matmul(&h).unwrap().to_vec(),
        &attendu.to_vec(),
        "g @ h[:, 5..9]",
    );
}

#[test]
fn produits_refuses() {
    let (a, b) = (tenseur("mm.a"), tenseur("mm.b"));
    assert_eq!(
        b.matmul(&b).unwrap_err(),
        TensorError::Matmul {
            left: vec![5, 2],
            right: vec![5, 2]
        }
    );
    let v = Tensor::from_vec(vec![1.0; 5], &[5]).unwrap();
    assert_eq!(
        a.matmul(&v).unwrap_err(),
        TensorError::Matmul {
            left: vec![3, 5],
            right: vec![5]
        }
    );
    // un vecteur à gauche non plus (PyTorch le traiterait comme une ligne ; pas ce tenseur)
    assert_eq!(
        v.matmul(&b).unwrap_err(),
        TensorError::Matmul {
            left: vec![5],
            right: vec![5, 2]
        }
    );
    assert_eq!(
        TensorError::Matmul {
            left: vec![5, 2],
            right: vec![5, 2]
        }
        .to_string(),
        "produit matriciel impossible : [5, 2] @ [5, 2]"
    );
}

#[test]
fn sommes_maximum_moyenne() {
    let r = tenseur("red.x");
    assert_dore(&r.sum_dim(0, true).unwrap(), "red.somme0_garde");
    assert_dore(&r.sum_dim(2, false).unwrap(), "red.somme2");
    assert_dore(&r.max_dim(1, true).unwrap(), "red.max1_garde");
    assert_dore(&r.mean_dim(2, false).unwrap(), "red.moyenne2");
    let (_, v) = common::dore("red.x");
    assert!((r.sum_all() - v.iter().sum::<f32>()).abs() <= common::TOL);
}

#[test]
fn reduction_d_une_vue() {
    let r = tenseur("red.x");
    let t = r.transpose(0, 2).unwrap(); // [4, 3, 2]
    // somme sur la dimension 0 de la vue = somme sur la dimension 2 de l'original, transposée
    let attendu = r.sum_dim(2, false).unwrap().transpose(0, 1).unwrap();
    assert_eq!(t.sum_dim(0, false).unwrap().to_vec(), attendu.to_vec());
    assert_eq!(
        r.sum_dim(3, true).unwrap_err(),
        TensorError::DimOutOfRange { dim: 3, ndim: 3 }
    );
}
