//! Emprunts et propriété : tranches lues (&[f32]), modifiées sur place (&mut [f32]), type qui possède.
mod common;
use common::{assert_close, g32, golden};
use s4a1::*;

#[test]
fn moyenne_et_tranche_vide() {
    assert_eq!(mean(&[1.0, 2.0, 6.0]), Some(3.0));
    assert_eq!(mean(&[-2.5]), Some(-2.5));
    assert_eq!(mean(&[]), None);
}

#[test]
fn argmax_premier_en_cas_d_egalite() {
    assert_eq!(argmax(&[0.1, 3.0, -1.0, 3.0]), Some(1));
    assert_eq!(argmax(&[-5.0, -4.0]), Some(1));
    assert_eq!(argmax(&[]), None);
}

#[test]
fn softmax_egal_a_pytorch() {
    let g = golden();
    for i in 0..4 {
        let x = g32(&g, &format!("softmax.entree.{i}"));
        let want = g32(&g, &format!("softmax.sortie.{i}"));
        assert_close(&softmax(&x), &want, &format!("softmax {i}"));
    }
}

#[test]
fn softmax_stable_sur_de_grands_logits() {
    // exp(1000) déborde en f32 : sans retirer le max, on obtient NaN.
    let p = softmax(&[1000.0, 1001.0, 1002.0]);
    assert!(p.iter().all(|v| v.is_finite()), "{p:?}");
    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
}

#[test]
fn softmax_n_emprunte_que_l_entree() {
    let x = vec![0.5, -1.0, 2.0];
    let p = softmax(&x);
    assert_eq!(x, vec![0.5, -1.0, 2.0], "l'entrée ne doit pas changer");
    assert_eq!(p.len(), 3);
    assert!(softmax(&[]).is_empty());
}

#[test]
fn rms_norm_sur_place_egale_a_pytorch() {
    let g = golden();
    let mut x = g32(&g, "rms.entree");
    let eps = g32(&g, "rms.eps")[0];
    rms_norm_in_place(&mut x, eps);
    assert_close(&x, &g32(&g, "rms.sortie"), "rms");
}

#[test]
fn rms_norm_eps_compte() {
    // sur [0, 0] seul eps évite la division par zéro ; sur un vecteur minuscule, il domine
    let mut z = [0.0f32, 0.0];
    rms_norm_in_place(&mut z, 1e-5);
    assert_eq!(z, [0.0, 0.0]);
    let mut petit = [1e-3f32, -1e-3];
    rms_norm_in_place(&mut petit, 1e-2);
    let attendu = 1e-3 / (1e-6f32 + 1e-2).sqrt();
    assert!((petit[0] - attendu).abs() < 1e-6, "{petit:?}");
}

#[test]
fn vector_possede_et_rend_ses_donnees() {
    let data = vec![3.0, 4.0];
    let v = Vector::new(data); // `data` est déplacé ici
    assert_eq!(v.len(), 2);
    assert!(!v.is_empty());
    assert!((v.norm() - 5.0).abs() < 1e-6);
    assert_eq!(v.as_slice(), &[3.0, 4.0]);
    assert_eq!(v.into_vec(), vec![3.0, 4.0]);
    assert!(Vector::new(vec![]).is_empty());
}

#[test]
fn vector_scale_par_emprunt_mutable() {
    let mut v = Vector::from(vec![1.0, -2.0, 0.5]);
    v.scale(2.0);
    assert_eq!(v.as_slice(), &[2.0, -4.0, 1.0]);
    v.scale(-0.5);
    assert_eq!(v.into_vec(), vec![-1.0, 2.0, -0.5]);
}

#[test]
fn vector_affichage_deux_decimales() {
    // 0,125 est exact en binaire : l'égalité se tranche vers le chiffre pair (0.12, pas 0.13)
    assert_eq!(
        Vector::from(vec![1.0, -2.5, 0.125, 0.126]).to_string(),
        "[1.00, -2.50, 0.12, 0.13]"
    );
    assert_eq!(Vector::from(vec![]).to_string(), "[]");
}
