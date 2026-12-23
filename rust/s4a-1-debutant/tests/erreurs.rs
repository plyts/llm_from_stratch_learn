//! Erreurs : `Result` et un type d'erreur à nous, plutôt qu'une panique.
mod common;
use common::{g32, golden};
use s4a1::*;

#[test]
fn produit_scalaire_et_ses_erreurs() {
    assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, -5.0, 0.5]), Ok(-4.5));
    assert_eq!(dot(&[], &[]), Err(NumError::Empty));
    assert_eq!(
        dot(&[1.0, 2.0], &[1.0]),
        Err(NumError::LengthMismatch { left: 2, right: 1 })
    );
    assert_eq!(
        dot(&[1.0], &[1.0, 2.0, 3.0]),
        Err(NumError::LengthMismatch { left: 1, right: 3 })
    );
}

#[test]
fn somme_et_tailles() {
    assert_eq!(add(&[1.0, 2.0], &[0.5, -2.0]), Ok(vec![1.5, 0.0]));
    assert_eq!(add(&[], &[]), Ok(vec![]));
    assert_eq!(
        add(&[1.0], &[1.0, 1.0]),
        Err(NumError::LengthMismatch { left: 1, right: 2 })
    );
}

#[test]
fn entropie_croisee_egale_a_pytorch() {
    let g = golden();
    for i in 0..3 {
        let logits = g32(&g, &format!("ce.logits.{i}"));
        let cible = g32(&g, &format!("ce.cible.{i}"))[0] as usize;
        let attendu = g32(&g, &format!("ce.perte.{i}"))[0];
        let perte = cross_entropy(&logits, cible).unwrap();
        assert!(
            (perte - attendu).abs() <= common::TOL,
            "cas {i} : {perte} au lieu de {attendu}"
        );
    }
}

#[test]
fn entropie_croisee_erreurs() {
    assert_eq!(cross_entropy(&[], 0), Err(NumError::Empty));
    assert_eq!(
        cross_entropy(&[0.1, 0.2, 0.3], 3),
        Err(NumError::TargetOutOfRange { target: 3, size: 3 })
    );
}

#[test]
fn lecture_d_un_vecteur() {
    assert_eq!(parse_vector("1.5, -2,3e-1"), Ok(vec![1.5, -2.0, 0.3]));
    assert_eq!(parse_vector("  4 ,  5  "), Ok(vec![4.0, 5.0]));
    assert_eq!(parse_vector(""), Err(NumError::Empty));
    assert_eq!(parse_vector("   "), Err(NumError::Empty));
    assert_eq!(
        parse_vector("1, deux, 3"),
        Err(NumError::Parse {
            index: 1,
            text: "deux".to_string()
        })
    );
    assert_eq!(
        parse_vector("1,,3"),
        Err(NumError::Parse {
            index: 1,
            text: String::new()
        })
    );
}

#[test]
fn messages_d_erreur_lisibles() {
    let m = NumError::LengthMismatch { left: 2, right: 5 }.to_string();
    assert!(m.contains('2') && m.contains('5'), "{m}");
    let m = NumError::TargetOutOfRange { target: 7, size: 4 }.to_string();
    assert!(m.contains('7') && m.contains('4'), "{m}");
    let m = NumError::Parse {
        index: 3,
        text: "abc".into(),
    }
    .to_string();
    assert!(m.contains('3') && m.contains("abc"), "{m}");
    assert!(!NumError::Empty.to_string().is_empty());
}

#[test]
fn l_operateur_point_d_interrogation_propage() {
    // une fonction de l'utilisateur qui enchaîne deux lectures et un produit scalaire
    fn score(a: &str, b: &str) -> Result<f32, NumError> {
        let a = parse_vector(a)?;
        let b = parse_vector(b)?;
        dot(&a, &b)
    }
    assert_eq!(score("1, 2", "3, 4"), Ok(11.0));
    assert_eq!(
        score("1, x", "3, 4"),
        Err(NumError::Parse {
            index: 1,
            text: "x".into()
        })
    );
    assert_eq!(
        score("1, 2", "3"),
        Err(NumError::LengthMismatch { left: 2, right: 1 })
    );
    // NumError est une std::error::Error : elle peut voyager dans un Box<dyn Error>
    let e: Box<dyn std::error::Error> = Box::new(NumError::Empty);
    assert!(!e.to_string().is_empty());
}
