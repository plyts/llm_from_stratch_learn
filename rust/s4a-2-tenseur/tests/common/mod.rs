#![allow(dead_code)] // chaque fichier de tests n'utilise qu'une partie de ces aides

use s4a2::Tensor;
use std::path::PathBuf;

pub const TOL: f32 = 1e-5;

fn golden() -> PathBuf {
    let base = std::env::var_os("GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden"));
    base.join("S4a-2").join("valeurs.txt")
}

fn ligne(nom: &str) -> Vec<f64> {
    let texte = std::fs::read_to_string(golden()).expect("golden/S4a-2/valeurs.txt illisible");
    let prefixe = format!("{nom}: ");
    let l = texte
        .lines()
        .find(|l| l.starts_with(&prefixe))
        .unwrap_or_else(|| panic!("« {nom} » absent du tenseur doré"));
    l[prefixe.len()..]
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect()
}

/// Forme et valeurs d'un tenseur doré (valeurs dans l'ordre ligne par ligne).
pub fn dore(nom: &str) -> (Vec<usize>, Vec<f32>) {
    let forme = ligne(&format!("{nom}.forme"))
        .iter()
        .map(|&d| d as usize)
        .collect();
    (forme, ligne(nom).iter().map(|&x| x as f32).collect())
}

pub fn tenseur(nom: &str) -> Tensor {
    let (forme, valeurs) = dore(nom);
    Tensor::from_vec(valeurs, &forme).unwrap()
}

pub fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what} : {} valeurs au lieu de {}",
        got.len(),
        want.len()
    );
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= TOL,
            "{what}[{i}] : obtenu {g}, attendu {w}"
        );
    }
}

/// Même forme et mêmes valeurs (à 1e-5) que le tenseur doré `nom`.
pub fn assert_dore(t: &Tensor, nom: &str) {
    let (forme, valeurs) = dore(nom);
    assert_eq!(t.shape(), forme.as_slice(), "{nom} : forme");
    assert_close(&t.to_vec(), &valeurs, nom);
}
