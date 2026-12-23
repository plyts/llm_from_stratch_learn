#![allow(dead_code)] // chaque fichier de tests n'utilise qu'une partie de ces aides

use s4a2::Tensor;
use s4a3::Var;
use std::path::PathBuf;

/// Tolérance : 1e-5, relative au-delà de 1 en valeur absolue (des gradients de l'ordre de 5
/// gardent ainsi la précision d'un f32, quelques unités sur le 7e chiffre).
pub const TOL: f32 = 1e-5;

fn golden() -> PathBuf {
    let base = std::env::var_os("GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden"));
    base.join("S4a-3").join("valeurs.txt")
}

fn ligne(nom: &str) -> Vec<f64> {
    let texte = std::fs::read_to_string(golden()).expect("golden/S4a-3/valeurs.txt illisible");
    let prefixe = format!("{nom}: ");
    let l = texte
        .lines()
        .find(|l| l.starts_with(&prefixe) || l.trim_end() == format!("{nom}:"))
        .unwrap_or_else(|| panic!("« {nom} » absent du tenseur doré"));
    l[(prefixe.len() - 1).min(l.len())..]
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

pub fn var(nom: &str) -> Var {
    Var::new(tenseur(nom))
}

pub fn scalaire(nom: &str) -> f32 {
    let (forme, valeurs) = dore(nom);
    assert!(
        forme.is_empty() && valeurs.len() == 1,
        "{nom} n'est pas un scalaire"
    );
    valeurs[0]
}

pub fn cibles(nom: &str) -> Vec<usize> {
    dore(nom).1.iter().map(|&x| x as usize).collect()
}

pub fn assert_proche(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what} : {} valeurs au lieu de {}",
        got.len(),
        want.len()
    );
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= TOL * w.abs().max(1.0),
            "{what}[{i}] : obtenu {g}, attendu {w}"
        );
    }
}

/// Le gradient de `v` existe, a la forme du tenseur doré `nom` et ses valeurs (tolérance TOL).
pub fn assert_grad(v: &Var, nom: &str) {
    let (forme, valeurs) = dore(nom);
    let g = v
        .grad()
        .unwrap_or_else(|| panic!("{nom} : pas de gradient"));
    assert_eq!(g.shape(), forme.as_slice(), "{nom} : forme");
    assert_proche(&g.to_vec(), &valeurs, nom);
}
