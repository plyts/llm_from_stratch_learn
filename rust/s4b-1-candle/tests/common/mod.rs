#![allow(dead_code)] // chaque fichier de tests n'utilise qu'une partie de ces aides

use candle_core::{DType, Device, Tensor};
use std::path::PathBuf;

/// Tolérance : 1e-5, relative au-delà de 1 en valeur absolue (même règle qu'en S4a).
pub const TOL: f64 = 1e-5;

/// Dossier des valeurs dorées d'un module (S4a-1 … S4b-1) ; `GOLDEN_DIR` si le dépôt a bougé.
pub fn golden(module: &str) -> PathBuf {
    let base = std::env::var_os("GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden"));
    base.join(module)
}

fn ligne(module: &str, nom: &str) -> Option<Vec<f64>> {
    let chemin = golden(module).join("valeurs.txt");
    let texte = std::fs::read_to_string(&chemin)
        .unwrap_or_else(|e| panic!("{} illisible : {e}", chemin.display()));
    let prefixe = format!("{nom}:");
    let l = texte.lines().find(|l| l.starts_with(&prefixe))?;
    Some(
        l[prefixe.len()..]
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect(),
    )
}

/// Nombres d'une ligne « nom: … » du fichier doré d'un module.
pub fn valeurs(module: &str, nom: &str) -> Vec<f64> {
    ligne(module, nom).unwrap_or_else(|| panic!("« {nom} » absent de golden/{module}"))
}

/// Forme d'un tenseur doré (ligne « nom.forme: … », vide pour un scalaire).
pub fn forme(module: &str, nom: &str) -> Vec<usize> {
    valeurs(module, &format!("{nom}.forme"))
        .iter()
        .map(|&x| x as usize)
        .collect()
}

/// L'appareil des tests : `S4B_APPAREIL` (cpu par défaut).
pub fn dev() -> Device {
    s4b1::appareil::depuis_env().expect("appareil demandé par S4B_APPAREIL indisponible")
}

/// Tenseur doré en float32, avec sa forme, sur l'appareil des tests.
pub fn tenseur(module: &str, nom: &str) -> Tensor {
    let v: Vec<f32> = valeurs(module, nom).iter().map(|&x| x as f32).collect();
    let f = forme(module, nom);
    Tensor::from_vec(v, f, &dev()).unwrap()
}

/// Tenseur d'une ligne sans forme (fichiers de S4a-1), en float32.
pub fn vecteur(module: &str, nom: &str) -> Tensor {
    let v: Vec<f32> = valeurs(module, nom).iter().map(|&x| x as f32).collect();
    Tensor::new(v.as_slice(), &dev()).unwrap()
}

/// Valeurs d'un tenseur candle, ligne par ligne, en f64 (quelle que soit sa disposition).
pub fn lire(t: &Tensor) -> Vec<f64> {
    t.to_dtype(DType::F64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f64>()
        .unwrap()
}

pub fn proches(calcule: &[f64], attendu: &[f64], quoi: &str) {
    assert_eq!(calcule.len(), attendu.len(), "{quoi} : nombre de valeurs");
    for (i, (a, b)) in calcule.iter().zip(attendu).enumerate() {
        assert!(
            (a - b).abs() <= TOL * b.abs().max(1.0),
            "{quoi}[{i}] : {a} au lieu de {b}"
        );
    }
}

/// Compare un tenseur candle à un tenseur doré : forme, puis valeurs.
pub fn comme(t: &Tensor, module: &str, nom: &str) {
    assert_eq!(t.dims(), forme(module, nom).as_slice(), "{nom} : forme");
    proches(&lire(t), &valeurs(module, nom), nom);
}
