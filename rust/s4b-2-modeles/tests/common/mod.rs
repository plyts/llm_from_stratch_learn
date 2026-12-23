#![allow(dead_code)] // chaque fichier de tests n'utilise qu'une partie de ces aides

use candle_core::{DType, Device, Tensor};
use s4b2::commun::{self, Poids};
use std::path::PathBuf;

/// Tolérance : 1e-5, relative au-delà de 1 en valeur absolue (même règle qu'en S4a et S3).
pub const TOL: f64 = 1e-5;

/// Dossier des valeurs dorées d'un module ; `GOLDEN_DIR` si le dépôt a bougé.
pub fn golden(module: &str) -> PathBuf {
    let base = std::env::var_os("GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden"));
    base.join(module)
}

/// L'appareil des tests : `S4B_APPAREIL=cuda` (avec `--features cuda`), sinon le CPU.
pub fn dev() -> Device {
    match std::env::var("S4B_APPAREIL").as_deref() {
        Ok("cuda") => Device::new_cuda(0).expect("CUDA demandé mais indisponible"),
        _ => Device::Cpu,
    }
}

/// Nombres d'une ligne « nom: … » de golden/<module>/valeurs.txt.
pub fn valeurs(module: &str, nom: &str) -> Vec<f64> {
    let chemin = golden(module).join("valeurs.txt");
    let texte = std::fs::read_to_string(&chemin)
        .unwrap_or_else(|e| panic!("{} illisible : {e}", chemin.display()));
    let prefixe = format!("{nom}:");
    let l = texte
        .lines()
        .find(|l| l.starts_with(&prefixe))
        .unwrap_or_else(|| panic!("« {nom} » absent de golden/{module}"));
    l[prefixe.len()..]
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect()
}

pub fn entiers(module: &str, nom: &str) -> Vec<usize> {
    valeurs(module, nom).iter().map(|&x| x as usize).collect()
}

/// Tenseur doré en float32, avec sa forme (ligne « nom.forme: … »).
pub fn tenseur(module: &str, nom: &str) -> Tensor {
    let v: Vec<f32> = valeurs(module, nom).iter().map(|&x| x as f32).collect();
    Tensor::from_vec(v, entiers(module, &format!("{nom}.forme")), &dev()).unwrap()
}

/// Un fichier safetensors doré (golden/<module>/<fichier>), chargé par `commun::charger`.
pub fn fichier(module: &str, nom: &str) -> Poids {
    commun::charger(&golden(module).join(nom), &dev()).unwrap()
}

pub fn i64s(p: &Poids, nom: &str) -> Vec<i64> {
    p[nom].to_vec1::<i64>().unwrap()
}

pub fn f64s(p: &Poids, nom: &str) -> Vec<f64> {
    p[nom].to_vec1::<f64>().unwrap()
}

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

/// Compare deux tenseurs candle : formes égales, valeurs à la tolérance.
pub fn memes(a: &Tensor, b: &Tensor, quoi: &str) {
    assert_eq!(a.dims(), b.dims(), "{quoi} : forme");
    proches(&lire(a), &lire(b), quoi);
}

/// Les ids d'une ligne du tenseur `idx` d'un fichier doré de S3, en u32.
pub fn ligne_ids(p: &Poids, ligne: usize) -> Vec<u32> {
    p["idx"]
        .get(ligne)
        .unwrap()
        .to_vec1::<i64>()
        .unwrap()
        .iter()
        .map(|&i| i as u32)
        .collect()
}
