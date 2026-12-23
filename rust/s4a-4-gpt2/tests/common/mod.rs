#![allow(dead_code)] // chaque fichier de tests n'utilise qu'une partie de ces aides

use s4a4::Gpt2;
use std::io::Cursor;
use std::path::PathBuf;

/// Tolérance : 1e-5, relative au-delà de 1 en valeur absolue (même règle qu'en S4a-2 et S4a-3).
pub const TOL: f32 = 1e-5;

pub fn golden(fichier: &str) -> PathBuf {
    let base = std::env::var_os("GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden"));
    base.join("S4a-4").join(fichier)
}

fn ligne(nom: &str) -> Vec<f64> {
    let texte =
        std::fs::read_to_string(golden("valeurs.txt")).expect("golden/S4a-4/valeurs.txt illisible");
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

/// Valeurs d'un tenseur doré, dans l'ordre ligne par ligne.
pub fn dore(nom: &str) -> Vec<f32> {
    ligne(nom).iter().map(|&x| x as f32).collect()
}

pub fn dore_f64(nom: &str) -> Vec<f64> {
    ligne(nom)
}

pub fn entiers(nom: &str) -> Vec<usize> {
    ligne(nom).iter().map(|&x| x as usize).collect()
}

pub fn octets(nom: &str) -> Vec<u8> {
    ligne(nom).iter().map(|&x| x as u8).collect()
}

/// (vocab, ctx, d, têtes, blocs) du mini GPT-2.
pub fn cfg() -> [usize; 5] {
    entiers("cfg").try_into().unwrap()
}

pub fn mini() -> Gpt2 {
    Gpt2::from_file(golden("mini_gpt2.safetensors"), cfg()[3]).expect("mini GPT-2 illisible")
}

pub fn octets_du_mini() -> Vec<u8> {
    std::fs::read(golden("mini_gpt2.safetensors")).unwrap()
}

/// Un fichier safetensors en mémoire : 8 octets de longueur, l'en-tête, puis les données.
pub fn fichier(entete: &str, donnees: &[u8]) -> Cursor<Vec<u8>> {
    let mut v = (entete.len() as u64).to_le_bytes().to_vec();
    v.extend_from_slice(entete.as_bytes());
    v.extend_from_slice(donnees);
    Cursor::new(v)
}

pub fn f32_le(valeurs: &[f32]) -> Vec<u8> {
    valeurs.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn proches(calcule: &[f32], attendu: &[f32], quoi: &str) {
    assert_eq!(calcule.len(), attendu.len(), "{quoi} : nombre de valeurs");
    for (i, (a, b)) in calcule.iter().zip(attendu).enumerate() {
        assert!(
            (a - b).abs() <= TOL * b.abs().max(1.0),
            "{quoi}[{i}] : {a} au lieu de {b}"
        );
    }
}
