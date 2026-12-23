//! Outils partagés par les tests : lecture du tenseur doré texte et comparaison à 1e-5.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::PathBuf;

pub const TOL: f32 = 1e-5;

fn golden_path() -> PathBuf {
    // GOLDEN_DIR : posé par `porte.py test S4a-1` pour la page blanche assemblée sous build/.
    let dir = std::env::var("GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden"));
    dir.join("S4a-1").join("valeurs.txt")
}

/// Toutes les lignes « nom: nombres » du fichier, en f64.
pub fn golden() -> HashMap<String, Vec<f64>> {
    let path = golden_path();
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("tenseur doré illisible ({}) : {e}", path.display()));
    let mut out = HashMap::new();
    for line in text
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        let (name, numbers) = line.split_once(':').expect("ligne sans « : »");
        let values = numbers
            .split_whitespace()
            .map(|v| v.parse::<f64>().unwrap())
            .collect();
        out.insert(name.to_string(), values);
    }
    out
}

/// Les valeurs d'une ligne, converties en f32 (les entrées sont des float32 exacts).
pub fn g32(g: &HashMap<String, Vec<f64>>, name: &str) -> Vec<f32> {
    g.get(name)
        .unwrap_or_else(|| panic!("{name} absent du tenseur doré"))
        .iter()
        .map(|&v| v as f32)
        .collect()
}

pub fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what} : tailles {} et {}",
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
