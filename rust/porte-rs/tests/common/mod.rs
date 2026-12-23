#![allow(dead_code)] // chaque fichier de tests n'utilise qu'une partie de ces aides

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
}

pub fn racine() -> PathBuf {
    fixtures().join("racine")
}

/// Clé d'essai d'une porte d'essai (fichier `cles_essai.txt`, écrit par le script Python).
pub fn cle_essai(porte: &str) -> String {
    let texte = fs::read_to_string(fixtures().join("cles_essai.txt")).unwrap();
    texte
        .lines()
        .filter(|l| !l.starts_with('#'))
        .find_map(|l| l.strip_prefix(&format!("{porte} ")))
        .unwrap_or_else(|| panic!("pas de clé d'essai pour {porte}"))
        .to_string()
}

/// Dossier vide, propre à un test, sous le dossier temporaire de cargo.
pub fn dossier_vide(nom: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("porte-rs")
        .join(nom);
    if d.exists() {
        fs::remove_dir_all(&d).unwrap();
    }
    fs::create_dir_all(&d).unwrap();
    d
}

/// Chemin relatif (séparateur « / ») -> octets, pour tous les fichiers sous `d`.
pub fn arbre(d: &Path) -> BTreeMap<String, Vec<u8>> {
    fn parcourir(base: &Path, d: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for e in fs::read_dir(d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                parcourir(base, &p, out);
            } else {
                let rel: Vec<String> = p
                    .strip_prefix(base)
                    .unwrap()
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect();
                out.insert(rel.join("/"), fs::read(&p).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    if d.exists() {
        parcourir(d, d, &mut out);
    }
    out
}
