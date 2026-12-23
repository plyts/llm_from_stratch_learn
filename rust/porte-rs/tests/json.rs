//! Les fichiers de porte sont écrits par `json.dump` de Python, qui écrit NaN, Infinity et
//! -Infinity (valeurs de certains exercices) : serde_json les refuse. Vu au scellement de S4a-1.

mod common;

use common::dossier_vide;
use porte::{cle_du_bloc_non_scelle, json_strict};
use std::fs;

#[test]
fn nombres_non_finis_de_python_deviennent_null() {
    let python = r#"{"x": [2.5, -Infinity, NaN, Infinity, 0.0], "y": -1.5}"#;
    let v: serde_json::Value = serde_json::from_str(&json_strict(python)).unwrap();
    assert_eq!(v["x"], serde_json::json!([2.5, null, null, null, 0.0]));
    assert_eq!(v["y"], serde_json::json!(-1.5));
}

#[test]
fn les_chaines_ne_changent_pas() {
    let python = r#"{"indice": "NaN n'est égal à rien ; -Infinity \" NaN \\", "n": NaN}"#;
    let v: serde_json::Value = serde_json::from_str(&json_strict(python)).unwrap();
    assert_eq!(v["indice"], r#"NaN n'est égal à rien ; -Infinity " NaN \"#);
    assert_eq!(v["n"], serde_json::Value::Null);
}

#[test]
fn json_deja_strict_inchange() {
    let s = r#"{"a": [1, -2.5e-3, "Infinity"], "b": {"c": null}}"#;
    assert_eq!(json_strict(s), s);
}

#[test]
fn une_porte_avec_des_non_finis_ne_bloque_pas_les_suivantes() {
    // aucune porte de ce dossier ne mène à S9 : la recherche doit lire chaque fichier sans erreur
    let d = dossier_vide("json-non-finis");
    let portes = d.join("locked").join("gates");
    fs::create_dir_all(&portes).unwrap();
    fs::write(
        portes.join("A-1.json"),
        r#"{"bloc_suivant": "A-2", "exercices": [{"x": [-Infinity, NaN]}]}"#,
    )
    .unwrap();
    assert!(matches!(cle_du_bloc_non_scelle(&d, "S9", "x-y"), Ok(None)));
}
