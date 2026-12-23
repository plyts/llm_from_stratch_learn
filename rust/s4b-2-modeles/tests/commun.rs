//! Les briques partagées : chargement, RoPE, attention groupée, cache (S4b-2, partie 1).

mod common;

use candle_core::{DType, Tensor};
use common::{dev, entiers, fichier, golden, lire, proches, tenseur, valeurs};
use s4b2::commun::{self, Cache, Rope};

#[test]
fn charger_passe_les_poids_16_bits_en_f32_et_garde_le_reste() {
    let p = fichier("S3-1", "llama_mini.safetensors");
    assert_eq!(
        p["cfg"].dtype(),
        DType::I64,
        "les entiers restent des entiers"
    );
    assert_eq!(p["hyper"].dtype(), DType::F64, "les f64 restent des f64");
    assert_eq!(p["hf.model.norm.weight"].dtype(), DType::F32);
    // un fichier en bf16, écrit pour le test : relu en f32, mêmes valeurs
    let dossier = std::env::temp_dir().join(format!("s4b2_bf16_{}", std::process::id()));
    std::fs::create_dir_all(&dossier).unwrap();
    let chemin = dossier.join("poids.safetensors");
    let x = Tensor::new(&[1.0f32, -0.5, 3.0, 0.1], &dev()).unwrap();
    let mut m = std::collections::HashMap::new();
    m.insert("w".to_string(), x.to_dtype(DType::BF16).unwrap());
    candle_core::safetensors::save(&m, &chemin).unwrap();
    let relu = commun::charger(&chemin, &dev()).unwrap();
    std::fs::remove_dir_all(&dossier).unwrap();
    assert_eq!(relu["w"].dtype(), DType::F32);
    assert_eq!(lire(&relu["w"]), vec![1.0, -0.5, 3.0, 0.10009765625]); // 0,1 arrondi en bf16
}

#[test]
fn un_poids_absent_ou_de_mauvaise_forme_est_nomme() {
    let p = fichier("S3-1", "llama_mini.safetensors");
    let e = commun::tenseur(&p, "hf.model.rien")
        .unwrap_err()
        .to_string();
    assert!(e.contains("hf.model.rien"), "{e}");
    let e = commun::tenseur_forme(&p, "hf.model.norm.weight", &[16])
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("hf.model.norm.weight") && e.contains("16"),
        "{e}"
    );
}

#[test]
fn frequences_simples_et_llama3() {
    proches(
        &commun::frequences(8, 1e4),
        &valeurs("S4b-2", "freqs.base"),
        "base",
    );
    proches(
        &commun::frequences_llama3(8, 1e4, 8.0, 1.0, 4.0, 64.0),
        &valeurs("S4b-2", "freqs.llama3_mini"),
        "llama3 (mini-Llama de S3-1)",
    );
    proches(
        &commun::frequences_llama3(128, 5e5, 8.0, 1.0, 4.0, 8192.0),
        &valeurs("S4b-2", "freqs.llama3_8b"),
        "llama3 (réglages de Llama 3.1 8B)",
    );
}

#[test]
fn rotations_par_moities_et_par_paires() {
    let rope = Rope::new(&valeurs("S4b-2", "freqs.base"), 8, &dev()).unwrap();
    let x = tenseur("S4b-2", "rope.x"); // [2 têtes, 3 positions, 8], positions 2 à 4
    let m = rope.moities(&x, 2).unwrap();
    assert_eq!(m.dims(), &[2, 3, 8]);
    proches(&lire(&m), &valeurs("S4b-2", "rope.moities"), "moitiés");
    let p = rope.paires(&x, 2).unwrap();
    assert_eq!(p.dims(), &[2, 3, 8]);
    proches(
        &lire(&p),
        &valeurs("S4b-2", "rope.paires"),
        "paires voisines",
    );
}

#[test]
fn rotation_hors_du_contexte_refusee() {
    let rope = Rope::new(&valeurs("S4b-2", "freqs.base"), 4, &dev()).unwrap();
    let x = tenseur("S4b-2", "rope.x");
    assert!(
        rope.moities(&x, 1).is_ok(),
        "positions 1 à 3 : dans le contexte de 4"
    );
    assert!(
        rope.moities(&x, 2).is_err(),
        "positions 2 à 4 : hors du contexte de 4"
    );
    assert!(rope.paires(&x, 2).is_err());
}

#[test]
fn attention_groupee_requetes_en_fin_de_suite() {
    let (q, k, v) = (
        tenseur("S4b-2", "attn.q"),
        tenseur("S4b-2", "attn.k"),
        tenseur("S4b-2", "attn.v"),
    );
    let o = commun::attention(&q, &k, &v).unwrap();
    assert_eq!(o.dims(), entiers("S4b-2", "attn.sortie.forme").as_slice());
    proches(&lire(&o), &valeurs("S4b-2", "attn.sortie"), "attention");
}

#[test]
fn attention_tetes_incompatibles_refusee() {
    let q = Tensor::zeros((3, 2, 4), DType::F32, &dev()).unwrap();
    let k = Tensor::zeros((2, 2, 4), DType::F32, &dev()).unwrap();
    assert!(
        commun::attention(&q, &k, &k).is_err(),
        "3 têtes de requête pour 2 têtes kv"
    );
}

#[test]
fn le_cache_met_les_positions_bout_a_bout() {
    let mut c = Cache::new(2);
    assert_eq!(c.longueur(), 0);
    let a = Tensor::ones((2, 3, 4), DType::F32, &dev()).unwrap();
    let b = Tensor::zeros((2, 1, 4), DType::F32, &dev()).unwrap();
    let (k, v) = c.ajouter(0, &a, &a).unwrap();
    assert_eq!((k.dims(), v.dims()), (&[2, 3, 4][..], &[2, 3, 4][..]));
    assert_eq!(c.longueur(), 3);
    let (k, _) = c.ajouter(0, &b, &b).unwrap();
    assert_eq!(k.dims(), &[2, 4, 4]);
    assert_eq!(
        lire(&k.get(0).unwrap().get(3).unwrap()),
        vec![0.0; 4],
        "la position 3 est la dernière ajoutée"
    );
    assert_eq!(c.longueur(), 4);
    assert!(c.ajouter(2, &b, &b).is_err(), "le bloc 2 n'existe pas");
    let _ = golden("S4b-2");
}
