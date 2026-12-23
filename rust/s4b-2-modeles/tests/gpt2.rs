//! GPT-2 en candle contre le mini GPT-2 doré de S4a-4 (S4b-2, partie 2).

mod common;

use common::{entiers, fichier, lire, memes, proches, valeurs};
use s4b2::commun::{self, Cache, Modele};
use s4b2::gpt2::{Config, Gpt2};

fn modele() -> Gpt2 {
    Gpt2::new(fichier("S4a-4", "mini_gpt2.safetensors"), 4).unwrap()
}

fn invite() -> Vec<u32> {
    entiers("S4a-4", "invite")
        .iter()
        .map(|&i| i as u32)
        .collect()
}

#[test]
fn configuration_et_parametres() {
    let m = modele();
    let c = entiers("S4a-4", "cfg");
    assert_eq!(
        m.cfg,
        Config {
            vocab: c[0],
            ctx: c[1],
            d: c[2],
            n_head: c[3],
            n_layer: c[4]
        }
    );
    assert_eq!(
        m.n_params(),
        entiers("S4a-4", "cfg.n_params")[0],
        "masques exclus"
    );
    assert!(
        Gpt2::new(fichier("S4a-4", "mini_gpt2.safetensors"), 5).is_err(),
        "32 / 5"
    );
}

#[test]
fn logits_comme_s4a4() {
    let m = modele();
    let l = m.logits(&invite(), &mut Cache::new(m.n_blocs())).unwrap();
    assert_eq!(l.dims(), entiers("S4a-4", "logits.forme").as_slice());
    proches(&lire(&l), &valeurs("S4a-4", "logits"), "logits");
}

#[test]
fn cache_par_morceaux_memes_logits() {
    let m = modele();
    let ids = invite();
    let complet = m.logits(&ids, &mut Cache::new(m.n_blocs())).unwrap();
    let mut cache = Cache::new(m.n_blocs());
    let mut morceaux = vec![];
    for (a, b) in [(0, 2), (2, 3), (3, 5)] {
        morceaux.push(m.logits(&ids[a..b], &mut cache).unwrap());
    }
    assert_eq!(cache.longueur(), 5);
    memes(
        &candle_core::Tensor::cat(&morceaux, 0).unwrap(),
        &complet,
        "logits par morceaux",
    );
}

#[test]
fn glouton_comme_s4a4() {
    let attendu: Vec<u32> = entiers("S4a-4", "glouton")
        .iter()
        .map(|&i| i as u32)
        .collect();
    let n = attendu.len() - invite().len();
    assert_eq!(commun::glouton(&modele(), &invite(), n).unwrap(), attendu);
}

#[test]
fn entrees_refusees_sans_toucher_au_cache() {
    let m = modele();
    let mut cache = Cache::new(m.n_blocs());
    assert!(m.logits(&[], &mut cache).is_err(), "aucun token");
    assert!(
        m.logits(&[48], &mut cache).is_err(),
        "id hors du vocabulaire de 48"
    );
    assert!(
        m.logits(&[1; 17], &mut cache).is_err(),
        "17 positions pour un contexte de 16"
    );
    m.logits(&[1; 15], &mut cache).unwrap();
    assert!(m.logits(&[1, 2], &mut cache).is_err(), "15 + 2 > 16");
    assert_eq!(
        cache.longueur(),
        15,
        "un appel refusé laisse le cache intact"
    );
    assert!(m.logits(&[1], &mut cache).is_ok());
}
