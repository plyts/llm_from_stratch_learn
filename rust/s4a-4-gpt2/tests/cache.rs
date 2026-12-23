//! Le cache KV : mêmes logits qu'un calcul complet, en ne passant que les nouveaux tokens.

mod common;

use common::{entiers, mini, proches};
use s4a4::Error;

#[test]
fn cache_egal_au_calcul_complet() {
    let m = mini();
    let ids = &entiers("glouton")[..9];
    let complet = m.forward(ids).unwrap();
    let mut cache = m.new_cache();
    assert!(cache.is_empty());
    let mut par_pas = m.forward_cached(&ids[..5], &mut cache).unwrap();
    for &id in &ids[5..] {
        par_pas.extend(m.forward_cached(&[id], &mut cache).unwrap());
    }
    assert_eq!(cache.len(), 9);
    proches(&par_pas, &complet, "logits par pas");
}

#[test]
fn cache_par_morceaux_quelconques() {
    let m = mini();
    let ids = &entiers("glouton")[..12];
    let complet = m.forward(ids).unwrap();
    let mut cache = m.new_cache();
    let mut morceaux = Vec::new();
    for bout in [&ids[..3], &ids[3..7], &ids[7..8], &ids[8..]] {
        morceaux.extend(m.forward_cached(bout, &mut cache).unwrap());
    }
    proches(&morceaux, &complet, "logits par morceaux");
}

#[test]
fn cache_plein() {
    let m = mini();
    let mut cache = m.new_cache();
    m.forward_cached(&[1; 16], &mut cache).unwrap();
    assert_eq!(cache.len(), 16);
    match m.forward_cached(&[2], &mut cache) {
        Err(Error::Context { len, max }) => assert_eq!((len, max), (17, 16)),
        autre => panic!("Context attendu, obtenu {autre:?}"),
    }
    assert_eq!(cache.len(), 16, "un appel refusé ne touche pas au cache");
    // un id refusé ne touche pas au cache non plus
    let mut cache = m.new_cache();
    m.forward_cached(&[3, 4], &mut cache).unwrap();
    assert!(matches!(
        m.forward_cached(&[5, 99], &mut cache),
        Err(Error::Token { .. })
    ));
    assert_eq!(cache.len(), 2);
}
