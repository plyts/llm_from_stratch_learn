//! Générer : choisir le token suivant (glouton, ou tiré avec température et top-k), puis recommencer.

mod common;

use common::{dore_f64, entiers, mini};
use s4a4::{Error, Sampler, SplitMix64, argmax, generate, greedy};

#[test]
fn splitmix64_comme_python() {
    let mut rng = SplitMix64::new(4404);
    let u: Vec<f64> = (0..8).map(|_| rng.next_f64()).collect();
    assert_eq!(u, dore_f64("echantillon.u"), "mêmes 53 bits, mêmes nombres");
    // valeur connue de l'algorithme : graine 0, premier tirage
    assert_eq!(SplitMix64::new(0).next_u64(), 0xE220_A839_7B1D_CDAF);
}

#[test]
fn argmax_a_egalite_le_plus_petit_id() {
    assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
    assert_eq!(argmax(&[-5.0, -1.0, -7.0]), 1);
    assert_eq!(argmax(&[0.5]), 0);
}

#[test]
fn glouton_comme_la_reference() {
    let m = mini();
    let invite = entiers("invite");
    let ids = greedy(&m, &invite, 8).unwrap();
    assert_eq!(ids, entiers("glouton"));
    assert_eq!(&ids[..invite.len()], invite, "l'invite est gardée en tête");
}

#[test]
fn echantillon_comme_la_reference() {
    let m = mini();
    let r = dore_f64("echantillon.reglages");
    let mut s = Sampler::new(r[0], r[1] as usize, r[2] as u64).unwrap();
    let ids = generate(&m, &entiers("invite"), 8, |l| s.pick(l)).unwrap();
    assert_eq!(ids, entiers("echantillon"));
}

#[test]
fn top_k_1_egal_glouton() {
    let m = mini();
    let mut s = Sampler::new(0.8, 1, 7).unwrap();
    let ids = generate(&m, &entiers("invite"), 8, |l| s.pick(l)).unwrap();
    assert_eq!(ids, entiers("glouton"));
}

#[test]
fn temperature_et_top_k_sur_des_logits_simples() {
    // top-k = 2 sur [0, 5, 4, 1] : seuls les ids 1 et 2 peuvent sortir
    let mut s = Sampler::new(1.0, 2, 11).unwrap();
    let tires: Vec<usize> = (0..200).map(|_| s.pick(&[0.0, 5.0, 4.0, 1.0])).collect();
    assert!(tires.iter().all(|&i| i == 1 || i == 2));
    assert!(tires.contains(&1) && tires.contains(&2));
    // une température très basse : toujours le meilleur
    let mut s = Sampler::new(1e-3, 4, 11).unwrap();
    assert!((0..50).all(|_| s.pick(&[0.0, 5.0, 4.0, 1.0]) == 1));
    // top-k plus grand que le vocabulaire : tout le vocabulaire
    let mut s = Sampler::new(1.0, 100, 3).unwrap();
    assert!((0..50).all(|_| s.pick(&[0.0, 0.0, 0.0]) < 3));
    // top-k coupe entre deux ex aequo : le plus petit id reste, comme pour argmax
    let mut s = Sampler::new(1.0, 1, 5).unwrap();
    assert!((0..50).all(|_| s.pick(&[2.0, 5.0, 5.0, 1.0]) == 1));
    let mut s = Sampler::new(1.0, 2, 5).unwrap();
    assert!((0..50).all(|_| s.pick(&[7.0, 3.0, 7.0, 7.0]) != 3));
}

#[test]
fn reglages_refuses() {
    for (t, k) in [
        (0.0, 5),
        (-1.0, 5),
        (f64::NAN, 5),
        (f64::INFINITY, 5),
        (1.0, 0),
    ] {
        assert!(
            matches!(Sampler::new(t, k, 1), Err(Error::Param(_))),
            "température {t}, top-k {k}"
        );
    }
}

#[test]
fn generation_dans_la_fenetre_de_contexte() {
    let m = mini();
    let invite = entiers("invite");
    assert_eq!(greedy(&m, &invite, 11).unwrap().len(), 16);
    match greedy(&m, &invite, 12) {
        Err(Error::Context { len, max }) => assert_eq!((len, max), (17, 16)),
        autre => panic!("Context attendu, obtenu {autre:?}"),
    }
    assert_eq!(greedy(&m, &invite, 0).unwrap(), invite);
}
