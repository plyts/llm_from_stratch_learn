//! Llama 3 en candle contre le mini-Llama doré de S3-1 (S4b-2, partie 3).

mod common;

use candle_core::Tensor;
use common::{f64s, fichier, i64s, ligne_ids, lire, memes, proches};
use s4b2::commun::{self, Cache, Modele, Poids};
use s4b2::llama::{Config, Llama};

fn poids() -> Poids {
    fichier("S3-1", "llama_mini.safetensors")
}

/// cfg = [V, C, L, h, kv, H, ctx], hyper = [theta, eps, facteur, bas, haut, contexte d'origine]
fn config(p: &Poids) -> Config {
    let c: Vec<usize> = i64s(p, "cfg").iter().map(|&x| x as usize).collect();
    let h = f64s(p, "hyper");
    Config {
        vocab: c[0],
        d: c[1],
        n_layer: c[2],
        n_head: c[3],
        n_kv: c[4],
        head_dim: c[1] / c[3],
        hidden: c[5],
        ctx: c[6],
        theta: h[0],
        eps: h[1],
        llama3: Some([h[2], h[3], h[4], h[5]]),
        qk_norm: false,
    }
}

fn modele() -> Llama {
    let p = poids();
    let c = config(&p);
    Llama::new(p, c, "hf.").unwrap()
}

#[test]
fn logits_comme_s3_1() {
    let p = poids();
    let m = modele();
    for ligne in 0..2 {
        let l = m
            .logits(&ligne_ids(&p, ligne), &mut Cache::new(m.n_blocs()))
            .unwrap();
        let attendu = p["out"].get(ligne).unwrap();
        assert_eq!(l.dims(), attendu.dims());
        proches(
            &lire(&l),
            &lire(&attendu),
            &format!("logits, ligne {ligne}"),
        );
    }
}

#[test]
fn cache_par_morceaux_memes_logits() {
    let p = poids();
    let m = modele();
    let ids = ligne_ids(&p, 1);
    let complet = m.logits(&ids, &mut Cache::new(m.n_blocs())).unwrap();
    let mut cache = Cache::new(m.n_blocs());
    let morceaux: Vec<Tensor> = [(0, 5), (5, 6), (6, 12)]
        .iter()
        .map(|&(a, b)| m.logits(&ids[a..b], &mut cache).unwrap())
        .collect();
    memes(
        &Tensor::cat(&morceaux, 0).unwrap(),
        &complet,
        "logits par morceaux",
    );
}

#[test]
fn glouton_avec_cache_comme_sans_cache() {
    let m = modele();
    let invite = vec![3u32, 7, 1];
    let avec = commun::glouton(&m, &invite, 6).unwrap();
    let mut sans = invite.clone();
    for _ in 0..6 {
        let l = m.logits(&sans, &mut Cache::new(m.n_blocs())).unwrap();
        let dernier = l.get(sans.len() - 1).unwrap();
        sans.push(dernier.argmax(0).unwrap().to_scalar::<u32>().unwrap());
    }
    assert_eq!(avec, sans);
}

#[test]
fn tetes_incompatibles_refusees() {
    let p = poids();
    let mut c = config(&p);
    c.n_kv = 3;
    let e = Llama::new(p, c, "hf.")
        .err()
        .expect("4 têtes pour 3 têtes kv")
        .to_string();
    // refusé pour les têtes, avant toute forme de poids
    assert!(e.contains("têtes") && !e.contains("proj"), "{e}");
}

#[test]
fn poids_de_mauvaise_forme_refuse_et_nomme() {
    let p = poids();
    let mut c = config(&p);
    c.n_kv = 4; // le fichier a 2 têtes kv : k_proj fait [16, 32], pas [32, 32]
    let e = Llama::new(p, c, "hf.")
        .err()
        .expect("forme MHA")
        .to_string();
    assert!(e.contains("k_proj"), "{e}");
}

#[test]
fn sans_la_mise_a_l_echelle_llama3_les_logits_changent() {
    // le mini-Llama a un contexte d'origine de 64 : les fréquences basses comptent dès 12 positions
    let p = poids();
    let mut c = config(&p);
    c.llama3 = None;
    let simple = Llama::new(poids(), c, "hf.").unwrap();
    let ids = ligne_ids(&p, 0);
    let a = simple.logits(&ids, &mut Cache::new(2)).unwrap();
    let b = modele().logits(&ids, &mut Cache::new(2)).unwrap();
    let ecart = lire(&(a - b).unwrap().abs().unwrap())
        .into_iter()
        .fold(0.0, f64::max);
    assert!(
        ecart > 1e-3,
        "écart {ecart} : la mise à l'échelle n'a pas d'effet ?"
    );
}
