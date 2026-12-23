//! Qwen3 en candle contre le mini-Qwen3 doré de S3-2 (S4b-2, partie 4).

mod common;

use candle_core::Tensor;
use common::{f64s, fichier, i64s, ligne_ids, lire, memes, proches};
use s4b2::commun::{Cache, Modele, Poids};
use s4b2::llama::{Config, Llama};

fn poids() -> Poids {
    fichier("S3-2", "qwen3_mini.safetensors")
}

/// cfg = [V, C, L, h, kv, hd, H, ctx], hyper = [theta, eps] ; head_dim 12, découplé de 32 / 4
fn config(p: &Poids) -> Config {
    let c: Vec<usize> = i64s(p, "cfg").iter().map(|&x| x as usize).collect();
    let h = f64s(p, "hyper");
    Config {
        vocab: c[0],
        d: c[1],
        n_layer: c[2],
        n_head: c[3],
        n_kv: c[4],
        head_dim: c[5],
        hidden: c[6],
        ctx: c[7],
        theta: h[0],
        eps: h[1],
        llama3: None,
        qk_norm: true,
    }
}

fn modele() -> Llama {
    let p = poids();
    let c = config(&p);
    Llama::new(p, c, "hf.").unwrap()
}

#[test]
fn logits_comme_s3_2() {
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
    let ids = ligne_ids(&p, 0);
    let complet = m.logits(&ids, &mut Cache::new(m.n_blocs())).unwrap();
    let mut cache = Cache::new(m.n_blocs());
    let morceaux: Vec<Tensor> = [(0, 1), (1, 7), (7, 12)]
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
fn head_dim_decouple_verifie() {
    let p = poids();
    let mut c = config(&p);
    c.head_dim = c.d / c.n_head; // 8, comme Llama : q_proj du fichier fait [48, 32]
    let e = Llama::new(p, c, "hf.")
        .err()
        .expect("head_dim 8")
        .to_string();
    assert!(e.contains("q_proj"), "{e}");
}

#[test]
fn qk_norm_demandee_mais_absente_refusee() {
    let p = fichier("S3-1", "llama_mini.safetensors"); // un Llama : pas de q_norm
    let c = Config {
        vocab: 13,
        d: 32,
        n_layer: 2,
        n_head: 4,
        n_kv: 2,
        head_dim: 8,
        hidden: 40,
        ctx: 64,
        theta: 1e4,
        eps: 1e-5,
        llama3: None,
        qk_norm: true,
    };
    let e = Llama::new(p, c, "hf.")
        .err()
        .expect("q_norm absent")
        .to_string();
    assert!(e.contains("q_norm"), "{e}");
}
