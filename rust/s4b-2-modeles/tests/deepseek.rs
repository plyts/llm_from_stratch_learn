//! MoE de type DeepSeek-V3 en candle contre le mini-DeepSeek doré de S3-3 (S4b-2, partie 5).

mod common;

use candle_core::Tensor;
use common::{entiers, f64s, fichier, i64s, ligne_ids, lire, memes, proches, valeurs};
use s4b2::commun::{Cache, Modele, Poids};
use s4b2::deepseek::{self, Config, Deepseek};

fn poids() -> Poids {
    fichier("S3-3", "deepseek_mini.safetensors")
}

/// cfg = [V, C, L, h, qr, rk, nope, rp, v, H, Hm, E, S, K, G, TG, dense, ctx],
/// hyper = [theta, eps, échelle]
fn config(p: &Poids) -> Config {
    let c: Vec<usize> = i64s(p, "cfg").iter().map(|&x| x as usize).collect();
    let h = f64s(p, "hyper");
    Config {
        vocab: c[0],
        d: c[1],
        n_layer: c[2],
        n_head: c[3],
        q_rang: c[4],
        kv_rang: c[5],
        nope: c[6],
        rope: c[7],
        v: c[8],
        hidden: c[9],
        hidden_expert: c[10],
        experts: c[11],
        partages: c[12],
        k: c[13],
        groupes: c[14],
        groupes_gardes: c[15],
        denses: c[16],
        ctx: c[17],
        theta: h[0],
        eps: h[1],
        echelle: h[2],
    }
}

fn modele() -> Deepseek {
    let p = poids();
    let c = config(&p);
    Deepseek::new(p, c, "w.").unwrap()
}

#[test]
fn routeur_comme_deepseek_v3() {
    for n in 0..5 {
        let pre = format!("routeur.{n}");
        let r = valeurs("S4b-2", &format!("{pre}.reglages"));
        let f32s = |nom: &str| -> Vec<f32> {
            valeurs("S4b-2", &format!("{pre}.{nom}"))
                .iter()
                .map(|&x| x as f32)
                .collect()
        };
        let choix = deepseek::router(
            &f32s("s"),
            &f32s("biais"),
            r[1] as usize,
            r[2] as usize,
            r[3] as usize,
            r[4],
        );
        let experts: Vec<usize> = choix.iter().map(|&(e, _)| e).collect();
        assert_eq!(
            experts,
            entiers("S4b-2", &format!("{pre}.choisis")),
            "{pre} : experts choisis"
        );
        let poids: Vec<f64> = choix.iter().map(|&(_, p)| f64::from(p)).collect();
        proches(
            &poids,
            &valeurs("S4b-2", &format!("{pre}.poids")),
            &format!("{pre} : poids"),
        );
    }
}

#[test]
fn logits_comme_s3_3() {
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
    let morceaux: Vec<Tensor> = [(0, 3), (3, 4), (4, 8)]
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
fn groupes_impossibles_refuses() {
    let p = poids();
    let mut c = config(&p);
    c.groupes = 4; // 6 experts en 4 groupes
    assert!(Deepseek::new(p, c, "w.").is_err());
}
