//! Le mini GPT-2 doré : chaque brique, puis le calcul avant complet, contre PyTorch en float64.

mod common;

use common::{cfg, dore, entiers, golden, mini, octets_du_mini, proches};
use s4a4::{Config, Error, Gpt2, SafeTensors, attention, gelu, layer_norm, linear};
use std::io::Cursor;

#[test]
fn configuration_et_nombre_de_parametres() {
    let m = mini();
    let [vocab, ctx, d, n_head, n_layer] = cfg();
    assert_eq!(
        m.cfg,
        Config {
            vocab,
            ctx,
            d,
            n_head,
            n_layer
        }
    );
    // les masques « attn.bias » ne sont pas des paramètres : ils ne sont pas chargés
    assert_eq!(m.n_params(), entiers("cfg.n_params")[0]);
}

#[test]
fn plongements_token_plus_position() {
    let m = mini();
    proches(
        &m.embed(&entiers("invite"), 0).unwrap(),
        &dore("emb"),
        "emb",
    );
}

#[test]
fn layer_norm_du_bloc_0() {
    let m = mini();
    let b = &m.blocks[0];
    proches(
        &layer_norm(&dore("emb"), &b.ln1_w, &b.ln1_b),
        &dore("b0.ln1"),
        "b0.ln1",
    );
}

#[test]
fn linear_au_format_conv1d() {
    let m = mini();
    let b = &m.blocks[0];
    let d = m.cfg.d;
    proches(
        &linear(&dore("b0.ln1"), &b.attn_w, &b.attn_b, d),
        &dore("b0.qkv"),
        "b0.qkv",
    );
}

#[test]
fn gelu_approximation_tanh() {
    let mut x = dore("gelu.x");
    gelu(&mut x);
    proches(&x, &dore("gelu.y"), "gelu");
}

#[test]
fn attention_causale_a_plusieurs_tetes() {
    let m = mini();
    let b = &m.blocks[0];
    let d = m.cfg.d;
    let att = attention(&dore("b0.qkv"), d, m.cfg.n_head);
    proches(
        &linear(&att, &b.proj_w, &b.proj_b, d),
        &dore("b0.attn"),
        "b0.attn",
    );
    // la première position ne voit qu'elle-même : sa sortie est sa propre valeur v
    let qkv = dore("b0.qkv");
    proches(&att[..d], &qkv[2 * d..3 * d], "position 0 = v0");
}

#[test]
fn bloc_complet() {
    let m = mini();
    let mut x = dore("emb");
    let mut cache = m.new_cache();
    m.block(0, &mut x, &mut cache);
    proches(&x, &dore("b0.sortie"), "b0.sortie");
}

#[test]
fn logits_du_calcul_avant() {
    let m = mini();
    let logits = m.forward(&entiers("invite")).unwrap();
    proches(&logits, &dore("logits"), "logits");
}

#[test]
fn entrees_refusees() {
    let m = mini();
    assert!(matches!(m.forward(&[]), Err(Error::Param(_))));
    match m.forward(&[0; 17]) {
        Err(Error::Context { len, max }) => assert_eq!((len, max), (17, 16)),
        autre => panic!("Context attendu, obtenu {autre:?}"),
    }
    match m.forward(&[1, 48]) {
        Err(Error::Token { id, vocab }) => assert_eq!((id, vocab), (48, 48)),
        autre => panic!("Token attendu, obtenu {autre:?}"),
    }
    assert!(matches!(
        Gpt2::from_file(golden("mini_gpt2.safetensors"), 5),
        Err(Error::Param(_))
    ));
}

/// Le mini fichier, son en-tête passé par `change` (qui doit en garder la taille en octets).
fn modifie(change: impl Fn(&str) -> String) -> Result<Gpt2, Error> {
    let mut octets = octets_du_mini();
    let n = u64::from_le_bytes(octets[..8].try_into().unwrap()) as usize;
    let entete = change(std::str::from_utf8(&octets[8..8 + n]).unwrap());
    assert_eq!(entete.len(), n, "l'en-tête garde sa taille");
    octets[8..8 + n].copy_from_slice(entete.as_bytes());
    let mut st = SafeTensors::read(Cursor::new(octets))?;
    Gpt2::from_safetensors(&mut st, 4)
}

#[test]
fn poids_manquant_ou_de_mauvaise_forme() {
    match modifie(|e| e.replace("\"h.1.ln_2.bias\"", "\"h.1.ln_2.biaZ\"")) {
        Err(Error::Missing(nom)) => assert_eq!(nom, "h.1.ln_2.bias"),
        autre => panic!("Missing attendu, obtenu {:?}", autre.err()),
    }
    // c_fc (32, 128) et c_proj du MLP (128, 32) ont la même taille : échangés, seule la forme trahit
    let echange = |e: &str| {
        e.replace("\"h.0.mlp.c_fc.weight\"", "@1")
            .replace("\"h.0.mlp.c_proj.weight\"", "\"h.0.mlp.c_fc.weight\"")
            .replace("@1", "\"h.0.mlp.c_proj.weight\"")
    };
    match modifie(echange) {
        Err(Error::Shape {
            name,
            expected,
            found,
        }) => {
            assert_eq!(name, "h.0.mlp.c_fc.weight");
            assert_eq!((expected, found), (vec![32, 128], vec![128, 32]));
        }
        autre => panic!("Shape attendu, obtenu {:?}", autre.err()),
    }
}
