//! Le bloc 0 du mini GPT-2 de S4a-4, lu et calculé avec candle, contre ses valeurs dorées.

mod common;

use candle_core::{DType, Module, Tensor};
use common::{comme, dev, golden, lire, proches, valeurs};
use s4b1::gpt2;

fn cfg() -> Vec<usize> {
    valeurs("S4a-4", "cfg")
        .iter()
        .map(|&x| x as usize)
        .collect()
}

fn poids() -> gpt2::Poids {
    gpt2::charger(&golden("S4a-4").join("mini_gpt2.safetensors"), &dev()).unwrap()
}

fn invite() -> Vec<u32> {
    valeurs("S4a-4", "invite")
        .iter()
        .map(|&x| x as u32)
        .collect()
}

#[test]
fn configuration_et_parametres() {
    let p = poids();
    let c = gpt2::config(&p, cfg()[3]).unwrap();
    assert_eq!(
        [c.vocab, c.ctx, c.d, c.n_head, c.n_layer],
        <[usize; 5]>::try_from(cfg()).unwrap()
    );
    let n = valeurs("S4a-4", "cfg.n_params")[0] as usize;
    assert_eq!(
        gpt2::n_params(&p),
        n,
        "les masques attn.bias ne sont pas des paramètres"
    );
}

#[test]
fn nombre_de_tetes_incompatible_refuse() {
    assert!(
        gpt2::config(&poids(), 5).is_err(),
        "d = 32 n'est pas divisible par 5"
    );
}

#[test]
fn plongement() {
    let x = gpt2::plongement(&poids(), &invite()).unwrap();
    comme(&x, "S4a-4", "emb");
}

#[test]
fn conv1d_et_linear_de_candle() {
    let p = poids();
    let x = gpt2::plongement(&p, &invite()).unwrap();
    let w = &p["h.0.attn.c_attn.weight"]; // rangé (entrée, sortie) : [32, 96]
    let b = &p["h.0.attn.c_attn.bias"];
    assert_eq!(w.dims(), &[32, 96]);
    let y = gpt2::conv1d(&x, w, b).unwrap();
    let lin = gpt2::vers_linear(w, b).unwrap();
    assert_eq!(
        lin.weight().dims(),
        &[96, 32],
        "Linear attend (sortie, entrée)"
    );
    proches(
        &lire(&lin.forward(&x).unwrap()),
        &lire(&y),
        "Linear contre Conv1D",
    );
}

#[test]
fn bloc_0_etape_par_etape() {
    let p = poids();
    let x = gpt2::plongement(&p, &invite()).unwrap();
    let s = gpt2::bloc(&p, 0, &x, cfg()[3]).unwrap();
    comme(&s.ln1, "S4a-4", "b0.ln1");
    comme(&s.qkv, "S4a-4", "b0.qkv");
    comme(&s.attn, "S4a-4", "b0.attn");
    comme(&s.sortie, "S4a-4", "b0.sortie");
}

#[test]
fn attention_causale_ligne_0_et_une_tete() {
    // t = 2, d = 2, une tête : la ligne 0 ne voit qu'elle-même, sa sortie est son v
    let qkv = Tensor::new(
        &[
            [1.0f32, 0.5, 2.0, -1.0, 3.0, 4.0],
            [0.0, 1.0, 1.0, 1.0, -2.0, 6.0],
        ],
        &dev(),
    )
    .unwrap();
    let y = lire(&gpt2::attention_causale(&qkv, 1).unwrap());
    proches(&y[..2], &[3.0, 4.0], "ligne 0");
    // ligne 1 : scores q1·k0 = -1, q1·k1 = 1, échelle 1/√2
    let (s0, s1) = (-1.0f64 / 2f64.sqrt(), 1.0f64 / 2f64.sqrt());
    let (e0, e1) = (s0.exp(), s1.exp());
    let (p0, p1) = (e0 / (e0 + e1), e1 / (e0 + e1));
    proches(
        &y[2..],
        &[p0 * 3.0 + p1 * -2.0, p0 * 4.0 + p1 * 6.0],
        "ligne 1",
    );
}

#[test]
fn le_bloc_garde_le_format_f32() {
    let p = poids();
    let x = gpt2::plongement(&p, &invite()).unwrap();
    assert_eq!(x.dtype(), DType::F32);
    assert_eq!(
        gpt2::bloc(&p, 1, &x, cfg()[3]).unwrap().sortie.dims(),
        &[5, 32]
    );
}
