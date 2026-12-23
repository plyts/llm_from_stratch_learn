//! Traits : une interface `Activation`, trois types, appel générique et appel dynamique (dyn).
mod common;
use common::{assert_close, g32, golden};
use s4a1::*;

#[test]
fn activations_egales_a_pytorch() {
    let g = golden();
    let x = g32(&g, "activation.x");
    assert_close(&apply_all(&Relu, &x), &g32(&g, "relu.y"), "relu");
    assert_close(
        &apply_all(&GeluTanh, &x),
        &g32(&g, "gelu_tanh.y"),
        "gelu_tanh",
    );
    assert_close(&apply_all(&Silu, &x), &g32(&g, "silu.y"), "silu");
}

#[test]
fn gelu_est_l_approximation_tanh() {
    // l'erf exacte donnerait 0,841345 en 1 ; l'approximation tanh donne 0,841192
    assert!(
        (GeluTanh.apply(1.0) - 0.841_192).abs() < 1e-5,
        "{}",
        GeluTanh.apply(1.0)
    );
}

#[test]
fn noms_des_activations() {
    assert_eq!(Relu.name(), "relu");
    assert_eq!(GeluTanh.name(), "gelu");
    assert_eq!(Silu.name(), "silu");
}

#[test]
fn choix_a_l_execution_par_le_nom() {
    for nom in ["relu", "gelu", "silu"] {
        let act = activation_by_name(nom).unwrap_or_else(|| panic!("{nom} introuvable"));
        assert_eq!(act.name(), nom);
    }
    assert!(activation_by_name("tanh").is_none());
    assert!(
        activation_by_name("RELU").is_none(),
        "les noms sont en minuscules"
    );
}

#[test]
fn appel_dynamique_egal_a_l_appel_generique() {
    let x = [-2.0f32, -0.5, 0.0, 0.5, 3.0];
    let liste: Vec<Box<dyn Activation>> = vec![Box::new(Relu), Box::new(GeluTanh), Box::new(Silu)];
    let statiques = [
        apply_all(&Relu, &x),
        apply_all(&GeluTanh, &x),
        apply_all(&Silu, &x),
    ];
    for (act, attendu) in liste.iter().zip(statiques.iter()) {
        assert_eq!(&apply_all(act.as_ref(), &x), attendu, "{}", act.name());
    }
    assert!(apply_all(&Relu, &[]).is_empty());
}
