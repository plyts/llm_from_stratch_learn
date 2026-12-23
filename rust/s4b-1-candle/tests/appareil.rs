//! Choisir l'appareil, et ce que coûte un format (S4b-1, partie 1).

mod common;

use candle_core::DType;
use common::{dev, valeurs};
use s4b1::{appareil, formats};

#[test]
fn le_cpu_est_toujours_disponible() {
    assert!(appareil::choisir("cpu").unwrap().is_cpu());
}

#[test]
fn un_nom_inconnu_est_refuse_et_nomme() {
    let e = appareil::choisir("tpu").unwrap_err().to_string();
    assert!(
        e.contains("tpu"),
        "le message doit nommer l'appareil refusé : {e}"
    );
}

#[cfg(not(feature = "cuda"))]
#[test]
fn cuda_sans_la_fonctionnalite_dit_comment_compiler() {
    let e = appareil::choisir("cuda").unwrap_err().to_string();
    assert!(
        e.contains("--features cuda"),
        "message sans la commande : {e}"
    );
}

#[cfg(not(feature = "cuda"))]
#[test]
fn auto_sans_cuda_rend_le_cpu() {
    assert!(appareil::choisir("auto").unwrap().is_cpu());
}

// Compilé seulement avec `--features cuda` : jamais par l'IA ni en CI (EXÉCUTÉ PAR L'UTILISATEUR).
#[cfg(feature = "cuda")]
#[test]
fn cuda_compile_et_present() {
    assert!(appareil::choisir("cuda").unwrap().is_cuda());
    assert!(appareil::choisir("auto").unwrap().is_cuda());
}

#[test]
fn arrondis_bf16_et_f16_comme_pytorch() {
    let x: Vec<f32> = valeurs("S4b-1", "dtype.x")
        .iter()
        .map(|&v| v as f32)
        .collect();
    for (dt, nom) in [(DType::BF16, "dtype.bf16"), (DType::F16, "dtype.f16")] {
        let calcule = formats::arrondir(&x, dt, &dev()).unwrap();
        let attendu = valeurs("S4b-1", nom);
        assert_eq!(calcule.len(), attendu.len(), "{nom} : nombre de valeurs");
        for (i, (a, b)) in calcule.iter().zip(&attendu).enumerate() {
            // exact, signe de zéro et infinis compris : un bf16 ou un f16 s'écrit sans perte en f64
            assert!(
                a.to_bits() == b.to_bits(),
                "{nom}[{i}] : {a} au lieu de {b} (pour {})",
                x[i]
            );
        }
    }
}

#[test]
fn octets_des_poids_selon_le_format() {
    let n = 124_439_808; // GPT-2 124M, tête liée
    assert_eq!(formats::octets_poids(n, DType::F32), 497_759_232);
    assert_eq!(formats::octets_poids(n, DType::BF16), 248_879_616);
    assert_eq!(formats::octets_poids(n, DType::F16), 248_879_616);
    assert_eq!(formats::octets_poids(n, DType::F64), 995_518_464);
}
