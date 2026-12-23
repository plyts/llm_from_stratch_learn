//! Lire un fichier safetensors : 8 octets de longueur, un en-tête JSON, puis les nombres bruts.

mod common;

use common::{f32_le, fichier, golden};
use s4a4::{Error, SafeTensors};
use std::fs::File;
use std::io::BufReader;

#[test]
fn en_tete_du_mini_gpt2() {
    let f = BufReader::new(File::open(golden("mini_gpt2.safetensors")).unwrap());
    let st = SafeTensors::read(f).unwrap();
    // wte, wpe, ln_f (2), et 13 tenseurs par bloc dont le masque « attn.bias »
    assert_eq!(st.tensors.len(), 4 + 2 * 13);
    assert_eq!(st.metadata, [("format".to_string(), "pt".to_string())]);
    let wte = st.info("wte.weight").unwrap();
    assert_eq!(
        (wte.dtype.as_str(), wte.shape.as_slice()),
        ("F32", &[48, 32][..])
    );
    assert_eq!(wte.end - wte.start, 48 * 32 * 4);
    assert_eq!(
        st.info("h.0.attn.bias").unwrap().shape,
        [1, 1, 16, 16],
        "le masque causal est un tenseur du fichier"
    );
    assert_eq!(
        st.info("h.1.attn.c_attn.weight").unwrap().shape,
        [32, 96],
        "Conv1D : (entrée, sortie)"
    );
}

#[test]
fn lire_un_tenseur_ecrit_a_la_main() {
    // l'en-tête peut finir par des espaces (alignement des données sur 8 octets)
    let entete = r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}    "#;
    let mut st = SafeTensors::read(fichier(entete, &f32_le(&[1.5, -2.0]))).unwrap();
    assert_eq!(st.read_f32("x").unwrap(), [1.5, -2.0]);
    assert!(st.metadata.is_empty());
    // deux tenseurs : les décalages comptent depuis le début des données, pas du fichier
    let entete = r#"{"b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]},"a":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}}"#;
    let mut st = SafeTensors::read(fichier(entete, &f32_le(&[7.0, 9.0]))).unwrap();
    assert_eq!(st.read_f32("b").unwrap(), [9.0]);
    assert_eq!(st.read_f32("a").unwrap(), [7.0]);
    assert_eq!(
        st.read_f32("b").unwrap(),
        [9.0],
        "relire après un autre tenseur"
    );
}

#[test]
fn fichier_tronque() {
    let court = std::io::Cursor::new(vec![1u8, 0, 0]);
    assert!(matches!(SafeTensors::read(court), Err(Error::Format(_))));
    // l'en-tête annonce 1000 octets, le fichier n'en a que 20
    let mut v = 1000u64.to_le_bytes().to_vec();
    v.extend_from_slice(b"{\"x\":            ");
    assert!(matches!(
        SafeTensors::read(std::io::Cursor::new(v)),
        Err(Error::Format(_))
    ));
}

#[test]
fn decalages_hors_des_donnees() {
    let entete = r#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
    assert!(matches!(
        SafeTensors::read(fichier(entete, &f32_le(&[1.0, 2.0]))),
        Err(Error::Format(_))
    ));
    let entete = r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}}"#;
    assert!(matches!(
        SafeTensors::read(fichier(entete, &f32_le(&[1.0, 2.0]))),
        Err(Error::Format(_))
    ));
}

#[test]
fn taille_incoherente_avec_la_forme() {
    // 8 octets pour 3 nombres F32 (12 octets) : trop peu, puis 8 octets pour 1 nombre : trop
    for forme in ["[3]", "[1]"] {
        let entete = format!(r#"{{"x":{{"dtype":"F32","shape":{forme},"data_offsets":[0,8]}}}}"#);
        assert!(
            matches!(
                SafeTensors::read(fichier(&entete, &f32_le(&[1.0, 2.0]))),
                Err(Error::Format(_))
            ),
            "forme {forme}"
        );
    }
}

#[test]
fn types_autres_que_f32() {
    // F16 : un type connu (2 octets), l'en-tête se lit ; c'est la conversion en f32 qui refuse
    let entete = r#"{"h":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#;
    let mut st = SafeTensors::read(fichier(entete, &[0u8; 8])).unwrap();
    match st.read_f32("h") {
        Err(Error::DType { name, dtype }) => {
            assert_eq!((name.as_str(), dtype.as_str()), ("h", "F16"))
        }
        autre => panic!("DType attendu, obtenu {autre:?}"),
    }
    // un type inconnu : la taille ne peut pas être vérifiée, le fichier est refusé
    let entete = r#"{"h":{"dtype":"F33","shape":[2],"data_offsets":[0,8]}}"#;
    assert!(matches!(
        SafeTensors::read(fichier(entete, &[0u8; 8])),
        Err(Error::Format(_))
    ));
}

#[test]
fn tenseur_absent_et_en_tete_invalide() {
    let entete = r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut st = SafeTensors::read(fichier(entete, &f32_le(&[1.0]))).unwrap();
    match st.read_f32("y") {
        Err(Error::Missing(nom)) => assert_eq!(nom, "y"),
        autre => panic!("Missing attendu, obtenu {autre:?}"),
    }
    // un nom en double, un en-tête qui n'est pas un objet, un JSON cassé
    let double = r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    assert!(matches!(
        SafeTensors::read(fichier(double, &f32_le(&[1.0]))),
        Err(Error::Format(_))
    ));
    assert!(matches!(
        SafeTensors::read(fichier("[1, 2]", &[])),
        Err(Error::Format(_))
    ));
    assert!(matches!(
        SafeTensors::read(fichier("{\"x\": ", &[])),
        Err(Error::Json { .. })
    ));
}
