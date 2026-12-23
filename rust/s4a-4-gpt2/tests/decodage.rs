//! Des ids au texte : vocab.json écrit chaque token avec l'alphabet « octet par octet » de GPT-2.

mod common;

use common::{entiers, golden, octets};
use s4a4::{Decoder, Error, byte_to_char};
use std::collections::HashSet;

#[test]
fn alphabet_octet_par_octet() {
    assert_eq!(byte_to_char(b'!'), '!');
    assert_eq!(byte_to_char(b'a'), 'a');
    assert_eq!(byte_to_char(b' '), 'Ġ', "l'espace");
    assert_eq!(byte_to_char(b'\n'), 'Ċ');
    assert_eq!(byte_to_char(0), 'Ā');
    assert_eq!(
        byte_to_char(0xAD),
        'Ń',
        "le tiret conditionnel n'est pas imprimable"
    );
    assert_eq!(byte_to_char(0xE9), 'é');
    let tous: HashSet<char> = (0..=255u8).map(byte_to_char).collect();
    assert_eq!(tous.len(), 256, "deux octets, deux caractères");
}

fn mini_vocab() -> Decoder {
    Decoder::from_file(golden("mini_vocab.json")).unwrap()
}

#[test]
fn decoder_comme_python() {
    let d = mini_vocab();
    assert_eq!(d.len(), 48);
    assert_eq!(d.token_bytes(29), Some(&b" le"[..]));
    assert_eq!(d.token_bytes(47), Some(&b"<|endoftext|>"[..]));
    for nom in ["glouton", "echantillon"] {
        let texte = d.decode(&entiers(nom)).unwrap();
        assert_eq!(texte.as_bytes(), octets(&format!("texte.{nom}")), "{nom}");
    }
    // é = deux octets, deux tokens : séparés, le premier seul n'est pas de l'UTF-8 valide
    assert_eq!(d.decode(&[33]).unwrap(), "\u{FFFD}");
    assert_eq!(d.decode(&[33]).unwrap().as_bytes(), octets("texte.coupe"));
    assert_eq!(d.decode(&[33, 34]).unwrap(), "é");
    assert_eq!(d.decode(&[]).unwrap(), "");
}

#[test]
fn id_hors_du_vocabulaire() {
    match mini_vocab().decode(&[1, 48]) {
        Err(Error::Token { id, vocab }) => assert_eq!((id, vocab), (48, 48)),
        autre => panic!("Token attendu, obtenu {autre:?}"),
    }
}

#[test]
fn vocabulaire_invalide() {
    for texte in [
        r#"{"a": 0, "b": 2}"#,   // il manque l'id 1
        r#"{"a": 0, "b": 0}"#,   // id en double
        r#"{"a": 0, "b": -1}"#,  // id négatif
        r#"{"a": 0, "b": "1"}"#, // id qui n'est pas un nombre
        "{\"\u{200}\": 0}",      // caractère hors de l'alphabet de GPT-2
        "[\"a\"]",               // pas un objet
    ] {
        assert!(
            matches!(Decoder::from_vocab_json(texte), Err(Error::Format(_))),
            "{texte}"
        );
    }
    assert!(matches!(
        Decoder::from_vocab_json("{\"a\": 0"),
        Err(Error::Json { .. })
    ));
}
