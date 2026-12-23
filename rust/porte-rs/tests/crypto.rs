//! Primitives : même résultat que `python/portelib/crypto.py`.

use porte::{derive_key, normalize_key};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[test]
fn normalisation_de_la_cle() {
    assert_eq!(normalize_key("Ka Lo-MI "), "ka-lo-mi");
    assert_eq!(normalize_key("  ka__lo--mi  "), "ka-lo-mi");
    assert_eq!(normalize_key("KA LO_MI"), "ka-lo-mi");
    assert_eq!(normalize_key(""), "");
}

#[test]
fn pbkdf2_sha256_vecteurs_rfc_7914() {
    // RFC 7914, section 11 ; mêmes valeurs que hashlib.pbkdf2_hmac (32 premiers octets).
    let k = derive_key("passwd", b"salt", 1);
    assert_eq!(
        hex(&k),
        "55ac046e56e3089fec1691c22544b605f94185216dde0465e68b9d57c20dacbc"
    );
    let k = derive_key("Password", b"NaCl", 80_000);
    assert_eq!(
        hex(&k),
        "4ddcd8f60b98be21830cee5ef22701f9641a4418d04c0414aeff08876b34ab56"
    );
}

#[test]
fn secret_en_utf8() {
    // Python encode le secret en UTF-8 : « é » fait 2 octets, pas 1.
    assert_ne!(derive_key("é", b"sel", 1), derive_key("e", b"sel", 1));
}
