//! Le lecteur JSON minimal : assez pour l'en-tête d'un safetensors et le vocab.json de GPT-2.

use s4a4::Error;
use s4a4::json::{Json, parse};

#[test]
fn objets_tableaux_et_litteraux() {
    let v = parse(r#" { "b": [1, -2.5e3, true, false, null], "a": {"c": "x"} } "#).unwrap();
    let cles: Vec<&str> = v
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, _)| k.as_str())
        .collect();
    assert_eq!(cles, ["b", "a"], "l'ordre du fichier est gardé");
    assert_eq!(
        v.get("b").unwrap().as_array().unwrap(),
        [
            Json::Number(1.0),
            Json::Number(-2500.0),
            Json::Bool(true),
            Json::Bool(false),
            Json::Null
        ]
    );
    assert_eq!(v.get("a").unwrap().get("c").unwrap().as_str(), Some("x"));
    assert_eq!(v.get("z"), None);
    assert_eq!(parse("[]").unwrap(), Json::Array(vec![]));
    assert_eq!(parse("{}").unwrap(), Json::Object(vec![]));
}

#[test]
fn echappements_et_utf8() {
    let v = parse(r#""\"\\\/\b\f\n\r\t\u00e9\u0120""#).unwrap();
    assert_eq!(v.as_str(), Some("\"\\/\u{8}\u{c}\n\r\té\u{120}"));
    // paire de substitution UTF-16 : un seul caractère hors du plan de base
    assert_eq!(parse(r#""\ud83d\ude00""#).unwrap().as_str(), Some("😀"));
    // UTF-8 écrit tel quel
    assert_eq!(parse("\"élève Ġ\"").unwrap().as_str(), Some("élève Ġ"));
}

#[test]
fn nombres_et_entiers_exacts() {
    assert_eq!(parse("0").unwrap().as_f64(), Some(0.0));
    assert_eq!(parse("-0.5").unwrap().as_f64(), Some(-0.5));
    assert_eq!(parse("1E3").unwrap().as_f64(), Some(1000.0));
    assert_eq!(parse("2.5e-1").unwrap().as_f64(), Some(0.25));
    assert_eq!(
        parse("548105171").unwrap().as_usize(),
        Some(548_105_171),
        "un décalage du vrai fichier"
    );
    assert_eq!(parse("1.5").unwrap().as_usize(), None);
    assert_eq!(parse("-1").unwrap().as_usize(), None);
    assert_eq!(parse("\"3\"").unwrap().as_usize(), None);
}

#[test]
fn erreurs_avec_position() {
    for (texte, pos) in [
        ("{\"a\": 1,}", 8),
        ("[1 2]", 3),
        ("\"abc", 4),
        ("{} x", 3),
        ("01", 1),
        ("\"\\x\"", 2),
        ("\"\\ud800\"", 7),
        ("\"\\u00g1\"", 3),
        ("\"a\nb\"", 2),
        ("1.", 2),
        ("-", 1),
        (".5", 0),
        ("tru", 0),
        ("", 0),
    ] {
        match parse(texte) {
            Err(Error::Json { pos: p, .. }) => assert_eq!(p, pos, "position pour {texte:?}"),
            autre => panic!("{texte:?} : erreur JSON attendue, obtenu {autre:?}"),
        }
    }
}

#[test]
fn imbrication_profonde_refusee_sans_debordement() {
    let ok = format!("{}{}", "[".repeat(64), "]".repeat(64));
    assert!(parse(&ok).is_ok(), "64 niveaux : accepté");
    // 100 000 niveaux : une erreur, pas un débordement de pile (leçon d'ERR-0041)
    assert!(matches!(
        parse(&"[".repeat(100_000)),
        Err(Error::Json { .. })
    ));
}
