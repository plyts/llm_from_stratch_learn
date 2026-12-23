//! Date d'ouverture notée dans progress/porte_state.json, au format de porte.py.

mod common;

use common::dossier_vide;
use porte::{date_civile, noter_ouverture};

#[test]
fn dates_civiles() {
    // jours depuis le 1970-01-01, vérifiés avec datetime.date de Python
    assert_eq!(date_civile(0), "1970-01-01");
    assert_eq!(date_civile(-1), "1969-12-31");
    assert_eq!(date_civile(11_017), "2000-03-01");
    assert_eq!(date_civile(19_782), "2024-02-29");
    assert_eq!(date_civile(20_810), "2026-12-23");
}

#[test]
fn etat_cree_au_format_de_python() {
    let f = dossier_vide("etat-cree")
        .join("progress")
        .join("porte_state.json");
    noter_ouverture(&f, "T-1", "2026-12-23").unwrap();
    // json.dumps(etat, indent=1, ensure_ascii=False)
    assert_eq!(
        std::fs::read_to_string(&f).unwrap(),
        "{\n \"_ouvertures\": {\n  \"T-1\": \"2026-12-23\"\n }\n}"
    );
}

#[test]
fn etat_existant_garde_ordre_et_accents() {
    let f = dossier_vide("etat-existant").join("porte_state.json");
    std::fs::write(
        &f,
        "{\"S1-1\": {\"E1\": {\"echecs\": 2}}, \"note\": \"élève\", \
         \"_ouvertures\": {\"I-2\": \"2026-12-01\"}}",
    )
    .unwrap();
    noter_ouverture(&f, "T-1", "2026-12-23").unwrap();
    assert_eq!(
        std::fs::read_to_string(&f).unwrap(),
        "{\n \"S1-1\": {\n  \"E1\": {\n   \"echecs\": 2\n  }\n },\n \"note\": \"élève\",\n \
         \"_ouvertures\": {\n  \"I-2\": \"2026-12-01\",\n  \"T-1\": \"2026-12-23\"\n }\n}"
    );
}
