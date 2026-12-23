//! Ouvrir un bloc scellé par portelib (Python) : mêmes fichiers, mêmes refus.

mod common;

use common::{arbre, cle_essai, dossier_vide, fixtures, racine};
use porte::{Erreur, cle_du_bloc_non_scelle, inline_captures, open_block};

#[test]
fn ouvre_un_bloc_comme_portelib() {
    let dest = dossier_vide("ouvre");
    let noms = open_block(&racine(), "T-1", &cle_essai("T-0"), &dest).unwrap();
    let attendu = arbre(&fixtures().join("attendu").join("T-1"));
    let obtenu = arbre(&dest);
    assert_eq!(
        obtenu.keys().collect::<Vec<_>>(),
        attendu.keys().collect::<Vec<_>>()
    );
    for (nom, octets) in &attendu {
        assert!(
            obtenu[nom] == *octets,
            "{nom} diffère de l'extraction de portelib"
        );
    }
    // les noms rendus : ceux de l'archive, dans son ordre
    let mut tries = noms.clone();
    tries.sort();
    assert_eq!(noms, tries);
    assert_eq!(noms.len(), attendu.len());
}

#[test]
fn la_cle_est_normalisee() {
    let dest = dossier_vide("normalisee");
    let cle = format!(
        "  {}  ",
        cle_essai("T-0").to_uppercase().replace('-', " _ ")
    );
    assert!(open_block(&racine(), "T-1", &cle, &dest).is_ok());
}

#[test]
fn mauvaise_cle_rien_n_est_ecrit() {
    let dest = dossier_vide("mauvaise");
    let err = open_block(&racine(), "T-1", "pas-la-bonne-cle", &dest).unwrap_err();
    assert!(matches!(err, Erreur::CleIncorrecte), "{err}");
    assert_eq!(err.to_string(), "clé incorrecte");
    assert!(arbre(&dest).is_empty());
}

#[test]
fn lien_symbolique_refuse_rien_n_est_ecrit() {
    let dest = dossier_vide("lien");
    let err = open_block(&racine(), "T-8", &cle_essai("T-0"), &dest).unwrap_err();
    assert_eq!(
        err.to_string(),
        "entrée d'archive refusée : guides/lien.html"
    );
    assert!(
        arbre(&dest).is_empty(),
        "le premier fichier, valide, ne doit pas être écrit non plus"
    );
}

#[test]
fn chemin_qui_sort_refuse_rien_n_est_ecrit() {
    let base = dossier_vide("sortie");
    let dest = base.join("dest");
    std::fs::create_dir(&dest).unwrap();
    let err = open_block(&racine(), "T-9", &cle_essai("T-0"), &dest).unwrap_err();
    assert_eq!(err.to_string(), "entrée d'archive refusée : ../dehors.txt");
    assert!(arbre(&base).is_empty());
}

#[test]
fn bloc_absent() {
    let dest = dossier_vide("absent");
    let err = open_block(&racine(), "T-2", &cle_essai("T-1"), &dest).unwrap_err();
    assert!(matches!(err, Erreur::NonScelle), "{err}");
}

#[test]
fn bloc_non_scelle_dit_si_la_cle_est_la_bonne() {
    assert_eq!(
        cle_du_bloc_non_scelle(&racine(), "T-2", &cle_essai("T-1")).unwrap(),
        Some(true)
    );
    let normalisee = cle_essai("T-1").to_uppercase().replace('-', " ");
    assert_eq!(
        cle_du_bloc_non_scelle(&racine(), "T-2", &normalisee).unwrap(),
        Some(true)
    );
    assert_eq!(
        cle_du_bloc_non_scelle(&racine(), "T-2", "autre-cle").unwrap(),
        Some(false)
    );
    // aucune porte ne mène à T-7
    assert_eq!(
        cle_du_bloc_non_scelle(&racine(), "T-7", "autre-cle").unwrap(),
        None
    );
}

#[test]
fn captures_integrees_comme_pagebuild() {
    let lire = |rel: &str| match rel {
        "captures/a.png" => Some(vec![1, 2, 3]),
        "captures/ui/b.SVG" => Some(b"<svg/>".to_vec()),
        _ => None,
    };
    let page = concat!(
        r#"<img src="../captures/a.png" alt="a">"#,
        r#"<img src="../captures/ui/b.SVG">"#,
        r#"<img src="../captures/manque.png">"#,
        r#"<img src="../captures/x/../a.png">"#,
        r#"<img src="../captures/a b.png">"#,
        r#"<img src="../captures/notes.txt">"#,
    );
    let (html, manquants) = inline_captures(page, lire);
    assert!(html.starts_with(
        r#"<img src="data:image/png;base64,AQID" data-capture="captures/a.png" alt="a">"#
    ));
    assert!(
        html.contains(
            r#"src="data:image/svg+xml;base64,PHN2Zy8+" data-capture="captures/ui/b.SVG""#
        )
    );
    for garde in ["manque.png", "x/../a.png", "a b.png", "notes.txt"] {
        assert!(
            html.contains(&format!(r#"src="../captures/{garde}""#)),
            "{garde}"
        );
    }
    // comme Python : « manque » (lu, absent) et « notes.txt » (type inconnu) sont signalés ;
    // les deux autres ne correspondent pas au motif.
    assert_eq!(manquants, vec!["captures/manque.png", "captures/notes.txt"]);
}
