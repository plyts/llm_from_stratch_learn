//! Le binaire `porte` : mêmes messages et codes de retour que `python porte.py open`.

mod common;

use common::{arbre, cle_essai, dossier_vide, racine};
use std::io::Write;
use std::process::{Command, Output, Stdio};

fn porte(args: &[&str], etat: &std::path::Path, entree: Option<&str>) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_porte"));
    cmd.arg("--racine")
        .arg(racine())
        .args(args)
        .env("PORTE_STATE", etat);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut enfant = cmd.spawn().unwrap();
    let mut stdin = enfant.stdin.take().unwrap();
    if let Some(e) = entree {
        stdin.write_all(e.as_bytes()).unwrap();
    }
    drop(stdin);
    enfant.wait_with_output().unwrap()
}

fn texte(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

#[test]
fn open_affiche_les_fichiers_et_note_la_date() {
    let base = dossier_vide("cli-open");
    let (dest, etat) = (base.join("dest"), base.join("etat.json"));
    let cle = cle_essai("T-0");
    let o = porte(
        &["--dest", dest.to_str().unwrap(), "open", "T-1", &cle],
        &etat,
        None,
    );
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let t = texte(&o);
    assert!(
        t.starts_with("Bloc T-1 ouvert : 6 fichier(s) extrait(s).\n"),
        "{t}"
    );
    assert!(t.contains("\n   guides/T-1.html\n"), "{t}");
    assert!(!t.contains(&cle), "la clé ne doit jamais être affichée");
    assert_eq!(arbre(&dest).len(), 6);
    let e = std::fs::read_to_string(&etat).unwrap();
    assert!(
        e.starts_with("{\n \"_ouvertures\": {\n  \"T-1\": \"20"),
        "{e}"
    );
}

#[test]
fn cle_lue_sur_l_entree_standard() {
    let base = dossier_vide("cli-stdin");
    let (dest, etat) = (base.join("dest"), base.join("etat.json"));
    let entree = format!("{}\n", cle_essai("T-0"));
    let o = porte(
        &["--dest", dest.to_str().unwrap(), "open", "T-1", "-"],
        &etat,
        Some(&entree),
    );
    assert_eq!(o.status.code(), Some(0), "{}", texte(&o));
    assert!(
        texte(&o).starts_with("Bloc T-1 ouvert : 6 fichier(s)"),
        "{}",
        texte(&o)
    );
    assert_eq!(arbre(&dest).len(), 6);
}

#[test]
fn mauvaise_cle_echec_et_code_1() {
    let base = dossier_vide("cli-mauvaise");
    let (dest, etat) = (base.join("dest"), base.join("etat.json"));
    let o = porte(
        &["--dest", dest.to_str().unwrap(), "open", "T-1", "faux"],
        &etat,
        None,
    );
    assert_eq!(o.status.code(), Some(1));
    assert_eq!(texte(&o), "ÉCHEC : clé incorrecte\n");
    assert!(!etat.exists(), "rien n'est noté quand la clé est fausse");
}

#[test]
fn bloc_pas_encore_scelle() {
    let etat = dossier_vide("cli-non-scelle").join("etat.json");
    let o = porte(&["open", "T-2", &cle_essai("T-1")], &etat, None);
    assert_eq!(o.status.code(), Some(0));
    assert_eq!(
        texte(&o),
        "Le bloc T-2 n'est pas encore scellé dans le dépôt (pas encore produit).\n\
         Clé : CORRECTE (gardée par toi, hors dépôt)\n"
    );
    let o = porte(&["open", "T-2", "faux"], &etat, None);
    assert_eq!(o.status.code(), Some(1));
    assert!(texte(&o).ends_with("Clé : INCORRECTE\n"));
    let o = porte(&["open", "T-7", "faux"], &etat, None);
    assert_eq!(o.status.code(), Some(1));
    assert_eq!(
        texte(&o),
        "Le bloc T-7 n'est pas encore scellé dans le dépôt (pas encore produit).\n"
    );
}

#[test]
fn archive_refusee_echec_et_code_1() {
    let base = dossier_vide("cli-refus");
    let (dest, etat) = (base.join("dest"), base.join("etat.json"));
    let o = porte(
        &[
            "--dest",
            dest.to_str().unwrap(),
            "open",
            "T-9",
            &cle_essai("T-0"),
        ],
        &etat,
        None,
    );
    assert_eq!(o.status.code(), Some(1));
    assert_eq!(
        texte(&o),
        "ÉCHEC : entrée d'archive refusée : ../dehors.txt\n"
    );
}

#[test]
fn usage() {
    let etat = dossier_vide("cli-usage").join("etat.json");
    let o = porte(&["ouvrir"], &etat, None);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("porte open <bloc> <clé>"));
}
