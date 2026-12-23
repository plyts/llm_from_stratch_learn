//! `porte` : les commandes de porte.py, en Rust (à partir de S4).
//!
//!     cargo run -p porte-rs --release -- open S4a-2 <clé>
//!     cargo run -p porte-rs --release -- open S4a-2 -        (clé lue sur l'entrée standard)
//!
//! Même effet que `python porte.py open S4a-2 <clé>` : vérifie la clé, déchiffre le bloc dans le
//! dépôt (guides/, captures/, companions/, exercises/), note la date dans progress/.

use std::io::BufRead;
use std::path::PathBuf;
use std::process::ExitCode;

use porte::{Erreur, cle_du_bloc_non_scelle, date_du_jour_utc, noter_ouverture, open_block};

const USAGE: &str = "usage : porte open <bloc> <clé>\n\
                     options : --racine DOSSIER (le dépôt), --dest DOSSIER (où extraire)\n\
                     clé « - » : lue sur l'entrée standard";

fn usage() -> ExitCode {
    eprintln!("{USAGE}");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let (mut racine, mut dest, mut reste) = (None, None, Vec::new());
    while let Some(a) = args.next() {
        match a.as_str() {
            "--racine" => racine = args.next().map(PathBuf::from),
            "--dest" => dest = args.next().map(PathBuf::from),
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            _ => reste.push(a),
        }
    }
    let [cmd, bloc, cle] = reste.as_slice() else {
        return usage();
    };
    if cmd != "open" {
        return usage();
    }
    let Some(racine) = racine.or_else(|| {
        std::env::current_dir()
            .ok()
            .and_then(|d| porte::trouver_racine(&d))
    }) else {
        eprintln!(
            "dépôt introuvable (aucun dossier locked/gates au-dessus) : lance porte depuis le dépôt, ou --racine"
        );
        return ExitCode::from(2);
    };
    let cle = if cle == "-" {
        let mut ligne = String::new();
        if std::io::stdin().lock().read_line(&mut ligne).is_err() {
            return usage();
        }
        ligne // le retour à la ligne est retiré par normalize_key, comme les espaces
    } else {
        cle.clone()
    };
    let dest = dest.unwrap_or_else(|| racine.clone());
    match open_block(&racine, bloc, &cle, &dest) {
        Ok(noms) => {
            let etat = std::env::var_os("PORTE_STATE")
                .map(PathBuf::from)
                .unwrap_or_else(|| racine.join("progress").join("porte_state.json"));
            if let Err(e) = noter_ouverture(&etat, bloc, &date_du_jour_utc()) {
                eprintln!("date d'ouverture non notée ({}) : {e}", etat.display());
            }
            println!("Bloc {bloc} ouvert : {} fichier(s) extrait(s).", noms.len());
            for n in noms {
                println!("   {n}");
            }
            ExitCode::SUCCESS
        }
        Err(Erreur::NonScelle) => {
            println!("Le bloc {bloc} n'est pas encore scellé dans le dépôt (pas encore produit).");
            match cle_du_bloc_non_scelle(&racine, bloc, &cle) {
                Ok(Some(true)) => {
                    println!("Clé : CORRECTE (gardée par toi, hors dépôt)");
                    ExitCode::SUCCESS
                }
                Ok(Some(false)) => {
                    println!("Clé : INCORRECTE");
                    ExitCode::from(1)
                }
                Ok(None) => ExitCode::from(1),
                Err(e) => {
                    println!("ÉCHEC : {e}");
                    ExitCode::from(1)
                }
            }
        }
        Err(e) => {
            println!("ÉCHEC : {e}");
            ExitCode::from(1)
        }
    }
}
