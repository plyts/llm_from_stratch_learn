//! Le décodeur seul, pour le comparer à tiktoken (tests/test_s4a_4_poids.py).
//!
//!     cargo run --release -p s4a4 --example decoder -- --ids 464,3139,286
//!     cargo run --release -p s4a4 --example decoder -- --tous
//!
//! --ids : une ligne « octets: » (les octets des tokens, en hexadécimal), puis une ligne « texte: »
//! (le texte lu en UTF-8, « � » à la place des suites invalides, en hexadécimal lui aussi : un
//! texte peut contenir un saut de ligne).
//! --tous : une ligne par token du vocabulaire, « id hex ».
//! --vocab FICHIER : par défaut data/weights/gpt2-124M/vocab.json du dépôt.

use s4a4::Decoder;
use std::path::PathBuf;
use std::process::ExitCode;

fn hex(octets: &[u8]) -> String {
    octets.iter().map(|b| format!("{b:02x}")).collect()
}

fn lancer() -> Result<(), Box<dyn std::error::Error>> {
    let mut vocab =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/weights/gpt2-124M/vocab.json");
    let (mut ids, mut tous) = (None, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--vocab" => vocab = args.next().ok_or("--vocab : valeur manquante")?.into(),
            "--tous" => tous = true,
            "--ids" => {
                let liste = args.next().ok_or("--ids : valeur manquante")?;
                ids = Some(
                    liste
                        .split(',')
                        .map(|x| x.trim().parse::<usize>())
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
            _ => return Err(format!("option inconnue : {a}").into()),
        }
    }
    let d = Decoder::from_file(&vocab)?;
    if tous {
        for id in 0..d.len() {
            println!("{id} {}", hex(d.token_bytes(id).unwrap_or_default()));
        }
    }
    if let Some(ids) = ids {
        let mut octets = Vec::new();
        for &id in &ids {
            octets.extend_from_slice(
                d.token_bytes(id)
                    .ok_or(s4a4::Error::Token { id, vocab: d.len() })?,
            );
        }
        println!("octets: {}", hex(&octets));
        println!("texte: {}", hex(d.decode(&ids)?.as_bytes()));
    }
    Ok(())
}

fn main() -> ExitCode {
    match lancer() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("erreur : {e}");
            ExitCode::FAILURE
        }
    }
}
