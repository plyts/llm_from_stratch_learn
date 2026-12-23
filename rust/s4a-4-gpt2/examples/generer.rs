//! Générer avec le vrai GPT-2 124M (poids et vocab.json : uv run python scripts/telecharger_gpt2.py).
//!
//!     cargo run --release -p s4a4 --example generer -- --ids 464,3139,286,4881,318 --n 12
//!     cargo run --release -p s4a4 --example generer -- --ids 464,3139,286,4881,318 --n 30 \
//!         --temperature 0.8 --top-k 40 --graine 1
//!
//! Les ids d'une invite viennent du tokeniseur de GPT-2, en Python (ce module ne fait que le sens
//! ids → texte) :
//!     uv run python -c "import tiktoken; print(tiktoken.get_encoding('gpt2').encode('The capital of France is'))"
//!
//! Options : --poids FICHIER, --vocab FICHIER (par défaut data/weights/gpt2-124M/ du dépôt),
//! --tetes 12, --logits (écrit aussi les logits de la dernière position de l'invite : pour les
//! tests croisés avec PyTorch).

use s4a4::{Decoder, Gpt2, Sampler, generate, greedy};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

struct Options {
    poids: PathBuf,
    vocab: PathBuf,
    tetes: usize,
    ids: Vec<usize>,
    n: usize,
    tirage: Option<(f64, usize, u64)>,
    logits: bool,
}

fn options() -> Result<Options, String> {
    let dossier = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/weights/gpt2-124M");
    let mut o = Options {
        poids: dossier.join("model.safetensors"),
        vocab: dossier.join("vocab.json"),
        tetes: 12,
        ids: Vec::new(),
        n: 20,
        tirage: None,
        logits: false,
    };
    let (mut temperature, mut top_k, mut graine) = (None, 40, 0);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut valeur = || args.next().ok_or(format!("{a} : valeur manquante"));
        let nombre = |v: String| {
            v.parse::<f64>()
                .map_err(|_| format!("{a} : nombre attendu"))
        };
        match a.as_str() {
            "--poids" => o.poids = valeur()?.into(),
            "--vocab" => o.vocab = valeur()?.into(),
            "--tetes" => o.tetes = nombre(valeur()?)? as usize,
            "--n" => o.n = nombre(valeur()?)? as usize,
            "--temperature" => temperature = Some(nombre(valeur()?)?),
            "--top-k" => top_k = nombre(valeur()?)? as usize,
            "--graine" => graine = nombre(valeur()?)? as u64,
            "--logits" => o.logits = true,
            "--ids" => {
                o.ids = valeur()?
                    .split(',')
                    .map(|x| x.trim().parse().map_err(|_| format!("--ids : {x:?}")))
                    .collect::<Result<_, _>>()?
            }
            _ => return Err(format!("option inconnue : {a}")),
        }
    }
    if o.ids.is_empty() {
        return Err("--ids attendu (ids séparés par des virgules)".into());
    }
    o.tirage = temperature.map(|t| (t, top_k, graine));
    Ok(o)
}

fn lancer(o: Options) -> Result<(), Box<dyn std::error::Error>> {
    let debut = Instant::now();
    let modele = Gpt2::from_file(&o.poids, o.tetes)?;
    let vocab = Decoder::from_file(&o.vocab)?;
    let c = modele.cfg;
    println!(
        "modèle : {} paramètres, {} blocs, d = {}, {} têtes, contexte {}, chargé en {:.2} s",
        modele.n_params(),
        c.n_layer,
        c.d,
        c.n_head,
        c.ctx,
        debut.elapsed().as_secs_f64()
    );
    println!("invite : {:?}", vocab.decode(&o.ids)?);
    if o.logits {
        let logits = modele.forward(&o.ids)?;
        let derniere = &logits[logits.len() - c.vocab..];
        let texte: Vec<String> = derniere.iter().map(|v| format!("{v:e}")).collect();
        println!("logits: {}", texte.join(" "));
    }
    let debut = Instant::now();
    let ids = match o.tirage {
        None => greedy(&modele, &o.ids, o.n)?,
        Some((t, k, graine)) => {
            println!("tirage : température {t}, top-k {k}, graine {graine}");
            let mut s = Sampler::new(t, k, graine)?;
            generate(&modele, &o.ids, o.n, |l| s.pick(l))?
        }
    };
    let duree = debut.elapsed().as_secs_f64();
    println!("suite : {:?}", vocab.decode(&ids[o.ids.len()..])?);
    let texte: Vec<String> = ids.iter().map(usize::to_string).collect();
    println!("ids: {}", texte.join(" "));
    println!(
        "temps : {} tokens générés en {duree:.2} s ({:.1} tokens/s, invite comprise)",
        o.n,
        o.n as f64 / duree
    );
    Ok(())
}

fn main() -> ExitCode {
    let o = match options() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    match lancer(o) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("erreur : {e}");
            ExitCode::FAILURE
        }
    }
}
