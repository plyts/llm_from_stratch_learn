//! Expériences de S4a-4 sur le vrai GPT-2 124M (uv run python scripts/telecharger_gpt2.py).
//!
//!     cargo run --release -p s4a4 --example experiences_s4a4             # constats
//!     cargo run --release -p s4a4 --example experiences_s4a4 -- --bench  # + temps et lignes CSV
//!
//! 1. l'en-tête se lit sans les données ; 2. les formes donnent la configuration et la mémoire ;
//! 3. le cache KV : même suite, beaucoup moins de positions calculées ; 4. tirages reproductibles.
//!
//! Invite : « The capital of France is » (ids donnés par tiktoken, voir l'exemple generer).

use s4a4::{Decoder, Gpt2, KvCache, SafeTensors, Sampler, argmax, generate, greedy};
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::time::Instant;

const INVITE: [usize; 5] = [464, 3139, 286, 4881, 318];

fn dossier() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/weights/gpt2-124M")
}

fn ms(debut: Instant) -> f64 {
    debut.elapsed().as_secs_f64() * 1e3
}

/// Date UTC « AAAA-MM-JJ hh:mm » sans dépendance (algorithme des jours civils de H. Hinnant).
fn maintenant_utc() -> String {
    let s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let (jours, sec) = (s.div_euclid(86_400), s.rem_euclid(86_400));
    let z = jours + 719_468;
    let ere = z.div_euclid(146_097);
    let doe = z - ere * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let jour = doy - (153 * mp + 2) / 5 + 1;
    let mois = if mp < 10 { mp + 3 } else { mp - 9 };
    let an = yoe + ere * 400 + i64::from(mois <= 2);
    format!(
        "{an:04}-{mois:02}-{jour:02} {:02}:{:02}",
        sec / 3600,
        sec % 3600 / 60
    )
}

/// Génération gloutonne SANS cache : à chaque pas, toute la suite repasse dans le modèle.
/// Rend la suite et le nombre de positions calculées.
fn glouton_sans_cache(m: &Gpt2, invite: &[usize], n: usize) -> (Vec<usize>, usize) {
    let (mut ids, mut positions) = (invite.to_vec(), 0);
    for _ in 0..n {
        let logits = m.forward(&ids).expect("dans la fenêtre");
        positions += ids.len();
        ids.push(argmax(&logits[logits.len() - m.cfg.vocab..]));
    }
    (ids, positions)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bench = std::env::args().any(|a| a == "--bench");
    let mut csv: Vec<(&str, usize, f64)> = Vec::new();
    let poids = dossier().join("model.safetensors");

    println!("== 1. l'en-tête d'abord : on sait tout du fichier sans lire les données");
    let t = Instant::now();
    let st = SafeTensors::read(BufReader::new(File::open(&poids)?))?;
    let t_entete = ms(t);
    let taille = std::fs::metadata(&poids)?.len();
    let donnees: usize = st.tensors.values().map(|i| i.end - i.start).sum();
    let masques = st
        .tensors
        .keys()
        .filter(|k| k.ends_with(".attn.bias"))
        .count();
    println!(
        "{} tenseurs ({masques} masques « .attn.bias » compris), métadonnées {:?}",
        st.tensors.len(),
        st.metadata
    );
    println!(
        "fichier : {taille} octets ; données décrites par l'en-tête : {donnees} octets ; reste \
         (8 octets de longueur + en-tête JSON) : {} octets",
        taille as usize - donnees
    );
    for nom in [
        "wte.weight",
        "wpe.weight",
        "h.0.attn.c_attn.weight",
        "h.0.attn.bias",
    ] {
        let i = st.info(nom)?;
        println!("  {nom:24} {} {:?}", i.dtype, i.shape);
    }
    let n_tenseurs = st.tensors.len();
    drop(st);

    println!("\n== 2. la configuration vient des formes ; la mémoire vient de la configuration");
    let t = Instant::now();
    let m = Gpt2::from_file(&poids, 12)?;
    let t_chargement = ms(t);
    let c = m.cfg;
    println!("{c:?}");
    println!(
        "paramètres : {} (masques exclus) ; en f32 : {:.1} Mo",
        m.n_params(),
        m.n_params() as f64 * 4.0 / 1e6
    );
    let par_position = 2 * c.n_layer * c.d * 4;
    println!(
        "cache KV : 2 (k, v) × {} blocs × {} × 4 octets = {par_position} octets par position ; \
         {:.1} Mo pour les {} positions de la fenêtre",
        c.n_layer,
        c.d,
        (par_position * c.ctx) as f64 / 1e6,
        c.ctx
    );
    let mut cache: KvCache = m.new_cache();
    m.forward_cached(&INVITE, &mut cache)?;
    println!("après l'invite : {} positions dans le cache", cache.len());

    println!("\n== 3. cache KV : même suite, beaucoup moins de positions calculées");
    let vocab = Decoder::from_file(dossier().join("vocab.json"))?;
    let n = 12;
    let t = Instant::now();
    let avec = greedy(&m, &INVITE, n)?;
    let t_avec = ms(t);
    let t = Instant::now();
    let (sans, positions_sans) = glouton_sans_cache(&m, &INVITE, n);
    let t_sans = ms(t);
    let positions_avec = INVITE.len() + n - 1; // le dernier token choisi ne repasse pas
    println!("avec cache : {:?}", vocab.decode(&avec)?);
    println!("mêmes ids sans cache : {}", avec == sans);
    println!(
        "positions calculées pour {n} tokens : {positions_avec} avec cache, {positions_sans} sans"
    );
    if bench {
        println!(
            "temps : {t_avec:.0} ms avec cache, {t_sans:.0} ms sans ({:.1} fois plus) ; \
             {:.1} tokens/s avec cache",
            t_sans / t_avec,
            n as f64 / (t_avec / 1e3)
        );
        csv.push(("entete_ms", n_tenseurs, t_entete));
        csv.push(("chargement_ms", m.n_params(), t_chargement));
        csv.push(("glouton_avec_cache_ms", n, t_avec));
        csv.push(("glouton_sans_cache_ms", n, t_sans));
    }

    println!("\n== 4. tirages : même graine, même texte ; autre graine, autre texte");
    let mut textes = Vec::new();
    for graine in [1, 1, 2] {
        let mut s = Sampler::new(0.8, 40, graine)?;
        let ids = generate(&m, &INVITE, 16, |l| s.pick(l))?;
        let texte = vocab.decode(&ids[INVITE.len()..])?;
        println!("graine {graine} : {texte:?}");
        textes.push(texte);
    }
    println!(
        "graine 1 deux fois, même texte : {} ; graine 2, autre texte : {}",
        textes[0] == textes[1],
        textes[0] != textes[2]
    );
    let mut s = Sampler::new(1.0, 1, 99)?;
    let k1 = generate(&m, &INVITE, n, |l| s.pick(l))?;
    println!("top-k = 1 donne la suite gloutonne : {}", k1 == avec);

    if bench {
        let cpus = std::thread::available_parallelism().map_or(0, |n| n.get());
        let machine = format!("IA cloud Linux CPU {cpus} vCPU, Rust release, un fil");
        let date = maintenant_utc();
        println!("\n== CSV");
        println!("date,machine,mesure,n,essais,valeur");
        for (mesure, n, val) in csv {
            println!("{date},\"{machine}\",{mesure},{n},1,{val:.4}");
        }
    }
    Ok(())
}
