//! S4b-2 : un vrai modèle en candle, de son dossier de poids (GPT-2 124M, SmolLM2-135M, Qwen3-0.6B).
//!
//!     cargo run --release -p s4b2 --example generer_s4b2 -- --dossier data/weights/qwen3-0.6B \
//!         --ids 785,6722,315,9625,374 --n 12 [--logits sortie.bin] [--sans-cache]
//!
//! L'architecture vient de config.json (`model_type` : llama ou qwen3) ; un dossier sans
//! config.json est un GPT-2 au format d'OpenAI (`--tetes`, 12 par défaut). Les ids viennent du
//! tokeniseur de Python (tests/test_s4b_2_poids.py) : cet exemple ne tokenise pas.
//!
//! Sortie, une ligne « clé : valeur » par mesure ; `--logits` écrit les logits de l'invite,
//! [t, vocab] en float32 petit-boutiste. `S4B_APPAREIL=cuda` (avec `--features cuda`) : sur le GPU,
//! étape EXÉCUTÉE PAR L'UTILISATEUR.

use candle_core::{Device, Result, Tensor};
use s4a4::json::{self, Json};
use s4b2::commun::{self, Cache, Modele, Poids};
use s4b2::{gpt2::Gpt2, llama::Llama};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn erreur(m: String) -> candle_core::Error {
    candle_core::Error::Msg(m)
}

/// Les paramètres comptés comme Python : sans les masques de GPT-2 ni la copie de la tête liée.
fn n_params(p: &Poids, liee: bool) -> usize {
    p.iter()
        .filter(|(nom, _)| !nom.ends_with(".attn.bias"))
        .filter(|(nom, _)| !(liee && nom.as_str() == "lm_head.weight"))
        .map(|(_, t)| t.elem_count())
        .sum()
}

fn champ(cfg: &Json, cle: &str) -> Result<f64> {
    cfg.get(cle)
        .and_then(Json::as_f64)
        .ok_or_else(|| erreur(format!("config.json : « {cle} » absent")))
}

/// La configuration de Llama 3 ou de Qwen3, lue dans config.json de Hugging Face.
fn config_llama(cfg: &Json) -> Result<s4b2::llama::Config> {
    let entier = |cle: &str| champ(cfg, cle).map(|x| x as usize);
    let (d, n_head) = (entier("hidden_size")?, entier("num_attention_heads")?);
    let llama3 = match cfg.get("rope_scaling").and_then(|r| r.get("rope_type")) {
        Some(t) if t.as_str() == Some("llama3") => {
            let r = cfg.get("rope_scaling").unwrap();
            Some([
                champ(r, "factor")?,
                champ(r, "low_freq_factor")?,
                champ(r, "high_freq_factor")?,
                champ(r, "original_max_position_embeddings")?,
            ])
        }
        Some(t) => return Err(erreur(format!("rope_scaling non géré : {:?}", t.as_str()))),
        None => None,
    };
    Ok(s4b2::llama::Config {
        vocab: entier("vocab_size")?,
        d,
        n_layer: entier("num_hidden_layers")?,
        n_head,
        n_kv: entier("num_key_value_heads")?,
        head_dim: entier("head_dim").unwrap_or(d / n_head),
        hidden: entier("intermediate_size")?,
        ctx: entier("max_position_embeddings")?,
        theta: champ(cfg, "rope_theta")?,
        eps: champ(cfg, "rms_norm_eps")?,
        llama3,
        qk_norm: cfg.get("model_type").and_then(Json::as_str) == Some("qwen3"),
    })
}

/// Le modèle du dossier, sa description et son nombre de paramètres.
fn charger(dossier: &Path, tetes: usize, dev: &Device) -> Result<(Box<dyn Modele>, String)> {
    let poids = commun::charger(&dossier.join("model.safetensors"), dev)?;
    let chemin_cfg = dossier.join("config.json");
    if !chemin_cfg.exists() {
        let n = n_params(&poids, false);
        let m = Gpt2::new(poids, tetes)?;
        let c = &m.cfg;
        let desc = format!(
            "gpt2, {} blocs, d = {}, {} têtes, {n} paramètres",
            c.n_layer, c.d, c.n_head
        );
        return Ok((Box::new(m), desc));
    }
    let texte = std::fs::read_to_string(&chemin_cfg)?;
    let cfg = json::parse(&texte).map_err(|e| erreur(format!("config.json : {e}")))?;
    let liee = cfg.get("tie_word_embeddings").and_then(|j| match j {
        Json::Bool(b) => Some(*b),
        _ => None,
    }) == Some(true);
    let n = n_params(&poids, liee);
    let c = config_llama(&cfg)?;
    let genre = if c.qk_norm { "qwen3" } else { "llama" };
    let desc = format!(
        "{genre}, {} blocs, d = {}, {} têtes ({} kv), head_dim {}, {n} paramètres",
        c.n_layer, c.d, c.n_head, c.n_kv, c.head_dim
    );
    let mut poids = poids;
    if liee {
        poids.remove("lm_head.weight"); // la copie du fichier : la tête reste les plongements
    }
    Ok((Box::new(Llama::new(poids, c, "")?), desc))
}

/// Le dernier argmax, pour une génération gloutonne.
fn suivant(logits: &Tensor) -> Result<u32> {
    logits
        .get(logits.dim(0)? - 1)?
        .argmax(0)?
        .to_scalar::<u32>()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let valeur = |cle: &str| {
        args.iter()
            .position(|a| a == cle)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let dossier =
        PathBuf::from(valeur("--dossier").ok_or_else(|| erreur("--dossier manquant".into()))?);
    let ids: Vec<u32> = valeur("--ids")
        .ok_or_else(|| erreur("--ids manquant (ex. --ids 15496,11,314)".into()))?
        .split(',')
        .map(|x| {
            x.trim()
                .parse()
                .map_err(|_| erreur(format!("id illisible : {x}")))
        })
        .collect::<Result<_>>()?;
    let n: usize = valeur("--n")
        .map_or(Ok(12), |x| x.parse())
        .map_err(|_| erreur("--n".into()))?;
    let tetes: usize = valeur("--tetes")
        .map_or(Ok(12), |x| x.parse())
        .map_err(|_| erreur("--tetes".into()))?;
    let sans_cache = args.iter().any(|a| a == "--sans-cache");
    let dev = match std::env::var("S4B_APPAREIL").as_deref() {
        Ok("cuda") => Device::new_cuda(0)?,
        _ => Device::Cpu,
    };

    let t0 = Instant::now();
    let (m, desc) = charger(&dossier, tetes, &dev)?;
    println!("modèle : {desc}");
    println!("appareil : {}", if dev.is_cuda() { "cuda" } else { "cpu" });
    println!("chargement : {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);

    // l'invite entière, une fois : ses logits, puis le premier token
    let mut cache = Cache::new(m.n_blocs());
    let t0 = Instant::now();
    let logits = m.logits(&ids, &mut cache)?;
    let mut sortie = ids.clone();
    sortie.push(suivant(&logits)?);
    let ms_invite = t0.elapsed().as_secs_f64() * 1e3;
    println!("invite : {} tokens en {ms_invite:.1} ms", ids.len());
    if let Some(f) = valeur("--logits") {
        let v: Vec<f32> = logits.flatten_all()?.to_vec1()?;
        let octets: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&f, octets)?;
        println!("logits : {:?} écrits dans {f}", logits.dims());
    }

    // la suite : un token à la fois avec le cache, ou toute la suite à chaque pas sans lui
    let t0 = Instant::now();
    for _ in 1..n {
        let l = if sans_cache {
            m.logits(&sortie, &mut Cache::new(m.n_blocs()))?
        } else {
            m.logits(&sortie[sortie.len() - 1..], &mut cache)?
        };
        sortie.push(suivant(&l)?);
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let mode = if sans_cache {
        "sans cache"
    } else {
        "avec cache"
    };
    if n > 1 {
        println!(
            "génération ({mode}) : {} tokens en {ms:.1} ms, {:.2} tokens/s",
            n - 1,
            (n - 1) as f64 / (ms / 1e3)
        );
    }
    let texte: Vec<String> = sortie.iter().map(u32::to_string).collect();
    println!("ids : {}", texte.join(" "));
    Ok(())
}
