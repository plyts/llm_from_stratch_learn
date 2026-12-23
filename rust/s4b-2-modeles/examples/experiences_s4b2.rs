//! S4b-2 : expériences sur les vrais poids, CPU (mesures pour le guide et le banc CSV).
//!
//!     cargo run --release -p s4b2 --example experiences_s4b2            # depuis rust/
//!     cargo run --release -p s4b2 --example experiences_s4b2 -- --bench # + lignes CSV
//!
//! 1. Ton GPT-2 de S4a-4 (Vec<f32> et boucles) contre le GPT-2 en candle : mêmes ids, écart des
//!    logits, durée de l'invite et de 16 tokens avec cache.
//! 2. Les trois vrais modèles en candle : chargement, invite de 32 tokens, 16 tokens avec et sans
//!    cache, taille du cache KV par token.
//! 3. Le routeur de DeepSeek-V3 avec le biais du mini-DeepSeek de S3-3, sur des scores tirés au
//!    hasard (pas ceux du modèle) : combien de MLP chaque token fait-il travailler ?
//!
//! Un dossier de poids absent saute son étape. Mesures de cette machine seulement (pas d'un GPU).

use candle_core::{Device, Result, Tensor};
use s4b2::commun::{self, Cache, Modele};
use s4b2::deepseek;
use std::path::{Path, PathBuf};
use std::time::Instant;

const T_INVITE: usize = 32;
const N_SUITE: usize = 16;

fn racine() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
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

fn ms(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1e3
}

/// Une invite déterministe de `t` ids pris dans les `vocab` premiers (les mêmes à chaque essai).
fn invite(t: usize, vocab: usize) -> Vec<u32> {
    let mut x: u64 = 0x5eed_4b02;
    (0..t)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % vocab.min(30_000) as u64) as u32
        })
        .collect()
}

fn argmax_dernier(l: &Tensor) -> Result<u32> {
    l.get(l.dim(0)? - 1)?.argmax(0)?.to_scalar::<u32>()
}

/// Invite, puis `n` tokens gloutons ; avec ou sans cache. Rend (ms invite, ms suite, ids).
fn mesurer(m: &dyn Modele, ids: &[u32], n: usize, cache_kv: bool) -> Result<(f64, f64, Vec<u32>)> {
    let mut cache = Cache::new(m.n_blocs());
    let t0 = Instant::now();
    let l = m.logits(ids, &mut cache)?;
    let mut suite = ids.to_vec();
    suite.push(argmax_dernier(&l)?);
    let ms_invite = ms(t0);
    let t0 = Instant::now();
    for _ in 1..n {
        let l = if cache_kv {
            m.logits(&suite[suite.len() - 1..], &mut cache)?
        } else {
            m.logits(&suite, &mut Cache::new(m.n_blocs()))?
        };
        suite.push(argmax_dernier(&l)?);
    }
    Ok((ms_invite, ms(t0), suite))
}

fn llama(dossier: &Path, dev: &Device) -> Result<Option<(s4b2::llama::Llama, usize)>> {
    if !dossier.join("model.safetensors").exists() {
        println!("poids absents ({}) : étape sautée", dossier.display());
        return Ok(None);
    }
    let texte = std::fs::read_to_string(dossier.join("config.json"))?;
    let j = s4a4::json::parse(&texte).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    let n = |k: &str| j.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
    let (d, h) = (n("hidden_size") as usize, n("num_attention_heads") as usize);
    let hd = j
        .get("head_dim")
        .and_then(|v| v.as_usize())
        .unwrap_or(d / h);
    let cfg = s4b2::llama::Config {
        vocab: n("vocab_size") as usize,
        d,
        n_layer: n("num_hidden_layers") as usize,
        n_head: h,
        n_kv: n("num_key_value_heads") as usize,
        head_dim: hd,
        hidden: n("intermediate_size") as usize,
        ctx: 256, // assez pour ces mesures : la table de RoPE reste petite
        theta: n("rope_theta"),
        eps: n("rms_norm_eps"),
        llama3: None, // ni SmolLM2 ni Qwen3 n'ont de rope_scaling (vérifié dans config.json)
        qk_norm: j.get("model_type").and_then(|v| v.as_str()) == Some("qwen3"),
    };
    let octets_kv = 2 * cfg.n_layer * cfg.n_kv * cfg.head_dim * 4;
    let mut p = commun::charger(&dossier.join("model.safetensors"), dev)?;
    p.remove("lm_head.weight"); // tête liée dans les deux modèles : la copie du fichier ne sert pas
    Ok(Some((s4b2::llama::Llama::new(p, cfg, "")?, octets_kv)))
}

fn main() -> Result<()> {
    let bench = std::env::args().any(|a| a == "--bench");
    let dev = Device::Cpu;
    let poids = racine().join("data/weights");
    let mut csv: Vec<(String, usize, usize, f64)> = Vec::new();
    println!(
        "candle 0.11.1 sur CPU, {} fil(s)",
        candle_core::utils::get_num_threads()
    );

    println!("\n== 1. ton GPT-2 de S4a-4 contre le GPT-2 en candle (GPT-2 124M, float32)");
    let gpt2 = poids.join("gpt2-124M/model.safetensors");
    if gpt2.exists() {
        let ids = invite(T_INVITE, 50257);
        let t0 = Instant::now();
        let main =
            s4a4::Gpt2::from_file(&gpt2, 12).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let ms_charge_main = ms(t0);
        let t0 = Instant::now();
        let m = s4b2::gpt2::Gpt2::new(commun::charger(&gpt2, &dev)?, 12)?;
        let ms_charge_candle = ms(t0);
        let ids_usize: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
        let t0 = Instant::now();
        let l_main = main
            .forward(&ids_usize)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let ms_main = ms(t0);
        let t0 = Instant::now();
        let l_candle: Vec<f32> = m
            .logits(&ids, &mut Cache::new(12))?
            .flatten_all()?
            .to_vec1()?;
        let ms_candle = ms(t0);
        let ecart = l_main
            .iter()
            .zip(&l_candle)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let max = l_main.iter().fold(0f32, |m, x| m.max(x.abs()));
        println!("chargement : S4a-4 {ms_charge_main:.0} ms, candle {ms_charge_candle:.0} ms");
        println!(
            "invite de {T_INVITE} tokens : S4a-4 {ms_main:.1} ms, candle {ms_candle:.1} ms \
             ({:.1} fois plus rapide)",
            ms_main / ms_candle
        );
        println!("écart des logits : {ecart:.3e} pour max|logit| = {max:.3}");
        let t0 = Instant::now();
        let g_main = s4a4::greedy(&main, &ids_usize, N_SUITE)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let ms_g_main = ms(t0);
        let t0 = Instant::now();
        let g_candle = commun::glouton(&m, &ids, N_SUITE)?;
        let ms_g_candle = ms(t0);
        let memes = g_main.iter().zip(&g_candle).all(|(&a, &b)| a == b as usize);
        println!(
            "invite + {N_SUITE} tokens gloutons avec cache : S4a-4 {ms_g_main:.0} ms, candle \
             {ms_g_candle:.0} ms ; mêmes tokens : {}",
            if memes { "oui" } else { "NON" }
        );
        csv.push(("gpt2_124m_s4a4_invite_ms".into(), T_INVITE, 1, ms_main));
        csv.push(("gpt2_124m_candle_invite_ms".into(), T_INVITE, 1, ms_candle));
        csv.push(("gpt2_124m_s4a4_glouton_ms".into(), N_SUITE, 1, ms_g_main));
        csv.push((
            "gpt2_124m_candle_glouton_ms".into(),
            N_SUITE,
            1,
            ms_g_candle,
        ));
    } else {
        println!("poids absents ({}) : étape sautée", gpt2.display());
    }

    println!("\n== 2. les vrais modèles en candle : invite de {T_INVITE}, puis {N_SUITE} tokens");
    for (nom, dossier) in [
        ("smollm2_135m", "smollm2-135M"),
        ("qwen3_0_6b", "qwen3-0.6B"),
    ] {
        let t0 = Instant::now();
        let Some((m, octets_kv)) = llama(&poids.join(dossier), &dev)? else {
            continue;
        };
        let ms_charge = ms(t0);
        let ids = invite(T_INVITE, m.cfg.vocab);
        let (ms_inv, ms_avec, a) = mesurer(&m, &ids, N_SUITE, true)?;
        let (_, ms_sans, b) = mesurer(&m, &ids, N_SUITE, false)?;
        let par_s = |ms: f64| (N_SUITE - 1) as f64 / (ms / 1e3);
        println!(
            "{dossier} : chargement {ms_charge:.0} ms ; invite {ms_inv:.0} ms ; \
             avec cache {:.2} tokens/s, sans cache {:.2} tokens/s ; mêmes tokens : {} ; \
             cache KV {octets_kv} octets par token ({:.1} Kio)",
            par_s(ms_avec),
            par_s(ms_sans),
            if a == b { "oui" } else { "NON" },
            octets_kv as f64 / 1024.0
        );
        csv.push((format!("{nom}_chargement_ms"), 1, 1, ms_charge));
        csv.push((format!("{nom}_invite_ms"), T_INVITE, 1, ms_inv));
        csv.push((
            format!("{nom}_avec_cache_tokens_s"),
            N_SUITE - 1,
            1,
            par_s(ms_avec),
        ));
        csv.push((
            format!("{nom}_sans_cache_tokens_s"),
            N_SUITE - 1,
            1,
            par_s(ms_sans),
        ));
    }

    println!(
        "\n== 3. le routeur : biais du mini-DeepSeek de S3-3, 16 tokens aux scores tirés au hasard"
    );
    let fichier = racine().join("golden/S3-3/deepseek_mini.safetensors");
    let p = commun::charger(&fichier, &dev)?;
    let lire = |nom: &str| -> Result<Vec<f32>> {
        p[nom]
            .to_dtype(candle_core::DType::F32)?
            .flatten_all()?
            .to_vec1()
    };
    let biais = lire("w.layers.1.mlp.gate.e_score_correction_bias")?;
    let e = biais.len();
    let mut compte = vec![0usize; e];
    let s_tous = candle_nn::ops::sigmoid(
        &Tensor::new(&invite(16 * e, 1000)[..], &dev)?
            .to_dtype(candle_core::DType::F32)?
            .reshape((16, e))?
            .affine(1.0 / 500.0, -1.0)?,
    )?
    .to_vec2::<f32>()?;
    for s in &s_tous {
        for (ex, _) in deepseek::router(s, &biais, 3, 2, 2, 2.5) {
            compte[ex] += 1;
        }
    }
    println!(
        "{e} experts routés, 2 choisis par token + 1 partagé : 3 MLP sur 7 par token ; \
         tokens reçus par expert sur 16 : {compte:?}"
    );

    if bench {
        let cpus = std::thread::available_parallelism().map_or(0, |n| n.get());
        let machine = format!("IA cloud Linux CPU {cpus} vCPU, candle 0.11.1, Rust release");
        let date = maintenant_utc();
        println!("\n== CSV");
        println!("date,machine,mesure,n,essais,valeur");
        for (mesure, n, essais, val) in csv {
            println!("{date},\"{machine}\",{mesure},{n},{essais},{val:.4}");
        }
    }
    Ok(())
}
