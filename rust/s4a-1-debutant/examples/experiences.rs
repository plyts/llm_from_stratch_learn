//! Expériences de S4a-1 (capture CAP-S4A-005).
//!
//!     cargo run --release -p s4a1 --example experiences            # sections 1 à 3
//!     cargo run --release -p s4a1 --example experiences -- --bench # + lignes CSV sur la sortie
//!
//! 1. softmax naïf contre softmax stable en f32 sur des logits de 1 000 ;
//! 2. trois écritures de l'entropie croisée en f32, comparées à un calcul en f64 ;
//! 3. ce que coûtent une copie (clone) et un appel dynamique (dyn), mesuré ici.

use s4a1::{Activation, GeluTanh, apply_all, cross_entropy, softmax};
use std::hint::black_box;
use std::time::Instant;

fn softmax_naif(xs: &[f32]) -> Vec<f32> {
    let total: f32 = xs.iter().map(|x| x.exp()).sum();
    xs.iter().map(|x| x.exp() / total).collect()
}

fn ce_naive(logits: &[f32], target: usize) -> f32 {
    logits.iter().map(|x| x.exp()).sum::<f32>().ln() - logits[target]
}

fn ce_max_plus_ln(logits: &[f32], target: usize) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|x| (x - max).exp()).sum();
    max + sum.ln() - logits[target]
}

fn ce_f64(logits: &[f32], target: usize) -> f64 {
    let max = logits
        .iter()
        .map(|&x| x as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
    sum.ln() - (logits[target] as f64 - max)
}

/// Médiane, en millisecondes, de `reps` exécutions de `f`.
fn mediane_ms(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut t: Vec<f64> = (0..reps)
        .map(|_| {
            let d = Instant::now();
            f();
            d.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[reps / 2]
}

fn somme_empruntee(v: &[f32]) -> f32 {
    v.iter().sum()
}

fn somme_possedee(v: Vec<f32>) -> f32 {
    v.iter().sum()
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

fn main() {
    let bench = std::env::args().any(|a| a == "--bench");

    println!("== 1. softmax en f32 sur [1000, 1001, 1002]");
    let grands = [1000.0f32, 1001.0, 1002.0];
    println!("naïf   : {:?}", softmax_naif(&grands));
    println!("stable : {:?}", softmax(&grands));
    println!(
        "exp(88) = {:e}, exp(89) = {:e} (f32::MAX = {:e})",
        88f32.exp(),
        89f32.exp(),
        f32::MAX
    );

    println!("\n== 2. entropie croisée, logits [1000, -1000, 999], cible 2");
    let logits = [1000.0f32, -1000.0, 999.0];
    let vrai = ce_f64(&logits, 2);
    println!("référence f64              : {vrai:.10}");
    for (nom, v) in [
        ("naïve ln Σ exp(x) − x_c   ", ce_naive(&logits, 2)),
        ("max + ln Σ exp(x − max) − x_c", ce_max_plus_ln(&logits, 2)),
        (
            "ln Σ exp(x − max) − (x_c − max)",
            cross_entropy(&logits, 2).unwrap(),
        ),
    ] {
        println!("{nom:32} : {v:<12} écart {:.2e}", (v as f64 - vrai).abs());
    }
    println!(
        "pas d'un f32 près de 1000 : {:e} ; près de 1 : {:e}",
        1000f32.next_up() - 1000.0,
        1f32.next_up() - 1.0
    );

    println!("\n== 3. coûts mesurés sur cette machine (médiane de 21 essais, profil release)");
    let n = 4_000_000;
    let v = vec![0.5f32; n];
    let emprunt = mediane_ms(21, || {
        black_box(somme_empruntee(black_box(&v)));
    });
    let copie = mediane_ms(21, || {
        black_box(somme_possedee(black_box(v.clone())));
    });
    println!("somme de {n} f32 par emprunt (&[f32])       : {emprunt:.3} ms");
    println!("somme de {n} f32 avec copie (v.clone())    : {copie:.3} ms");
    let xs: Vec<f32> = (0..n).map(|i| (i % 1000) as f32 / 250.0 - 2.0).collect();
    let dynamique: Box<dyn Activation> = Box::new(GeluTanh);
    let generique = mediane_ms(21, || {
        black_box(apply_all(black_box(&GeluTanh), black_box(&xs)));
    });
    let par_dyn = mediane_ms(21, || {
        black_box(apply_all(black_box(dynamique.as_ref()), black_box(&xs)));
    });
    println!("GELU sur {n} f32, appel générique          : {generique:.3} ms");
    println!("GELU sur {n} f32, appel par Box<dyn>       : {par_dyn:.3} ms");

    if bench {
        let cpus = std::thread::available_parallelism().map_or(0, |n| n.get());
        let machine = format!("IA cloud Linux CPU {cpus} vCPU, Rust release");
        let date = maintenant_utc();
        println!("\n== CSV");
        println!("date,machine,mesure,n,essais,valeur");
        for (mesure, val) in [
            ("somme_emprunt_ms", emprunt),
            ("somme_clone_ms", copie),
            ("gelu_generique_ms", generique),
            ("gelu_dyn_ms", par_dyn),
        ] {
            println!("{date},\"{machine}\",{mesure},{n},21,{val:.3}");
        }
    }
}
