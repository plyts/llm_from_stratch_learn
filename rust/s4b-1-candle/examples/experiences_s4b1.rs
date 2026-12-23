//! Expériences de S4b-1 (candle sur CPU) : vues, produit matriciel contre S4a-2, formats, GPT-2.
//!
//!     cargo run --release -p s4b1 --example experiences_s4b1            # expériences
//!     cargo run --release -p s4b1 --example experiences_s4b1 -- --bench # + lignes CSV
//!
//! Le nombre de fils de candle suit `RAYON_NUM_THREADS` (tous les cœurs si elle est absente).
//! Aucune étape GPU ici : la version CUDA de ces mesures est à lancer par l'élève.

use candle_core::{DType, Device, Tensor};
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

/// Valeurs pseudo-aléatoires reproductibles : multiples de 1/8 dans [-2, 2] (même générateur
/// qu'en S4a-2). Exactes en f32, bf16 et f16 ; un produit de taille ≤ 1024 l'est aussi en f32.
fn valeurs(n: usize, graine: u64) -> Vec<f32> {
    let mut x = graine;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((x >> 33) % 33) as f32 / 8.0 - 2.0
        })
        .collect()
}

/// Même boucle i-k-j qu'en S4a-2 (21 GFLOP/s mesurés en CAP-S4A-009).
fn matmul_ikj(a: &[f32], b: &[f32], n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; n * n];
    for i in 0..n {
        let ligne_c = &mut c[i * n..(i + 1) * n];
        for p in 0..n {
            let aip = a[i * n + p];
            let ligne_b = &b[p * n..(p + 1) * n];
            for (cij, bpj) in ligne_c.iter_mut().zip(ligne_b) {
                *cij += aip * bpj;
            }
        }
    }
    c
}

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

fn gflops(n: usize, ms: f64) -> f64 {
    2.0 * (n as f64).powi(3) / (ms * 1e-3) / 1e9
}

fn lire(t: &Tensor) -> Vec<f64> {
    t.to_dtype(DType::F64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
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

fn main() -> candle_core::Result<()> {
    let bench = std::env::args().any(|a| a == "--bench");
    let dev = Device::Cpu;
    let fils = candle_core::utils::get_num_threads();
    let mut csv: Vec<(String, usize, usize, f64)> = Vec::new();
    println!("candle 0.11.1 sur CPU, {fils} fil(s)");

    println!("\n== 1. une vue ne copie rien (1024 × 1024, médiane de 21 essais)");
    let m = 1024;
    let a = Tensor::from_vec(valeurs(m * m, 1), (m, m), &dev)?;
    let t = a.t()?;
    println!(
        "a : strides {:?} ; aᵀ : strides {:?}, contigu : {}",
        a.stride(),
        t.stride(),
        t.is_contiguous()
    );
    let vue = mediane_ms(21, || {
        black_box(black_box(&a).t().unwrap());
    });
    let copie = mediane_ms(21, || {
        black_box(black_box(&a).t().unwrap().contiguous().unwrap());
    });
    println!("transpose (vue) : {vue:.4} ms ; contiguous (copie) : {copie:.3} ms");
    csv.push(("candle_transpose_vue_ms".into(), m, 21, vue));
    csv.push(("candle_contiguous_copie_ms".into(), m, 21, copie));

    println!("\n== 2. produit f32 n × n : candle contre la boucle i-k-j et le tenseur de S4a-2");
    for n in [256, 512, 1024] {
        let (x, y) = (valeurs(n * n, 3), valeurs(n * n, 4));
        let (ta, tb) = (
            Tensor::from_vec(x.clone(), (n, n), &dev)?,
            Tensor::from_vec(y.clone(), (n, n), &dev)?,
        );
        let ref_ikj = matmul_ikj(&x, &y, n);
        let c = ta.matmul(&tb)?.flatten_all()?.to_vec1::<f32>()?;
        let egal = c == ref_ikj;
        let essais = if n == 1024 { 5 } else { 7 };
        let ms_candle = mediane_ms(essais, || {
            black_box(black_box(&ta).matmul(black_box(&tb)).unwrap());
        });
        let ms_ikj = mediane_ms(essais, || {
            black_box(matmul_ikj(black_box(&x), black_box(&y), n));
        });
        let (sa, sb) = (
            s4a2::Tensor::from_vec(x.clone(), &[n, n]).unwrap(),
            s4a2::Tensor::from_vec(y.clone(), &[n, n]).unwrap(),
        );
        let ms_s4a2 = mediane_ms(3, || {
            black_box(black_box(&sa).matmul(black_box(&sb)).unwrap());
        });
        println!(
            "n = {n} : candle {ms_candle:.2} ms ({:.1} GFLOP/s) ; i-k-j {ms_ikj:.2} ms ({:.1}) ; \
             s4a2::Tensor {ms_s4a2:.1} ms ({:.2}) ; résultat identique à i-k-j : {egal}",
            gflops(n, ms_candle),
            gflops(n, ms_ikj),
            gflops(n, ms_s4a2)
        );
        csv.push((format!("candle_matmul_ms_{fils}fils"), n, essais, ms_candle));
        csv.push(("ikj_matmul_ms".into(), n, essais, ms_ikj));
        csv.push(("s4a2_tensor_matmul_ms".into(), n, 3, ms_s4a2));
    }

    println!("\n== 3. le même produit (n = 512) dans quatre formats, contre le résultat exact");
    let n = 512;
    let (x, y) = (valeurs(n * n, 5), valeurs(n * n, 6));
    let exact = lire(
        &Tensor::from_vec(x.clone(), (n, n), &dev)?
            .to_dtype(DType::F64)?
            .matmul(&Tensor::from_vec(y.clone(), (n, n), &dev)?.to_dtype(DType::F64)?)?,
    );
    for dt in [DType::F64, DType::F32, DType::BF16, DType::F16] {
        let ta = Tensor::from_vec(x.clone(), (n, n), &dev)?.to_dtype(dt)?;
        let tb = Tensor::from_vec(y.clone(), (n, n), &dev)?.to_dtype(dt)?;
        let r = lire(&ta.matmul(&tb)?);
        let ecart = r
            .iter()
            .zip(&exact)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0.0, f64::max);
        let ms = mediane_ms(5, || {
            black_box(black_box(&ta).matmul(black_box(&tb)).unwrap());
        });
        println!(
            "{dt:?} : écart relatif max {ecart:.2e} ; {ms:.2} ms ({:.1} GFLOP/s)",
            gflops(n, ms)
        );
        csv.push((format!("matmul_{dt:?}_ms").to_lowercase(), n, 5, ms));
    }

    println!("\n== 4. GPT-2 124M avec candle_core::safetensors::load");
    let chemin = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/weights/gpt2-124M/model.safetensors");
    if chemin.exists() {
        let d = Instant::now();
        let poids = s4b1::gpt2::charger(&chemin, &dev)?;
        let ms = d.elapsed().as_secs_f64() * 1e3;
        let n = s4b1::gpt2::n_params(&poids);
        println!(
            "{} tenseurs lus en {ms:.1} ms (un essai) ; {n} paramètres (masques exclus)",
            poids.len()
        );
        for dt in [DType::F32, DType::BF16] {
            println!(
                "poids en {dt:?} : {} octets",
                s4b1::formats::octets_poids(n, dt)
            );
        }
        csv.push(("gpt2_124m_chargement_ms".into(), n, 1, ms));
    } else {
        println!("poids absents ({}) : étape sautée", chemin.display());
    }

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
