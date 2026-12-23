//! Expériences de S4a-2 (capture CAP-S4A-009).
//!
//!     cargo run --release -p s4a2 --example experiences            # sections 1 à 3
//!     cargo run --release -p s4a2 --example experiences -- --bench # + lignes CSV sur la sortie
//!
//! 1. une vue (transpose, expand) ne copie rien ; `contiguous` copie, et ce que ça coûte ;
//! 2. l'ordre des boucles du produit matriciel (i-j-k contre i-k-j) sur des tranches contiguës ;
//! 3. le même produit par l'API `Tensor` : facteur B contigu, ou vue transposée d'un stockage Bᵀ.

use s4a2::Tensor;
use std::hint::black_box;
use std::time::Instant;

/// Valeurs pseudo-aléatoires reproductibles : multiples de 1/8 dans [-2, 2] (générateur
/// congruentiel de Knuth, sans dépendance).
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

/// C = A B pour des matrices n × n rangées ligne par ligne : boucles i, j, k.
/// La boucle intérieure lit B colonne par colonne (pas de n éléments).
fn matmul_ijk(a: &[f32], b: &[f32], n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..n {
                acc += a[i * n + p] * b[p * n + j];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

/// Même produit, boucles i, k, j : la boucle intérieure lit une ligne de B et écrit une ligne
/// de C, toutes deux contiguës. Chaque C[i][j] reçoit ses termes dans le même ordre (p croissant)
/// qu'avec i-j-k : le résultat est identique bit à bit.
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

fn ecart_max(x: &[f32], y: &[f32]) -> f32 {
    x.iter()
        .zip(y)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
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

/// Milliards d'opérations flottantes par seconde d'un produit n × n (2 n³ opérations).
fn gflops(n: usize, ms: f64) -> f64 {
    2.0 * (n as f64).powi(3) / (ms * 1e-3) / 1e9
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
    let mut csv: Vec<(String, usize, usize, f64)> = Vec::new();

    println!("== 1. une vue ne copie rien (tenseur 1024 × 1024, médiane de 21 essais)");
    let m = 1024;
    let a = Tensor::from_vec(valeurs(m * m, 1), &[m, m]).unwrap();
    let t = a.transpose(0, 1).unwrap();
    println!(
        "a : forme {:?}, strides {:?} ; aᵀ : forme {:?}, strides {:?}",
        a.shape(),
        a.strides(),
        t.shape(),
        t.strides()
    );
    println!(
        "aᵀ partage le stockage de a : {} ; aᵀ contigu : {}",
        t.shares_storage(&a),
        t.is_contiguous()
    );
    let c = t.contiguous();
    println!(
        "aᵀ.contiguous() : strides {:?}, partage le stockage : {}, mêmes valeurs : {}",
        c.strides(),
        c.shares_storage(&a),
        c.to_vec() == t.to_vec()
    );
    let col = Tensor::from_vec(valeurs(m, 2), &[m, 1]).unwrap();
    let e = col.expand(&[m, m]).unwrap();
    println!(
        "colonne [{m}, 1] étendue en {:?} : strides {:?}, {} éléments vus, partage le stockage : {}",
        e.shape(),
        e.strides(),
        e.numel(),
        e.shares_storage(&col)
    );
    let vue_ms = mediane_ms(21, || {
        black_box(black_box(&a).transpose(0, 1).unwrap());
    });
    let copie_ms = mediane_ms(21, || {
        black_box(black_box(&t).contiguous());
    });
    println!("transpose (vue)            : {:.4} ms", vue_ms);
    println!("contiguous (copie de aᵀ)   : {:.3} ms", copie_ms);
    csv.push(("transpose_vue_ms".into(), m, 21, vue_ms));
    csv.push(("contiguous_copie_ms".into(), m, 21, copie_ms));

    println!("\n== 2. ordre des boucles, tranches f32 contiguës (médiane de 7 essais)");
    for n in [256, 512] {
        let (x, y) = (valeurs(n * n, 3), valeurs(n * n, 4));
        let ecart = ecart_max(&matmul_ijk(&x, &y, n), &matmul_ikj(&x, &y, n));
        let ijk = mediane_ms(7, || {
            black_box(matmul_ijk(black_box(&x), black_box(&y), n));
        });
        let ikj = mediane_ms(7, || {
            black_box(matmul_ikj(black_box(&x), black_box(&y), n));
        });
        println!(
            "n = {n} : i-j-k {ijk:.2} ms ({:.2} GFLOP/s) ; i-k-j {ikj:.2} ms ({:.2} GFLOP/s) ; \
             écart max {ecart:e}",
            gflops(n, ijk),
            gflops(n, ikj)
        );
        csv.push(("matmul_ijk_ms".into(), n, 7, ijk));
        csv.push(("matmul_ikj_ms".into(), n, 7, ikj));
    }

    println!("\n== 3. Tensor::matmul : B contigu, ou B vue transposée d'un stockage Bᵀ");
    let n = 256;
    let (x, y) = (valeurs(n * n, 3), valeurs(n * n, 4));
    let a = Tensor::from_vec(x, &[n, n]).unwrap();
    let b = Tensor::from_vec(y, &[n, n]).unwrap();
    let b_vue = b
        .transpose(0, 1)
        .unwrap()
        .contiguous()
        .transpose(0, 1)
        .unwrap();
    println!(
        "B : strides {:?} ; B vue : strides {:?}, mêmes valeurs : {}",
        b.strides(),
        b_vue.strides(),
        b.to_vec() == b_vue.to_vec()
    );
    let (r1, r2) = (a.matmul(&b).unwrap(), a.matmul(&b_vue).unwrap());
    println!(
        "écart max entre les deux produits : {:e}",
        ecart_max(&r1.to_vec(), &r2.to_vec())
    );
    let contigu = mediane_ms(7, || {
        black_box(black_box(&a).matmul(black_box(&b)).unwrap());
    });
    let vue = mediane_ms(7, || {
        black_box(black_box(&a).matmul(black_box(&b_vue)).unwrap());
    });
    println!(
        "n = {n} : B contigu {contigu:.2} ms ({:.2} GFLOP/s) ; B vue transposée {vue:.2} ms \
         ({:.2} GFLOP/s)",
        gflops(n, contigu),
        gflops(n, vue)
    );
    csv.push(("tensor_matmul_b_contigu_ms".into(), n, 7, contigu));
    csv.push(("tensor_matmul_b_vue_transposee_ms".into(), n, 7, vue));

    if bench {
        let cpus = std::thread::available_parallelism().map_or(0, |n| n.get());
        let machine = format!("IA cloud Linux CPU {cpus} vCPU, Rust release");
        let date = maintenant_utc();
        println!("\n== CSV");
        println!("date,machine,mesure,n,essais,valeur");
        for (mesure, n, essais, val) in csv {
            println!("{date},\"{machine}\",{mesure},{n},{essais},{val:.4}");
        }
    }
}
