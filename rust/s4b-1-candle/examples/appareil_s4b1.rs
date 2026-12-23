//! Mesures de S4b-1 sur l'appareil choisi par `S4B_APPAREIL` (cpu par défaut ; cuda chez l'élève).
//!
//!     cargo run --release -p s4b1 --example appareil_s4b1                    # CPU
//!     S4B_APPAREIL=cuda cargo run --release -p s4b1 --features cuda --example appareil_s4b1
//!
//! Sous PowerShell : `$env:S4B_APPAREIL = "cuda"` avant la commande. La version CUDA est
//! EXÉCUTÉE PAR L'UTILISATEUR : l'IA n'a ni GPU NVIDIA ni nvcc, elle n'a lancé que la version CPU.
//! Mémoire (estimation) : 3 matrices 4096 × 4096 en f32 (192 Mio) et leurs copies bf16/f16, puis
//! les poids de GPT-2 124M en f32 (475 Mio), plus le contexte CUDA : loin des 6 Go d'une RTX 3050.

use candle_core::{DType, Device, Tensor};
use std::path::Path;
use std::time::Instant;

/// Mêmes huitièmes reproductibles que les autres expériences (exacts dans tous les formats).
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

/// Médiane de `reps` essais ; `synchronize` attend la fin du calcul (un GPU calcule en différé).
fn mediane_ms(
    dev: &Device,
    reps: usize,
    mut f: impl FnMut() -> candle_core::Result<Tensor>,
) -> candle_core::Result<f64> {
    f()?; // échauffement : chargement des noyaux, allocations
    dev.synchronize()?;
    let mut t = Vec::with_capacity(reps);
    for _ in 0..reps {
        let d = Instant::now();
        let r = f()?;
        dev.synchronize()?;
        t.push(d.elapsed().as_secs_f64() * 1e3);
        drop(r);
    }
    t.sort_by(f64::total_cmp);
    Ok(t[reps / 2])
}

fn ecart_max(a: &Tensor, b: &Tensor) -> candle_core::Result<f64> {
    let a: Vec<f64> = a.to_dtype(DType::F64)?.flatten_all()?.to_vec1()?;
    let b: Vec<f64> = b.to_dtype(DType::F64)?.flatten_all()?.to_vec1()?;
    Ok(a.iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
        .fold(0.0, f64::max))
}

fn main() -> candle_core::Result<()> {
    let dev = s4b1::appareil::depuis_env()?;
    println!("appareil : {:?}", dev.location());

    println!("\n== 1. produit n × n sur l'appareil (médiane de 5 essais, après synchronisation)");
    for n in [1024, 2048, 4096] {
        let a = Tensor::from_vec(valeurs(n * n, 3), (n, n), &dev)?;
        let b = Tensor::from_vec(valeurs(n * n, 4), (n, n), &dev)?;
        for dt in [DType::F32, DType::BF16, DType::F16] {
            let (x, y) = (a.to_dtype(dt)?, b.to_dtype(dt)?);
            let ms = mediane_ms(&dev, 5, || x.matmul(&y))?;
            let gflops = 2.0 * (n as f64).powi(3) / (ms * 1e-3) / 1e9;
            println!("n = {n} {dt:?} : {ms:.3} ms ({gflops:.1} GFLOP/s)");
        }
    }

    println!("\n== 2. écart au produit exact (n = 512, référence f64 sur CPU)");
    let n = 512;
    let (x, y) = (valeurs(n * n, 5), valeurs(n * n, 6));
    let exact = Tensor::from_vec(x.clone(), (n, n), &Device::Cpu)?
        .to_dtype(DType::F64)?
        .matmul(&Tensor::from_vec(y.clone(), (n, n), &Device::Cpu)?.to_dtype(DType::F64)?)?;
    for dt in [DType::F32, DType::BF16, DType::F16] {
        let a = Tensor::from_vec(x.clone(), (n, n), &dev)?.to_dtype(dt)?;
        let b = Tensor::from_vec(y.clone(), (n, n), &dev)?.to_dtype(dt)?;
        let r = a.matmul(&b)?.to_device(&Device::Cpu)?;
        println!("{dt:?} : écart relatif max {:.2e}", ecart_max(&r, &exact)?);
    }

    println!("\n== 3. GPT-2 124M : poids sur l'appareil, bloc 0 comparé au CPU");
    let chemin = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/weights/gpt2-124M/model.safetensors");
    if !chemin.exists() {
        println!("poids absents ({}) : étape sautée", chemin.display());
        return Ok(());
    }
    let d = Instant::now();
    let poids = s4b1::gpt2::charger(&chemin, &dev)?;
    dev.synchronize()?;
    println!(
        "chargement : {:.1} ms (un essai)",
        d.elapsed().as_secs_f64() * 1e3
    );
    let poids_cpu = s4b1::gpt2::charger(&chemin, &Device::Cpu)?;
    let ids: Vec<u32> = vec![15496, 11, 314, 1101, 257, 3303, 2746, 13]; // « Hello, I'm a language model. »
    let x = s4b1::gpt2::plongement(&poids, &ids)?;
    let x_cpu = s4b1::gpt2::plongement(&poids_cpu, &ids)?;
    let ms = mediane_ms(&dev, 5, || Ok(s4b1::gpt2::bloc(&poids, 0, &x, 12)?.sortie))?;
    let y = s4b1::gpt2::bloc(&poids, 0, &x, 12)?
        .sortie
        .to_device(&Device::Cpu)?;
    let y_cpu = s4b1::gpt2::bloc(&poids_cpu, 0, &x_cpu, 12)?.sortie;
    println!(
        "bloc 0 sur 8 tokens : {ms:.3} ms ; écart relatif max au CPU : {:.2e}",
        ecart_max(&y, &y_cpu)?
    );
    Ok(())
}
