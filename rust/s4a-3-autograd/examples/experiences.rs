//! Expériences de S4a-3 (capture CAP-S4A-013).
//!
//!     cargo run --release -p s4a3 --example experiences            # sections 1 à 4, sans chrono
//!     cargo run --release -p s4a3 --example experiences -- --bench # + temps et lignes CSV
//!
//! 1. contrôle par différences finies en f32 : l'écart à autograd selon le pas h ;
//! 2. écart d'autograd (f32) aux gradients de PyTorch (float64) sur les cas dorés ;
//! 3. le même MLP par deux moteurs : `Value` (un nœud par nombre) et `Var` (un nœud par tenseur) ;
//! 4. une chaîne d'un million d'opérations scalaires : backward et libération sans récursion.

use s4a2::Tensor;
use s4a3::{Value, Var};
use std::hint::black_box;
use std::time::Instant;

// ------------------------------------------------------------------ tenseurs dorés

fn golden() -> String {
    let chemin =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/S4a-3/valeurs.txt");
    std::fs::read_to_string(chemin).expect("golden/S4a-3/valeurs.txt illisible")
}

fn ligne(texte: &str, nom: &str) -> Vec<f64> {
    let prefixe = format!("{nom}:");
    let l = texte
        .lines()
        .find(|l| l.starts_with(&prefixe))
        .unwrap_or_else(|| panic!("« {nom} » absent"));
    l[prefixe.len()..]
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect()
}

fn dore(texte: &str, nom: &str) -> (Vec<usize>, Vec<f32>) {
    let forme = ligne(texte, &format!("{nom}.forme"))
        .iter()
        .map(|&d| d as usize)
        .collect();
    (forme, ligne(texte, nom).iter().map(|&x| x as f32).collect())
}

fn tenseur(texte: &str, nom: &str) -> Tensor {
    let (forme, v) = dore(texte, nom);
    Tensor::from_vec(v, &forme).unwrap()
}

/// Plus grand écart relatif |g − w| / max(1, |w|).
fn ecart_rel(g: &[f32], w: &[f32]) -> f32 {
    g.iter()
        .zip(w)
        .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
        .fold(0.0, f32::max)
}

// ------------------------------------------------------------------ le MLP, deux moteurs

const NOMS: [&str; 4] = ["w1", "b1", "w2", "b2"];

/// Perte du MLP relu(X W1 + b1) W2 + b2 par le moteur tensoriel ; rend aussi les feuilles.
fn perte_var(params: &[Tensor; 4], x: &Tensor, y: &[usize]) -> (Var, Vec<Var>) {
    let p: Vec<Var> = params.iter().map(|t| Var::new(t.clone())).collect();
    let h = Var::new(x.clone())
        .matmul(&p[0])
        .unwrap()
        .add(&p[1])
        .unwrap()
        .relu();
    let l = h
        .matmul(&p[2])
        .unwrap()
        .add(&p[3])
        .unwrap()
        .cross_entropy(y)
        .unwrap();
    (l, p)
}

/// Le même calcul par le moteur scalaire : un `Value` par nombre. `n` compte les opérations.
fn perte_value(
    params: &[Tensor; 4],
    x: &Tensor,
    y: &[usize],
    n: &mut usize,
) -> (Value, Vec<Vec<Value>>) {
    let feuilles: Vec<Vec<Value>> = params
        .iter()
        .map(|t| t.to_vec().into_iter().map(Value::new).collect())
        .collect();
    let (w1, b1, w2, b2) = (&feuilles[0], &feuilles[1], &feuilles[2], &feuilles[3]);
    let (lignes, entrees) = (x.shape()[0], x.shape()[1]);
    let (cachees, classes) = (b1.len(), b2.len());
    let xv = x.to_vec();
    let mut op = |v: Value| {
        *n += 1;
        v
    };
    let mut total = Value::new(0.0);
    for i in 0..lignes {
        let h: Vec<Value> = (0..cachees)
            .map(|j| {
                let mut z = b1[j].clone();
                for p in 0..entrees {
                    let terme = op(w1[p * cachees + j].mul(&Value::new(xv[i * entrees + p])));
                    z = op(z.add(&terme));
                }
                op(z.relu())
            })
            .collect();
        let logits: Vec<Value> = (0..classes)
            .map(|c| {
                let mut z = b2[c].clone();
                for (j, hj) in h.iter().enumerate() {
                    let terme = op(hj.mul(&w2[j * classes + c]));
                    z = op(z.add(&terme));
                }
                z
            })
            .collect();
        // log-somme-exp stable : m est une constante, ln Σ exp(z − m) + m a le même gradient
        let m = logits
            .iter()
            .map(Value::data)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut somme = Value::new(0.0);
        for z in &logits {
            let decale = op(z.sub(&Value::new(m)));
            let e = op(decale.exp());
            somme = op(somme.add(&e));
        }
        let ln_somme = op(somme.ln());
        let lse = op(ln_somme.add(&Value::new(m)));
        let perte_i = op(lse.sub(&logits[y[i]]));
        total = op(total.add(&perte_i));
    }
    let perte = op(total.div(&Value::new(lignes as f32)));
    (perte, feuilles)
}

// ------------------------------------------------------------------ mesure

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

fn chaine(n: usize) -> (Value, Value) {
    let x = Value::new(0.5);
    let mut y = x.clone();
    for _ in 0..n {
        y = y.mul(&Value::new(1.0));
    }
    (x, y)
}

fn main() {
    let bench = std::env::args().any(|a| a == "--bench");
    let mut csv: Vec<(String, usize, usize, f64)> = Vec::new();
    let g = golden();
    let x = tenseur(&g, "mlp.x");
    let y: Vec<usize> = dore(&g, "mlp.cibles")
        .1
        .iter()
        .map(|&v| v as usize)
        .collect();
    let params: [Tensor; 4] = NOMS.map(|n| tenseur(&g, &format!("mlp.{n}")));

    println!("== 1. différences finies en f32 contre autograd (perte du MLP doré)");
    let (l, feuilles) = perte_var(&params, &x, &y);
    l.backward().unwrap();
    let auto: Vec<Vec<f32>> = feuilles
        .iter()
        .map(|v| v.grad().unwrap().to_vec())
        .collect();
    // les 3 biais de sortie et les 8 premiers poids de W1
    let suivis: Vec<(usize, usize)> = (0..3)
        .map(|k| (3, k))
        .chain((0..8).map(|k| (0, k)))
        .collect();
    let perte_avec = |p: usize, k: usize, delta: f32| -> f32 {
        let mut q = params.clone();
        let mut v = q[p].to_vec();
        v[k] += delta;
        q[p] = Tensor::from_vec(v, q[p].shape()).unwrap();
        perte_var(&q, &x, &y).0.value().to_vec()[0]
    };
    println!(
        "{} paramètres suivis ; écart max |(L(p+h) − L(p−h)) / 2h − autograd| :",
        suivis.len()
    );
    for h in [1e-1f32, 1e-2, 1e-3, 1e-4, 1e-5] {
        let ecart = suivis
            .iter()
            .map(|&(p, k)| {
                ((perte_avec(p, k, h) - perte_avec(p, k, -h)) / (2.0 * h) - auto[p][k]).abs()
            })
            .fold(0.0f32, f32::max);
        println!("  h = {h:.0e} : {ecart:.2e}");
    }

    println!("\n== 2. autograd (f32) contre PyTorch (float64) : écart relatif max, cas dorés");
    let pytorch: Vec<Vec<f32>> = NOMS
        .iter()
        .map(|n| dore(&g, &format!("mlp.grad_{n}")).1)
        .collect();
    for (k, n) in NOMS.iter().enumerate() {
        println!("  mlp.grad_{n} : {:.2e}", ecart_rel(&auto[k], &pytorch[k]));
    }
    let (bx, by) = (Var::new(tenseur(&g, "br.x")), Var::new(tenseur(&g, "br.y")));
    bx.mul(&by)
        .unwrap()
        .add(&bx)
        .unwrap()
        .sub(&by)
        .unwrap()
        .sum_all()
        .backward()
        .unwrap();
    let (ma, mb) = (Var::new(tenseur(&g, "mm.a")), Var::new(tenseur(&g, "mm.b")));
    ma.matmul(&mb).unwrap().tanh().sum_all().backward().unwrap();
    let (lx, lw) = (Var::new(tenseur(&g, "ls.x")), Var::new(tenseur(&g, "ls.w")));
    lx.log_softmax()
        .unwrap()
        .mul(&lw)
        .unwrap()
        .sum_all()
        .backward()
        .unwrap();
    for (nom, v) in [
        ("br.grad_x", &bx),
        ("br.grad_y", &by),
        ("mm.grad_a", &ma),
        ("mm.grad_b", &mb),
        ("ls.grad_x", &lx),
    ] {
        println!(
            "  {nom} : {:.2e}",
            ecart_rel(&v.grad().unwrap().to_vec(), &dore(&g, nom).1)
        );
    }

    println!("\n== 3. le même MLP, deux moteurs");
    let mut ops = 0;
    let (lv, fv) = perte_value(&params, &x, &y, &mut ops);
    lv.backward();
    let feuilles_value: usize = fv.iter().map(Vec::len).sum();
    println!(
        "Value : {feuilles_value} feuilles de paramètres, {ops} opérations (un nœud chacune) ; \
         Var : 4 feuilles de paramètres, 6 opérations"
    );
    println!(
        "perte : Value {:.7} ; Var {:.7}",
        lv.data(),
        l.value().to_vec()[0]
    );
    let ecart_moteurs = fv
        .iter()
        .zip(&auto)
        .map(|(vs, a)| {
            let gv: Vec<f32> = vs.iter().map(Value::grad).collect();
            ecart_rel(&gv, a)
        })
        .fold(0.0f32, f32::max);
    println!("écart relatif max entre les gradients des deux moteurs : {ecart_moteurs:.2e}");
    if bench {
        let t_value = mediane_ms(21, || {
            let mut n = 0;
            let (l, _f) = perte_value(black_box(&params), &x, &y, &mut n);
            l.backward();
        });
        let t_var = mediane_ms(21, || {
            let (l, _f) = perte_var(black_box(&params), &x, &y);
            l.backward().unwrap();
        });
        println!("avant + arrière, médiane de 21 : Value {t_value:.3} ms ; Var {t_var:.3} ms");
        csv.push(("mlp_value_ms".into(), ops, 21, t_value));
        csv.push(("mlp_var_ms".into(), 6, 21, t_var));
    }

    println!("\n== 4. une chaîne d'un million d'opérations scalaires");
    let n = 1_000_000;
    let (cx, cy) = chaine(n);
    let t0 = Instant::now();
    cy.backward();
    let t_backward = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "backward : gradient de la feuille {} (attendu 1)",
        cx.grad()
    );
    let t0 = Instant::now();
    drop(cy);
    let t_drop = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "libération de {} nœuds : terminée, sans débordement de pile",
        2 * n
    );
    if bench {
        println!("temps (un essai) : backward {t_backward:.1} ms ; libération {t_drop:.1} ms");
        csv.push(("chaine_backward_ms".into(), n, 1, t_backward));
        csv.push(("chaine_liberation_ms".into(), n, 1, t_drop));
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
