//! S4b-1 : prise en main de candle (référence).
//!
//! Les mêmes calculs qu'en S4a, écrits cette fois avec candle : un appareil choisi à l'exécution,
//! des formats (f32, bf16, f16), des vues à strides, des opérations de base, un autograd fourni
//! par la bibliothèque et le bloc 0 du mini GPT-2. Les tests relisent les valeurs dorées de S4a-1
//! à S4a-4 : mêmes tests d'équivalence.

pub mod appareil {
    use candle_core::{Device, Result};

    /// "cpu", "cuda" ou "auto" (CUDA s'il est compilé et présent, sinon le CPU). Un nom inconnu, ou
    /// "cuda" sans la fonctionnalité `cuda`, est refusé avec un message qui nomme le problème.
    pub fn choisir(nom: &str) -> Result<Device> {
        match nom {
            "cpu" => Ok(Device::Cpu),
            "cuda" => {
                if cfg!(feature = "cuda") {
                    Device::new_cuda(0)
                } else {
                    candle_core::bail!(
                        "CUDA demandé, mais s4b1 est compilé sans CUDA : \
                         relance avec `--features cuda` (GPU NVIDIA et CUDA Toolkit requis)"
                    )
                }
            }
            "auto" => Device::cuda_if_available(0),
            autre => candle_core::bail!("appareil inconnu « {autre} » : cpu, cuda ou auto"),
        }
    }

    /// L'appareil nommé par la variable d'environnement `S4B_APPAREIL` ("cpu" si elle est absente).
    pub fn depuis_env() -> Result<Device> {
        choisir(&std::env::var("S4B_APPAREIL").unwrap_or_else(|_| "cpu".into()))
    }
}

pub mod formats {
    use candle_core::{DType, Device, Result, Tensor};

    /// Les valeurs converties au format `dt` (sur l'appareil `dev`), relues en f64.
    pub fn arrondir(x: &[f32], dt: DType, dev: &Device) -> Result<Vec<f64>> {
        Tensor::new(x, dev)?
            .to_dtype(dt)?
            .to_dtype(DType::F64)?
            .to_vec1::<f64>()
    }

    /// Octets occupés par `n` paramètres au format `dt`.
    pub fn octets_poids(n: usize, dt: DType) -> usize {
        n * dt.size_in_bytes()
    }
}

pub mod vues {
    use candle_core::{Result, Tensor};

    /// Une vue : aucune copie, seules forme, strides et décalage changent.
    #[derive(Clone, Debug)]
    pub enum Vue {
        Transpose(usize, usize),
        Narrow {
            dim: usize,
            debut: usize,
            longueur: usize,
        },
        Permute(Vec<usize>),
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct Disposition {
        pub forme: Vec<usize>,
        pub strides: Vec<usize>,
        pub decalage: usize,
        pub contigu: bool,
    }

    /// Applique les vues dans l'ordre.
    pub fn appliquer(t: &Tensor, vues: &[Vue]) -> Result<Tensor> {
        let mut t = t.clone(); // clone d'un Tensor : un compteur de références, pas les données
        for v in vues {
            t = match v {
                Vue::Transpose(a, b) => t.transpose(*a, *b)?,
                Vue::Narrow {
                    dim,
                    debut,
                    longueur,
                } => t.narrow(*dim, *debut, *longueur)?,
                Vue::Permute(ordre) => t.permute(ordre.as_slice())?,
            };
        }
        Ok(t)
    }

    /// Forme, strides, décalage et contiguïté d'un tenseur candle (lus dans sa disposition).
    pub fn disposition(t: &Tensor) -> Disposition {
        let l = t.layout();
        Disposition {
            forme: t.dims().to_vec(),
            strides: l.stride().to_vec(),
            decalage: l.start_offset(),
            contigu: t.is_contiguous(),
        }
    }

    /// Position dans le stockage de l'élément `indice`.
    pub fn position(d: &Disposition, indice: &[usize]) -> usize {
        d.decalage
            + indice
                .iter()
                .zip(&d.strides)
                .map(|(i, s)| i * s)
                .sum::<usize>()
    }
}

pub mod ops {
    use candle_core::{D, Result, Tensor};

    /// Produit matriciel, lots diffusés ([2, 1, 3, 4] @ [5, 4, 2] -> [2, 5, 3, 2]).
    pub fn produit(a: &Tensor, b: &Tensor) -> Result<Tensor> {
        a.broadcast_matmul(b)
    }

    /// Softmax stable le long de `dim`, avec les opérations de base (pas `candle_nn`).
    pub fn softmax(x: &Tensor, dim: usize) -> Result<Tensor> {
        let e = x.broadcast_sub(&x.max_keepdim(dim)?)?.exp()?;
        e.broadcast_div(&e.sum_keepdim(dim)?)
    }

    /// Log-softmax stable le long de `dim`.
    pub fn log_softmax(x: &Tensor, dim: usize) -> Result<Tensor> {
        let z = x.broadcast_sub(&x.max_keepdim(dim)?)?;
        z.broadcast_sub(&z.exp()?.sum_keepdim(dim)?.log()?)
    }

    /// Entropie croisée moyenne : logits [n, c], cibles u32 [n] ; rend un scalaire.
    pub fn entropie_croisee(logits: &Tensor, cibles: &Tensor) -> Result<Tensor> {
        let ls = log_softmax(logits, 1)?;
        ls.gather(&cibles.unsqueeze(1)?, 1)?.neg()?.mean_all()
    }

    /// RMSNorm sur la dernière dimension, sans gain.
    pub fn rms_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
        let moyenne = x.sqr()?.mean_keepdim(D::Minus1)?;
        x.broadcast_div(&(moyenne + eps)?.sqrt()?)
    }

    /// GELU, approximation tanh de GPT-2.
    pub fn gelu_tanh(x: &Tensor) -> Result<Tensor> {
        let c = (2.0 / std::f64::consts::PI).sqrt();
        let cube = (x.sqr()? * x)?;
        let interieur = ((x + (cube * 0.044715)?)? * c)?;
        (x * 0.5)? * (interieur.tanh()? + 1.0)?
    }

    /// LayerNorm sur la dernière dimension (variance biaisée), gain `gamma`, biais `beta`.
    pub fn layer_norm(x: &Tensor, gamma: &Tensor, beta: &Tensor, eps: f64) -> Result<Tensor> {
        let centre = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
        let var = centre.sqr()?.mean_keepdim(D::Minus1)?;
        centre
            .broadcast_div(&(var + eps)?.sqrt()?)?
            .broadcast_mul(gamma)?
            .broadcast_add(beta)
    }
}

pub mod calculs {
    use super::ops;
    use candle_core::{Result, Tensor, Var};
    use candle_nn::Optimizer;

    /// relu(v − w) + relu(w − v·a)² + v³ − w / b, avec u = a·b + c, v = tanh(u)·a − b / c,
    /// w = ln(1 + exp(a·c)).
    pub fn expression(a: &Var, b: &Var, c: &Var) -> Result<Tensor> {
        let (a, b, c) = (a.as_tensor(), b.as_tensor(), c.as_tensor());
        let u = ((a * b)? + c)?;
        let v = ((u.tanh()? * a)? - (b / c)?)?;
        let w = ((a * c)?.exp()? + 1.0)?.log()?;
        let premier = (&v - &w)?.relu()?;
        let second = (&w - (&v * a)?)?.relu()?.sqr()?;
        let cube = (v.sqr()? * &v)?;
        ((premier + second)? + cube)? - (w / b)?
    }

    /// somme de x·y + x − y (diffusés).
    pub fn diffusion(x: &Var, y: &Var) -> Result<Tensor> {
        let (x, y) = (x.as_tensor(), y.as_tensor());
        x.broadcast_mul(y)?
            .broadcast_add(x)?
            .broadcast_sub(y)?
            .sum_all()
    }

    /// somme de tanh(a @ b), lots diffusés.
    pub fn produit_lots(a: &Var, b: &Var) -> Result<Tensor> {
        ops::produit(a.as_tensor(), b.as_tensor())?
            .tanh()?
            .sum_all()
    }

    /// somme de log_softmax(x) · w (dernière dimension).
    pub fn log_softmax_pondere(x: &Var, w: &Tensor) -> Result<Tensor> {
        let x = x.as_tensor();
        (ops::log_softmax(x, x.rank() - 1)? * w)?.sum_all()
    }

    /// moyenne de exp(xᵀ⁽⁰²⁾ remis en [4, 6], @ m, / 4).
    pub fn transpose_produit(x: &Var, m: &Var) -> Result<Tensor> {
        let xt = x.as_tensor().transpose(0, 2)?.reshape((4, 6))?;
        (xt.matmul(m.as_tensor())? / 4.0)?.exp()?.mean_all()
    }

    /// relu(x @ w1 + b1) @ w2 + b2, entropie croisée.
    pub struct Mlp {
        pub w1: Var,
        pub b1: Var,
        pub w2: Var,
        pub b2: Var,
    }

    impl Mlp {
        pub fn perte(&self, x: &Tensor, cibles: &Tensor) -> Result<Tensor> {
            let h = x.matmul(&self.w1)?.broadcast_add(&self.b1)?.relu()?;
            let logits = h.matmul(&self.w2)?.broadcast_add(&self.b2)?;
            ops::entropie_croisee(&logits, cibles)
        }

        pub fn vars(&self) -> Vec<Var> {
            vec![
                self.w1.clone(),
                self.b1.clone(),
                self.w2.clone(),
                self.b2.clone(),
            ]
        }
    }

    /// `pas` pas de SGD (taux `lr`, `candle_nn::SGD`) ; rend les pas + 1 pertes, la dernière
    /// calculée après le dernier pas.
    pub fn sgd(mlp: &Mlp, x: &Tensor, cibles: &Tensor, lr: f64, pas: usize) -> Result<Vec<f32>> {
        let mut opt = candle_nn::SGD::new(mlp.vars(), lr)?;
        let mut pertes = Vec::with_capacity(pas + 1);
        for _ in 0..pas {
            let perte = mlp.perte(x, cibles)?;
            pertes.push(perte.to_scalar::<f32>()?);
            opt.backward_step(&perte)?;
        }
        pertes.push(mlp.perte(x, cibles)?.to_scalar::<f32>()?);
        Ok(pertes)
    }
}

pub mod gpt2 {
    use super::ops;
    use candle_core::{Device, Result, Tensor};
    use std::collections::HashMap;
    use std::path::Path;

    pub type Poids = HashMap<String, Tensor>;

    pub struct Config {
        pub vocab: usize,
        pub ctx: usize,
        pub d: usize,
        pub n_head: usize,
        pub n_layer: usize,
    }

    pub struct SortiesBloc {
        pub ln1: Tensor,
        pub qkv: Tensor,
        pub attn: Tensor,
        pub sortie: Tensor,
    }

    /// Tous les tenseurs d'un fichier safetensors, sur `dev`.
    pub fn charger(chemin: &Path, dev: &Device) -> Result<Poids> {
        candle_core::safetensors::load(chemin, dev)
    }

    fn tenseur<'a>(p: &'a Poids, nom: &str) -> Result<&'a Tensor> {
        p.get(nom)
            .ok_or_else(|| candle_core::Error::Msg(format!("tenseur « {nom} » absent")))
    }

    /// Un masque `h.{i}.attn.bias` (avec le point) : pas `h.{i}.attn.c_attn.bias`.
    fn est_un_masque(nom: &str) -> bool {
        nom.ends_with(".attn.bias")
    }

    /// Configuration déduite des formes ; le nombre de têtes n'est pas dans le fichier.
    pub fn config(p: &Poids, n_head: usize) -> Result<Config> {
        let (vocab, d) = tenseur(p, "wte.weight")?.dims2()?;
        let (ctx, _) = tenseur(p, "wpe.weight")?.dims2()?;
        if n_head == 0 || d % n_head != 0 {
            candle_core::bail!("d = {d} n'est pas divisible par {n_head} têtes");
        }
        let n_layer = (0..)
            .take_while(|i| p.contains_key(&format!("h.{i}.ln_1.weight")))
            .count();
        Ok(Config {
            vocab,
            ctx,
            d,
            n_head,
            n_layer,
        })
    }

    /// Nombre de paramètres (les masques `h.{i}.attn.bias` n'en sont pas).
    pub fn n_params(p: &Poids) -> usize {
        p.iter()
            .filter(|(nom, _)| !est_un_masque(nom))
            .map(|(_, t)| t.elem_count())
            .sum()
    }

    /// x @ w + b, w rangé (entrée, sortie) comme les Conv1D de GPT-2.
    pub fn conv1d(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
        x.matmul(w)?.broadcast_add(b)
    }

    /// Le même calcul en `candle_nn::Linear`, qui attend des poids (sortie, entrée).
    pub fn vers_linear(w: &Tensor, b: &Tensor) -> Result<candle_nn::Linear> {
        Ok(candle_nn::Linear::new(
            w.t()?.contiguous()?,
            Some(b.clone()),
        ))
    }

    /// wte[ids] + wpe[0..t].
    pub fn plongement(p: &Poids, ids: &[u32]) -> Result<Tensor> {
        let wte = tenseur(p, "wte.weight")?;
        let idx = Tensor::new(ids, wte.device())?;
        wte.index_select(&idx, 0)?
            .add(&tenseur(p, "wpe.weight")?.narrow(0, 0, ids.len())?)
    }

    /// qkv [t, 3d] (sortie de c_attn) -> attention causale [t, d], avant c_proj.
    pub fn attention_causale(qkv: &Tensor, n_head: usize) -> Result<Tensor> {
        let (t, d3) = qkv.dims2()?;
        let d = d3 / 3;
        let hd = d / n_head;
        // [t, d] -> [têtes, t, hd]
        let tetes = |k: usize| -> Result<Tensor> {
            qkv.narrow(1, k * d, d)?
                .reshape((t, n_head, hd))?
                .transpose(0, 1)?
                .contiguous()
        };
        let (q, k, v) = (tetes(0)?, tetes(1)?, tetes(2)?);
        let scores = (q.matmul(&k.t()?)? / (hd as f64).sqrt())?;
        // masque causal : j > i reçoit −inf, donc un poids nul après le softmax
        let masque: Vec<u8> = (0..t)
            .flat_map(|i| (0..t).map(move |j| u8::from(j <= i)))
            .collect();
        let masque =
            Tensor::from_vec(masque, (t, t), qkv.device())?.broadcast_as(scores.shape())?;
        let moins_inf = Tensor::new(f32::NEG_INFINITY, qkv.device())?
            .to_dtype(scores.dtype())?
            .broadcast_as(scores.shape())?;
        let poids = ops::softmax(&masque.where_cond(&scores, &moins_inf)?, 2)?;
        poids.matmul(&v)?.transpose(0, 1)?.reshape((t, d))
    }

    /// Le bloc `i` appliqué à x [t, d] ; rend aussi ses étapes intermédiaires.
    pub fn bloc(p: &Poids, i: usize, x: &Tensor, n_head: usize) -> Result<SortiesBloc> {
        let w = |nom: &str| tenseur(p, &format!("h.{i}.{nom}"));
        let ln = |z: &Tensor, nom: &str| -> Result<Tensor> {
            ops::layer_norm(
                z,
                w(&format!("{nom}.weight"))?,
                w(&format!("{nom}.bias"))?,
                1e-5,
            )
        };
        let ln1 = ln(x, "ln_1")?;
        let qkv = conv1d(&ln1, w("attn.c_attn.weight")?, w("attn.c_attn.bias")?)?;
        let y = attention_causale(&qkv, n_head)?;
        let attn = conv1d(&y, w("attn.c_proj.weight")?, w("attn.c_proj.bias")?)?;
        let x = (x + &attn)?;
        let m = conv1d(&ln(&x, "ln_2")?, w("mlp.c_fc.weight")?, w("mlp.c_fc.bias")?)?;
        let m = conv1d(
            &ops::gelu_tanh(&m)?,
            w("mlp.c_proj.weight")?,
            w("mlp.c_proj.bias")?,
        )?;
        let sortie = (x + m)?;
        Ok(SortiesBloc {
            ln1,
            qkv,
            attn,
            sortie,
        })
    }
}
