//! S4b-2 : GPT-2, Llama 3, Qwen3 et un MoE de type DeepSeek-V3 en candle (référence).
//!
//! Les modèles de S2, S3 et S4a, écrits une dernière fois avec candle, et vérifiés contre les
//! mêmes valeurs dorées : le mini GPT-2 de S4a-4, le mini-Llama de S3-1, le mini-Qwen3 de S3-2 et
//! le mini-DeepSeek-V3 de S3-3, tous calculés à la main en float64. Un même cache KV et une même
//! génération gloutonne servent aux quatre modèles, par un trait.

pub mod commun {
    use candle_core::{D, DType, Device, Result, Tensor};
    use std::collections::HashMap;
    use std::path::Path;

    pub type Poids = HashMap<String, Tensor>;

    /// Tous les tenseurs d'un fichier safetensors, sur `dev`. Les poids en bf16 ou f16 passent
    /// en f32 ; les entiers et les f64 (configurations des fichiers dorés) restent tels quels.
    pub fn charger(chemin: &Path, dev: &Device) -> Result<Poids> {
        let mut p = candle_core::safetensors::load(chemin, dev)?;
        for t in p.values_mut() {
            if matches!(t.dtype(), DType::BF16 | DType::F16) {
                *t = t.to_dtype(DType::F32)?;
            }
        }
        Ok(p)
    }

    /// Le tenseur `nom`, ou une erreur qui le nomme.
    pub fn tenseur(p: &Poids, nom: &str) -> Result<Tensor> {
        p.get(nom)
            .cloned()
            .ok_or_else(|| candle_core::Error::Msg(format!("poids absent : {nom}")))
    }

    /// Le tenseur `nom`, dont la forme doit être `forme`.
    pub fn tenseur_forme(p: &Poids, nom: &str, forme: &[usize]) -> Result<Tensor> {
        let t = tenseur(p, nom)?;
        if t.dims() != forme {
            candle_core::bail!("{nom} : forme {:?}, attendue {forme:?}", t.dims());
        }
        Ok(t)
    }

    /// x @ wᵀ : poids rangés (sortie, entrée), comme nn.Linear (Llama, Qwen3, DeepSeek).
    pub fn lineaire(x: &Tensor, w: &Tensor) -> Result<Tensor> {
        x.broadcast_matmul(&w.t()?)
    }

    /// RMSNorm sur la dernière dimension, avec gain.
    pub fn rms_norm(x: &Tensor, gain: &Tensor, eps: f64) -> Result<Tensor> {
        let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
        x.broadcast_div(&(ms + eps)?.sqrt()?)?.broadcast_mul(gain)
    }

    /// LayerNorm sur la dernière dimension (variance biaisée), gain et biais (GPT-2).
    pub fn layer_norm(x: &Tensor, gain: &Tensor, biais: &Tensor, eps: f64) -> Result<Tensor> {
        let c = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
        let var = c.sqr()?.mean_keepdim(D::Minus1)?;
        c.broadcast_div(&(var + eps)?.sqrt()?)?
            .broadcast_mul(gain)?
            .broadcast_add(biais)
    }

    /// MLP SwiGLU : down(silu(gate(x)) · up(x)), poids `{prefixe}gate_proj.weight`, etc.
    pub fn swiglu(x: &Tensor, p: &Poids, prefixe: &str) -> Result<Tensor> {
        let a = lineaire(x, &tenseur(p, &format!("{prefixe}gate_proj.weight"))?)?;
        let u = lineaire(x, &tenseur(p, &format!("{prefixe}up_proj.weight"))?)?;
        lineaire(
            &(a.silu()? * u)?,
            &tenseur(p, &format!("{prefixe}down_proj.weight"))?,
        )
    }

    /// Fréquences de RoPE : theta^(−2i / dim), pour i de 0 à dim/2 − 1.
    pub fn frequences(dim: usize, theta: f64) -> Vec<f64> {
        (0..dim / 2)
            .map(|i| theta.powf(-2.0 * i as f64 / dim as f64))
            .collect()
    }

    /// Fréquences de Llama 3.1 (« llama3 ») : longueurs d'onde courtes gardées, longues divisées
    /// par `facteur`, lissage linéaire entre les deux seuils `contexte / haut` et `contexte / bas`.
    pub fn frequences_llama3(
        dim: usize,
        theta: f64,
        facteur: f64,
        bas: f64,
        haut: f64,
        contexte: f64,
    ) -> Vec<f64> {
        frequences(dim, theta)
            .into_iter()
            .map(|f| {
                let onde = 2.0 * std::f64::consts::PI / f;
                if onde < contexte / haut {
                    f
                } else if onde > contexte / bas {
                    f / facteur
                } else {
                    let s = (contexte / onde - bas) / (haut - bas);
                    (1.0 - s) * f / facteur + s * f
                }
            })
            .collect()
    }

    /// Tables de RoPE : cos et sin de position × fréquence, [ctx, dim/2], angles calculés en f64.
    pub struct Rope {
        cos: Tensor,
        sin: Tensor,
    }

    impl Rope {
        pub fn new(freqs: &[f64], ctx: usize, dev: &Device) -> Result<Self> {
            let angles: Vec<f64> = (0..ctx)
                .flat_map(|p| freqs.iter().map(move |f| p as f64 * f))
                .collect();
            let table = |f: fn(f64) -> f64| -> Result<Tensor> {
                let v: Vec<f32> = angles.iter().map(|&a| f(a) as f32).collect();
                Tensor::from_vec(v, (ctx, freqs.len()), dev)
            };
            Ok(Rope {
                cos: table(f64::cos)?,
                sin: table(f64::sin)?,
            })
        }

        /// cos et sin des positions `debut` à `debut + t − 1`, [t, dim/2].
        fn tranche(&self, debut: usize, t: usize) -> Result<(Tensor, Tensor)> {
            let ctx = self.cos.dim(0)?;
            if debut + t > ctx {
                candle_core::bail!("positions {debut} à {} hors du contexte ({ctx})", debut + t);
            }
            Ok((self.cos.narrow(0, debut, t)?, self.sin.narrow(0, debut, t)?))
        }

        /// Rotation « par moitiés » (Llama, Qwen3) : la paire (i, i + dim/2). x [têtes, t, dim].
        pub fn moities(&self, x: &Tensor, debut: usize) -> Result<Tensor> {
            let (_, t, dim) = x.dims3()?;
            let (c, s) = self.tranche(debut, t)?;
            let a = x.narrow(2, 0, dim / 2)?;
            let b = x.narrow(2, dim / 2, dim / 2)?;
            let ra = (a.broadcast_mul(&c)? - b.broadcast_mul(&s)?)?;
            let rb = (a.broadcast_mul(&s)? + b.broadcast_mul(&c)?)?;
            Tensor::cat(&[ra, rb], 2)
        }

        /// Rotation « par paires voisines » (DeepSeek-V3 de S3-3) : la paire (2i, 2i + 1).
        pub fn paires(&self, x: &Tensor, debut: usize) -> Result<Tensor> {
            let (h, t, dim) = x.dims3()?;
            let (c, s) = self.tranche(debut, t)?;
            let x4 = x.reshape((h, t, dim / 2, 2))?;
            let a = x4.narrow(3, 0, 1)?.squeeze(3)?;
            let b = x4.narrow(3, 1, 1)?.squeeze(3)?;
            let ra = (a.broadcast_mul(&c)? - b.broadcast_mul(&s)?)?;
            let rb = (a.broadcast_mul(&s)? + b.broadcast_mul(&c)?)?;
            Tensor::stack(&[ra, rb], 3)?.reshape((h, t, dim))
        }
    }

    /// Attention causale à têtes groupées. q [hq, tq, dk], k [hkv, tk, dk], v [hkv, tk, dv] ;
    /// la tête de requête i lit la tête kv i / (hq / hkv) ; la requête a est à la position
    /// tk − tq + a et voit les clés 0 à cette position. Échelle 1/√dk. Rend [hq, tq, dv].
    pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let (hq, tq, dk) = q.dims3()?;
        let (hkv, tk, _) = k.dims3()?;
        let dv = v.dim(2)?;
        if hkv == 0 || !hq.is_multiple_of(hkv) {
            candle_core::bail!("{hq} têtes de requête pour {hkv} têtes kv : pas un multiple");
        }
        if tq > tk {
            candle_core::bail!("{tq} requêtes pour {tk} clés");
        }
        let g = hq / hkv;
        let etendre = |x: &Tensor, d: usize| -> Result<Tensor> {
            x.unsqueeze(1)?
                .broadcast_as((hkv, g, tk, d))?
                .reshape((hq, tk, d))
        };
        let (k, v) = (etendre(k, dk)?, etendre(v, dv)?);
        let scores = (q.matmul(&k.t()?)? / (dk as f64).sqrt())?;
        let masque: Vec<u8> = (0..tq)
            .flat_map(|a| (0..tk).map(move |j| u8::from(j <= tk - tq + a)))
            .collect();
        let masque =
            Tensor::from_vec(masque, (tq, tk), q.device())?.broadcast_as(scores.shape())?;
        let moins_inf = Tensor::new(f32::NEG_INFINITY, q.device())?
            .to_dtype(scores.dtype())?
            .broadcast_as(scores.shape())?;
        let poids = candle_nn::ops::softmax_last_dim(&masque.where_cond(&scores, &moins_inf)?)?;
        poids.matmul(&v)
    }

    /// Cache KV : pour chaque bloc, k et v de toutes les positions déjà vues ([hkv, t, d]).
    pub struct Cache {
        kv: Vec<Option<(Tensor, Tensor)>>,
    }

    impl Cache {
        pub fn new(n_blocs: usize) -> Self {
            Cache {
                kv: vec![None; n_blocs],
            }
        }

        /// Nombre de positions gardées (celles du premier bloc).
        pub fn longueur(&self) -> usize {
            match self.kv.first() {
                Some(Some((k, _))) => k.dims()[1],
                _ => 0,
            }
        }

        /// Ajoute k et v au bloc `bloc` et rend k et v de toutes ses positions.
        pub fn ajouter(&mut self, bloc: usize, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
            let case = self
                .kv
                .get_mut(bloc)
                .ok_or_else(|| candle_core::Error::Msg(format!("bloc {bloc} hors du cache")))?;
            let tout = match case.take() {
                None => (k.clone(), v.clone()),
                Some((k0, v0)) => (Tensor::cat(&[&k0, k], 1)?, Tensor::cat(&[&v0, v], 1)?),
            };
            *case = Some(tout.clone());
            Ok(tout)
        }
    }

    /// Ce que les quatre modèles ont en commun pour générer.
    pub trait Modele {
        fn n_blocs(&self) -> usize;
        /// Logits [t, vocab] des tokens `ids`, placés après les positions déjà dans `cache`.
        fn logits(&self, ids: &[u32], cache: &mut Cache) -> Result<Tensor>;
    }

    /// Génération gloutonne avec cache : l'invite une fois, puis chaque token choisi seul.
    pub fn glouton<M: Modele>(m: &M, invite: &[u32], n: usize) -> Result<Vec<u32>> {
        let mut cache = Cache::new(m.n_blocs());
        let mut ids = invite.to_vec();
        let mut entree = invite.to_vec();
        for _ in 0..n {
            let logits = m.logits(&entree, &mut cache)?;
            let dernier = logits.get(logits.dim(0)? - 1)?;
            let suivant = dernier.argmax(0)?.to_scalar::<u32>()?;
            ids.push(suivant);
            entree = vec![suivant];
        }
        Ok(ids)
    }

    /// Vérifie les ids et la place dans la fenêtre, avant tout calcul (le cache reste intact).
    pub fn verifier(ids: &[u32], vocab: usize, debut: usize, ctx: usize) -> Result<()> {
        if ids.is_empty() {
            candle_core::bail!("aucun token");
        }
        if let Some(&i) = ids.iter().find(|&&i| i as usize >= vocab) {
            candle_core::bail!("id {i} hors du vocabulaire ({vocab})");
        }
        if debut + ids.len() > ctx {
            candle_core::bail!(
                "{} positions au-delà de la fenêtre de {ctx}",
                debut + ids.len()
            );
        }
        Ok(())
    }
}

pub mod gpt2 {
    use crate::commun::{self, Cache, Modele, Poids};
    use candle_core::{Result, Tensor};

    #[derive(Clone, Debug, PartialEq)]
    pub struct Config {
        pub vocab: usize,
        pub ctx: usize,
        pub d: usize,
        pub n_head: usize,
        pub n_layer: usize,
    }

    /// GPT-2 au format du fichier d'OpenAI : Conv1D rangées (entrée, sortie), tête liée à wte.
    pub struct Gpt2 {
        pub cfg: Config,
        poids: Poids,
    }

    fn est_un_masque(nom: &str) -> bool {
        nom.ends_with(".attn.bias")
    }

    impl Gpt2 {
        pub fn new(poids: Poids, n_head: usize) -> Result<Self> {
            let wte = commun::tenseur(&poids, "wte.weight")?;
            let wpe = commun::tenseur(&poids, "wpe.weight")?;
            let (vocab, d) = wte.dims2()?;
            let ctx = wpe.dim(0)?;
            let n_layer = (0..)
                .take_while(|i| poids.contains_key(&format!("h.{i}.ln_1.weight")))
                .count();
            if n_head == 0 || !d.is_multiple_of(n_head) {
                candle_core::bail!("d = {d} n'est pas divisible par {n_head} têtes");
            }
            let cfg = Config {
                vocab,
                ctx,
                d,
                n_head,
                n_layer,
            };
            for i in 0..n_layer {
                for (nom, forme) in [
                    ("attn.c_attn.weight", [d, 3 * d]),
                    ("attn.c_proj.weight", [d, d]),
                    ("mlp.c_fc.weight", [d, 4 * d]),
                    ("mlp.c_proj.weight", [4 * d, d]),
                ] {
                    commun::tenseur_forme(&poids, &format!("h.{i}.{nom}"), &forme)?;
                }
            }
            Ok(Gpt2 { cfg, poids })
        }

        /// Paramètres, masques `attn.bias` exclus.
        pub fn n_params(&self) -> usize {
            self.poids
                .iter()
                .filter(|(nom, _)| !est_un_masque(nom))
                .map(|(_, t)| t.elem_count())
                .sum()
        }

        fn w(&self, nom: &str) -> Result<Tensor> {
            commun::tenseur(&self.poids, nom)
        }

        fn ln(&self, x: &Tensor, nom: &str) -> Result<Tensor> {
            commun::layer_norm(
                x,
                &self.w(&format!("{nom}.weight"))?,
                &self.w(&format!("{nom}.bias"))?,
                1e-5,
            )
        }

        /// x @ w + b (Conv1D de GPT-2).
        fn conv1d(&self, x: &Tensor, nom: &str) -> Result<Tensor> {
            x.matmul(&self.w(&format!("{nom}.weight"))?)?
                .broadcast_add(&self.w(&format!("{nom}.bias"))?)
        }
    }

    impl Modele for Gpt2 {
        fn n_blocs(&self) -> usize {
            self.cfg.n_layer
        }

        fn logits(&self, ids: &[u32], cache: &mut Cache) -> Result<Tensor> {
            let Config {
                vocab,
                ctx,
                d,
                n_head,
                n_layer,
            } = self.cfg;
            let debut = cache.longueur();
            commun::verifier(ids, vocab, debut, ctx)?;
            let t = ids.len();
            let hd = d / n_head;
            let wte = self.w("wte.weight")?;
            let idx = Tensor::new(ids, wte.device())?;
            let mut x = wte
                .index_select(&idx, 0)?
                .add(&self.w("wpe.weight")?.narrow(0, debut, t)?)?;
            for i in 0..n_layer {
                let p = format!("h.{i}");
                let qkv = self.conv1d(
                    &self.ln(&x, &format!("{p}.ln_1"))?,
                    &format!("{p}.attn.c_attn"),
                )?;
                let tetes = |k: usize| -> Result<Tensor> {
                    qkv.narrow(1, k * d, d)?
                        .reshape((t, n_head, hd))?
                        .transpose(0, 1)?
                        .contiguous()
                };
                let (k, v) = cache.ajouter(i, &tetes(1)?, &tetes(2)?)?;
                let a = commun::attention(&tetes(0)?, &k, &v)?
                    .transpose(0, 1)?
                    .reshape((t, d))?;
                x = (x + self.conv1d(&a, &format!("{p}.attn.c_proj"))?)?;
                let h = self.conv1d(
                    &self.ln(&x, &format!("{p}.ln_2"))?,
                    &format!("{p}.mlp.c_fc"),
                )?;
                x = (x + self.conv1d(&h.gelu()?, &format!("{p}.mlp.c_proj"))?)?;
            }
            self.ln(&x, "ln_f")?.matmul(&wte.t()?)
        }
    }
}

pub mod llama {
    use crate::commun::{self, Cache, Modele, Poids, Rope};
    use candle_core::{Result, Tensor};

    /// Llama 3 et Qwen3 : Qwen3 = Llama 3 + QK-norm + head_dim découplé de d / n_head.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Config {
        pub vocab: usize,
        pub d: usize,
        pub n_layer: usize,
        pub n_head: usize,
        pub n_kv: usize,
        pub head_dim: usize,
        pub hidden: usize,
        pub ctx: usize,
        pub theta: f64,
        pub eps: f64,
        /// Mise à l'échelle « llama3 » de RoPE : (facteur, bas, haut, contexte d'origine).
        pub llama3: Option<[f64; 4]>,
        /// Qwen3 : RMSNorm de chaque tête de q et de k (gain de taille head_dim), avant RoPE.
        pub qk_norm: bool,
    }

    pub struct Llama {
        pub cfg: Config,
        poids: Poids,
        prefixe: String,
        rope: Rope,
    }

    impl Llama {
        /// `prefixe` : ce qui précède `model.` dans les noms (« hf. » dans les fichiers dorés).
        pub fn new(poids: Poids, cfg: Config, prefixe: &str) -> Result<Self> {
            let c = &cfg;
            if c.n_kv == 0 || !c.n_head.is_multiple_of(c.n_kv) {
                candle_core::bail!(
                    "{} têtes pour {} têtes kv : pas un multiple",
                    c.n_head,
                    c.n_kv
                );
            }
            let hd = c.head_dim;
            let m = format!("{prefixe}model.");
            commun::tenseur_forme(&poids, &format!("{m}embed_tokens.weight"), &[c.vocab, c.d])?;
            for i in 0..c.n_layer {
                let a = format!("{m}layers.{i}.self_attn.");
                commun::tenseur_forme(&poids, &format!("{a}q_proj.weight"), &[c.n_head * hd, c.d])?;
                commun::tenseur_forme(&poids, &format!("{a}k_proj.weight"), &[c.n_kv * hd, c.d])?;
                commun::tenseur_forme(&poids, &format!("{a}v_proj.weight"), &[c.n_kv * hd, c.d])?;
                commun::tenseur_forme(&poids, &format!("{a}o_proj.weight"), &[c.d, c.n_head * hd])?;
                if c.qk_norm {
                    commun::tenseur_forme(&poids, &format!("{a}q_norm.weight"), &[hd])?;
                    commun::tenseur_forme(&poids, &format!("{a}k_norm.weight"), &[hd])?;
                }
            }
            let freqs = match c.llama3 {
                Some([facteur, bas, haut, orig]) => {
                    commun::frequences_llama3(hd, c.theta, facteur, bas, haut, orig)
                }
                None => commun::frequences(hd, c.theta),
            };
            let dev = poids[&format!("{m}embed_tokens.weight")].device().clone();
            let rope = Rope::new(&freqs, c.ctx, &dev)?;
            Ok(Llama {
                cfg,
                poids,
                prefixe: prefixe.to_string(),
                rope,
            })
        }

        fn w(&self, nom: &str) -> Result<Tensor> {
            commun::tenseur(&self.poids, &format!("{}{nom}", self.prefixe))
        }

        /// [t, n·hd] -> [n, t, hd]
        fn tetes(x: &Tensor, n: usize, hd: usize) -> Result<Tensor> {
            let t = x.dim(0)?;
            x.reshape((t, n, hd))?.transpose(0, 1)?.contiguous()
        }
    }

    impl Modele for Llama {
        fn n_blocs(&self) -> usize {
            self.cfg.n_layer
        }

        fn logits(&self, ids: &[u32], cache: &mut Cache) -> Result<Tensor> {
            let c = &self.cfg;
            let debut = cache.longueur();
            commun::verifier(ids, c.vocab, debut, c.ctx)?;
            let (t, hd) = (ids.len(), c.head_dim);
            let emb = self.w("model.embed_tokens.weight")?;
            let mut x = emb.index_select(&Tensor::new(ids, emb.device())?, 0)?;
            for i in 0..c.n_layer {
                let l = format!("model.layers.{i}.");
                let a = format!("{l}self_attn.");
                let z =
                    commun::rms_norm(&x, &self.w(&format!("{l}input_layernorm.weight"))?, c.eps)?;
                let proj = |nom: &str, n: usize| -> Result<Tensor> {
                    Self::tetes(
                        &commun::lineaire(&z, &self.w(&format!("{a}{nom}_proj.weight"))?)?,
                        n,
                        hd,
                    )
                };
                let (mut q, mut k, v) =
                    (proj("q", c.n_head)?, proj("k", c.n_kv)?, proj("v", c.n_kv)?);
                if c.qk_norm {
                    q = commun::rms_norm(&q, &self.w(&format!("{a}q_norm.weight"))?, c.eps)?;
                    k = commun::rms_norm(&k, &self.w(&format!("{a}k_norm.weight"))?, c.eps)?;
                }
                let q = self.rope.moities(&q, debut)?;
                let k = self.rope.moities(&k, debut)?;
                let (k, v) = cache.ajouter(i, &k, &v)?;
                let o = commun::attention(&q, &k, &v)?
                    .transpose(0, 1)?
                    .reshape((t, c.n_head * hd))?;
                x = (x + commun::lineaire(&o, &self.w(&format!("{a}o_proj.weight"))?)?)?;
                let z = commun::rms_norm(
                    &x,
                    &self.w(&format!("{l}post_attention_layernorm.weight"))?,
                    c.eps,
                )?;
                let prefixe = format!("{}{l}mlp.", self.prefixe);
                x = (x + commun::swiglu(&z, &self.poids, &prefixe)?)?;
            }
            let x = commun::rms_norm(&x, &self.w("model.norm.weight")?, c.eps)?;
            // tête liée aux plongements si le fichier n'a pas de lm_head
            let tete = self
                .w("lm_head.weight")
                .or_else(|_| Ok::<_, candle_core::Error>(emb))?;
            commun::lineaire(&x, &tete)
        }
    }
}

pub mod deepseek {
    use crate::commun::{self, Cache, Modele, Poids, Rope};
    use candle_core::{Result, Tensor};

    /// Mini-DeepSeek-V3 de S3-3 : MLA, puis `denses` blocs denses et des blocs MoE.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Config {
        pub vocab: usize,
        pub d: usize,
        pub n_layer: usize,
        pub n_head: usize,
        /// rang de la compression de q, puis du latent kv
        pub q_rang: usize,
        pub kv_rang: usize,
        /// dimensions par tête : partie sans rotation, partie tournée, valeurs
        pub nope: usize,
        pub rope: usize,
        pub v: usize,
        pub hidden: usize,
        pub hidden_expert: usize,
        pub experts: usize,
        pub partages: usize,
        pub k: usize,
        pub groupes: usize,
        pub groupes_gardes: usize,
        pub denses: usize,
        pub ctx: usize,
        pub theta: f64,
        pub eps: f64,
        pub echelle: f64,
    }

    /// Routage de DeepSeek-V3 pour un token. `s` : scores (sigmoïdes) ; `biais` : correction,
    /// qui sert à CHOISIR seulement. Groupe = somme de ses deux meilleurs s + biais ; on garde
    /// `gardes` groupes, puis les `k` meilleurs experts permis. Poids : s / Σ s choisis × échelle.
    /// Rend (expert, poids), du plus haut s + biais au plus bas (ex aequo : le plus petit indice).
    pub fn router(
        s: &[f32],
        biais: &[f32],
        groupes: usize,
        gardes: usize,
        k: usize,
        echelle: f64,
    ) -> Vec<(usize, f32)> {
        let ch: Vec<f64> = s
            .iter()
            .zip(biais)
            .map(|(&a, &b)| f64::from(a) + f64::from(b))
            .collect();
        let par = ch.len() / groupes;
        let score_groupe = |g: usize| -> f64 {
            let mut v = ch[g * par..(g + 1) * par].to_vec();
            v.sort_by(|a, b| b.total_cmp(a));
            v.iter().take(2).sum()
        };
        let mut ordre: Vec<usize> = (0..groupes).collect();
        ordre.sort_by(|&a, &b| score_groupe(b).total_cmp(&score_groupe(a)));
        let gardes = &ordre[..gardes];
        let mut permis: Vec<usize> = (0..ch.len())
            .filter(|e| gardes.contains(&(e / par)))
            .collect();
        permis.sort_by(|&a, &b| ch[b].total_cmp(&ch[a]));
        let choisis = &permis[..k];
        let total: f64 = choisis.iter().map(|&e| f64::from(s[e])).sum();
        choisis
            .iter()
            .map(|&e| (e, (f64::from(s[e]) / total * echelle) as f32))
            .collect()
    }

    pub struct Deepseek {
        pub cfg: Config,
        poids: Poids,
        prefixe: String,
        rope: Rope,
    }

    impl Deepseek {
        pub fn new(poids: Poids, cfg: Config, prefixe: &str) -> Result<Self> {
            let c = &cfg;
            if c.groupes == 0
                || !c.experts.is_multiple_of(c.groupes)
                || c.groupes_gardes > c.groupes
            {
                candle_core::bail!(
                    "{} experts en {} groupes : impossible",
                    c.experts,
                    c.groupes
                );
            }
            commun::tenseur_forme(
                &poids,
                &format!("{prefixe}embed_tokens.weight"),
                &[c.vocab, c.d],
            )?;
            let dev = poids[&format!("{prefixe}embed_tokens.weight")]
                .device()
                .clone();
            let rope = Rope::new(&commun::frequences(c.rope, c.theta), c.ctx, &dev)?;
            Ok(Deepseek {
                cfg,
                poids,
                prefixe: prefixe.to_string(),
                rope,
            })
        }

        fn w(&self, nom: &str) -> Result<Tensor> {
            commun::tenseur(&self.poids, &format!("{}{nom}", self.prefixe))
        }

        /// Attention latente (MLA) du bloc `i` sur z [t, d] ; k et v complets vont au cache.
        fn mla(&self, i: usize, z: &Tensor, debut: usize, cache: &mut Cache) -> Result<Tensor> {
            let c = &self.cfg;
            let (t, h, dqk) = (z.dim(0)?, c.n_head, c.nope + c.rope);
            let a = format!("layers.{i}.self_attn.");
            let w = |nom: &str| self.w(&format!("{a}{nom}.weight"));
            // q : compression, RMSNorm, décompression, puis découpe par tête
            let cq = commun::rms_norm(
                &commun::lineaire(z, &w("q_a_proj")?)?,
                &w("q_a_layernorm")?,
                c.eps,
            )?;
            let q = commun::lineaire(&cq, &w("q_b_proj")?)?
                .reshape((t, h, dqk))?
                .transpose(0, 1)?;
            let q_rot = self
                .rope
                .paires(&q.narrow(2, c.nope, c.rope)?.contiguous()?, debut)?;
            let q = Tensor::cat(&[&q.narrow(2, 0, c.nope)?, &q_rot], 2)?;
            // kv : un latent de kv_rang nombres et une clé tournée partagée par les têtes
            let ckv = commun::lineaire(z, &w("kv_a_proj_with_mqa")?)?;
            let lat =
                commun::rms_norm(&ckv.narrow(1, 0, c.kv_rang)?, &w("kv_a_layernorm")?, c.eps)?;
            let k_rot = self.rope.paires(
                &ckv.narrow(1, c.kv_rang, c.rope)?
                    .unsqueeze(0)?
                    .contiguous()?,
                debut,
            )?;
            let kv = commun::lineaire(&lat, &w("kv_b_proj")?)?
                .reshape((t, h, c.nope + c.v))?
                .transpose(0, 1)?;
            let k = Tensor::cat(
                &[
                    &kv.narrow(2, 0, c.nope)?,
                    &k_rot.broadcast_as((h, t, c.rope))?,
                ],
                2,
            )?;
            let v = kv.narrow(2, c.nope, c.v)?.contiguous()?;
            let (k, v) = cache.ajouter(i, &k.contiguous()?, &v)?;
            let o = commun::attention(&q.contiguous()?, &k, &v)?
                .transpose(0, 1)?
                .reshape((t, h * c.v))?;
            commun::lineaire(&o, &w("o_proj")?)
        }

        /// MoE du bloc `i` : expert partagé, plus les experts routés, token par token.
        fn moe(&self, i: usize, z: &Tensor) -> Result<Tensor> {
            let c = &self.cfg;
            let m = format!("{}layers.{i}.mlp.", self.prefixe);
            let s = candle_nn::ops::sigmoid(&commun::lineaire(
                z,
                &self.w(&format!("layers.{i}.mlp.gate.weight"))?,
            )?)?;
            let biais = self
                .w(&format!("layers.{i}.mlp.gate.e_score_correction_bias"))?
                .to_vec1::<f32>()?;
            let mut par_expert: Vec<(Vec<u32>, Vec<f32>)> = vec![(vec![], vec![]); c.experts];
            for (tok, st) in s.to_vec2::<f32>()?.iter().enumerate() {
                for (e, p) in router(st, &biais, c.groupes, c.groupes_gardes, c.k, c.echelle) {
                    par_expert[e].0.push(tok as u32);
                    par_expert[e].1.push(p);
                }
            }
            let mut y = commun::swiglu(z, &self.poids, &format!("{m}shared_experts."))?;
            for (e, (toks, poids)) in par_expert.iter().enumerate() {
                if toks.is_empty() {
                    continue; // aucun token pour cet expert : aucun calcul
                }
                let idx = Tensor::new(toks.as_slice(), z.device())?;
                let p = Tensor::from_vec(poids.clone(), (toks.len(), 1), z.device())?;
                let ye = commun::swiglu(
                    &z.index_select(&idx, 0)?,
                    &self.poids,
                    &format!("{m}experts.{e}."),
                )?
                .broadcast_mul(&p)?;
                y = y.index_add(&idx, &ye, 0)?;
            }
            Ok(y)
        }
    }

    impl Modele for Deepseek {
        fn n_blocs(&self) -> usize {
            self.cfg.n_layer
        }

        fn logits(&self, ids: &[u32], cache: &mut Cache) -> Result<Tensor> {
            let c = &self.cfg;
            let debut = cache.longueur();
            commun::verifier(ids, c.vocab, debut, c.ctx)?;
            let emb = self.w("embed_tokens.weight")?;
            let mut x = emb.index_select(&Tensor::new(ids, emb.device())?, 0)?;
            for i in 0..c.n_layer {
                let l = format!("layers.{i}.");
                let z =
                    commun::rms_norm(&x, &self.w(&format!("{l}input_layernorm.weight"))?, c.eps)?;
                x = (x + self.mla(i, &z, debut, cache)?)?;
                let z = commun::rms_norm(
                    &x,
                    &self.w(&format!("{l}post_attention_layernorm.weight"))?,
                    c.eps,
                )?;
                let y = if i < c.denses {
                    commun::swiglu(&z, &self.poids, &format!("{}{l}mlp.", self.prefixe))?
                } else {
                    self.moe(i, &z)?
                };
                x = (x + y)?;
            }
            let x = commun::rms_norm(&x, &self.w("norm.weight")?, c.eps)?;
            commun::lineaire(&x, &self.w("lm_head.weight")?)
        }
    }
}
