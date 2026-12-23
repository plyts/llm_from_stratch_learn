//! GPT-2 au format publié par OpenAI : les poids, le calcul avant, le cache KV.
//!
//! Noms des tenseurs : wte.weight [vocab, d], wpe.weight [ctx, d], h.{i}.ln_1.weight/bias,
//! h.{i}.attn.c_attn.weight [d, 3d] et .bias, h.{i}.attn.c_proj.weight [d, d] et .bias,
//! h.{i}.ln_2.weight/bias, h.{i}.mlp.c_fc.weight [d, 4d] et .bias, h.{i}.mlp.c_proj.weight [4d, d]
//! et .bias, ln_f.weight/bias. Les couches « Conv1D » rangent W en (entrée, sortie). Les tampons
//! h.{i}.attn.bias (le masque causal) ne sont pas des poids : ignorés. Pas de lm_head : la tête
//! réutilise wte.
//!
//! Tout est en f32, à plat, ligne par ligne (row-major) : un tableau [t, d] est un `Vec<f32>` de
//! t × d nombres. Pas de tenseur général ici : toutes les formes sont connues et contiguës.

use crate::{Error, SafeTensors};
use std::f32::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub vocab: usize,
    pub ctx: usize,
    pub d: usize,
    pub n_head: usize,
    pub n_layer: usize,
}

/// Les poids d'un bloc, chacun à plat, ligne par ligne.
pub struct Block {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub attn_w: Vec<f32>,
    pub attn_b: Vec<f32>,
    pub proj_w: Vec<f32>,
    pub proj_b: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub fc_w: Vec<f32>,
    pub fc_b: Vec<f32>,
    pub out_w: Vec<f32>,
    pub out_b: Vec<f32>,
}

impl Block {
    fn tous(&self) -> [&Vec<f32>; 12] {
        [
            &self.ln1_w,
            &self.ln1_b,
            &self.attn_w,
            &self.attn_b,
            &self.proj_w,
            &self.proj_b,
            &self.ln2_w,
            &self.ln2_b,
            &self.fc_w,
            &self.fc_b,
            &self.out_w,
            &self.out_b,
        ]
    }
}

pub struct Gpt2 {
    pub cfg: Config,
    pub wte: Vec<f32>,
    pub wpe: Vec<f32>,
    pub blocks: Vec<Block>,
    pub lnf_w: Vec<f32>,
    pub lnf_b: Vec<f32>,
}

/// Clés et valeurs déjà calculées, une paire de tableaux [positions × d] par bloc.
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

impl KvCache {
    /// Nombre de positions déjà dans le cache.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// LayerNorm de chaque ligne de `x` (largeur w.len()) : (x − moyenne) / √(variance + 1e-5) · w + b.
/// Variance biaisée (divisée par d), comme GPT-2.
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let d = w.len();
    let mut out = Vec::with_capacity(x.len());
    for ligne in x.chunks_exact(d) {
        let moyenne = ligne.iter().sum::<f32>() / d as f32;
        let variance = ligne.iter().map(|v| (v - moyenne).powi(2)).sum::<f32>() / d as f32;
        let inv = 1.0 / (variance + 1e-5).sqrt();
        out.extend(
            ligne
                .iter()
                .zip(w)
                .zip(b)
                .map(|((v, w), b)| (v - moyenne) * inv * w + b),
        );
    }
    out
}

/// Couche « Conv1D » : y = x · W + b, x a `n_in` colonnes, W est rangée (n_in, n_out), n_out = b.len().
///
/// Ordre i-k-j (S4a-2) : pour chaque ligne de x, on ajoute x[k] fois la ligne k de W. W se lit
/// ainsi ligne par ligne, dans l'ordre de la mémoire : c'est ce que permet le rangement (entrée,
/// sortie) du fichier, sans transposer.
pub fn linear(x: &[f32], w: &[f32], b: &[f32], n_in: usize) -> Vec<f32> {
    let n_out = b.len();
    assert_eq!(
        w.len(),
        n_in * n_out,
        "W : {n_in} × {n_out} nombres attendus"
    );
    assert_eq!(x.len() % n_in, 0, "x : lignes de {n_in} nombres attendues");
    let mut y = Vec::with_capacity(x.len() / n_in * n_out);
    for ligne in x.chunks_exact(n_in) {
        let debut = y.len();
        y.extend_from_slice(b);
        let sortie = &mut y[debut..];
        for (xk, wk) in ligne.iter().zip(w.chunks_exact(n_out)) {
            for (s, wkj) in sortie.iter_mut().zip(wk) {
                *s += xk * wkj;
            }
        }
    }
    y
}

/// GELU, approximation tanh de GPT-2 : 0,5 x (1 + tanh(√(2/π) (x + 0,044715 x³))), sur place.
pub fn gelu(x: &mut [f32]) {
    const RACINE_2_SUR_PI: f32 = FRAC_2_SQRT_PI * FRAC_1_SQRT_2; // (2/√π)(1/√2) = √(2/π)
    for v in x {
        let u = RACINE_2_SUR_PI * (*v + 0.044715 * *v * *v * *v);
        *v = 0.5 * *v * (1.0 + u.tanh());
    }
}

/// Attention causale à `n_head` têtes. `q` : les n nouvelles positions ; `k`, `v` : toutes les
/// positions, du début jusqu'à la dernière nouvelle. La position absolue p ne voit que 0..=p.
fn attention_kv(q: &[f32], k: &[f32], v: &[f32], d: usize, n_head: usize) -> Vec<f32> {
    let n = q.len() / d;
    let debut = k.len() / d - n;
    let hd = d / n_head;
    let echelle = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0; n * d];
    let mut scores = Vec::with_capacity(debut + n);
    for i in 0..n {
        let visibles = debut + i + 1; // le masque causal, sans tableau de masque
        for h in 0..n_head {
            let qi = &q[i * d + h * hd..][..hd];
            scores.clear();
            for j in 0..visibles {
                let kj = &k[j * d + h * hd..][..hd];
                scores.push(qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * echelle);
            }
            // softmax stable : on retire le maximum avant l'exponentielle (S4a-1)
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut somme = 0.0;
            for s in scores.iter_mut() {
                *s = (*s - m).exp();
                somme += *s;
            }
            let oi = &mut out[i * d + h * hd..][..hd];
            for (j, s) in scores.iter().enumerate() {
                let p = s / somme;
                for (o, vj) in oi.iter_mut().zip(&v[j * d + h * hd..][..hd]) {
                    *o += p * vj;
                }
            }
        }
    }
    out
}

/// Attention causale à `n_head` têtes sur un qkv [t, 3d] (q, puis k, puis v) : rend [t, d],
/// avant la projection c_proj.
pub fn attention(qkv: &[f32], d: usize, n_head: usize) -> Vec<f32> {
    let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for ligne in qkv.chunks_exact(3 * d) {
        q.extend_from_slice(&ligne[..d]);
        k.extend_from_slice(&ligne[d..2 * d]);
        v.extend_from_slice(&ligne[2 * d..]);
    }
    attention_kv(&q, &k, &v, d, n_head)
}

impl Gpt2 {
    /// Construit le modèle depuis un fichier ouvert : configuration déduite des formes (vocab et d
    /// de wte, ctx de wpe, nombre de blocs), chaque forme vérifiée, masques ignorés.
    pub fn from_safetensors<R: Read + Seek>(
        st: &mut SafeTensors<R>,
        n_head: usize,
    ) -> Result<Self, Error> {
        let [vocab, d] = st.info("wte.weight")?.shape[..] else {
            return Err(Error::Format(
                "wte.weight : deux dimensions attendues".into(),
            ));
        };
        let ctx = st.info("wpe.weight")?.shape.first().copied().unwrap_or(0);
        if n_head == 0 || d % n_head != 0 {
            return Err(Error::Param(format!(
                "{d} dimensions ne se partagent pas en {n_head} têtes"
            )));
        }
        let n_layer = (0..)
            .take_while(|i| st.tensors.contains_key(&format!("h.{i}.ln_1.weight")))
            .count();
        let cfg = Config {
            vocab,
            ctx,
            d,
            n_head,
            n_layer,
        };
        // lit un tenseur après avoir vérifié sa forme
        let mut lire = |nom: &str, forme: &[usize]| -> Result<Vec<f32>, Error> {
            let trouve = &st.info(nom)?.shape;
            if trouve != forme {
                return Err(Error::Shape {
                    name: nom.to_string(),
                    expected: forme.to_vec(),
                    found: trouve.clone(),
                });
            }
            st.read_f32(nom)
        };
        let wte = lire("wte.weight", &[vocab, d])?;
        let wpe = lire("wpe.weight", &[ctx, d])?;
        let mut blocks = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = |nom: &str| format!("h.{i}.{nom}");
            blocks.push(Block {
                ln1_w: lire(&p("ln_1.weight"), &[d])?,
                ln1_b: lire(&p("ln_1.bias"), &[d])?,
                attn_w: lire(&p("attn.c_attn.weight"), &[d, 3 * d])?,
                attn_b: lire(&p("attn.c_attn.bias"), &[3 * d])?,
                proj_w: lire(&p("attn.c_proj.weight"), &[d, d])?,
                proj_b: lire(&p("attn.c_proj.bias"), &[d])?,
                ln2_w: lire(&p("ln_2.weight"), &[d])?,
                ln2_b: lire(&p("ln_2.bias"), &[d])?,
                fc_w: lire(&p("mlp.c_fc.weight"), &[d, 4 * d])?,
                fc_b: lire(&p("mlp.c_fc.bias"), &[4 * d])?,
                out_w: lire(&p("mlp.c_proj.weight"), &[4 * d, d])?,
                out_b: lire(&p("mlp.c_proj.bias"), &[d])?,
            });
        }
        let lnf_w = lire("ln_f.weight", &[d])?;
        let lnf_b = lire("ln_f.bias", &[d])?;
        Ok(Self {
            cfg,
            wte,
            wpe,
            blocks,
            lnf_w,
            lnf_b,
        })
    }

    pub fn from_file(path: impl AsRef<Path>, n_head: usize) -> Result<Self, Error> {
        let mut st = SafeTensors::read(BufReader::new(File::open(path)?))?;
        Self::from_safetensors(&mut st, n_head)
    }

    /// Nombre de paramètres (les masques n'en sont pas).
    pub fn n_params(&self) -> usize {
        let blocs: usize = self
            .blocks
            .iter()
            .flat_map(|b| b.tous())
            .map(Vec::len)
            .sum();
        self.wte.len() + self.wpe.len() + blocs + self.lnf_w.len() + self.lnf_b.len()
    }

    pub fn new_cache(&self) -> KvCache {
        KvCache {
            k: vec![Vec::new(); self.cfg.n_layer],
            v: vec![Vec::new(); self.cfg.n_layer],
            len: 0,
        }
    }

    /// wte[id] + wpe[debut + t] pour chaque token ; vérifie les ids et la fenêtre de contexte.
    pub fn embed(&self, ids: &[usize], debut: usize) -> Result<Vec<f32>, Error> {
        let Config { vocab, ctx, d, .. } = self.cfg;
        if debut + ids.len() > ctx {
            return Err(Error::Context {
                len: debut + ids.len(),
                max: ctx,
            });
        }
        let mut x = Vec::with_capacity(ids.len() * d);
        for (t, &id) in ids.iter().enumerate() {
            if id >= vocab {
                return Err(Error::Token { id, vocab });
            }
            let jeton = &self.wte[id * d..][..d];
            let position = &self.wpe[(debut + t) * d..][..d];
            x.extend(jeton.iter().zip(position).map(|(a, b)| a + b));
        }
        Ok(x)
    }

    /// Le bloc `i` sur x (les positions qui suivent celles du cache) : x ← x + attn(ln_1(x)),
    /// puis x ← x + mlp(ln_2(x)). Ajoute les clés et valeurs de x au cache de ce bloc.
    pub fn block(&self, i: usize, x: &mut [f32], cache: &mut KvCache) {
        let (b, d) = (&self.blocks[i], self.cfg.d);
        let qkv = linear(&layer_norm(x, &b.ln1_w, &b.ln1_b), &b.attn_w, &b.attn_b, d);
        let (ck, cv) = (&mut cache.k[i], &mut cache.v[i]);
        let mut q = Vec::with_capacity(x.len());
        for ligne in qkv.chunks_exact(3 * d) {
            q.extend_from_slice(&ligne[..d]);
            ck.extend_from_slice(&ligne[d..2 * d]);
            cv.extend_from_slice(&ligne[2 * d..]);
        }
        let att = attention_kv(&q, ck, cv, d, self.cfg.n_head);
        let y = linear(&att, &b.proj_w, &b.proj_b, d);
        for (xi, yi) in x.iter_mut().zip(&y) {
            *xi += yi;
        }
        let mut h = linear(&layer_norm(x, &b.ln2_w, &b.ln2_b), &b.fc_w, &b.fc_b, d);
        gelu(&mut h);
        let m = linear(&h, &b.out_w, &b.out_b, 4 * d);
        for (xi, mi) in x.iter_mut().zip(&m) {
            *xi += mi;
        }
    }

    /// Logits [ids.len(), vocab] des positions données, à la suite de celles du cache, qui grandit
    /// d'autant. Un appel refusé (aucun id, id hors vocabulaire, contexte dépassé) ne touche pas
    /// au cache.
    pub fn forward_cached(&self, ids: &[usize], cache: &mut KvCache) -> Result<Vec<f32>, Error> {
        if ids.is_empty() {
            return Err(Error::Param("aucun token à calculer".into()));
        }
        let mut x = self.embed(ids, cache.len)?; // les refus arrivent ici, avant tout calcul
        for i in 0..self.cfg.n_layer {
            self.block(i, &mut x, cache);
        }
        cache.len += ids.len();
        let h = layer_norm(&x, &self.lnf_w, &self.lnf_b);
        // tête liée : logit[v] = h · wte[v], une ligne de wte par token du vocabulaire
        let d = self.cfg.d;
        let mut logits = Vec::with_capacity(ids.len() * self.cfg.vocab);
        for ligne in h.chunks_exact(d) {
            logits.extend(
                self.wte
                    .chunks_exact(d)
                    .map(|e| ligne.iter().zip(e).map(|(a, b)| a * b).sum::<f32>()),
            );
        }
        Ok(logits)
    }

    /// Logits [ids.len(), vocab], avec un cache neuf.
    pub fn forward(&self, ids: &[usize]) -> Result<Vec<f32>, Error> {
        self.forward_cached(ids, &mut self.new_cache())
    }
}
