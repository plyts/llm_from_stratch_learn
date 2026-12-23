//! Générer : un générateur pseudo-aléatoire reproductible, deux façons de choisir le token
//! suivant, et la boucle qui les appelle avec le cache KV.

use crate::{Error, Gpt2};

/// SplitMix64 : un état de 64 bits, trois mélanges. Même suite de nombres en Python et en Rust :
/// le tirage du fichier doré se refait à l'identique.
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// état += 0x9E3779B97F4A7C15 ; z = état ; z = (z ^ (z >> 30)) · 0xBF58476D1CE4E5B9 ;
    /// z = (z ^ (z >> 27)) · 0x94D049BB133111EB ; rend z ^ (z >> 31) (calculs modulo 2⁶⁴).
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Un nombre de [0, 1) : les 53 bits de poids fort de next_u64, fois 2⁻⁵³ (exact en f64).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// L'id du plus grand logit ; à égalité, le plus petit id.
pub fn argmax(logits: &[f32]) -> usize {
    let mut meilleur = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[meilleur] {
            meilleur = i;
        }
    }
    meilleur
}

/// Tirage avec température et top-k.
pub struct Sampler {
    temperature: f64,
    top_k: usize,
    rng: SplitMix64,
}

impl Sampler {
    /// Température finie et > 0, top-k ≥ 1 ; sinon `Error::Param`.
    pub fn new(temperature: f64, top_k: usize, seed: u64) -> Result<Self, Error> {
        if !(temperature.is_finite() && temperature > 0.0) {
            return Err(Error::Param(format!(
                "température {temperature} : un nombre fini > 0 est attendu (0 : utilise argmax)"
            )));
        }
        if top_k == 0 {
            return Err(Error::Param("top-k = 0 : aucun token à tirer".into()));
        }
        Ok(Self {
            temperature,
            top_k,
            rng: SplitMix64::new(seed),
        })
    }

    /// 1. les ids par logit décroissant (à égalité, le plus petit id d'abord), on garde les top_k
    ///    premiers ; 2. poids exp((logit − max) / température), en f64 ; 3. u = next_f64() × somme
    ///    des poids ; on rend le premier id (dans l'ordre du 1.) dont la somme cumulée dépasse u.
    pub fn pick(&mut self, logits: &[f32]) -> usize {
        let mut ordre: Vec<usize> = (0..logits.len()).collect();
        ordre.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        ordre.truncate(self.top_k);
        let max = f64::from(logits[ordre[0]]);
        let poids: Vec<f64> = ordre
            .iter()
            .map(|&j| ((f64::from(logits[j]) - max) / self.temperature).exp())
            .collect();
        let cible = self.rng.next_f64() * poids.iter().sum::<f64>();
        let mut cumul = 0.0;
        for (&j, w) in ordre.iter().zip(&poids) {
            cumul += w;
            if cible < cumul {
                return j;
            }
        }
        ordre[ordre.len() - 1] // arrondi : u × somme a atteint la somme
    }
}

/// Ajoute `n` tokens à `prompt`, un à la fois, avec le cache KV ; `choisir` reçoit les logits de
/// la dernière position. Rend l'invite suivie des tokens choisis. La suite entière doit tenir
/// dans la fenêtre de contexte, sinon `Error::Context`.
///
/// Avec le cache, l'invite passe une fois dans le modèle, puis chaque nouveau token seul : le
/// travail d'un pas ne grandit plus qu'avec l'attention, pas avec tout le calcul avant.
pub fn generate(
    model: &Gpt2,
    prompt: &[usize],
    n: usize,
    mut choisir: impl FnMut(&[f32]) -> usize,
) -> Result<Vec<usize>, Error> {
    let total = prompt.len() + n;
    if total > model.cfg.ctx {
        return Err(Error::Context {
            len: total,
            max: model.cfg.ctx,
        });
    }
    let mut ids = prompt.to_vec();
    if n == 0 {
        return Ok(ids);
    }
    let vocab = model.cfg.vocab;
    let mut cache = model.new_cache();
    let mut logits = model.forward_cached(prompt, &mut cache)?;
    loop {
        let suivant = choisir(&logits[logits.len() - vocab..]);
        ids.push(suivant);
        if ids.len() == total {
            return Ok(ids);
        }
        logits = model.forward_cached(&[suivant], &mut cache)?;
    }
}

/// `generate` avec `argmax`.
pub fn greedy(model: &Gpt2, prompt: &[usize], n: usize) -> Result<Vec<usize>, Error> {
    generate(model, prompt, n, argmax)
}
