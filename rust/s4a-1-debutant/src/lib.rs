//! S4a-1 Rust pour débutant : propriété, emprunts, traits, gestion d'erreurs et tests, appliqués
//! aux petits calculs numériques d'un LLM (softmax, RMSNorm, activations, entropie croisée).
//!
//! Code de référence. La page blanche de l'élève part d'un squelette où chaque fonction vaut
//! `todo!()` ; la même suite (`tests/`) doit y échouer test par test, puis passer entièrement.

use std::fmt;

// ---------------------------------------------------------------------------------------------
// 1. Emprunts : lire une tranche (&[f32]) sans la posséder, la modifier sur place (&mut [f32])
// ---------------------------------------------------------------------------------------------

/// Moyenne d'une tranche ; `None` si elle est vide.
pub fn mean(xs: &[f32]) -> Option<f32> {
    if xs.is_empty() {
        return None;
    }
    Some(xs.iter().sum::<f32>() / xs.len() as f32)
}

/// Indice du plus grand élément (le premier en cas d'égalité) ; `None` si la tranche est vide.
pub fn argmax(xs: &[f32]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, &x) in xs.iter().enumerate() {
        // `>` strict : en cas d'égalité, le premier indice reste
        if best.is_none_or(|b| x > xs[b]) {
            best = Some(i);
        }
    }
    best
}

/// Softmax stable : on retire le maximum avant l'exponentielle. L'entrée n'est qu'empruntée.
pub fn softmax(xs: &[f32]) -> Vec<f32> {
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = xs.iter().map(|&x| (x - max).exp()).collect();
    let total: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / total).collect()
}

/// RMSNorm sans gain, sur place : x / sqrt(moyenne(x²) + eps).
pub fn rms_norm_in_place(xs: &mut [f32], eps: f32) {
    if xs.is_empty() {
        return;
    }
    let mean_sq = xs.iter().map(|x| x * x).sum::<f32>() / xs.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for x in xs.iter_mut() {
        *x *= inv;
    }
}

// ---------------------------------------------------------------------------------------------
// 2. Propriété : un type qui possède ses données
// ---------------------------------------------------------------------------------------------

/// Un vecteur qui possède son `Vec<f32>`.
#[derive(Debug, Clone, PartialEq)]
pub struct Vector {
    data: Vec<f32>,
}

impl Vector {
    /// Prend possession de `data` (le `Vec` est déplacé, pas copié).
    pub fn new(data: Vec<f32>) -> Self {
        Self { data }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Norme euclidienne.
    pub fn norm(&self) -> f32 {
        self.data.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    /// Multiplie chaque composante par `a` (emprunt mutable).
    pub fn scale(&mut self, a: f32) {
        for x in &mut self.data {
            *x *= a;
        }
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Rend le `Vec` intérieur : consomme le vecteur.
    pub fn into_vec(self) -> Vec<f32> {
        self.data
    }
}

impl From<Vec<f32>> for Vector {
    fn from(data: Vec<f32>) -> Self {
        Self::new(data)
    }
}

/// Affichage à deux décimales : `[1.00, -2.50]`.
impl fmt::Display for Vector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for (i, x) in self.data.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{x:.2}")?;
        }
        write!(f, "]")
    }
}

// ---------------------------------------------------------------------------------------------
// 3. Traits : une interface, plusieurs activations
// ---------------------------------------------------------------------------------------------

pub trait Activation {
    fn apply(&self, x: f32) -> f32;
    fn name(&self) -> &'static str;
}

/// max(0, x).
pub struct Relu;
/// GELU, approximation tanh de GPT-2 : 0,5 x (1 + tanh(√(2/π) (x + 0,044715 x³))).
pub struct GeluTanh;
/// SiLU (ou swish) : x · σ(x).
pub struct Silu;

impl Activation for Relu {
    fn apply(&self, x: f32) -> f32 {
        x.max(0.0)
    }
    fn name(&self) -> &'static str {
        "relu"
    }
}

impl Activation for GeluTanh {
    fn apply(&self, x: f32) -> f32 {
        let c = (2.0 / std::f32::consts::PI).sqrt();
        0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
    }
    fn name(&self) -> &'static str {
        "gelu"
    }
}

impl Activation for Silu {
    fn apply(&self, x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }
    fn name(&self) -> &'static str {
        "silu"
    }
}

/// Applique une activation à chaque élément. `?Sized` : accepte aussi `dyn Activation`.
pub fn apply_all<A: Activation + ?Sized>(act: &A, xs: &[f32]) -> Vec<f32> {
    xs.iter().map(|&x| act.apply(x)).collect()
}

/// "relu", "gelu" ou "silu" -> l'activation, choisie à l'exécution ; `None` sinon.
pub fn activation_by_name(name: &str) -> Option<Box<dyn Activation>> {
    match name {
        "relu" => Some(Box::new(Relu)),
        "gelu" => Some(Box::new(GeluTanh)),
        "silu" => Some(Box::new(Silu)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// 4. Erreurs : Result plutôt que panique
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum NumError {
    /// Entrée vide.
    Empty,
    /// Deux tranches de tailles différentes.
    LengthMismatch { left: usize, right: usize },
    /// Indice de classe hors du vocabulaire.
    TargetOutOfRange { target: usize, size: usize },
    /// Élément `index` (à partir de 0) illisible comme nombre.
    Parse { index: usize, text: String },
}

impl fmt::Display for NumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NumError::Empty => write!(f, "entrée vide"),
            NumError::LengthMismatch { left, right } => {
                write!(f, "tailles différentes : {left} et {right}")
            }
            NumError::TargetOutOfRange { target, size } => {
                write!(f, "classe {target} hors du vocabulaire de {size}")
            }
            NumError::Parse { index, text } => {
                write!(f, "élément {index} illisible : « {text} »")
            }
        }
    }
}

impl std::error::Error for NumError {}

/// Produit scalaire ; erreur si une tranche est vide ou si les tailles diffèrent.
pub fn dot(a: &[f32], b: &[f32]) -> Result<f32, NumError> {
    if a.len() != b.len() {
        return Err(NumError::LengthMismatch {
            left: a.len(),
            right: b.len(),
        });
    }
    if a.is_empty() {
        return Err(NumError::Empty);
    }
    Ok(a.iter().zip(b).map(|(x, y)| x * y).sum())
}

/// Somme composante par composante ; erreur si les tailles diffèrent.
pub fn add(a: &[f32], b: &[f32]) -> Result<Vec<f32>, NumError> {
    if a.len() != b.len() {
        return Err(NumError::LengthMismatch {
            left: a.len(),
            right: b.len(),
        });
    }
    Ok(a.iter().zip(b).map(|(x, y)| x + y).collect())
}

/// Entropie croisée d'un jeton : log Σ exp(logits) − logits[target], calculée de façon stable.
pub fn cross_entropy(logits: &[f32], target: usize) -> Result<f32, NumError> {
    if logits.is_empty() {
        return Err(NumError::Empty);
    }
    if target >= logits.len() {
        return Err(NumError::TargetOutOfRange {
            target,
            size: logits.len(),
        });
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    // ln Σ exp(x − max) − (x_cible − max) : ne jamais repasser par max + ln Σ, qui vaut ~1000 pour
    // des logits de 1000, là où un float32 ne garde que 6e-5 près (ERR-0036)
    Ok(sum.ln() - (logits[target] - max))
}

/// Lit « 1.5, -2, 3e-1 » (virgules, espaces tolérés) ; texte vide -> `Empty`.
pub fn parse_vector(text: &str) -> Result<Vec<f32>, NumError> {
    if text.trim().is_empty() {
        return Err(NumError::Empty);
    }
    text.split(',')
        .enumerate()
        .map(|(index, item)| {
            let item = item.trim();
            item.parse::<f32>().map_err(|_| NumError::Parse {
                index,
                text: item.to_string(),
            })
        })
        .collect()
}
