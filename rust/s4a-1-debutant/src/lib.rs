//! S4a-1 Rust pour débutant : propriété, emprunts, traits, gestion d'erreurs et tests, appliqués
//! aux petits calculs numériques d'un LLM (softmax, RMSNorm, activations, entropie croisée).
//!
//! Squelette : chaque fonction vaut `todo!()`. La suite de référence (`tests/`) doit échouer test
//! par test, puis passer entièrement.

use std::fmt;

// ---------------------------------------------------------------------------------------------
// 1. Emprunts : lire une tranche (&[f32]) sans la posséder, la modifier sur place (&mut [f32])
// ---------------------------------------------------------------------------------------------

/// Moyenne d'une tranche ; `None` si elle est vide.
pub fn mean(xs: &[f32]) -> Option<f32> {
    let _ = xs;
    todo!()
}

/// Indice du plus grand élément (le premier en cas d'égalité) ; `None` si la tranche est vide.
pub fn argmax(xs: &[f32]) -> Option<usize> {
    let _ = xs;
    todo!()
}

/// Softmax stable : on retire le maximum avant l'exponentielle. L'entrée n'est qu'empruntée.
pub fn softmax(xs: &[f32]) -> Vec<f32> {
    let _ = xs;
    todo!()
}

/// RMSNorm sans gain, sur place : x / sqrt(moyenne(x²) + eps).
pub fn rms_norm_in_place(xs: &mut [f32], eps: f32) {
    let _ = (xs, eps);
    todo!()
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
        todo!()
    }

    pub fn is_empty(&self) -> bool {
        todo!()
    }

    /// Norme euclidienne.
    pub fn norm(&self) -> f32 {
        todo!()
    }

    /// Multiplie chaque composante par `a` (emprunt mutable).
    pub fn scale(&mut self, a: f32) {
        let _ = a;
        todo!()
    }

    pub fn as_slice(&self) -> &[f32] {
        todo!()
    }

    /// Rend le `Vec` intérieur : consomme le vecteur.
    pub fn into_vec(self) -> Vec<f32> {
        todo!()
    }
}

impl From<Vec<f32>> for Vector {
    fn from(data: Vec<f32>) -> Self {
        let _ = data;
        todo!()
    }
}

/// Affichage à deux décimales : `[1.00, -2.50]`.
impl fmt::Display for Vector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let _ = f;
        todo!()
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
        let _ = x;
        todo!()
    }
    fn name(&self) -> &'static str {
        todo!()
    }
}

impl Activation for GeluTanh {
    fn apply(&self, x: f32) -> f32 {
        let _ = x;
        todo!()
    }
    fn name(&self) -> &'static str {
        todo!()
    }
}

impl Activation for Silu {
    fn apply(&self, x: f32) -> f32 {
        let _ = x;
        todo!()
    }
    fn name(&self) -> &'static str {
        todo!()
    }
}

/// Applique une activation à chaque élément. `?Sized` : accepte aussi `dyn Activation`.
pub fn apply_all<A: Activation + ?Sized>(act: &A, xs: &[f32]) -> Vec<f32> {
    let _ = (act, xs);
    todo!()
}

/// "relu", "gelu" ou "silu" -> l'activation, choisie à l'exécution ; `None` sinon.
pub fn activation_by_name(name: &str) -> Option<Box<dyn Activation>> {
    let _ = name;
    todo!()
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
        let _ = f;
        todo!()
    }
}

impl std::error::Error for NumError {}

/// Produit scalaire ; erreur si une tranche est vide ou si les tailles diffèrent.
pub fn dot(a: &[f32], b: &[f32]) -> Result<f32, NumError> {
    let _ = (a, b);
    todo!()
}

/// Somme composante par composante ; erreur si les tailles diffèrent.
pub fn add(a: &[f32], b: &[f32]) -> Result<Vec<f32>, NumError> {
    let _ = (a, b);
    todo!()
}

/// Entropie croisée d'un jeton : log Σ exp(logits) − logits[target], calculée de façon stable.
pub fn cross_entropy(logits: &[f32], target: usize) -> Result<f32, NumError> {
    let _ = (logits, target);
    todo!()
}

/// Lit « 1.5, -2, 3e-1 » (virgules, espaces tolérés) ; texte vide -> `Empty`.
pub fn parse_vector(text: &str) -> Result<Vec<f32>, NumError> {
    let _ = text;
    todo!()
}
