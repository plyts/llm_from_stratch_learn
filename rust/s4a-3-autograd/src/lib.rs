//! S4a-3 : autograd fait main (squelette : chaque fonction vaut `todo!()`).

use s4a2::{Tensor, TensorError};
use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

/// Ce qui peut mal tourner pendant un calcul différentiable.
#[derive(Debug, Clone, PartialEq)]
pub enum AutogradError {
    /// Une erreur du tenseur (S4a-2), remontée par `?`.
    Tensor(TensorError),
    /// `backward` part d'un scalaire (un seul élément).
    NotScalar(Vec<usize>),
    /// L'entropie croisée attend des logits [N, C].
    NotMatrix(Vec<usize>),
    TargetCount {
        expected: usize,
        got: usize,
    },
    TargetOutOfRange {
        index: usize,
        target: usize,
        classes: usize,
    },
}

impl From<TensorError> for AutogradError {
    fn from(_e: TensorError) -> Self {
        todo!()
    }
}

impl fmt::Display for AutogradError {
    fn fmt(&self, _f: &mut fmt::Formatter<'_>) -> fmt::Result {
        todo!()
    }
}

impl std::error::Error for AutogradError {}

// ------------------------------------------------------------------ scalaire

/// Un nombre dans un graphe de calcul. Cloner un `Value` copie un pointeur, pas le nœud.
#[derive(Clone)]
pub struct Value(Rc<RefCell<Scalaire>>);

#[allow(dead_code)] // squelette : champs lus par le code que tu écriras
struct Scalaire {
    data: f32,
    grad: f32,
    /// (parent, dérivée locale ∂sortie/∂parent), calculée au moment du calcul avant.
    parents: Vec<(Value, f32)>,
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = self.0.borrow();
        write!(f, "Value(data={}, grad={})", n.data, n.grad)
    }
}

impl Value {
    /// Une feuille : un nombre qui n'est le résultat d'aucun calcul.
    pub fn new(_data: f32) -> Value {
        todo!()
    }
    pub fn data(&self) -> f32 {
        todo!()
    }
    /// Le gradient accumulé d'une feuille (0 pour un nœud intérieur).
    pub fn grad(&self) -> f32 {
        todo!()
    }
    pub fn is_leaf(&self) -> bool {
        todo!()
    }
    pub fn zero_grad(&self) {
        todo!()
    }
    pub fn add(&self, _other: &Value) -> Value {
        todo!()
    }
    pub fn sub(&self, _other: &Value) -> Value {
        todo!()
    }
    pub fn mul(&self, _other: &Value) -> Value {
        todo!()
    }
    pub fn div(&self, _other: &Value) -> Value {
        todo!()
    }
    pub fn neg(&self) -> Value {
        todo!()
    }
    pub fn powf(&self, _p: f32) -> Value {
        todo!()
    }
    pub fn exp(&self) -> Value {
        todo!()
    }
    pub fn ln(&self) -> Value {
        todo!()
    }
    pub fn tanh(&self) -> Value {
        todo!()
    }
    pub fn relu(&self) -> Value {
        todo!()
    }
    /// Gradient de `self` par rapport à chaque feuille, ajouté à son gradient.
    pub fn backward(&self) {
        todo!()
    }
}

impl std::ops::Add for &Value {
    type Output = Value;
    fn add(self, _other: &Value) -> Value {
        todo!()
    }
}

impl std::ops::Sub for &Value {
    type Output = Value;
    fn sub(self, _other: &Value) -> Value {
        todo!()
    }
}

impl std::ops::Mul for &Value {
    type Output = Value;
    fn mul(self, _other: &Value) -> Value {
        todo!()
    }
}

impl std::ops::Div for &Value {
    type Output = Value;
    fn div(self, _other: &Value) -> Value {
        todo!()
    }
}

impl std::ops::Neg for &Value {
    type Output = Value;
    fn neg(self) -> Value {
        todo!()
    }
}

// ------------------------------------------------------------------ tenseurs

/// Un tenseur dans un graphe de calcul.
#[derive(Clone)]
pub struct Var(Rc<RefCell<Noeud>>);

#[allow(dead_code)] // squelette : champs lus par le code que tu écriras
struct Noeud {
    value: Tensor,
    grad: Option<Tensor>,
    op: Op,
}

/// L'opération qui a produit un nœud, et ce qu'il faut pour remonter le gradient.
#[allow(dead_code)]
enum Op {
    Leaf,
    Add(Var, Var),
    Sub(Var, Var),
    Mul(Var, Var),
    Scale(Var, f32),
    MatMul(Var, Var),
    Relu(Var),
    Tanh(Var),
    Exp(Var),
    SumAll(Var),
    MeanAll(Var),
    Transpose(Var, usize, usize),
    Reshape(Var),
    LogSoftmax(Var),
    CrossEntropy(Var, Vec<usize>),
}

impl fmt::Debug for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Var(forme={:?})", self.0.borrow().value.shape())
    }
}

/// Somme `grad` sur les dimensions qui ont été diffusées pour passer de `shape` à sa forme.
pub fn unbroadcast(_grad: &Tensor, _shape: &[usize]) -> Result<Tensor, TensorError> {
    todo!()
}

/// Un pas de descente de gradient : valeur −= lr × gradient, pour chaque paramètre qui en a un.
pub fn sgd_step(_params: &[Var], _lr: f32) -> Result<(), AutogradError> {
    todo!()
}

impl Var {
    pub fn new(_value: Tensor) -> Var {
        todo!()
    }
    pub fn value(&self) -> Tensor {
        todo!()
    }
    /// Le gradient accumulé d'une feuille (`None` pour un nœud intérieur ou avant backward).
    pub fn grad(&self) -> Option<Tensor> {
        todo!()
    }
    pub fn is_leaf(&self) -> bool {
        todo!()
    }
    pub fn zero_grad(&self) {
        todo!()
    }
    pub fn add(&self, _other: &Var) -> Result<Var, AutogradError> {
        todo!()
    }
    pub fn sub(&self, _other: &Var) -> Result<Var, AutogradError> {
        todo!()
    }
    pub fn mul(&self, _other: &Var) -> Result<Var, AutogradError> {
        todo!()
    }
    pub fn scale(&self, _k: f32) -> Var {
        todo!()
    }
    pub fn matmul(&self, _other: &Var) -> Result<Var, AutogradError> {
        todo!()
    }
    pub fn relu(&self) -> Var {
        todo!()
    }
    pub fn tanh(&self) -> Var {
        todo!()
    }
    pub fn exp(&self) -> Var {
        todo!()
    }
    pub fn sum_all(&self) -> Var {
        todo!()
    }
    pub fn mean_all(&self) -> Var {
        todo!()
    }
    pub fn transpose(&self, _d0: usize, _d1: usize) -> Result<Var, AutogradError> {
        todo!()
    }
    pub fn reshape(&self, _shape: &[usize]) -> Result<Var, AutogradError> {
        todo!()
    }
    /// log_softmax sur la dernière dimension.
    pub fn log_softmax(&self) -> Result<Var, AutogradError> {
        todo!()
    }
    /// Entropie croisée moyenne de logits [N, C] contre N cibles.
    pub fn cross_entropy(&self, _targets: &[usize]) -> Result<Var, AutogradError> {
        todo!()
    }
    /// Gradient de `self` (un scalaire) par rapport à chaque feuille, ajouté à son gradient.
    pub fn backward(&self) -> Result<(), AutogradError> {
        todo!()
    }
}
