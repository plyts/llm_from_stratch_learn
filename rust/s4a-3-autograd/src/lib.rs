//! S4a-3 : autograd fait main.
//!
//! Deux moteurs, la même idée. Le calcul avant construit un graphe : chaque nœud garde sa valeur et
//! l'opération qui l'a produit. `backward` parcourt ce graphe à l'envers, dans l'ordre topologique,
//! et applique la règle de dérivation en chaîne. Comme PyTorch, seules les feuilles (les nœuds créés
//! par `new`) gardent leur gradient, et un second `backward` l'ajoute au premier.
//!
//! - `Value` : un nombre par nœud ; chaque nœud connaît ses parents et ses dérivées locales.
//! - `Var` : un tenseur `s4a2::Tensor` par nœud ; chaque opération sait remonter un gradient
//!   (produit vecteur-jacobienne), y compris à travers la diffusion et le produit par lots.

use s4a2::{Tensor, TensorError};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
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
    fn from(e: TensorError) -> Self {
        AutogradError::Tensor(e)
    }
}

impl fmt::Display for AutogradError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AutogradError::Tensor(e) => write!(f, "{e}"),
            AutogradError::NotScalar(s) => {
                write!(
                    f,
                    "backward demande un scalaire, pas un tenseur de forme {s:?}"
                )
            }
            AutogradError::NotMatrix(s) => {
                write!(
                    f,
                    "entropie croisée : logits de forme {s:?}, il faut [N, C]"
                )
            }
            AutogradError::TargetCount { expected, got } => {
                write!(f, "{got} cibles pour {expected} lignes de logits")
            }
            AutogradError::TargetOutOfRange {
                index,
                target,
                classes,
            } => {
                write!(
                    f,
                    "cible {target} (ligne {index}) hors des {classes} classes"
                )
            }
        }
    }
}

impl std::error::Error for AutogradError {}

/// Ordre topologique des nœuds atteints depuis `racine` : chaque nœud après tous ses parents.
/// Parcours en profondeur avec une pile explicite (pas de récursion : un graphe profond ne fait
/// pas déborder la pile d'appels). Un nœud partagé n'apparaît qu'une fois.
fn ordre_topologique<N: Clone>(
    racine: &N,
    id: impl Fn(&N) -> usize,
    parents: impl Fn(&N) -> Vec<N>,
) -> Vec<N> {
    let mut ordre = Vec::new();
    let mut vus = HashSet::new();
    let mut pile = vec![(racine.clone(), false)];
    while let Some((n, parents_faits)) = pile.pop() {
        if parents_faits {
            ordre.push(n);
            continue;
        }
        if !vus.insert(id(&n)) {
            continue;
        }
        pile.push((n.clone(), true));
        for p in parents(&n) {
            if !vus.contains(&id(&p)) {
                pile.push((p, false));
            }
        }
    }
    ordre
}

// ------------------------------------------------------------------ scalaire

/// Un nombre dans un graphe de calcul. Cloner un `Value` copie un pointeur, pas le nœud.
#[derive(Clone)]
pub struct Value(Rc<RefCell<Scalaire>>);

struct Scalaire {
    data: f32,
    grad: f32,
    /// (parent, dérivée locale ∂sortie/∂parent), calculée au moment du calcul avant.
    parents: Vec<(Value, f32)>,
}

/// Libérer un nœud libère ses parents dont il tenait la dernière référence, qui libèrent les
/// leurs... : le `Drop` automatique est récursif et déborde la pile sur une longue chaîne. On
/// détache donc les parents à la main, avec une pile explicite.
impl Drop for Scalaire {
    fn drop(&mut self) {
        let mut pile: Vec<Value> = self.parents.drain(..).map(|(p, _)| p).collect();
        while let Some(v) = pile.pop() {
            // dernière référence : on récupère le nœud et on détache ses parents avant qu'il meure
            if let Ok(cellule) = Rc::try_unwrap(v.0) {
                pile.extend(cellule.into_inner().parents.drain(..).map(|(p, _)| p));
            }
        }
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = self.0.borrow();
        write!(f, "Value(data={}, grad={})", n.data, n.grad)
    }
}

impl Value {
    fn noeud(data: f32, parents: Vec<(Value, f32)>) -> Value {
        Value(Rc::new(RefCell::new(Scalaire {
            data,
            grad: 0.0,
            parents,
        })))
    }

    fn id(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }

    /// Une feuille : un nombre qui n'est le résultat d'aucun calcul.
    pub fn new(data: f32) -> Value {
        Value::noeud(data, Vec::new())
    }
    pub fn data(&self) -> f32 {
        self.0.borrow().data
    }
    /// Le gradient accumulé d'une feuille (0 pour un nœud intérieur).
    pub fn grad(&self) -> f32 {
        self.0.borrow().grad
    }
    pub fn is_leaf(&self) -> bool {
        self.0.borrow().parents.is_empty()
    }
    pub fn zero_grad(&self) {
        self.0.borrow_mut().grad = 0.0;
    }
    pub fn add(&self, other: &Value) -> Value {
        Value::noeud(
            self.data() + other.data(),
            vec![(self.clone(), 1.0), (other.clone(), 1.0)],
        )
    }
    pub fn sub(&self, other: &Value) -> Value {
        Value::noeud(
            self.data() - other.data(),
            vec![(self.clone(), 1.0), (other.clone(), -1.0)],
        )
    }
    pub fn mul(&self, other: &Value) -> Value {
        let (a, b) = (self.data(), other.data());
        Value::noeud(a * b, vec![(self.clone(), b), (other.clone(), a)])
    }
    pub fn div(&self, other: &Value) -> Value {
        let (a, b) = (self.data(), other.data());
        Value::noeud(
            a / b,
            vec![(self.clone(), 1.0 / b), (other.clone(), -a / (b * b))],
        )
    }
    pub fn neg(&self) -> Value {
        Value::noeud(-self.data(), vec![(self.clone(), -1.0)])
    }
    pub fn powf(&self, p: f32) -> Value {
        let a = self.data();
        Value::noeud(a.powf(p), vec![(self.clone(), p * a.powf(p - 1.0))])
    }
    pub fn exp(&self) -> Value {
        let e = self.data().exp();
        Value::noeud(e, vec![(self.clone(), e)])
    }
    pub fn ln(&self) -> Value {
        let a = self.data();
        Value::noeud(a.ln(), vec![(self.clone(), 1.0 / a)])
    }
    pub fn tanh(&self) -> Value {
        let t = self.data().tanh();
        Value::noeud(t, vec![(self.clone(), 1.0 - t * t)])
    }
    pub fn relu(&self) -> Value {
        let a = self.data();
        // dérivée 0 en 0, comme PyTorch
        let d = if a > 0.0 { 1.0 } else { 0.0 };
        Value::noeud(a.max(0.0), vec![(self.clone(), d)])
    }

    /// Gradient de `self` par rapport à chaque feuille, ajouté à son gradient.
    pub fn backward(&self) {
        let ordre = ordre_topologique(self, Value::id, |v| {
            v.0.borrow()
                .parents
                .iter()
                .map(|(p, _)| p.clone())
                .collect()
        });
        // gradients des nœuds intérieurs : de passage, gardés ici et pas dans le graphe
        let mut grads: HashMap<usize, f32> = HashMap::from([(self.id(), 1.0)]);
        for n in ordre.iter().rev() {
            let Some(&g) = grads.get(&n.id()) else {
                continue;
            };
            if n.is_leaf() {
                n.0.borrow_mut().grad += g;
                continue;
            }
            for (p, d) in &n.0.borrow().parents {
                *grads.entry(p.id()).or_insert(0.0) += g * d;
            }
        }
    }
}

impl std::ops::Add for &Value {
    type Output = Value;
    fn add(self, other: &Value) -> Value {
        Value::add(self, other)
    }
}

impl std::ops::Sub for &Value {
    type Output = Value;
    fn sub(self, other: &Value) -> Value {
        Value::sub(self, other)
    }
}

impl std::ops::Mul for &Value {
    type Output = Value;
    fn mul(self, other: &Value) -> Value {
        Value::mul(self, other)
    }
}

impl std::ops::Div for &Value {
    type Output = Value;
    fn div(self, other: &Value) -> Value {
        Value::div(self, other)
    }
}

impl std::ops::Neg for &Value {
    type Output = Value;
    fn neg(self) -> Value {
        Value::neg(self)
    }
}

// ------------------------------------------------------------------ tenseurs

/// Un tenseur dans un graphe de calcul.
#[derive(Clone)]
pub struct Var(Rc<RefCell<Noeud>>);

struct Noeud {
    value: Tensor,
    grad: Option<Tensor>,
    op: Op,
}

/// L'opération qui a produit un nœud, et ce qu'il faut pour remonter le gradient.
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

impl Op {
    fn parents(&self) -> Vec<Var> {
        match self {
            Op::Leaf => vec![],
            Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::MatMul(a, b) => {
                vec![a.clone(), b.clone()]
            }
            Op::Scale(a, _)
            | Op::Relu(a)
            | Op::Tanh(a)
            | Op::Exp(a)
            | Op::SumAll(a)
            | Op::MeanAll(a)
            | Op::Transpose(a, _, _)
            | Op::Reshape(a)
            | Op::LogSoftmax(a)
            | Op::CrossEntropy(a, _) => vec![a.clone()],
        }
    }
}

impl Op {
    /// Les parents, en consommant l'opération (sans cloner les `Rc`).
    fn into_parents(self) -> Vec<Var> {
        match self {
            Op::Leaf => vec![],
            Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::MatMul(a, b) => vec![a, b],
            Op::Scale(a, _)
            | Op::Relu(a)
            | Op::Tanh(a)
            | Op::Exp(a)
            | Op::SumAll(a)
            | Op::MeanAll(a)
            | Op::Transpose(a, _, _)
            | Op::Reshape(a)
            | Op::LogSoftmax(a)
            | Op::CrossEntropy(a, _) => vec![a],
        }
    }
}

/// Même libération sans récursion que pour `Scalaire`.
impl Drop for Noeud {
    fn drop(&mut self) {
        let mut pile = std::mem::replace(&mut self.op, Op::Leaf).into_parents();
        while let Some(v) = pile.pop() {
            if let Ok(cellule) = Rc::try_unwrap(v.0) {
                let mut noeud = cellule.into_inner();
                pile.extend(std::mem::replace(&mut noeud.op, Op::Leaf).into_parents());
            }
        }
    }
}

impl fmt::Debug for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Var(forme={:?})", self.0.borrow().value.shape())
    }
}

/// Somme `grad` sur les dimensions qui ont été diffusées pour passer de `shape` à sa forme :
/// les dimensions ajoutées à gauche, puis celles de taille 1 dans `shape`.
pub fn unbroadcast(grad: &Tensor, shape: &[usize]) -> Result<Tensor, TensorError> {
    let refus = || TensorError::Broadcast {
        left: grad.shape().to_vec(),
        right: shape.to_vec(),
    };
    if grad.ndim() < shape.len() {
        return Err(refus());
    }
    let mut g = grad.clone();
    while g.ndim() > shape.len() {
        g = g.sum_dim(0, false)?;
    }
    for (k, &d) in shape.iter().enumerate() {
        if g.shape()[k] == d {
            continue;
        }
        if d != 1 {
            return Err(refus());
        }
        g = g.sum_dim(k, true)?;
    }
    Ok(g)
}

/// Un pas de descente de gradient : valeur −= lr × gradient, pour chaque paramètre qui en a un.
/// Les gradients restent : `zero_grad` avant le pas suivant, comme avec PyTorch.
pub fn sgd_step(params: &[Var], lr: f32) -> Result<(), AutogradError> {
    for p in params {
        let nouvelle = {
            let n = p.0.borrow();
            match &n.grad {
                Some(g) => n.value.sub(&g.map(|x| x * lr))?,
                None => continue,
            }
        };
        p.0.borrow_mut().value = nouvelle;
    }
    Ok(())
}

/// log_softmax sur la dernière dimension : x − max − ln Σ exp(x − max).
fn log_softmax_valeur(x: &Tensor) -> Result<Tensor, TensorError> {
    let d = x
        .ndim()
        .checked_sub(1)
        .ok_or(TensorError::DimOutOfRange { dim: 0, ndim: 0 })?;
    let decale = x.sub(&x.max_dim(d, true)?)?;
    let lse = decale.map(f32::exp).sum_dim(d, true)?.map(f32::ln);
    decale.sub(&lse)
}

impl Var {
    fn noeud(value: Tensor, op: Op) -> Var {
        Var(Rc::new(RefCell::new(Noeud {
            value,
            grad: None,
            op,
        })))
    }

    fn id(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }

    pub fn new(value: Tensor) -> Var {
        Var::noeud(value, Op::Leaf)
    }
    pub fn value(&self) -> Tensor {
        self.0.borrow().value.clone()
    }
    /// Le gradient accumulé d'une feuille (`None` pour un nœud intérieur ou avant backward).
    pub fn grad(&self) -> Option<Tensor> {
        self.0.borrow().grad.clone()
    }
    pub fn is_leaf(&self) -> bool {
        matches!(self.0.borrow().op, Op::Leaf)
    }
    pub fn zero_grad(&self) {
        self.0.borrow_mut().grad = None;
    }
    pub fn add(&self, other: &Var) -> Result<Var, AutogradError> {
        let v = self.value().add(&other.value())?;
        Ok(Var::noeud(v, Op::Add(self.clone(), other.clone())))
    }
    pub fn sub(&self, other: &Var) -> Result<Var, AutogradError> {
        let v = self.value().sub(&other.value())?;
        Ok(Var::noeud(v, Op::Sub(self.clone(), other.clone())))
    }
    pub fn mul(&self, other: &Var) -> Result<Var, AutogradError> {
        let v = self.value().mul(&other.value())?;
        Ok(Var::noeud(v, Op::Mul(self.clone(), other.clone())))
    }
    pub fn scale(&self, k: f32) -> Var {
        Var::noeud(self.value().map(|x| x * k), Op::Scale(self.clone(), k))
    }
    pub fn matmul(&self, other: &Var) -> Result<Var, AutogradError> {
        let v = self.value().matmul(&other.value())?;
        Ok(Var::noeud(v, Op::MatMul(self.clone(), other.clone())))
    }
    pub fn relu(&self) -> Var {
        Var::noeud(self.value().map(|x| x.max(0.0)), Op::Relu(self.clone()))
    }
    pub fn tanh(&self) -> Var {
        Var::noeud(self.value().map(f32::tanh), Op::Tanh(self.clone()))
    }
    pub fn exp(&self) -> Var {
        Var::noeud(self.value().map(f32::exp), Op::Exp(self.clone()))
    }
    pub fn sum_all(&self) -> Var {
        Var::noeud(
            Tensor::scalar(self.value().sum_all()),
            Op::SumAll(self.clone()),
        )
    }
    pub fn mean_all(&self) -> Var {
        let v = self.value();
        let m = v.sum_all() / v.numel() as f32;
        Var::noeud(Tensor::scalar(m), Op::MeanAll(self.clone()))
    }
    pub fn transpose(&self, d0: usize, d1: usize) -> Result<Var, AutogradError> {
        let v = self.value().transpose(d0, d1)?;
        Ok(Var::noeud(v, Op::Transpose(self.clone(), d0, d1)))
    }
    pub fn reshape(&self, shape: &[usize]) -> Result<Var, AutogradError> {
        let v = self.value().reshape(shape)?;
        Ok(Var::noeud(v, Op::Reshape(self.clone())))
    }
    /// log_softmax sur la dernière dimension.
    pub fn log_softmax(&self) -> Result<Var, AutogradError> {
        let v = log_softmax_valeur(&self.value())?;
        Ok(Var::noeud(v, Op::LogSoftmax(self.clone())))
    }
    /// Entropie croisée moyenne de logits [N, C] contre N cibles : −(1/N) Σᵢ log_softmax[i, cᵢ].
    pub fn cross_entropy(&self, targets: &[usize]) -> Result<Var, AutogradError> {
        let x = self.value();
        if x.ndim() != 2 {
            return Err(AutogradError::NotMatrix(x.shape().to_vec()));
        }
        let (n, c) = (x.shape()[0], x.shape()[1]);
        if targets.len() != n {
            return Err(AutogradError::TargetCount {
                expected: n,
                got: targets.len(),
            });
        }
        if let Some((index, &target)) = targets.iter().enumerate().find(|&(_, &t)| t >= c) {
            return Err(AutogradError::TargetOutOfRange {
                index,
                target,
                classes: c,
            });
        }
        let ls = log_softmax_valeur(&x)?;
        let total: f32 = targets
            .iter()
            .enumerate()
            .map(|(i, &t)| ls.get(&[i, t]))
            .sum::<Result<f32, TensorError>>()?;
        let perte = Tensor::scalar(-total / n as f32);
        Ok(Var::noeud(
            perte,
            Op::CrossEntropy(self.clone(), targets.to_vec()),
        ))
    }

    /// Gradient de `self` (un scalaire) par rapport à chaque feuille, ajouté à son gradient.
    pub fn backward(&self) -> Result<(), AutogradError> {
        let forme = self.value().shape().to_vec();
        if self.value().numel() != 1 {
            return Err(AutogradError::NotScalar(forme));
        }
        let ordre = ordre_topologique(self, Var::id, |v| v.0.borrow().op.parents());
        let mut grads: HashMap<usize, Tensor> =
            HashMap::from([(self.id(), Tensor::from_vec(vec![1.0], &forme)?)]);
        for n in ordre.iter().rev() {
            let Some(g) = grads.remove(&n.id()) else {
                continue;
            };
            if n.is_leaf() {
                let mut noeud = n.0.borrow_mut();
                noeud.grad = Some(match noeud.grad.take() {
                    Some(ancien) => ancien.add(&g)?,
                    None => g,
                });
                continue;
            }
            let noeud = n.0.borrow();
            for (p, gp) in vjp(&noeud.op, &noeud.value, &g)? {
                let somme = match grads.remove(&p.id()) {
                    Some(deja) => deja.add(&gp)?,
                    None => gp,
                };
                grads.insert(p.id(), somme);
            }
        }
        Ok(())
    }
}

/// Produit vecteur-jacobienne : le gradient `g` de la sortie `y` de `op`, remonté à chaque parent.
fn vjp(op: &Op, y: &Tensor, g: &Tensor) -> Result<Vec<(Var, Tensor)>, TensorError> {
    let val = |v: &Var| v.value();
    Ok(match op {
        Op::Leaf => vec![],
        Op::Add(a, b) => vec![
            (a.clone(), unbroadcast(g, val(a).shape())?),
            (b.clone(), unbroadcast(g, val(b).shape())?),
        ],
        Op::Sub(a, b) => vec![
            (a.clone(), unbroadcast(g, val(a).shape())?),
            (b.clone(), unbroadcast(&g.map(|x| -x), val(b).shape())?),
        ],
        Op::Mul(a, b) => vec![
            (a.clone(), unbroadcast(&g.mul(&val(b))?, val(a).shape())?),
            (b.clone(), unbroadcast(&g.mul(&val(a))?, val(b).shape())?),
        ],
        Op::Scale(a, k) => vec![(a.clone(), g.map(|x| x * k))],
        Op::MatMul(a, b) => {
            // C = A B : dA = dC Bᵀ, dB = Aᵀ dC, puis somme sur les lots diffusés
            let (va, vb) = (val(a), val(b));
            let bt = vb.transpose(vb.ndim() - 2, vb.ndim() - 1)?;
            let at = va.transpose(va.ndim() - 2, va.ndim() - 1)?;
            vec![
                (a.clone(), unbroadcast(&g.matmul(&bt)?, va.shape())?),
                (b.clone(), unbroadcast(&at.matmul(g)?, vb.shape())?),
            ]
        }
        Op::Relu(a) => {
            let ga = g.zip_with(&val(a), |g, x| if x > 0.0 { g } else { 0.0 })?;
            vec![(a.clone(), ga)]
        }
        Op::Tanh(a) => vec![(a.clone(), g.zip_with(y, |g, t| g * (1.0 - t * t))?)],
        Op::Exp(a) => vec![(a.clone(), g.mul(y)?)],
        Op::SumAll(a) => vec![(a.clone(), g.expand(val(a).shape())?)],
        Op::MeanAll(a) => {
            let va = val(a);
            let n = va.numel() as f32;
            vec![(a.clone(), g.map(|x| x / n).expand(va.shape())?)]
        }
        Op::Transpose(a, d0, d1) => vec![(a.clone(), g.transpose(*d0, *d1)?)],
        Op::Reshape(a) => vec![(a.clone(), g.reshape(val(a).shape())?)],
        Op::LogSoftmax(a) => {
            // dx = g − softmax · Σ g (sur la dernière dimension)
            let d = y.ndim() - 1;
            let somme = g.sum_dim(d, true)?;
            vec![(a.clone(), g.sub(&y.map(f32::exp).mul(&somme)?)?)]
        }
        Op::CrossEntropy(a, cibles) => {
            // d perte / d logits = (softmax − un-chaud) / N, fois le gradient reçu
            let x = val(a);
            let (n, c) = (x.shape()[0], x.shape()[1]);
            let mut p = log_softmax_valeur(&x)?.map(f32::exp).to_vec();
            for (i, &t) in cibles.iter().enumerate() {
                p[i * c + t] -= 1.0;
            }
            let echelle = g.to_vec()[0] / n as f32;
            let ga = Tensor::from_vec(p.into_iter().map(|v| v * echelle).collect(), &[n, c])?;
            vec![(a.clone(), ga)]
        }
    })
}
