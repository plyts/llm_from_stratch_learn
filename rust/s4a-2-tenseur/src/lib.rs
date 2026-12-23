//! S4a-2 : un tenseur fait main.
//!
//! Un stockage plat partagé (`Rc<Vec<f32>>`), une forme, des strides et un décalage. Les vues
//! (transpose, permute, narrow, expand, view) ne copient rien : elles changent forme, strides et
//! décalage, et partagent le stockage. Les opérations (diffusion, réductions, produit matriciel)
//! rendent un tenseur neuf et contigu.

use std::fmt;
use std::rc::Rc;

/// Ce qui peut mal tourner sur un tenseur.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorError {
    /// Nombre de valeurs différent du nombre d'éléments de la forme.
    LengthMismatch {
        expected: usize,
        got: usize,
    },
    /// Nombre d'indices différent du rang.
    RankMismatch {
        expected: usize,
        got: usize,
    },
    IndexOutOfRange {
        dim: usize,
        index: usize,
        size: usize,
    },
    DimOutOfRange {
        dim: usize,
        ndim: usize,
    },
    InvalidPermutation(Vec<usize>),
    /// `view` demande un tenseur contigu (`reshape` copie si besoin).
    NotContiguous,
    NarrowOutOfRange {
        dim: usize,
        start: usize,
        len: usize,
        size: usize,
    },
    ExpandMismatch {
        from: Vec<usize>,
        to: Vec<usize>,
    },
    Broadcast {
        left: Vec<usize>,
        right: Vec<usize>,
    },
    Matmul {
        left: Vec<usize>,
        right: Vec<usize>,
    },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorError::LengthMismatch { expected, got } => {
                write!(f, "{got} valeurs pour une forme de {expected} éléments")
            }
            TensorError::RankMismatch { expected, got } => {
                write!(f, "{got} indices pour un tenseur de rang {expected}")
            }
            TensorError::IndexOutOfRange { dim, index, size } => {
                write!(
                    f,
                    "indice {index} hors de la dimension {dim} (taille {size})"
                )
            }
            TensorError::DimOutOfRange { dim, ndim } => {
                write!(f, "dimension {dim} hors d'un tenseur de rang {ndim}")
            }
            TensorError::InvalidPermutation(p) => write!(f, "permutation invalide : {p:?}"),
            TensorError::NotContiguous => {
                write!(
                    f,
                    "vue impossible : tenseur non contigu (reshape ou contiguous d'abord)"
                )
            }
            TensorError::NarrowOutOfRange {
                dim,
                start,
                len,
                size,
            } => write!(
                f,
                "tranche {start}..{} hors de la dimension {dim} (taille {size})",
                start + len
            ),
            TensorError::ExpandMismatch { from, to } => {
                write!(f, "expansion impossible : {from:?} vers {to:?}")
            }
            TensorError::Broadcast { left, right } => {
                write!(f, "formes {left:?} et {right:?} non diffusables")
            }
            TensorError::Matmul { left, right } => {
                write!(f, "produit matriciel impossible : {left:?} @ {right:?}")
            }
        }
    }
}

impl std::error::Error for TensorError {}

/// Un tenseur : un stockage plat partagé, une forme, des strides, un décalage.
///
/// L'élément d'indices (i₀, …, iₙ₋₁) est `storage[offset + Σ iₖ · strides[k]]`.
#[derive(Debug, Clone)]
pub struct Tensor {
    storage: Rc<Vec<f32>>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize,
}

/// Strides d'un tenseur rangé ligne par ligne : la dernière dimension a le pas 1. Comme PyTorch,
/// une dimension de taille 0 compte pour 1 dans le pas : [3, 0, 2] -> [2, 2, 1].
pub fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![0; shape.len()];
    let mut pas = 1;
    for k in (0..shape.len()).rev() {
        strides[k] = pas;
        pas *= shape[k].max(1);
    }
    strides
}

/// Forme commune de deux formes diffusées : alignées à droite, chaque paire de tailles est égale
/// ou contient un 1.
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>, TensorError> {
    let n = a.len().max(b.len());
    let mut out = vec![0; n];
    for k in 0..n {
        // k compte depuis la droite
        let da = if k < a.len() { a[a.len() - 1 - k] } else { 1 };
        let db = if k < b.len() { b[b.len() - 1 - k] } else { 1 };
        out[n - 1 - k] = match (da, db) {
            _ if da == db => da,
            (1, _) => db,
            (_, 1) => da,
            _ => {
                return Err(TensorError::Broadcast {
                    left: a.to_vec(),
                    right: b.to_vec(),
                });
            }
        };
    }
    Ok(out)
}

/// Appelle `f` sur chaque n-uplet d'indices de `shape`, dans l'ordre ligne par ligne.
fn pour_chaque_indice(shape: &[usize], mut f: impl FnMut(&[usize])) {
    if shape.contains(&0) {
        return;
    }
    let mut idx = vec![0; shape.len()];
    loop {
        f(&idx);
        // incrémenter comme un compteur kilométrique, la dernière dimension d'abord
        let mut k = shape.len();
        loop {
            if k == 0 {
                return;
            }
            k -= 1;
            idx[k] += 1;
            if idx[k] < shape[k] {
                break;
            }
            idx[k] = 0;
        }
    }
}

impl Tensor {
    fn neuf(data: Vec<f32>, shape: &[usize]) -> Tensor {
        Tensor {
            storage: Rc::new(data),
            shape: shape.to_vec(),
            strides: contiguous_strides(shape),
            offset: 0,
        }
    }

    /// Une vue du même stockage.
    fn vue(&self, shape: Vec<usize>, strides: Vec<usize>, offset: usize) -> Tensor {
        Tensor {
            storage: Rc::clone(&self.storage),
            shape,
            strides,
            offset,
        }
    }

    pub fn from_vec(data: Vec<f32>, shape: &[usize]) -> Result<Tensor, TensorError> {
        let expected: usize = shape.iter().product();
        if data.len() != expected {
            return Err(TensorError::LengthMismatch {
                expected,
                got: data.len(),
            });
        }
        Ok(Tensor::neuf(data, shape))
    }

    pub fn zeros(shape: &[usize]) -> Tensor {
        Tensor::neuf(vec![0.0; shape.iter().product()], shape)
    }

    /// Un tenseur de rang 0 (forme vide, un élément).
    pub fn scalar(value: f32) -> Tensor {
        Tensor::neuf(vec![value], &[])
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }
    pub fn offset(&self) -> usize {
        self.offset
    }
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Rangé ligne par ligne sans trou : les strides sont ceux de `contiguous_strides`
    /// (une dimension de taille 1 peut avoir n'importe quel pas, comme dans PyTorch).
    pub fn is_contiguous(&self) -> bool {
        if self.numel() == 0 {
            return true; // aucun élément : rien n'est mal rangé (comme PyTorch)
        }
        let attendu = contiguous_strides(&self.shape);
        self.shape
            .iter()
            .zip(self.strides.iter().zip(&attendu))
            .all(|(&d, (&s, &a))| d <= 1 || s == a)
    }

    pub fn shares_storage(&self, other: &Tensor) -> bool {
        Rc::ptr_eq(&self.storage, &other.storage)
    }

    fn position(&self, index: &[usize]) -> usize {
        self.offset
            + index
                .iter()
                .zip(&self.strides)
                .map(|(i, s)| i * s)
                .sum::<usize>()
    }

    pub fn get(&self, index: &[usize]) -> Result<f32, TensorError> {
        if index.len() != self.ndim() {
            return Err(TensorError::RankMismatch {
                expected: self.ndim(),
                got: index.len(),
            });
        }
        for (dim, (&i, &size)) in index.iter().zip(&self.shape).enumerate() {
            if i >= size {
                return Err(TensorError::IndexOutOfRange {
                    dim,
                    index: i,
                    size,
                });
            }
        }
        Ok(self.storage[self.position(index)])
    }

    /// Les éléments dans l'ordre ligne par ligne (la dernière dimension varie le plus vite).
    pub fn to_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.numel());
        pour_chaque_indice(&self.shape, |idx| {
            out.push(self.storage[self.position(idx)])
        });
        out
    }

    /// Le même tenseur rangé ligne par ligne : sans copie s'il l'est déjà.
    pub fn contiguous(&self) -> Tensor {
        if self.is_contiguous() {
            return self.clone(); // comme PyTorch : le décalage ne compte pas
        }
        Tensor::neuf(self.to_vec(), &self.shape)
    }

    fn verifier_dim(&self, dim: usize) -> Result<(), TensorError> {
        if dim >= self.ndim() {
            return Err(TensorError::DimOutOfRange {
                dim,
                ndim: self.ndim(),
            });
        }
        Ok(())
    }

    pub fn transpose(&self, d0: usize, d1: usize) -> Result<Tensor, TensorError> {
        self.verifier_dim(d0)?;
        self.verifier_dim(d1)?;
        let (mut shape, mut strides) = (self.shape.clone(), self.strides.clone());
        shape.swap(d0, d1);
        strides.swap(d0, d1);
        Ok(self.vue(shape, strides, self.offset))
    }

    pub fn permute(&self, order: &[usize]) -> Result<Tensor, TensorError> {
        let mut vu = vec![false; self.ndim()];
        let valide = order.len() == self.ndim()
            && order
                .iter()
                .all(|&d| d < vu.len() && !std::mem::replace(&mut vu[d], true));
        if !valide {
            return Err(TensorError::InvalidPermutation(order.to_vec()));
        }
        let shape = order.iter().map(|&d| self.shape[d]).collect();
        let strides = order.iter().map(|&d| self.strides[d]).collect();
        Ok(self.vue(shape, strides, self.offset))
    }

    /// Les éléments `start..start + len` de la dimension `dim`, sans copie.
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Tensor, TensorError> {
        self.verifier_dim(dim)?;
        let size = self.shape[dim];
        if start + len > size {
            return Err(TensorError::NarrowOutOfRange {
                dim,
                start,
                len,
                size,
            });
        }
        let mut shape = self.shape.clone();
        shape[dim] = len;
        let offset = self.offset + start * self.strides[dim];
        Ok(self.vue(shape, self.strides.clone(), offset))
    }

    fn verifier_taille(&self, shape: &[usize]) -> Result<(), TensorError> {
        let expected: usize = shape.iter().product();
        if expected != self.numel() {
            return Err(TensorError::LengthMismatch {
                expected,
                got: self.numel(),
            });
        }
        Ok(())
    }

    /// Nouvelle forme sans copie : seulement pour un tenseur contigu.
    pub fn view(&self, shape: &[usize]) -> Result<Tensor, TensorError> {
        self.verifier_taille(shape)?;
        if !self.is_contiguous() {
            return Err(TensorError::NotContiguous);
        }
        Ok(self.vue(shape.to_vec(), contiguous_strides(shape), self.offset))
    }

    /// Nouvelle forme : une vue si le tenseur est contigu, sinon une copie rangée.
    pub fn reshape(&self, shape: &[usize]) -> Result<Tensor, TensorError> {
        self.verifier_taille(shape)?;
        if self.is_contiguous() {
            return self.view(shape);
        }
        Ok(Tensor::neuf(self.to_vec(), shape))
    }

    /// Répète les dimensions de taille 1 (et ajoute des dimensions à gauche) avec un pas nul.
    pub fn expand(&self, shape: &[usize]) -> Result<Tensor, TensorError> {
        let refus = || TensorError::ExpandMismatch {
            from: self.shape.clone(),
            to: shape.to_vec(),
        };
        if shape.len() < self.ndim() {
            return Err(refus());
        }
        let decalage = shape.len() - self.ndim();
        let mut strides = vec![0; shape.len()];
        for (k, &cible) in shape.iter().enumerate() {
            if k < decalage {
                continue; // dimension ajoutée : pas nul
            }
            let (d, s) = (self.shape[k - decalage], self.strides[k - decalage]);
            strides[k] = match d {
                _ if d == cible => s,
                1 => 0,
                _ => return Err(refus()),
            };
        }
        Ok(self.vue(shape.to_vec(), strides, self.offset))
    }

    pub fn map(&self, f: impl Fn(f32) -> f32) -> Tensor {
        Tensor::neuf(self.to_vec().into_iter().map(f).collect(), &self.shape)
    }

    /// `f` élément par élément après diffusion des deux formes.
    pub fn zip_with(
        &self,
        other: &Tensor,
        f: impl Fn(f32, f32) -> f32,
    ) -> Result<Tensor, TensorError> {
        let shape = broadcast_shapes(&self.shape, &other.shape)?;
        let (a, b) = (self.expand(&shape)?, other.expand(&shape)?);
        let mut out = Vec::with_capacity(shape.iter().product());
        pour_chaque_indice(&shape, |idx| {
            out.push(f(a.storage[a.position(idx)], b.storage[b.position(idx)]))
        });
        Ok(Tensor::neuf(out, &shape))
    }

    pub fn add(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, |x, y| x + y)
    }
    pub fn sub(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, |x, y| x - y)
    }
    pub fn mul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, |x, y| x * y)
    }
    pub fn div(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.zip_with(other, |x, y| x / y)
    }

    /// Réduit la dimension `dim` avec `f` (valeur de départ `init`).
    fn reduire(
        &self,
        dim: usize,
        keepdim: bool,
        init: f32,
        f: impl Fn(f32, f32) -> f32,
    ) -> Result<Tensor, TensorError> {
        self.verifier_dim(dim)?;
        let mut garde = self.shape.clone();
        garde[dim] = 1;
        let mut out = vec![init; garde.iter().product()];
        let pas_sortie = contiguous_strides(&garde);
        pour_chaque_indice(&self.shape, |idx| {
            let j: usize = idx
                .iter()
                .zip(&pas_sortie)
                .enumerate()
                .map(|(k, (i, s))| if k == dim { 0 } else { i * s })
                .sum();
            out[j] = f(out[j], self.storage[self.position(idx)]);
        });
        if !keepdim {
            garde.remove(dim);
        }
        Ok(Tensor::neuf(out, &garde))
    }

    pub fn sum_dim(&self, dim: usize, keepdim: bool) -> Result<Tensor, TensorError> {
        self.reduire(dim, keepdim, 0.0, |acc, x| acc + x)
    }

    pub fn max_dim(&self, dim: usize, keepdim: bool) -> Result<Tensor, TensorError> {
        self.reduire(dim, keepdim, f32::NEG_INFINITY, f32::max)
    }

    pub fn mean_dim(&self, dim: usize, keepdim: bool) -> Result<Tensor, TensorError> {
        let n = self.shape.get(dim).copied().unwrap_or(1) as f32;
        Ok(self.sum_dim(dim, keepdim)?.map(|s| s / n))
    }

    pub fn sum_all(&self) -> f32 {
        self.to_vec().iter().sum()
    }

    /// Produit matriciel sur les deux dernières dimensions ; les dimensions de lot (toutes les
    /// autres) sont diffusées : [2, 1, m, k] @ [5, k, n] -> [2, 5, m, n].
    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        let refus = || TensorError::Matmul {
            left: self.shape.clone(),
            right: other.shape.clone(),
        };
        let (na, nb) = (self.ndim(), other.ndim());
        if na < 2 || nb < 2 || self.shape[na - 1] != other.shape[nb - 2] {
            return Err(refus());
        }
        let (m, k, n) = (self.shape[na - 2], self.shape[na - 1], other.shape[nb - 1]);
        let lot =
            broadcast_shapes(&self.shape[..na - 2], &other.shape[..nb - 2]).map_err(|_| refus())?;
        let forme = |a: usize, b: usize| [lot.as_slice(), &[a, b]].concat();
        let a = self.expand(&forme(m, k))?;
        let b = other.expand(&forme(k, n))?;
        let (sa, sb) = (&a.strides[lot.len()..], &b.strides[lot.len()..]);
        let mut out = Vec::with_capacity(lot.iter().product::<usize>() * m * n);
        let mut lot_vide = lot.clone();
        lot_vide.push(1); // pour parcourir les lots même quand il n'y en a pas
        pour_chaque_indice(&lot_vide, |idx| {
            let idx = &idx[..lot.len()];
            let (base_a, base_b) = (
                a.offset
                    + idx
                        .iter()
                        .zip(&a.strides)
                        .map(|(i, s)| i * s)
                        .sum::<usize>(),
                b.offset
                    + idx
                        .iter()
                        .zip(&b.strides)
                        .map(|(i, s)| i * s)
                        .sum::<usize>(),
            );
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f32;
                    for p in 0..k {
                        acc += a.storage[base_a + i * sa[0] + p * sa[1]]
                            * b.storage[base_b + p * sb[0] + j * sb[1]];
                    }
                    out.push(acc);
                }
            }
        });
        Ok(Tensor::neuf(out, &forme(m, n)))
    }
}
