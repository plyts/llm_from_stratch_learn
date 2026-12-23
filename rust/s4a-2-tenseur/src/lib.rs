//! S4a-2 : un tenseur fait main (squelette : chaque fonction vaut `todo!()`).

use std::fmt;
use std::rc::Rc;

/// Ce qui peut mal tourner sur un tenseur.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorError {
    LengthMismatch {
        expected: usize,
        got: usize,
    },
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
    fn fmt(&self, _f: &mut fmt::Formatter<'_>) -> fmt::Result {
        todo!()
    }
}

impl std::error::Error for TensorError {}

/// Un tenseur : un stockage plat partagé, une forme, des strides, un décalage.
#[derive(Debug, Clone)]
pub struct Tensor {
    storage: Rc<Vec<f32>>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize,
}

pub fn contiguous_strides(_shape: &[usize]) -> Vec<usize> {
    todo!()
}

pub fn broadcast_shapes(_a: &[usize], _b: &[usize]) -> Result<Vec<usize>, TensorError> {
    todo!()
}

impl Tensor {
    pub fn from_vec(_data: Vec<f32>, _shape: &[usize]) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn zeros(_shape: &[usize]) -> Tensor {
        todo!()
    }
    pub fn scalar(_value: f32) -> Tensor {
        todo!()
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
        todo!()
    }
    pub fn is_contiguous(&self) -> bool {
        todo!()
    }
    pub fn shares_storage(&self, other: &Tensor) -> bool {
        Rc::ptr_eq(&self.storage, &other.storage)
    }
    pub fn get(&self, _index: &[usize]) -> Result<f32, TensorError> {
        todo!()
    }
    pub fn to_vec(&self) -> Vec<f32> {
        todo!()
    }
    pub fn contiguous(&self) -> Tensor {
        todo!()
    }
    pub fn transpose(&self, _d0: usize, _d1: usize) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn permute(&self, _order: &[usize]) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn narrow(&self, _dim: usize, _start: usize, _len: usize) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn view(&self, _shape: &[usize]) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn reshape(&self, _shape: &[usize]) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn expand(&self, _shape: &[usize]) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn map(&self, _f: impl Fn(f32) -> f32) -> Tensor {
        todo!()
    }
    pub fn zip_with(
        &self,
        _other: &Tensor,
        _f: impl Fn(f32, f32) -> f32,
    ) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn add(&self, _other: &Tensor) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn sub(&self, _other: &Tensor) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn mul(&self, _other: &Tensor) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn div(&self, _other: &Tensor) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn sum_dim(&self, _dim: usize, _keepdim: bool) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn max_dim(&self, _dim: usize, _keepdim: bool) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn mean_dim(&self, _dim: usize, _keepdim: bool) -> Result<Tensor, TensorError> {
        todo!()
    }
    pub fn sum_all(&self) -> f32 {
        todo!()
    }
    pub fn matmul(&self, _other: &Tensor) -> Result<Tensor, TensorError> {
        todo!()
    }
}
