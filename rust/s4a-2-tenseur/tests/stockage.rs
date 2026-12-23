//! 4.1 à 4.3 : un stockage plat, une forme, des strides.

mod common;

use s4a2::{Tensor, TensorError, contiguous_strides};

#[test]
fn strides_contigus() {
    assert_eq!(contiguous_strides(&[2, 3, 4]), vec![12, 4, 1]);
    assert_eq!(contiguous_strides(&[5]), vec![1]);
    assert_eq!(contiguous_strides(&[]), Vec::<usize>::new());
    // comme torch.empty(3, 0, 2).stride() : une taille 0 compte pour 1 dans le pas
    assert_eq!(contiguous_strides(&[3, 0, 2]), vec![2, 2, 1]);
    assert_eq!(contiguous_strides(&[2, 3, 0]), vec![3, 1, 1]);
    // aucun élément : contigu même transposé (comme PyTorch)
    assert!(
        Tensor::zeros(&[3, 0, 2])
            .transpose(0, 2)
            .unwrap()
            .is_contiguous()
    );
}

#[test]
fn creation_et_taille() {
    let t = Tensor::from_vec((0..24).map(|i| i as f32).collect(), &[2, 3, 4]).unwrap();
    assert_eq!(t.shape(), &[2, 3, 4]);
    assert_eq!(t.strides(), &[12, 4, 1]);
    assert_eq!((t.ndim(), t.numel(), t.offset()), (3, 24, 0));
    assert!(t.is_contiguous());
    let z = Tensor::zeros(&[2, 2]);
    assert_eq!(z.to_vec(), vec![0.0; 4]);
}

#[test]
fn mauvaise_longueur() {
    let err = Tensor::from_vec(vec![1.0; 5], &[2, 3]).unwrap_err();
    assert_eq!(
        err,
        TensorError::LengthMismatch {
            expected: 6,
            got: 5
        }
    );
    assert_eq!(err.to_string(), "5 valeurs pour une forme de 6 éléments");
}

#[test]
fn scalaire_rang_zero() {
    let s = Tensor::scalar(2.5);
    assert_eq!((s.ndim(), s.numel()), (0, 1));
    assert_eq!(s.shape(), &[] as &[usize]);
    assert_eq!(s.get(&[]).unwrap(), 2.5);
}

#[test]
fn lire_un_element() {
    let a = common::tenseur("vue.a");
    let (_, v) = common::dore("vue.a");
    // a[1, 2, 3] = stockage[1*12 + 2*4 + 3]
    assert_eq!(a.get(&[1, 2, 3]).unwrap(), v[23]);
    assert_eq!(a.get(&[0, 1, 0]).unwrap(), v[4]);
}

#[test]
fn indices_refuses() {
    let a = common::tenseur("vue.a");
    assert_eq!(
        a.get(&[0, 3, 0]),
        Err(TensorError::IndexOutOfRange {
            dim: 1,
            index: 3,
            size: 3
        })
    );
    assert_eq!(
        a.get(&[0, 0]),
        Err(TensorError::RankMismatch {
            expected: 3,
            got: 2
        })
    );
    assert_eq!(
        TensorError::IndexOutOfRange {
            dim: 1,
            index: 3,
            size: 3
        }
        .to_string(),
        "indice 3 hors de la dimension 1 (taille 3)"
    );
}
