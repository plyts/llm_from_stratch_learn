//! 4.4 et 4.5 : vues sans copie (transpose, permute, narrow, expand), contiguous, view, reshape.

mod common;

use common::{assert_dore, tenseur};
use s4a2::TensorError;

#[test]
fn transpose_est_une_vue() {
    let a = tenseur("vue.a");
    let t = a.transpose(0, 1).unwrap();
    assert!(t.shares_storage(&a), "transpose ne copie pas");
    assert_eq!(t.shape(), &[3, 2, 4]);
    assert_eq!(t.strides(), &[4, 12, 1]);
    assert!(!t.is_contiguous());
    assert_dore(&t, "vue.transpose01");
}

#[test]
fn permute_et_narrow() {
    let a = tenseur("vue.a");
    let p = a.permute(&[2, 0, 1]).unwrap();
    assert!(p.shares_storage(&a));
    assert_eq!(p.strides(), &[1, 12, 4]);
    assert_dore(&p, "vue.permute201");
    let n = a.narrow(2, 1, 2).unwrap();
    assert!(n.shares_storage(&a));
    assert_eq!((n.offset(), n.strides()), (1, &[12usize, 4, 1][..]));
    assert_dore(&n, "vue.narrow2_1_2");
}

#[test]
fn vues_en_chaine() {
    // narrow d'un transposé : offset et strides se composent
    let a = tenseur("vue.a");
    let v = a.transpose(1, 2).unwrap().narrow(1, 2, 2).unwrap();
    assert_eq!(
        (v.shape(), v.strides(), v.offset()),
        (&[2usize, 2, 3][..], &[12usize, 1, 4][..], 2)
    );
    let (_, va) = common::dore("vue.a");
    assert_eq!(v.get(&[1, 1, 2]).unwrap(), va[12 + 3 + 8]);
}

#[test]
fn contiguous_copie_seulement_si_il_faut() {
    let a = tenseur("vue.a");
    let c = a.contiguous();
    assert!(c.shares_storage(&a), "déjà contigu : pas de copie");
    let t = a.transpose(0, 1).unwrap().contiguous();
    assert!(!t.shares_storage(&a) && t.is_contiguous());
    assert_eq!(t.strides(), &[8, 4, 1]);
    assert_dore(&t, "vue.transpose01");
}

#[test]
fn une_dimension_de_taille_1_ne_compte_pas() {
    // comme torch.zeros(3, 1, 4).transpose(0, 1).is_contiguous() == True
    let t = tenseur("diff.x").transpose(0, 1).unwrap(); // [1, 3, 4], strides [4, 4, 1]
    assert_eq!(t.strides(), &[4, 4, 1]);
    assert!(t.is_contiguous());
    assert!(t.view(&[12]).unwrap().shares_storage(&t));
    // une tranche de la première dimension reste contiguë, avec un décalage
    let n = tenseur("vue.a").narrow(0, 1, 1).unwrap();
    assert!(n.is_contiguous() && n.contiguous().shares_storage(&n));
    assert_eq!(n.view(&[3, 4]).unwrap().to_vec(), n.to_vec());
}

#[test]
fn view_refuse_un_tenseur_non_contigu() {
    let a = tenseur("vue.a");
    let v = a.view(&[6, 4]).unwrap();
    assert!(v.shares_storage(&a) && v.shape() == [6, 4]);
    let t = a.transpose(1, 2).unwrap();
    assert_eq!(t.view(&[8, 3]).unwrap_err(), TensorError::NotContiguous);
    assert_eq!(
        a.view(&[5, 5]).unwrap_err(),
        TensorError::LengthMismatch {
            expected: 25,
            got: 24
        }
    );
}

#[test]
fn reshape_copie_un_tenseur_non_contigu() {
    let a = tenseur("vue.a");
    let t = a.transpose(1, 2).unwrap();
    let r = t.reshape(&[8, 3]).unwrap();
    assert!(!r.shares_storage(&a));
    assert_dore(&r, "vue.transpose12_reshape8_3");
    assert!(a.reshape(&[4, 6]).unwrap().shares_storage(&a));
}

#[test]
fn expand_stride_nul() {
    let x = tenseur("diff.x"); // forme [3, 1, 4]
    let e = x.expand(&[2, 3, 5, 4]).unwrap();
    assert!(e.shares_storage(&x));
    assert_eq!(e.strides(), &[0, 4, 0, 1]);
    assert_eq!(e.get(&[1, 2, 4, 3]).unwrap(), x.get(&[2, 0, 3]).unwrap());
    assert_eq!(
        x.expand(&[3, 2, 5]).unwrap_err(),
        TensorError::ExpandMismatch {
            from: vec![3, 1, 4],
            to: vec![3, 2, 5]
        }
    );
}

#[test]
fn dimensions_et_permutations_refusees() {
    let a = tenseur("vue.a");
    assert_eq!(
        a.transpose(0, 3).unwrap_err(),
        TensorError::DimOutOfRange { dim: 3, ndim: 3 }
    );
    assert_eq!(
        a.permute(&[0, 0, 1]).unwrap_err(),
        TensorError::InvalidPermutation(vec![0, 0, 1])
    );
    assert_eq!(
        a.permute(&[1, 0]).unwrap_err(),
        TensorError::InvalidPermutation(vec![1, 0])
    );
    assert_eq!(
        a.narrow(2, 3, 2).unwrap_err(),
        TensorError::NarrowOutOfRange {
            dim: 2,
            start: 3,
            len: 2,
            size: 4
        }
    );
}
