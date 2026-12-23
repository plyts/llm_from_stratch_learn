//! Vues, diffusion explicite, produits et réductions de candle contre les valeurs de S4a-2.

mod common;

use candle_core::D;
use common::{comme, lire, tenseur};
use s4b1::ops;
use s4b1::vues::{self, Vue};

#[test]
fn transpose_est_une_vue_comme_en_s4a2() {
    let a = tenseur("S4a-2", "vue.a");
    let t = vues::appliquer(&a, &[Vue::Transpose(0, 1)]).unwrap();
    let d = vues::disposition(&t);
    assert_eq!(d.forme, vec![3, 2, 4]);
    assert_eq!(d.strides, vec![4, 12, 1]);
    assert_eq!(d.decalage, 0);
    assert!(!d.contigu);
    comme(&t, "S4a-2", "vue.transpose01");
}

#[test]
fn permute_et_narrow() {
    let a = tenseur("S4a-2", "vue.a");
    let p = vues::appliquer(&a, &[Vue::Permute(vec![2, 0, 1])]).unwrap();
    assert_eq!(vues::disposition(&p).strides, vec![1, 12, 4]);
    comme(&p, "S4a-2", "vue.permute201");
    let n = vues::appliquer(
        &a,
        &[Vue::Narrow {
            dim: 2,
            debut: 1,
            longueur: 2,
        }],
    )
    .unwrap();
    let d = vues::disposition(&n);
    assert_eq!((d.strides.clone(), d.decalage), (vec![12, 4, 1], 1));
    comme(&n, "S4a-2", "vue.narrow2_1_2");
}

#[test]
fn vues_enchainees_puis_copie() {
    let a = tenseur("S4a-2", "vue.a");
    let t = vues::appliquer(&a, &[Vue::Transpose(1, 2)]).unwrap();
    let r = t.reshape((8, 3)).unwrap(); // pas contigu : candle copie
    assert!(vues::disposition(&r).contigu);
    comme(&r, "S4a-2", "vue.transpose12_reshape8_3");
}

#[test]
fn position_dans_le_stockage() {
    // la valeur rangée à `position` dans le stockage de a est bien l'élément de la vue
    let a = tenseur("S4a-2", "vue.a");
    let stockage = lire(&a);
    let v = vues::appliquer(
        &a,
        &[
            Vue::Transpose(0, 2),
            Vue::Narrow {
                dim: 1,
                debut: 1,
                longueur: 2,
            },
            Vue::Permute(vec![1, 2, 0]),
        ],
    )
    .unwrap();
    let d = vues::disposition(&v);
    assert_eq!(d.forme, vec![2, 2, 4]);
    let valeurs_vue = lire(&v);
    let mut k = 0;
    for i in 0..2 {
        for j in 0..2 {
            for l in 0..4 {
                let p = vues::position(&d, &[i, j, l]);
                assert_eq!(stockage[p], valeurs_vue[k], "élément [{i}, {j}, {l}]");
                k += 1;
            }
        }
    }
}

/// Comportement de candle (pas de code à écrire) : `+` exige deux formes égales.
#[test]
fn la_diffusion_est_explicite() {
    let x = tenseur("S4a-2", "diff.x"); // [3, 1, 4]
    let y = tenseur("S4a-2", "diff.y"); // [2, 1]
    assert!(
        (&x + &y).is_err(),
        "candle refuse `+` entre formes différentes"
    );
    comme(&x.broadcast_add(&y).unwrap(), "S4a-2", "diff.x_plus_y");
    comme(&x.broadcast_mul(&y).unwrap(), "S4a-2", "diff.x_fois_y");
}

#[test]
fn produits_par_lots_diffuses() {
    let a = tenseur("S4a-2", "mm.a");
    let b = tenseur("S4a-2", "mm.b");
    comme(&ops::produit(&a, &b).unwrap(), "S4a-2", "mm.a_b");
    let f = tenseur("S4a-2", "mm.f");
    comme(
        &ops::produit(&a.t().unwrap(), &f).unwrap(),
        "S4a-2",
        "mm.at_f",
    );
    // [2, 1, 3, 4] @ [5, 4, 2] -> [2, 5, 3, 2] : matmul refuse, il faut diffuser les lots
    let c = tenseur("S4a-2", "mm.c");
    let d = tenseur("S4a-2", "mm.d");
    assert!(c.matmul(&d).is_err());
    comme(&ops::produit(&c, &d).unwrap(), "S4a-2", "mm.c_d");
    let g = tenseur("S4a-2", "mm.g");
    let h = tenseur("S4a-2", "mm.h");
    comme(&ops::produit(&g, &h).unwrap(), "S4a-2", "mm.g_h");
}

/// Comportement de candle (pas de code à écrire) : `keepdim` explicite, comme `sum(dim, keepdim=True)`.
#[test]
fn reductions() {
    let r = tenseur("S4a-2", "red.x");
    comme(&r.sum_keepdim(0).unwrap(), "S4a-2", "red.somme0_garde");
    comme(&r.sum(2).unwrap(), "S4a-2", "red.somme2");
    comme(&r.max_keepdim(1).unwrap(), "S4a-2", "red.max1_garde");
    comme(&r.mean(D::Minus1).unwrap(), "S4a-2", "red.moyenne2");
}
