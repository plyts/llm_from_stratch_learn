//! Un graphe très profond (une longue chaîne d'opérations) : backward et libération sans
//! récursion. Un fil de test n'a que 2 Mio de pile : une récursion par nœud y déborde bien avant
//! 200 000 nœuds, en parcourant le graphe comme en le libérant (Drop d'un Rc qui libère son
//! parent, qui libère le sien...).

use s4a2::Tensor;
use s4a3::{Value, Var};

const N: usize = 200_000;

#[test]
fn chaine_scalaire_tres_profonde() {
    let x = Value::new(0.5);
    let mut y = x.clone();
    for _ in 0..N {
        y = y.mul(&Value::new(1.0));
    }
    y.backward();
    assert_eq!(x.grad(), 1.0);
    drop(y); // libère 400 000 nœuds
}

#[test]
fn chaine_de_tenseurs_tres_profonde() {
    let x = Var::new(Tensor::from_vec(vec![0.5, -0.25], &[2]).unwrap());
    let mut y = x.clone();
    for _ in 0..N {
        y = y.scale(1.0);
    }
    y.sum_all().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![1.0, 1.0]);
    drop(y);
}
