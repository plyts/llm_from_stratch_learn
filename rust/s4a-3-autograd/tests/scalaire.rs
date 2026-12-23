//! 4.1 à 4.3 : autograd scalaire (un nombre par nœud), comparé à PyTorch.

mod common;

use common::scalaire;
use s4a3::Value;

fn proche(got: f32, want: f32, what: &str) {
    common::assert_proche(&[got], &[want], what);
}

#[test]
fn expression_contre_pytorch() {
    let a = Value::new(scalaire("sc.entree_a"));
    let b = Value::new(scalaire("sc.entree_b"));
    let c = Value::new(scalaire("sc.entree_c"));
    let un = Value::new(1.0);
    let u = a.mul(&b).add(&c);
    let v = u.tanh().mul(&a).sub(&b.div(&c));
    let w = un.add(&a.mul(&c).exp()).ln();
    let f = v
        .sub(&w)
        .relu()
        .add(&w.sub(&v.mul(&a)).relu().powf(2.0))
        .add(&v.powf(3.0))
        .sub(&w.div(&b));
    proche(f.data(), scalaire("sc.f"), "f");
    f.backward();
    proche(a.grad(), scalaire("sc.grad_a"), "df/da");
    proche(b.grad(), scalaire("sc.grad_b"), "df/db");
    proche(c.grad(), scalaire("sc.grad_c"), "df/dc");
}

/// Une opération à une entrée.
type Op = fn(&Value) -> Value;

#[test]
fn derivees_locales() {
    let cas: [(&str, Op, f32, f32); 7] = [
        ("exp", |x| x.exp(), 0.6, 0.6f32.exp()),
        ("ln", |x| x.ln(), 0.6, 1.0 / 0.6),
        ("tanh", |x| x.tanh(), 0.6, 1.0 - 0.6f32.tanh().powi(2)),
        ("powf 3", |x| x.powf(3.0), 0.6, 3.0 * 0.36),
        ("relu > 0", |x| x.relu(), 0.5, 1.0),
        ("relu < 0", |x| x.relu(), -0.5, 0.0),
        ("relu en 0 (comme PyTorch)", |x| x.relu(), 0.0, 0.0),
    ];
    for (nom, f, x0, attendu) in cas {
        let x = Value::new(x0);
        f(&x).backward();
        proche(x.grad(), attendu, nom);
    }
    let (a, b) = (Value::new(1.5), Value::new(-0.5));
    a.div(&b).backward();
    proche(a.grad(), -2.0, "d(a/b)/da = 1/b");
    proche(b.grad(), -6.0, "d(a/b)/db = -a/b²");
    let x = Value::new(0.75);
    x.neg().backward();
    assert_eq!(x.grad(), -1.0);
}

#[test]
fn une_variable_utilisee_plusieurs_fois() {
    // y = x³ + x² : chaque usage de x ajoute sa part, dy/dx = 3x² + 2x
    let x = Value::new(0.75);
    let y = x.mul(&x).mul(&x).add(&x.mul(&x));
    y.backward();
    assert_eq!(y.data(), 0.421875 + 0.5625);
    assert_eq!(x.grad(), 3.0 * 0.5625 + 1.5);
}

#[test]
fn graphe_en_losange() {
    // b = exp(a) sert deux fois : d = b + b² ; dd/da = e^a + 2 e^(2a)
    let a = Value::new(0.25);
    let b = a.exp();
    let d = b.add(&b.mul(&b));
    d.backward();
    proche(a.grad(), 0.25f32.exp() + 2.0 * 0.5f32.exp(), "losange");
}

#[test]
fn backward_accumule_et_zero_grad() {
    let (a, b) = (Value::new(2.0), Value::new(-3.0));
    let c = a.mul(&b);
    c.backward();
    assert_eq!((a.grad(), b.grad()), (-3.0, 2.0));
    c.backward(); // comme PyTorch : les gradients des feuilles s'ajoutent
    assert_eq!((a.grad(), b.grad()), (-6.0, 4.0));
    a.zero_grad();
    assert_eq!((a.grad(), b.grad()), (0.0, 4.0));
}

#[test]
fn seules_les_feuilles_gardent_leur_gradient() {
    let (a, b) = (Value::new(2.0), Value::new(-3.0));
    let c = a.mul(&b);
    let d = c.add(&a);
    d.backward();
    assert!(a.is_leaf() && b.is_leaf());
    assert!(!c.is_leaf() && !d.is_leaf());
    assert_eq!(c.grad(), 0.0, "un nœud intérieur ne garde pas de gradient");
    assert_eq!(a.grad(), -2.0);
}

#[test]
fn operateurs() {
    let (a, b, c) = (Value::new(1.5), Value::new(-0.5), Value::new(0.25));
    let avec_operateurs = &(&(&a * &b) + &c) / &(&a - &(-&b));
    let avec_methodes = a.mul(&b).add(&c).div(&a.sub(&b.neg()));
    assert_eq!(avec_operateurs.data(), avec_methodes.data());
    avec_operateurs.backward();
    let ga = a.grad();
    a.zero_grad();
    avec_methodes.backward();
    assert_eq!(ga, a.grad());
}
