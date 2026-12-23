"""Tests de mutation de S4a-2 (tenseur fait main) : chaque version fausse doit faire échouer la suite.

    uv run python scripts/mutants_s4a_2.py

Crée chaque mutant dans un dossier temporaire (src/ modifié + tests/ de référence), lance
`cargo test` dessus (portelib.rust), affiche le bilan et les tests qui le tuent. Un mutant qui ne
compile plus arrête le script en erreur (il ne prouverait rien). Code de retour 1 si un mutant
passe toute la suite.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from portelib import rust  # noqa: E402

CRATE = ROOT / "rust" / "s4a-2-tenseur"
MUTANTS = {
    # stockage, strides
    "strides : pas calculés de gauche à droite": (
        "    for k in (0..shape.len()).rev() {\n        strides[k] = pas;",
        "    for k in 0..shape.len() {\n        strides[k] = pas;",
    ),
    "strides : une taille 0 annule le pas": (
        "        pas *= shape[k].max(1);",
        "        pas *= shape[k];",
    ),
    "contigu : tenseur vide jugé sur ses strides": (
        "        if self.numel() == 0 {\n            return true;",
        "        if self.numel() == 0 && false {\n            return true;",
    ),
    "position : décalage oublié": (
        "        self.offset\n            + index",
        "        0\n            + index",
    ),
    "get : indice égal à la taille accepté": (
        "            if i >= size {",
        "            if i > size {",
    ),
    "get : rang non vérifié": (
        "        if index.len() != self.ndim() {\n            return Err(TensorError::RankMismatch",
        "        if index.len() > self.ndim() {\n            return Err(TensorError::RankMismatch",
    ),
    "to_vec : première dimension la plus rapide": (
        "        let mut k = shape.len();\n        loop {\n            if k == 0 {\n                return;\n            }\n            k -= 1;",
        "        let mut k = usize::MAX;\n        loop {\n            k = k.wrapping_add(1);\n            if k == shape.len() {\n                return;\n            }",
    ),
    "is_contiguous : taille 1 comptée": (
        "            .all(|(&d, (&s, &a))| d <= 1 || s == a)",
        "            .all(|(&d, (&s, &a))| d == 0 || s == a)",
    ),
    "contiguous : copie toujours": (
        "        if self.is_contiguous() {\n            return self.clone();",
        "        if self.is_contiguous() && false {\n            return self.clone();",
    ),
    # vues
    "transpose : strides non échangés": (
        "        shape.swap(d0, d1);\n        strides.swap(d0, d1);",
        "        shape.swap(d0, d1);\n        let _ = &mut strides;",
    ),
    "transpose : dimension non vérifiée": (
        "        self.verifier_dim(d1)?;\n",
        "        let _ = d1;\n",
    ),
    "permute : doublons acceptés": (
        ".all(|&d| d < vu.len() && !std::mem::replace(&mut vu[d], true));",
        ".all(|&d| d < vu.len());",
    ),
    "permute : strides non permutés": (
        "        let strides = order.iter().map(|&d| self.strides[d]).collect();",
        "        let strides = self.strides.clone();",
    ),
    "narrow : décalage non avancé": (
        "        let offset = self.offset + start * self.strides[dim];",
        "        let offset = self.offset;\n        let _ = start;",
    ),
    "narrow : fin non vérifiée": ("        if start + len > size {", "        if start > size {"),
    "view : contiguïté non vérifiée": (
        "        if !self.is_contiguous() {\n            return Err(TensorError::NotContiguous);",
        "        if false {\n            return Err(TensorError::NotContiguous);",
    ),
    "view : taille non vérifiée": (
        "    pub fn view(&self, shape: &[usize]) -> Result<Tensor, TensorError> {\n        self.verifier_taille(shape)?;",
        "    pub fn view(&self, shape: &[usize]) -> Result<Tensor, TensorError> {",
    ),
    "reshape : toujours une vue": (
        "        if self.is_contiguous() {\n            return self.view(shape);\n        }\n        Ok(Tensor::neuf(self.to_vec(), shape))",
        "        Ok(self.vue(shape.to_vec(), contiguous_strides(shape), self.offset))",
    ),
    "reshape : toujours une copie": (
        "        if self.is_contiguous() {\n            return self.view(shape);\n        }",
        "",
    ),
    "expand : pas gardé pour une taille 1": ("                1 => 0,", "                1 => s,"),
    "expand : tailles différentes acceptées": (
        "                _ => return Err(refus()),\n            };\n        }\n        Ok(self.vue(shape.to_vec(), strides, self.offset))",
        "                _ => s,\n            };\n        }\n        Ok(self.vue(shape.to_vec(), strides, self.offset))",
    ),
    # diffusion
    "diffusion : alignée à gauche": (
        "        let da = if k < a.len() { a[a.len() - 1 - k] } else { 1 };\n        let db = if k < b.len() { b[b.len() - 1 - k] } else { 1 };",
        "        let da = if n - 1 - k < a.len() { a[n - 1 - k] } else { 1 };\n        let db = if n - 1 - k < b.len() { b[n - 1 - k] } else { 1 };",
    ),
    "diffusion : tailles différentes, la plus grande gagne": (
        "            _ => {\n                return Err(TensorError::Broadcast {",
        "            _ if true => da.max(db),\n            _ => {\n                return Err(TensorError::Broadcast {",
    ),
    "diffusion : 1 contre n donne 1": ("            (1, _) => db,", "            (1, _) => da,"),
    "sub : opérandes inversés": (
        "self.zip_with(other, |x, y| x - y)",
        "self.zip_with(other, |x, y| y - x)",
    ),
    "div : opérandes inversés": (
        "self.zip_with(other, |x, y| x / y)",
        "self.zip_with(other, |x, y| y / x)",
    ),
    # réductions
    "réduction : keepdim inversé": (
        "        if !keepdim {\n            garde.remove(dim);",
        "        if keepdim {\n            garde.remove(dim);",
    ),
    "max : départ à 0": (
        "self.reduire(dim, keepdim, f32::NEG_INFINITY, f32::max)",
        "self.reduire(dim, keepdim, 0.0, f32::max)",
    ),
    "moyenne : divise par le nombre total d'éléments": (
        "        let n = self.shape.get(dim).copied().unwrap_or(1) as f32;",
        "        let n = self.numel() as f32;",
    ),
    "réduction : dimension non vérifiée (mauvais rang accepté)": (
        "        self.verifier_dim(dim)?;\n        let mut garde",
        "        if dim >= self.ndim() {\n            return Ok(self.clone());\n        }\n        let mut garde",
    ),
    # produit matriciel
    "matmul : dimension intérieure non vérifiée": (
        "        if na < 2 || nb < 2 || self.shape[na - 1] != other.shape[nb - 2] {",
        "        if na < 2 || nb < 2 {",
    ),
    "matmul : lots non diffusés": (
        "        let lot =\n            broadcast_shapes(&self.shape[..na - 2], &other.shape[..nb - 2]).map_err(|_| refus())?;",
        "        let lot = self.shape[..na - 2].to_vec();\n        if lot != other.shape[..nb - 2] {\n            return Err(refus());\n        }",
    ),
    "matmul : pas des lignes pris pour celui des colonnes": (
        "                        acc += a.storage[base_a + i * sa[0] + p * sa[1]]",
        "                        acc += a.storage[base_a + i * sa[0] + p]",
    ),
    "matmul : décalage du premier facteur oublié": (
        "                a.offset\n                    + idx",
        "                0\n                    + idx",
    ),
    "matmul : décalage du second facteur oublié": (
        "                b.offset\n                    + idx",
        "                0\n                    + idx",
    ),
    "matmul : 1D accepté comme ligne": (
        "        if na < 2 || nb < 2 || self.shape",
        "        if na < 1 || nb < 2 || self.shape",
    ),
}


def main() -> int:
    code = (CRATE / "src" / "lib.rs").read_text(encoding="utf-8")
    survivants = 0
    with tempfile.TemporaryDirectory() as tmp:
        for nom, (old, new) in MUTANTS.items():
            assert code.count(old) == 1, f"motif introuvable ou ambigu : {old!r}"
            src = Path(tmp) / "src"
            shutil.rmtree(src, ignore_errors=True)
            src.mkdir()
            (src / "lib.rs").write_text(code.replace(old, new), encoding="utf-8")
            r = rust.cargo_test(rust.assembler(src, CRATE / "tests", Path(tmp) / "crate"))
            if not r.compile:
                print(f"ERREUR  {nom} : le mutant ne compile pas\n{r.sortie[-1500:]}")
                return 2
            tue = r.code != 0
            survivants += not tue
            bilan = f"{r.reussis} réussi(s), {len(r.echecs)} échoué(s)"
            print(f"{'tué    ' if tue else 'SURVIT '} {nom:62s} {bilan}", flush=True)
            print(f"        tué par : {', '.join(r.echecs[:6]) or '-'}", flush=True)
    print(f"{len(MUTANTS) - survivants}/{len(MUTANTS)} mutants tués")
    return 1 if survivants else 0


if __name__ == "__main__":
    sys.exit(main())
