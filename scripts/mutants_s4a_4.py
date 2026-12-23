"""Tests de mutation de S4a-4 (petit GPT-2 en Rust) : chaque version fausse doit faire échouer la suite.

    uv run python scripts/mutants_s4a_4.py

Crée chaque mutant dans un dossier temporaire (src/ modifié + tests/ de référence), lance
`cargo test` dessus (portelib.rust), affiche le bilan et les tests qui le tuent. Un mutant qui ne
compile plus arrête le script en erreur (il ne prouverait rien). Code de retour 1 si un mutant
passe toute la suite.

Mutants exclus, parce qu'équivalents sur les données des tests : softmax sans retirer le maximum
(même résultat tant qu'aucun score ne dépasse 88, la limite de exp en f32) et « cible <= cumul »
au lieu de « < » dans le tirage (ne change rien hors d'une égalité exacte, que le générateur des
fichiers dorés écarte avec une marge de 1e-4).
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from portelib import rust  # noqa: E402

CRATE = ROOT / "rust" / "s4a-4-gpt2"
MUTANTS = {
    # json.rs
    "JSON : profondeur non bornée": (
        "json.rs",
        "if depth > MAX_DEPTH {",
        "if depth > usize::MAX - 1 {",
    ),
    "JSON : texte après la valeur accepté": ("json.rs", "if p.i != p.s.len() {", "if false {"),
    "JSON : zéro en tête accepté": (
        "json.rs",
        "Some(b'0') => self.i += 1,",
        "Some(b'0') => self.digits()?,",
    ),
    "JSON : « 1. » accepté": (
        "json.rs",
        "if self.peek() == Some(b'.') {\n            self.i += 1;\n            self.digits()?;",
        "if self.peek() == Some(b'.') {\n            self.i += 1;\n            let _ = self.digits();",
    ),
    "JSON : saut de ligne brut accepté dans une chaîne": ("json.rs", "b < 0x20", "b < 0x0a"),
    "JSON : demi-paire sans seconde moitié lue plus loin": (
        "json.rs",
        'if !self.s[self.i..].starts_with(b"\\\\u") {',
        "if false {",
    ),
    "JSON : paire de substitution sans + 0x10000": (
        "json.rs",
        "0x10000 + ((haut - 0xD800) << 10)",
        "((haut - 0xD800) << 10)",
    ),
    "JSON : position de l'échappement inconnu décalée": ("json.rs", "self.i -= 1;", ""),
    "JSON : chiffres hexadécimaux non vérifiés": (
        "json.rs",
        "Some(h) if h.iter().all(u8::is_ascii_hexdigit) =>",
        "Some(h) =>",
    ),
    "as_usize : fraction acceptée": ("json.rs", "x.fract() == 0.0 && ", ""),
    "as_usize : négatif accepté": ("json.rs", "x >= 0.0 && ", ""),
    # safetensors.rs
    "safetensors : en-tête plus long que le fichier accepté": (
        "safetensors.rs",
        "if n > MAX_HEADER || n > taille - 8 {",
        "if n > MAX_HEADER {",
    ),
    "safetensors : décalages hors des données acceptés": (
        "safetensors.rs",
        "if start > end || end > donnees {",
        "if end > donnees {",
    ),
    "safetensors : taille non comparée à la forme": (
        "safetensors.rs",
        "if end - start != attendu {",
        "if end - start < attendu {",
    ),
    "safetensors : nom en double accepté": (
        "safetensors.rs",
        "if tensors.insert(nom.clone(), info).is_some() {",
        "if tensors.insert(nom.clone(), info).is_some() && false {",
    ),
    "safetensors : type non vérifié à la lecture": (
        "safetensors.rs",
        'if info.dtype != "F32" {',
        'if info.dtype == "F64" {',
    ),
    "safetensors : type inconnu accepté": ("safetensors.rs", "_ => return None,", "_ => 4,"),
    "safetensors : décalage compté depuis le début du fichier": (
        "safetensors.rs",
        "SeekFrom::Start(self.data_start + start)",
        "SeekFrom::Start(start)",
    ),
    "safetensors : octets lus en gros-boutiste": (
        "safetensors.rs",
        "f32::from_le_bytes([c[0], c[1], c[2], c[3]])",
        "f32::from_be_bytes([c[0], c[1], c[2], c[3]])",
    ),
    # model.rs : briques
    "layer_norm : variance non centrée": ("model.rs", "(v - moyenne).powi(2)", "v.powi(2)"),
    "layer_norm : epsilon oublié": ("model.rs", "(variance + 1e-5).sqrt()", "variance.sqrt()"),
    "linear : biais oublié": (
        "model.rs",
        "y.extend_from_slice(b);",
        "y.extend(std::iter::repeat_n(0.0, n_out));",
    ),
    "gelu : terme cubique oublié": ("model.rs", "(*v + 0.044715 * *v * *v * *v)", "*v"),
    "gelu : facteur 0,5 oublié": (
        "model.rs",
        "*v = 0.5 * *v * (1.0 + u.tanh());",
        "*v = *v * (1.0 + u.tanh());",
    ),
    "attention : pas de division par √hd": (
        "model.rs",
        "let echelle = 1.0 / (hd as f32).sqrt();",
        "let echelle = 1.0;",
    ),
    "attention : √d au lieu de √hd": (
        "model.rs",
        "let echelle = 1.0 / (hd as f32).sqrt();",
        "let echelle = 1.0 / (d as f32).sqrt();",
    ),
    "attention : masque causal oublié": (
        "model.rs",
        "let visibles = debut + i + 1;",
        "let visibles = k.len() / d;",
    ),
    "attention : la position ne se voit pas elle-même": (
        "model.rs",
        "let visibles = debut + i + 1;",
        "let visibles = debut + i;",
    ),
    "attention : même tranche de q pour toutes les têtes": (
        "model.rs",
        "let qi = &q[i * d + h * hd..][..hd];",
        "let qi = &q[i * d..][..hd];",
    ),
    # model.rs : bloc, chargement, calcul avant
    "bloc : résidu de l'attention oublié": ("model.rs", "*xi += yi;", "*xi = *yi;"),
    "bloc : résidu du MLP oublié": ("model.rs", "*xi += mi;", "*xi = *mi;"),
    "bloc : GELU oublié": ("model.rs", "        gelu(&mut h);\n", ""),
    "bloc : ln_1 à la place de ln_2": (
        "model.rs",
        "layer_norm(x, &b.ln2_w, &b.ln2_b)",
        "layer_norm(x, &b.ln1_w, &b.ln1_b)",
    ),
    "chargement : formes non vérifiées": ("model.rs", "if trouve != forme {", "if false {"),
    "chargement : un bloc de moins": (
        "model.rs",
        '.take_while(|i| st.tensors.contains_key(&format!("h.{i}.ln_1.weight")))\n'
        "            .count();",
        '.take_while(|i| st.tensors.contains_key(&format!("h.{i}.ln_1.weight")))\n'
        "            .count()\n            - 1;",
    ),
    "embed : position comptée depuis 0 malgré le cache": (
        "model.rs",
        "let position = &self.wpe[(debut + t) * d..][..d];",
        "let position = &self.wpe[t * d..][..d];",
    ),
    "embed : id égal au vocabulaire accepté": ("model.rs", "if id >= vocab {", "if id > vocab {"),
    "embed : contexte non vérifié": ("model.rs", "if debut + ids.len() > ctx {", "if false {"),
    "forward_cached : aucun id accepté": ("model.rs", "if ids.is_empty() {", "if false {"),
    "forward_cached : longueur du cache remplacée": (
        "model.rs",
        "cache.len += ids.len();",
        "cache.len = ids.len();",
    ),
    # generate.rs
    "SplitMix64 : incrément faux": (
        "generate.rs",
        "wrapping_add(0x9E37_79B9_7F4A_7C15)",
        "wrapping_add(0x9E37_79B9_7F4A_7C16)",
    ),
    "SplitMix64 : décalage 30 remplacé par 31": (
        "generate.rs",
        "z = (z ^ (z >> 30)).wrapping_mul",
        "z = (z ^ (z >> 31)).wrapping_mul",
    ),
    "next_f64 : 64 bits divisés par u64::MAX": (
        "generate.rs",
        "(self.next_u64() >> 11) as f64 / (1u64 << 53) as f64",
        "self.next_u64() as f64 / u64::MAX as f64",
    ),
    "argmax : à égalité, le plus grand id": (
        "generate.rs",
        "if v > logits[meilleur] {",
        "if v >= logits[meilleur] {",
    ),
    "pick : à égalité, le plus grand id d'abord": (
        "generate.rs",
        ".then(a.cmp(&b))",
        ".then(b.cmp(&a))",
    ),
    "pick : top-k ignoré": ("generate.rs", "        ordre.truncate(self.top_k);\n", ""),
    "pick : température ignorée": (
        "generate.rs",
        "((f64::from(logits[j]) - max) / self.temperature).exp()",
        "(f64::from(logits[j]) - max).exp()",
    ),
    "pick : température multipliée": (
        "generate.rs",
        "((f64::from(logits[j]) - max) / self.temperature).exp()",
        "((f64::from(logits[j]) - max) * self.temperature).exp()",
    ),
    "Sampler : température nulle acceptée": (
        "generate.rs",
        "temperature > 0.0",
        "temperature >= 0.0",
    ),
    "Sampler : top-k nul accepté": ("generate.rs", "if top_k == 0 {", "if false {"),
    "generate : un token au-delà du contexte accepté": (
        "generate.rs",
        "if total > model.cfg.ctx {",
        "if total > model.cfg.ctx + 1 {",
    ),
    "generate : n = 0 calcule quand même": ("generate.rs", "if n == 0 {", "if false {"),
    "generate : logits de la première position": (
        "generate.rs",
        "&logits[logits.len() - vocab..]",
        "&logits[..vocab]",
    ),
    # tokenizer.rs
    "alphabet : ¬ (0xAC) traité comme non imprimable": (
        "tokenizer.rs",
        "0xA1..=0xAC",
        "0xA1..=0xAB",
    ),
    "alphabet : 255 au lieu de 256": ("tokenizer.rs", "256 + rang", "255 + rang"),
    "vocab : id égal au nombre de tokens accepté": (
        "tokenizer.rs",
        ".filter(|&i| i < n)",
        ".filter(|&i| i <= n)",
    ),
    "vocab : id en double accepté": (
        "tokenizer.rs",
        "if tokens[id].replace(octets).is_some() {",
        "if tokens[id].replace(octets).is_some() && false {",
    ),
    "decode : UTF-8 invalide donne un texte vide": (
        "tokenizer.rs",
        "String::from_utf8_lossy(&octets).into_owned()",
        "String::from_utf8(octets).unwrap_or_default()",
    ),
}


def main() -> int:
    sources = {p.name: p.read_text(encoding="utf-8") for p in (CRATE / "src").glob("*.rs")}
    survivants = 0
    with tempfile.TemporaryDirectory() as tmp:
        for nom, (fichier, old, new) in MUTANTS.items():
            code = sources[fichier]
            assert code.count(old) == 1, f"{fichier} : motif introuvable ou ambigu : {old!r}"
            src = Path(tmp) / "src"
            shutil.rmtree(src, ignore_errors=True)
            src.mkdir()
            for nom_fichier, texte in sources.items():
                if nom_fichier == fichier:
                    texte = texte.replace(old, new)
                (src / nom_fichier).write_text(texte, encoding="utf-8")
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
