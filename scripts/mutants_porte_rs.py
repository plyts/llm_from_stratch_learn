"""Tests de mutation de porte-rs : chaque version fausse doit faire échouer `cargo test`.

    uv run python scripts/mutants_porte_rs.py

Crée chaque mutant dans un dossier temporaire (src/ modifié + tests/ et fixtures de référence),
lance `cargo test` dessus (portelib.rust), affiche le bilan et les tests qui le tuent. Un mutant qui
ne compile plus arrête le script en erreur (il ne prouverait rien). Code de retour 1 si un mutant
passe toute la suite.

Mutants équivalents écartés (aucune entrée ne les distingue, ils ne prouveraient rien) :
- retirer le refus de « .. » dans `inline_captures` : le motif n'admet de point que dans le
  dernier segment, et « .. » n'y a pas de suffixe d'image ; ce refus double celui de pagebuild ;
- retirer la vérification « dans dest » du lecteur de captures : sans « .. », un chemin ne peut
  sortir de dest que par un lien symbolique déjà présent, qu'aucune archive ne peut créer.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from portelib import rust  # noqa: E402

CRATE = ROOT / "rust" / "porte-rs"
L, M = "lib.rs", "main.rs"
MUTANTS = {
    # primitives
    "clé : « _ » gardé": (L, ".replace(['_', ' '], \"-\")", ".replace(' ', \"-\")"),
    "clé : majuscules gardées": (L, "text.trim().to_lowercase()", "text.trim().to_string()"),
    "PBKDF2 : sel ignoré": (
        L,
        "pbkdf2_hmac_array::<Sha256, 32>(secret.as_bytes(), salt, iterations)",
        "pbkdf2_hmac_array::<Sha256, 32>(secret.as_bytes(), &salt[..0], iterations)",
    ),
    "PBKDF2 : une itération": (
        L,
        "pbkdf2_hmac_array::<Sha256, 32>(secret.as_bytes(), salt, iterations)",
        "pbkdf2_hmac_array::<Sha256, 32>(secret.as_bytes(), salt, iterations.min(1))",
    ),
    "hachage : seules les longueurs comparées": (
        L,
        "a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0",
        "a.len() == b.len()",
    ),
    "AES-GCM : données associées ignorées": (L, "aad: aad.as_bytes()", 'aad: b""'),
    # archive
    "tar : en-tête PAX global pris pour un membre": (
        L,
        "if genre.is_pax_global_extensions() {\n            continue;",
        "if genre.is_pax_global_extensions() && false {\n            continue;",
    ),
    "tar : lien symbolique accepté": (
        L,
        "let fichier = genre.is_file() || genre == tar::EntryType::Continuous;",
        "let fichier = true;\n        let _ = genre;",
    ),
    "tar : « .. » accepté": (
        L,
        "matches!(c, Component::Normal(_)))",
        "matches!(c, Component::Normal(_) | Component::ParentDir))",
    ),
    "tar : refus = arrêt sans erreur (extraction partielle)": (
        L,
        "return Err(Erreur::EntreeRefusee(nom));",
        "let _ = nom;\n            return Ok(out);",
    ),
    # captures
    "guide : captures non intégrées": (
        L,
        'if nom.starts_with("guides/") && nom.ends_with(".html") {',
        'if nom.starts_with("guides/") && nom.ends_with(".html") && false {',
    ),
    "captures : suffixe en majuscules refusé": (
        L,
        "let ext = nom[i + 1..].to_lowercase();",
        "let ext = nom[i + 1..].to_string();",
    ),
    "captures : sans data-capture": (
        L,
        '"src=\\"data:{m};base64,{}\\" data-capture=\\"{rel}\\""',
        '"src=\\"data:{m};base64,{}\\""',
    ),
    "captures : espace accepté dans le nom": (
        L,
        "dernier.chars().all(|c| mot(c) || c == '.' || c == '-')",
        "dernier.chars().all(|c| mot(c) || c == '.' || c == '-' || c == ' ')",
    ),
    "captures : manquants non signalés": (L, "manquants.push(rel.to_string());", "let _ = rel;"),
    # bloc non scellé, état
    "bloc non scellé : clé non normalisée": (
        L,
        'return key_matches(&normalize_key(cle), champ(&porte, "cle")?).map(Some);',
        'return key_matches(cle, champ(&porte, "cle")?).map(Some);',
    ),
    "état : indentation de 2": (
        L,
        'format!("\\n{}", " ".repeat(n))',
        'format!("\\n{}", "  ".repeat(n))',
    ),
    "date : mois décalé": (
        L,
        "let mois = if mp < 10 { mp + 3 } else { mp - 9 };",
        "let mois = if mp < 10 { mp + 2 } else { mp - 9 };",
    ),
    "date : année de mars à décembre": (L, "i64::from(mois <= 2)", "i64::from(mois <= 3)"),
    # binaire
    "binaire : date non notée": (
        M,
        "if let Err(e) = noter_ouverture(&etat, bloc, &date_du_jour_utc()) {",
        "let _ = (noter_ouverture, &etat);\n            if let Err(e) = std::io::Result::Ok(()) {",
    ),
    "binaire : mauvaise clé d'un bloc non scellé rend 0": (
        M,
        '                    println!("Clé : INCORRECTE");\n                    ExitCode::from(1)',
        '                    println!("Clé : INCORRECTE");\n                    ExitCode::SUCCESS',
    ),
    # JSON écrit par Python (NaN, Infinity, -Infinity), ERR-0044
    "JSON : chaînes non suivies": (
        L,
        "        } else if c == '\"' {\n            dans_chaine = true;",
        "        } else if c == '\\u{0}' {\n            dans_chaine = true;",
    ),
    "JSON : échappement ignoré": (
        L,
        "                echappe = true;",
        "                echappe = false;",
    ),
    "JSON : -Infinity oublié": (
        L,
        '["-Infinity", "Infinity", "NaN"]',
        '["Infinity", "NaN"]',
    ),
    "JSON : lu sans json_strict": (
        L,
        "serde_json::from_str(&json_strict(&s))",
        "serde_json::from_str(&s)",
    ),
}


def main() -> int:
    survivants = 0
    with tempfile.TemporaryDirectory() as tmp:
        for nom, (fichier, old, new) in MUTANTS.items():
            src = Path(tmp) / "src"
            shutil.rmtree(src, ignore_errors=True)
            shutil.copytree(CRATE / "src", src)
            code = (src / fichier).read_text(encoding="utf-8")
            assert code.count(old) == 1, f"{nom} : motif introuvable ou ambigu : {old!r}"
            (src / fichier).write_text(code.replace(old, new), encoding="utf-8")
            r = rust.cargo_test(rust.assembler(src, CRATE / "tests", Path(tmp) / "crate"))
            if not r.compile:
                print(f"ERREUR  {nom} : le mutant ne compile pas\n{r.sortie[-1500:]}")
                return 2
            tue = r.code != 0
            survivants += not tue
            bilan = f"{r.reussis} réussi(s), {len(r.echecs)} échoué(s)"
            print(f"{'tué    ' if tue else 'SURVIT '} {nom:55s} {bilan}", flush=True)
            print(f"        tué par : {', '.join(r.echecs[:6]) or '-'}", flush=True)
    print(f"{len(MUTANTS) - survivants}/{len(MUTANTS)} mutants tués")
    return 1 if survivants else 0


if __name__ == "__main__":
    sys.exit(main())
