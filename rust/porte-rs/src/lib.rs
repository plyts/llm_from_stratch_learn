//! Portes du parcours en Rust : vérifier une clé, ouvrir un bloc scellé.
//!
//! Même format que `python/portelib` : PBKDF2-HMAC-SHA256 puis AES-256-GCM, le tag de 16 octets
//! collé au chiffré (comme WebCrypto), une archive tar.gz dedans. Un bloc scellé par Python
//! s'ouvre ici à l'identique : mêmes fichiers, mêmes refus, captures intégrées au guide.
//!
//! Ceci est un verrou pédagogique, pas une sécurité forte.

use std::fmt;
use std::fs;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use serde_json::Value;
use sha2::Sha256;

/// Ce qui empêche d'ouvrir un bloc.
#[derive(Debug)]
pub enum Erreur {
    /// `locked/<bloc>.enc.json` n'existe pas (bloc pas encore produit).
    NonScelle,
    CleIncorrecte,
    /// La clé est la bonne, mais le chiffré ne se déchiffre pas (fichier abîmé).
    ArchiveIllisible,
    /// Une entrée qui n'est pas un fichier, ou qui sortirait du dossier de destination.
    EntreeRefusee(String),
    /// Un fichier JSON sans le champ attendu.
    Format(String),
    Fichier(PathBuf, io::Error),
}

impl fmt::Display for Erreur {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Erreur::NonScelle => write!(f, "bloc pas encore scellé dans le dépôt"),
            Erreur::CleIncorrecte => write!(f, "clé incorrecte"),
            Erreur::ArchiveIllisible => write!(f, "archive illisible avec cette clé"),
            Erreur::EntreeRefusee(nom) => write!(f, "entrée d'archive refusée : {nom}"),
            Erreur::Format(quoi) => write!(f, "fichier mal formé : {quoi}"),
            Erreur::Fichier(p, e) => write!(f, "{} : {e}", p.display()),
        }
    }
}

impl std::error::Error for Erreur {}

// ---------------------------------------------------------------- primitives

/// `"Ka Lo-MI "` -> `"ka-lo-mi"` (comme `crypto.normalize_key`).
pub fn normalize_key(text: &str) -> String {
    let t = text.trim().to_lowercase().replace(['_', ' '], "-");
    t.split('-')
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("-")
}

/// Clé AES de 32 octets dérivée d'un secret (UTF-8) : PBKDF2-HMAC-SHA256.
pub fn derive_key(secret: &str, salt: &[u8], iterations: u32) -> [u8; 32] {
    pbkdf2::pbkdf2_hmac_array::<Sha256, 32>(secret.as_bytes(), salt, iterations)
}

fn champ<'a>(v: &'a Value, nom: &str) -> Result<&'a Value, Erreur> {
    v.get(nom)
        .ok_or_else(|| Erreur::Format(format!("champ « {nom} » absent")))
}

fn texte<'a>(v: &'a Value, nom: &str) -> Result<&'a str, Erreur> {
    champ(v, nom)?
        .as_str()
        .ok_or_else(|| Erreur::Format(format!("« {nom} » n'est pas un texte")))
}

fn b64(v: &Value, nom: &str) -> Result<Vec<u8>, Erreur> {
    B64.decode(texte(v, nom)?)
        .map_err(|_| Erreur::Format(format!("« {nom} » : base64 invalide")))
}

fn iterations(v: &Value) -> Result<u32, Erreur> {
    champ(v, "iter")?
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| Erreur::Format("« iter » n'est pas un entier".into()))
}

/// Comparaison en temps constant (comme `hmac.compare_digest`).
fn egaux(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// La clé correspond-elle au hachage salé `record` (`{"salt", "iter", "hash"}`) ?
pub fn key_matches(secret: &str, record: &Value) -> Result<bool, Erreur> {
    let digest = derive_key(secret, &b64(record, "salt")?, iterations(record)?);
    Ok(egaux(&digest, &b64(record, "hash")?))
}

/// Déchiffre `blob` (`{"salt", "iter", "nonce", "aad", "ct"}`) ; `None` si le secret est faux.
pub fn unseal(blob: &Value, secret: &str) -> Result<Option<Vec<u8>>, Erreur> {
    let key = derive_key(secret, &b64(blob, "salt")?, iterations(blob)?);
    let nonce_octets = b64(blob, "nonce")?;
    let nonce = <&Nonce<_>>::try_from(nonce_octets.as_slice())
        .map_err(|_| Erreur::Format("le nonce doit faire 12 octets".into()))?;
    let aad = blob.get("aad").and_then(Value::as_str).unwrap_or("");
    let ct = b64(blob, "ct")?;
    let cipher = Aes256Gcm::new_from_slice(&key).expect("clé de 32 octets");
    Ok(cipher
        .decrypt(
            nonce,
            Payload {
                msg: &ct,
                aad: aad.as_bytes(),
            },
        )
        .ok())
}

// ---------------------------------------------------------------- fichiers du dépôt

/// `json.dump` de Python écrit NaN, Infinity et -Infinity (données de certains exercices), que
/// serde_json refuse. Hors des chaînes, on les remplace par null : porte-rs n'en lit aucun.
pub fn json_strict(texte: &str) -> String {
    let mut out = String::with_capacity(texte.len());
    let (mut dans_chaine, mut echappe) = (false, false);
    let mut reste = texte;
    while let Some(c) = reste.chars().next() {
        if dans_chaine {
            if echappe {
                echappe = false;
            } else if c == '\\' {
                echappe = true;
            } else if c == '"' {
                dans_chaine = false;
            }
        } else if c == '"' {
            dans_chaine = true;
        } else if let Some(m) = ["-Infinity", "Infinity", "NaN"]
            .into_iter()
            .find(|m| reste.starts_with(m))
        {
            out.push_str("null");
            reste = &reste[m.len()..];
            continue;
        }
        out.push(c);
        reste = &reste[c.len_utf8()..];
    }
    out
}

fn lire_json(p: &Path) -> Result<Value, Erreur> {
    let s = fs::read_to_string(p).map_err(|e| Erreur::Fichier(p.to_path_buf(), e))?;
    serde_json::from_str(&json_strict(&s))
        .map_err(|e| Erreur::Format(format!("{} : {e}", p.display())))
}

pub fn gate_path(racine: &Path, porte: &str) -> PathBuf {
    racine
        .join("locked")
        .join("gates")
        .join(format!("{porte}.json"))
}

pub fn block_path(racine: &Path, bloc: &str) -> PathBuf {
    racine.join("locked").join(format!("{bloc}.enc.json"))
}

/// Le dossier qui contient `locked/gates`, en remontant depuis `depart`.
pub fn trouver_racine(depart: &Path) -> Option<PathBuf> {
    depart
        .ancestors()
        .find(|d| d.join("locked").join("gates").is_dir())
        .map(Path::to_path_buf)
}

/// Pour un bloc pas encore scellé : la porte qui y mène accepte-t-elle cette clé ?
/// `None` si aucune porte n'y mène.
pub fn cle_du_bloc_non_scelle(
    racine: &Path,
    bloc: &str,
    cle: &str,
) -> Result<Option<bool>, Erreur> {
    let dossier = racine.join("locked").join("gates");
    let mut portes: Vec<PathBuf> = fs::read_dir(&dossier)
        .map_err(|e| Erreur::Fichier(dossier.clone(), e))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    portes.sort();
    for p in portes {
        let porte = lire_json(&p)?;
        if porte.get("bloc_suivant").and_then(Value::as_str) == Some(bloc) {
            return key_matches(&normalize_key(cle), champ(&porte, "cle")?).map(Some);
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------- archive

/// Un nom d'archive sûr : relatif, sans « .. », sans racine ni lecteur.
fn chemin_sur(nom: &Path) -> bool {
    nom.components().next().is_some() && nom.components().all(|c| matches!(c, Component::Normal(_)))
}

/// Lit toute l'archive avant d'écrire quoi que ce soit : une seule entrée refusée, et rien
/// n'est extrait (comme `core.open_block`).
fn entrees(tar_gz: &[u8]) -> Result<Vec<(String, Vec<u8>)>, Erreur> {
    let illisible = |_| Erreur::ArchiveIllisible;
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(tar_gz));
    let mut out = Vec::new();
    for e in archive.entries().map_err(illisible)? {
        let mut e = e.map_err(illisible)?;
        let genre = e.header().entry_type();
        if genre.is_pax_global_extensions() {
            continue; // consommé par tarfile aussi, jamais un membre
        }
        let chemin = e.path().map_err(illisible)?.into_owned();
        let nom = chemin.to_string_lossy().replace('\\', "/");
        let fichier = genre.is_file() || genre == tar::EntryType::Continuous;
        if !fichier || !chemin_sur(&chemin) {
            return Err(Erreur::EntreeRefusee(nom));
        }
        let mut octets = Vec::with_capacity(e.size() as usize);
        e.read_to_end(&mut octets).map_err(illisible)?;
        out.push((nom, octets));
    }
    Ok(out)
}

const IMAGE_MIME: [(&str, &str); 5] = [
    ("png", "image/png"),
    ("jpg", "image/jpeg"),
    ("jpeg", "image/jpeg"),
    ("webp", "image/webp"),
    ("svg", "image/svg+xml"),
];

fn mime(rel: &str) -> Option<&'static str> {
    let nom = rel.rsplit('/').next().unwrap_or(rel);
    // comme Path.suffix (Python 3.12) : un point ni en tête ni en fin du nom
    let i = nom.rfind('.')?;
    if i == 0 || i + 1 == nom.len() {
        return None;
    }
    let ext = nom[i + 1..].to_lowercase();
    IMAGE_MIME.iter().find(|(e, _)| *e == ext).map(|(_, m)| *m)
}

fn mot(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// `captures/...` qui suit `src="../` : le motif `(?:[\w-]+/)*[\w.-]+` de pagebuild.
fn motif_capture(reste: &str) -> bool {
    let segments: Vec<&str> = reste.split('/').collect();
    let (dernier, dossiers) = segments
        .split_last()
        .expect("split rend au moins un morceau");
    dossiers
        .iter()
        .all(|s| !s.is_empty() && s.chars().all(|c| mot(c) || c == '-'))
        && !dernier.is_empty()
        && dernier.chars().all(|c| mot(c) || c == '.' || c == '-')
}

/// Remplace chaque `src="../captures/X"` par une URL `data:` (comme `pagebuild.inline_captures`).
/// `lire("captures/X")` rend les octets, ou `None` : le lien reste alors tel quel et le chemin
/// est rendu dans la liste des manquants.
pub fn inline_captures(
    page: &str,
    lire: impl Fn(&str) -> Option<Vec<u8>>,
) -> (String, Vec<String>) {
    const DEBUT: &str = "src=\"../";
    let mut sortie = String::with_capacity(page.len());
    let mut manquants = Vec::new();
    let mut reste = page;
    while let Some(i) = reste.find(DEBUT) {
        let apres = &reste[i + DEBUT.len()..];
        let remplacement = apres.find('"').and_then(|fin| {
            let rel = &apres[..fin];
            let chemin = rel.strip_prefix("captures/")?;
            if !motif_capture(chemin) {
                return None;
            }
            let lu = mime(rel)
                .filter(|_| !rel.split('/').any(|s| s == ".."))
                .and_then(|m| {
                    lire(rel).map(|o| {
                        format!(
                            "src=\"data:{m};base64,{}\" data-capture=\"{rel}\"",
                            B64.encode(o)
                        )
                    })
                });
            if lu.is_none() {
                manquants.push(rel.to_string());
            }
            Some((lu, DEBUT.len() + fin + 1))
        });
        match remplacement {
            Some((Some(html), longueur)) => {
                sortie.push_str(&reste[..i]);
                sortie.push_str(&html);
                reste = &reste[i + longueur..];
            }
            Some((None, longueur)) => {
                sortie.push_str(&reste[..i + longueur]);
                reste = &reste[i + longueur..];
            }
            None => {
                sortie.push_str(&reste[..i + 1]);
                reste = &reste[i + 1..];
            }
        }
    }
    sortie.push_str(reste);
    (sortie, manquants)
}

/// Lit `dest/captures/...` ; `None` si absent ou hors de `dest`.
fn lecteur_captures(dest: &Path) -> impl Fn(&str) -> Option<Vec<u8>> + '_ {
    move |rel: &str| {
        let base = dest.canonicalize().ok()?;
        let p = dest.join(rel).canonicalize().ok()?;
        (p.starts_with(&base) && p != base && p.is_file())
            .then(|| fs::read(&p).ok())
            .flatten()
    }
}

/// Vérifie la clé et extrait le bloc dans `dest` ; rend les noms extraits, dans l'ordre de
/// l'archive. Les guides extraits reçoivent leurs captures en URL `data:`, pour s'afficher
/// complets même ouverts seuls.
pub fn open_block(
    racine: &Path,
    bloc: &str,
    cle: &str,
    dest: &Path,
) -> Result<Vec<String>, Erreur> {
    let chemin = block_path(racine, bloc);
    if !chemin.is_file() {
        return Err(Erreur::NonScelle);
    }
    let rec = lire_json(&chemin)?;
    let porte = lire_json(&gate_path(racine, texte(&rec, "ouvert_par")?))?;
    let cle = normalize_key(cle);
    if !key_matches(&cle, champ(&porte, "cle")?)? {
        return Err(Erreur::CleIncorrecte);
    }
    let tar_gz = unseal(champ(&rec, "archive")?, &cle)?.ok_or(Erreur::ArchiveIllisible)?;
    let fichiers = entrees(&tar_gz)?;
    for (nom, octets) in &fichiers {
        let cible = dest.join(nom);
        if let Some(parent) = cible.parent() {
            fs::create_dir_all(parent).map_err(|e| Erreur::Fichier(parent.to_path_buf(), e))?;
        }
        fs::write(&cible, octets).map_err(|e| Erreur::Fichier(cible.clone(), e))?;
    }
    let lire = lecteur_captures(dest);
    for (nom, octets) in &fichiers {
        if nom.starts_with("guides/") && nom.ends_with(".html") {
            let page = String::from_utf8_lossy(octets);
            let (html, _) = inline_captures(&page, &lire);
            let cible = dest.join(nom);
            fs::write(&cible, html).map_err(|e| Erreur::Fichier(cible, e))?;
        }
    }
    Ok(fichiers.into_iter().map(|(nom, _)| nom).collect())
}

// ---------------------------------------------------------------- état de l'élève

/// `AAAA-MM-JJ` du jour numéro `jours` depuis le 1970-01-01 (calendrier grégorien).
pub fn date_civile(jours: i64) -> String {
    // H. Hinnant, « chrono-Compatible Low-Level Date Algorithms », civil_from_days
    let z = jours + 719_468;
    let ere = z.div_euclid(146_097);
    let jde = z.rem_euclid(146_097); // jour de l'ère, [0, 146096]
    let ade = (jde - jde / 1_460 + jde / 36_524 - jde / 146_096) / 365; // année de l'ère
    let jda = jde - (365 * ade + ade / 4 - ade / 100); // jour de l'année (mars = 0)
    let mp = (5 * jda + 2) / 153;
    let jour = jda - (153 * mp + 2) / 5 + 1;
    let mois = if mp < 10 { mp + 3 } else { mp - 9 };
    let annee = ade + ere * 400 + i64::from(mois <= 2);
    format!("{annee:04}-{mois:02}-{jour:02}")
}

/// La date du jour en temps universel (porte.py écrit la date locale : au plus un jour d'écart).
pub fn date_du_jour_utc() -> String {
    let s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    date_civile(s.div_euclid(86_400))
}

/// Note `etat["_ouvertures"][bloc] = date`, au format de porte.py (indentation 1, accents gardés).
pub fn noter_ouverture(fichier: &Path, bloc: &str, date: &str) -> io::Result<()> {
    let mut etat: Value = match fs::read_to_string(fichier) {
        Ok(s) => serde_json::from_str(&s).map_err(io::Error::other)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Value::Object(Default::default()),
        Err(e) => return Err(e),
    };
    let objet = etat
        .as_object_mut()
        .ok_or_else(|| io::Error::other("état : objet JSON attendu"))?;
    let ouvertures = objet
        .entry("_ouvertures")
        .or_insert_with(|| Value::Object(Default::default()));
    ouvertures
        .as_object_mut()
        .ok_or_else(|| io::Error::other("« _ouvertures » : objet JSON attendu"))?
        .insert(bloc.to_string(), Value::String(date.to_string()));
    let mut texte = String::new();
    json_python(&etat, 0, &mut texte);
    if let Some(parent) = fichier.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(fichier, texte)
}

/// `json.dumps(v, indent=1, ensure_ascii=False)` : mêmes retours à la ligne, mêmes séparateurs.
fn json_python(v: &Value, niveau: usize, out: &mut String) {
    let marge = |n: usize| format!("\n{}", " ".repeat(n));
    match v {
        Value::Object(m) if !m.is_empty() => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                out.push_str(if i == 0 { "" } else { "," });
                out.push_str(&marge(niveau + 1));
                out.push_str(&Value::String(k.clone()).to_string());
                out.push_str(": ");
                json_python(x, niveau + 1, out);
            }
            out.push_str(&marge(niveau));
            out.push('}');
        }
        Value::Array(a) if !a.is_empty() => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                out.push_str(if i == 0 { "" } else { "," });
                out.push_str(&marge(niveau + 1));
                json_python(x, niveau + 1, out);
            }
            out.push_str(&marge(niveau));
            out.push(']');
        }
        // {} et [] vides, textes (échappés comme Python), nombres, booléens, null
        autre => out.push_str(&autre.to_string()),
    }
}
