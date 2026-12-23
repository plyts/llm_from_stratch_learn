//! Des ids au texte. vocab.json écrit chaque token avec un alphabet de 256 caractères
//! imprimables, un par octet : on repasse des caractères aux octets, puis des octets au texte.
//!
//! Le sens inverse (texte → ids) demande le BPE de S1-1 et la découpe de GPT-2 : pas dans ce
//! module ; l'invite arrive en ids (tiktoken en Python, voir le guide).

use crate::{Error, json};
use std::collections::HashMap;
use std::path::Path;

/// Octets que vocab.json écrit tels quels : ! à ~, ¡ à ¬, ® à ÿ.
fn imprimable(b: u8) -> bool {
    matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF)
}

/// L'octet `b` tel que vocab.json l'écrit. Les octets imprimables ! à ~, ¡ à ¬, ® à ÿ gardent leur
/// caractère ; les 68 autres prennent, dans l'ordre, les caractères 256, 257… (l'espace : « Ġ »).
pub fn byte_to_char(b: u8) -> char {
    if imprimable(b) {
        return char::from(b);
    }
    let rang = (0..b).filter(|&x| !imprimable(x)).count() as u32;
    char::from_u32(256 + rang).unwrap_or(char::REPLACEMENT_CHARACTER) // 256 à 323 : toujours valides
}

pub struct Decoder {
    tokens: Vec<Vec<u8>>,
}

impl Decoder {
    /// Lit un vocab.json : chaque id de 0 à n − 1 une fois, chaque caractère dans l'alphabet.
    pub fn from_vocab_json(text: &str) -> Result<Self, Error> {
        let octet_de: HashMap<char, u8> = (0..=255u8).map(|b| (byte_to_char(b), b)).collect();
        let racine = json::parse(text)?;
        let objet = racine
            .as_object()
            .ok_or_else(|| Error::Format("vocab : objet JSON attendu".into()))?;
        let n = objet.len();
        let mut tokens: Vec<Option<Vec<u8>>> = vec![None; n];
        for (texte, id) in objet {
            let id = id
                .as_usize()
                .filter(|&i| i < n)
                .ok_or_else(|| Error::Format(format!("vocab : id invalide pour {texte:?}")))?;
            let octets = texte
                .chars()
                .map(|c| {
                    octet_de.get(&c).copied().ok_or_else(|| {
                        Error::Format(format!("vocab : {c:?} hors de l'alphabet de GPT-2"))
                    })
                })
                .collect::<Result<Vec<u8>, _>>()?;
            if tokens[id].replace(octets).is_some() {
                return Err(Error::Format(format!("vocab : id {id} en double")));
            }
        }
        // n clés, n ids distincts tous < n : chaque id de 0 à n − 1 est là
        Ok(Self {
            tokens: tokens.into_iter().flatten().collect(),
        })
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::from_vocab_json(&std::fs::read_to_string(path)?)
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn token_bytes(&self, id: usize) -> Option<&[u8]> {
        self.tokens.get(id).map(Vec::as_slice)
    }

    /// Les octets des tokens mis bout à bout, puis lus en UTF-8 ; une suite invalide devient
    /// « � » (U+FFFD), comme `bytes.decode("utf-8", errors="replace")` en Python.
    pub fn decode(&self, ids: &[usize]) -> Result<String, Error> {
        let mut octets = Vec::new();
        for &id in ids {
            let t = self.token_bytes(id).ok_or(Error::Token {
                id,
                vocab: self.len(),
            })?;
            octets.extend_from_slice(t);
        }
        Ok(String::from_utf8_lossy(&octets).into_owned())
    }
}
