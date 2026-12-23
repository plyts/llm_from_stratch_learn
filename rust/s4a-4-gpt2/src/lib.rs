//! S4a-4 : un petit GPT-2 sur CPU, en Rust, sans dépendance.
//!
//! - `json` : un lecteur JSON minimal (l'en-tête d'un safetensors, le vocab.json de GPT-2) ;
//! - `safetensors` : lire l'en-tête, puis un tenseur f32 à la demande ;
//! - `model` : les poids de GPT-2 au format publié par OpenAI, le calcul avant, le cache KV ;
//! - `generate` : choisir le token suivant (glouton, ou tiré avec température et top-k) ;
//! - `tokenizer` : repasser des ids aux octets, puis au texte.

pub mod generate;
pub mod json;
pub mod model;
pub mod safetensors;
pub mod tokenizer;

pub use generate::{Sampler, SplitMix64, argmax, generate, greedy};
pub use json::Json;
pub use model::{Block, Config, Gpt2, KvCache, attention, gelu, layer_norm, linear};
pub use safetensors::{SafeTensors, TensorInfo};
pub use tokenizer::{Decoder, byte_to_char};

use std::fmt;

/// Tout ce qui peut mal tourner, du fichier au token.
#[derive(Debug)]
pub enum Error {
    /// Lecture du fichier.
    Io(std::io::Error),
    /// JSON mal formé : position (en octets depuis le début du texte) et raison.
    Json { pos: usize, msg: String },
    /// Fichier safetensors ou vocabulaire incohérent.
    Format(String),
    /// Tenseur absent du fichier.
    Missing(String),
    /// Tenseur présent, mais d'une autre forme que celle attendue.
    Shape {
        name: String,
        expected: Vec<usize>,
        found: Vec<usize>,
    },
    /// Type de nombres que ce lecteur ne convertit pas en f32.
    DType { name: String, dtype: String },
    /// Plus de tokens que la fenêtre de contexte du modèle.
    Context { len: usize, max: usize },
    /// Un id hors du vocabulaire.
    Token { id: usize, vocab: usize },
    /// Un réglage impossible (température, top-k, nombre de têtes, aucun token…).
    Param(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "lecture : {e}"),
            Error::Json { pos, msg } => write!(f, "JSON, octet {pos} : {msg}"),
            Error::Format(quoi) => write!(f, "fichier incohérent : {quoi}"),
            Error::Missing(nom) => write!(f, "tenseur absent : {nom}"),
            Error::Shape {
                name,
                expected,
                found,
            } => write!(f, "{name} : forme {found:?}, {expected:?} attendue"),
            Error::DType { name, dtype } => write!(f, "{name} : type {dtype}, F32 attendu"),
            Error::Context { len, max } => {
                write!(f, "{len} tokens : la fenêtre de contexte en prend {max}")
            }
            Error::Token { id, vocab } => write!(f, "id {id} hors du vocabulaire ({vocab} tokens)"),
            Error::Param(quoi) => write!(f, "réglage impossible : {quoi}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
