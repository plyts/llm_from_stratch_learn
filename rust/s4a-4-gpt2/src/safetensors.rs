//! Le format safetensors : 8 octets (n, entier non signé little-endian), n octets d'en-tête JSON
//! {nom: {dtype, shape, data_offsets}}, puis les données brutes. Les décalages comptent depuis le
//! début des données, pas du fichier.
//!
//! L'en-tête est lu et vérifié une fois ; chaque tenseur se lit ensuite à la demande, en se
//! plaçant à son début (`Seek`) : le fichier n'est jamais chargé en entier (548 Mo pour GPT-2).

use crate::{Error, Json, json};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

/// Un en-tête plus long que ça est refusé (c'est la limite du format : 100 Mo).
pub const MAX_HEADER: u64 = 100_000_000;

/// Ce que l'en-tête dit d'un tenseur : type, forme, octets [start, end) dans les données.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

/// Taille d'un élément, en octets, pour les types que le format connaît.
fn dtype_size(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "F8_E4M3" | "F8_E5M2" | "I8" | "U8" | "BOOL" => 1,
        _ => return None,
    })
}

/// Un fichier ouvert : l'en-tête est lu et vérifié, les tenseurs se lisent à la demande.
pub struct SafeTensors<R> {
    reader: R,
    data_start: u64,
    pub tensors: BTreeMap<String, TensorInfo>,
    /// Le contenu de « __metadata__ », dans l'ordre du fichier.
    pub metadata: Vec<(String, String)>,
}

impl<R: Read + Seek> SafeTensors<R> {
    /// Lit et vérifie l'en-tête : taille, JSON, chaque tenseur (type connu, forme, octets dans les
    /// données, taille = nombre d'éléments × taille d'un élément), noms uniques.
    pub fn read(mut reader: R) -> Result<Self, Error> {
        let taille = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        if taille < 8 {
            return Err(Error::Format(format!(
                "{taille} octets : moins que les 8 de la longueur d'en-tête"
            )));
        }
        let mut n8 = [0u8; 8];
        reader.read_exact(&mut n8)?;
        let n = u64::from_le_bytes(n8);
        if n > MAX_HEADER || n > taille - 8 {
            return Err(Error::Format(format!(
                "en-tête de {n} octets annoncé, fichier de {taille} octets"
            )));
        }
        let mut entete = vec![0u8; n as usize];
        reader.read_exact(&mut entete)?;
        let texte = String::from_utf8(entete)
            .map_err(|_| Error::Format("en-tête : UTF-8 invalide".to_string()))?;
        let racine = json::parse(&texte)?;
        let objet = racine
            .as_object()
            .ok_or_else(|| Error::Format("en-tête : objet JSON attendu".to_string()))?;
        let donnees = (taille - 8 - n) as usize;
        let mut tensors = BTreeMap::new();
        let mut metadata = Vec::new();
        for (nom, v) in objet {
            if nom == "__metadata__" {
                let paires = v
                    .as_object()
                    .ok_or_else(|| Error::Format("__metadata__ : objet attendu".to_string()))?;
                for (k, x) in paires {
                    let x = x.as_str().ok_or_else(|| {
                        Error::Format(format!("__metadata__.{k} : texte attendu"))
                    })?;
                    metadata.push((k.clone(), x.to_string()));
                }
                continue;
            }
            let info = lire_info(nom, v, donnees)?;
            if tensors.insert(nom.clone(), info).is_some() {
                return Err(Error::Format(format!("{nom} : nom en double")));
            }
        }
        Ok(Self {
            reader,
            data_start: 8 + n,
            tensors,
            metadata,
        })
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo, Error> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::Missing(name.to_string()))
    }

    /// Lit un tenseur F32 (little-endian) ; tout autre type : `Error::DType`.
    pub fn read_f32(&mut self, name: &str) -> Result<Vec<f32>, Error> {
        let info = self.info(name)?;
        if info.dtype != "F32" {
            return Err(Error::DType {
                name: name.to_string(),
                dtype: info.dtype.clone(),
            });
        }
        let (start, longueur) = (info.start as u64, info.end - info.start);
        self.reader.seek(SeekFrom::Start(self.data_start + start))?;
        let mut octets = vec![0u8; longueur];
        self.reader.read_exact(&mut octets)?;
        Ok(octets
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

fn lire_info(nom: &str, v: &Json, donnees: usize) -> Result<TensorInfo, Error> {
    let faux = |quoi: String| Error::Format(format!("{nom} : {quoi}"));
    let dtype = v
        .get("dtype")
        .and_then(Json::as_str)
        .ok_or_else(|| faux("dtype manquant".to_string()))?
        .to_string();
    let shape = v
        .get("shape")
        .and_then(Json::as_array)
        .ok_or_else(|| faux("shape manquante".to_string()))?
        .iter()
        .map(|d| {
            d.as_usize()
                .ok_or_else(|| faux("dimension invalide".to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let decalages = v
        .get("data_offsets")
        .and_then(Json::as_array)
        .ok_or_else(|| faux("data_offsets manquant".to_string()))?;
    let [debut, fin] = decalages else {
        return Err(faux("data_offsets : deux nombres attendus".to_string()));
    };
    let (Some(start), Some(end)) = (debut.as_usize(), fin.as_usize()) else {
        return Err(faux("data_offsets : entiers attendus".to_string()));
    };
    if start > end || end > donnees {
        return Err(faux(format!(
            "octets {start}..{end}, hors des {donnees} octets de données"
        )));
    }
    let taille = dtype_size(&dtype).ok_or_else(|| faux(format!("type {dtype} inconnu")))?;
    let attendu = shape
        .iter()
        .try_fold(taille, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| faux("taille trop grande".to_string()))?;
    if end - start != attendu {
        return Err(faux(format!(
            "{} octets pour la forme {shape:?} en {dtype} : {attendu} attendus",
            end - start
        )));
    }
    Ok(TensorInfo {
        dtype,
        shape,
        start,
        end,
    })
}
