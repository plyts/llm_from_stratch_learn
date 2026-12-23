//! Un lecteur JSON minimal, écrit à la main : assez pour l'en-tête d'un safetensors et le
//! vocab.json de GPT-2 (50 257 clés, 35 908 échappements \uXXXX).
//!
//! Descente récursive : une fonction par sorte de valeur. La profondeur est bornée (64 niveaux) :
//! un texte de 100 000 « [ » donne une erreur, pas un débordement de pile (leçon d'ERR-0041).

use crate::Error;

/// Une valeur JSON. Un objet garde l'ordre de ses clés.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    /// La valeur de `key` si `self` est un objet qui la contient.
    pub fn get(&self, key: &str) -> Option<&Json> {
        self.as_object()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Number(x) => Some(*x),
            _ => None,
        }
    }

    /// Un entier naturel exact (tailles et décalages d'un safetensors) ; `None` sinon. Un f64
    /// représente exactement tout entier jusqu'à 2⁵³ : bien au-delà des 548 Mo du vrai fichier.
    pub fn as_usize(&self) -> Option<usize> {
        let x = self.as_f64()?;
        (x >= 0.0 && x.fract() == 0.0 && x <= 9_007_199_254_740_992.0).then_some(x as usize)
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Object(m) => Some(m),
            _ => None,
        }
    }
}

const MAX_DEPTH: usize = 64;

/// Lit un texte JSON entier (une seule valeur, des blancs autour au plus).
pub fn parse(text: &str) -> Result<Json, Error> {
    let mut p = Parser {
        s: text.as_bytes(),
        i: 0,
    };
    let v = p.value(0)?;
    p.ws();
    if p.i != p.s.len() {
        return Err(p.err("texte après la valeur"));
    }
    Ok(v)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn err(&self, msg: &str) -> Error {
        Error::Json {
            pos: self.i,
            msg: msg.to_string(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.peek() {
            self.i += 1;
        }
    }

    fn eat(&mut self, b: u8) -> Result<(), Error> {
        if self.peek() == Some(b) {
            self.i += 1;
            Ok(())
        } else {
            Err(self.err(&format!("« {} » attendu", b as char)))
        }
    }

    fn value(&mut self, depth: usize) -> Result<Json, Error> {
        if depth > MAX_DEPTH {
            return Err(self.err("imbrication de plus de 64 niveaux"));
        }
        self.ws();
        match self.peek() {
            None => Err(self.err("fin du texte, valeur attendue")),
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b't') => self.literal("true", Json::Bool(true)),
            Some(b'f') => self.literal("false", Json::Bool(false)),
            Some(b'n') => self.literal("null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(_) => Err(self.err("valeur attendue")),
        }
    }

    fn literal(&mut self, word: &str, v: Json) -> Result<Json, Error> {
        if self.s[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            Err(self.err("valeur inconnue"))
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, Error> {
        self.eat(b'{')?;
        let mut m = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Json::Object(m));
        }
        loop {
            self.ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("clé attendue"));
            }
            let k = self.string()?;
            self.ws();
            self.eat(b':')?;
            let v = self.value(depth + 1)?;
            m.push((k, v));
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Json::Object(m));
                }
                _ => return Err(self.err("« , » ou « } » attendu")),
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Json, Error> {
        self.eat(b'[')?;
        let mut v = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Json::Array(v));
        }
        loop {
            v.push(self.value(depth + 1)?);
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(Json::Array(v));
                }
                _ => return Err(self.err("« , » ou « ] » attendu")),
            }
        }
    }

    fn digits(&mut self) -> Result<(), Error> {
        let debut = self.i;
        while let Some(b'0'..=b'9') = self.peek() {
            self.i += 1;
        }
        if self.i == debut {
            Err(self.err("chiffre attendu"))
        } else {
            Ok(())
        }
    }

    /// -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)? : la grammaire de JSON, plus stricte que
    /// celle de `f64::from_str` (ni « .5 », ni « 1. », ni zéro en tête).
    fn number(&mut self) -> Result<Json, Error> {
        let debut = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        match self.peek() {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => self.digits()?,
            _ => return Err(self.err("chiffre attendu")),
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            self.digits()?;
        }
        if let Some(b'e' | b'E') = self.peek() {
            self.i += 1;
            if let Some(b'+' | b'-') = self.peek() {
                self.i += 1;
            }
            self.digits()?;
        }
        // que de l'ASCII entre debut et i : la conversion en &str ne peut pas échouer
        let texte = std::str::from_utf8(&self.s[debut..self.i]).unwrap_or_default();
        texte.parse().map(Json::Number).map_err(|_| Error::Json {
            pos: debut,
            msg: "nombre illisible".to_string(),
        })
    }

    fn string(&mut self) -> Result<String, Error> {
        self.eat(b'"')?;
        let mut out = String::new();
        loop {
            // les octets sans guillemet, antislash ni contrôle, recopiés d'un bloc : le texte vient
            // d'un &str, et on ne coupe que devant un octet ASCII, donc jamais dans un caractère
            let debut = self.i;
            while let Some(b) = self.peek() {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.i += 1;
            }
            out.push_str(std::str::from_utf8(&self.s[debut..self.i]).unwrap_or_default());
            match self.peek() {
                None => return Err(self.err("chaîne non fermée")),
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.i += 1;
                    self.escape(&mut out)?;
                }
                Some(_) => return Err(self.err("caractère de contrôle dans une chaîne")),
            }
        }
    }

    fn escape(&mut self, out: &mut String) -> Result<(), Error> {
        let Some(c) = self.peek() else {
            return Err(self.err("échappement coupé"));
        };
        self.i += 1;
        match c {
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'/' => out.push('/'),
            b'b' => out.push('\u{8}'),
            b'f' => out.push('\u{c}'),
            b'n' => out.push('\n'),
            b'r' => out.push('\r'),
            b't' => out.push('\t'),
            b'u' => {
                let haut = self.hex4()?;
                let code = if (0xD800..0xDC00).contains(&haut) {
                    // première moitié d'une paire de substitution UTF-16 : la seconde doit suivre
                    if !self.s[self.i..].starts_with(b"\\u") {
                        return Err(self.err("demi-paire UTF-16 seule"));
                    }
                    self.i += 2;
                    let bas = self.hex4()?;
                    if !(0xDC00..0xE000).contains(&bas) {
                        return Err(self.err("demi-paire UTF-16 seule"));
                    }
                    0x10000 + ((haut - 0xD800) << 10) + (bas - 0xDC00)
                } else {
                    haut
                };
                // une seconde moitié seule (DC00 à DFFF) n'est pas un caractère
                let ch = char::from_u32(code).ok_or_else(|| self.err("demi-paire UTF-16 seule"))?;
                out.push(ch);
            }
            _ => {
                self.i -= 1;
                return Err(self.err("échappement inconnu"));
            }
        }
        Ok(())
    }

    fn hex4(&mut self) -> Result<u32, Error> {
        match self.s.get(self.i..self.i + 4) {
            Some(h) if h.iter().all(u8::is_ascii_hexdigit) => {
                let v = h.iter().fold(0, |acc, &c| {
                    acc * 16 + (c as char).to_digit(16).unwrap_or(0)
                });
                self.i += 4;
                Ok(v)
            }
            _ => Err(self.err("quatre chiffres hexadécimaux attendus après \\u")),
        }
    }
}
