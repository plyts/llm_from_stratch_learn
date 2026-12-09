//! I-1 : petites fonctions utilitaires testées, première prise de contact avec `cargo test`.

/// Extrait `(majeur, mineur, correctif)` d'une chaîne comme `"rustc 1.97.0 (abc 2026-07-07)"`.
///
/// Renvoie `None` si aucun motif `a.b` numérique n'est trouvé.
pub fn parse_version(text: &str) -> Option<(u32, u32, u32)> {
    text.split_whitespace().find_map(|tok| {
        let mut it = tok.split('.');
        let major = it.next()?.parse().ok()?;
        let minor = it.next()?.parse().ok()?;
        let patch = it
            .next()
            .map(|p| {
                p.chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect::<String>()
            })
            .and_then(|p| p.parse().ok())
            .unwrap_or(0);
        Some((major, minor, patch))
    })
}

/// Taille en octets d'un tenseur dense de `numel` éléments de `bytes_per_elem` octets.
pub fn tensor_bytes(shape: &[usize], bytes_per_elem: usize) -> usize {
    shape.iter().product::<usize>() * bytes_per_elem
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_rustc_line() {
        assert_eq!(
            parse_version("rustc 1.97.0 (2d8144b78 2026-07-07)"),
            Some((1, 97, 0))
        );
    }

    #[test]
    fn parse_python_line() {
        assert_eq!(parse_version("Python 3.12.13"), Some((3, 12, 13)));
        assert_eq!(parse_version("2.15.0+cpu"), Some((2, 15, 0)));
    }

    #[test]
    fn parse_none() {
        assert_eq!(parse_version("pas de version ici"), None);
    }

    #[test]
    fn bytes_of_gpt2_wte() {
        // wte de GPT-2 124M : 50257 x 768 float32
        assert_eq!(tensor_bytes(&[50257, 768], 4), 154_389_504);
    }
}
