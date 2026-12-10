//! `CoreBpe`: pre-tokenize with the encoding's regex, BPE each piece, split on special tokens.

use crate::bpe::{encode_piece, Rank, Ranks};
use fancy_regex::Regex as FancyRegex;
use rustc_hash::{FxHashMap, FxHashSet};

pub struct CoreBpe {
    ranks: Ranks,
    decoder: FxHashMap<Rank, Vec<u8>>,
    special: FxHashMap<String, Rank>,
    pattern: FancyRegex,
    all_special: Option<regex::Regex>,
}

#[derive(Debug)]
pub enum Error {
    Config(String),
    Regex(String),
    UnknownToken(Rank),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(m) | Error::Regex(m) => f.write_str(m),
            Error::UnknownToken(t) => write!(f, "unknown token id {t}"),
        }
    }
}

/// Alternation of literal tokens, longest first so a prefix never shadows a longer token.
pub fn special_regex<'a>(tokens: impl IntoIterator<Item = &'a str>) -> Option<regex::Regex> {
    let mut toks: Vec<&str> = tokens.into_iter().collect();
    if toks.is_empty() {
        return None;
    }
    toks.sort_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b)));
    let alt: Vec<String> = toks.iter().map(|t| regex::escape(t)).collect();
    Some(regex::Regex::new(&alt.join("|")).expect("escaped literals always compile"))
}

impl CoreBpe {
    pub fn new(
        ranks: Ranks,
        special: FxHashMap<String, Rank>,
        pattern: &str,
    ) -> Result<Self, Error> {
        if let Some(b) = (0..=255u8).find(|b| !ranks.contains_key(&[*b][..])) {
            return Err(Error::Config(format!(
                "mergeable_ranks lacks single byte {b}"
            )));
        }
        let pattern = FancyRegex::new(pattern).map_err(|e| Error::Regex(e.to_string()))?;
        let mut decoder: FxHashMap<Rank, Vec<u8>> =
            ranks.iter().map(|(k, v)| (*v, k.clone())).collect();
        if decoder.len() != ranks.len() {
            return Err(Error::Config("mergeable_ranks has duplicate ranks".into()));
        }
        for (s, r) in &special {
            if decoder.insert(*r, s.as_bytes().to_vec()).is_some() {
                return Err(Error::Config(format!(
                    "special token id {r} collides with a rank"
                )));
            }
        }
        let all_special = special_regex(special.keys().map(String::as_str));
        Ok(Self {
            ranks,
            decoder,
            special,
            pattern,
            all_special,
        })
    }

    pub fn encode_ordinary_into(&self, text: &str, out: &mut Vec<Rank>) -> Result<(), Error> {
        for m in self.pattern.find_iter(text) {
            let m = m.map_err(|e| Error::Regex(e.to_string()))?;
            encode_piece(m.as_str().as_bytes(), &self.ranks, out);
        }
        Ok(())
    }

    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<Rank>, Error> {
        let mut out = Vec::with_capacity(text.len() / 3);
        self.encode_ordinary_into(text, &mut out)?;
        Ok(out)
    }

    /// Encode, mapping each occurrence of an `allowed` special token to its id; everything else
    /// (including non-allowed special tokens) is ordinary text. Checking for *disallowed*
    /// tokens is the caller's job.
    pub fn encode_with_special(
        &self,
        text: &str,
        allowed: &FxHashSet<String>,
    ) -> Result<Vec<Rank>, Error> {
        let built;
        let re = if allowed.len() == self.special.len() {
            self.all_special.as_ref()
        } else {
            built = special_regex(
                allowed
                    .iter()
                    .filter(|t| self.special.contains_key(*t))
                    .map(String::as_str),
            );
            built.as_ref()
        };
        let Some(re) = re else {
            return self.encode_ordinary(text);
        };
        let mut out = Vec::with_capacity(text.len() / 3);
        let mut start = 0;
        for m in re.find_iter(text) {
            self.encode_ordinary_into(&text[start..m.start()], &mut out)?;
            out.push(self.special[m.as_str()]);
            start = m.end();
        }
        self.encode_ordinary_into(&text[start..], &mut out)?;
        Ok(out)
    }

    pub fn decode_bytes(&self, tokens: &[Rank]) -> Result<Vec<u8>, Error> {
        let mut out = Vec::with_capacity(tokens.len() * 4);
        for t in tokens {
            out.extend_from_slice(self.decoder.get(t).ok_or(Error::UnknownToken(*t))?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CL100K: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s";

    fn toy() -> CoreBpe {
        let mut ranks: Ranks = (0..=255u8).map(|b| (vec![b], b as Rank)).collect();
        ranks.insert(b"he".to_vec(), 256);
        ranks.insert(b" w".to_vec(), 257);
        let special = [("<|a|>".to_string(), 300), ("<|a|>x".to_string(), 301)]
            .into_iter()
            .collect();
        CoreBpe::new(ranks, special, CL100K).unwrap()
    }

    #[test]
    fn roundtrip_and_specials() {
        let bpe = toy();
        let ids = bpe.encode_ordinary("he wo").unwrap();
        assert_eq!(ids, vec![256, 257, b'o' as Rank]);
        assert_eq!(bpe.decode_bytes(&ids).unwrap(), b"he wo");
        let all: FxHashSet<String> = ["<|a|>".into(), "<|a|>x".into()].into_iter().collect();
        assert_eq!(bpe.encode_with_special("<|a|>x", &all).unwrap(), vec![301]);
        let one: FxHashSet<String> = ["<|a|>".into()].into_iter().collect();
        assert_eq!(
            bpe.encode_with_special("<|a|>x", &one).unwrap(),
            vec![300, b'x' as Rank]
        );
        assert_eq!(
            bpe.encode_with_special("<|a|>", &FxHashSet::default())
                .unwrap()
                .len(),
            5
        );
    }

    #[test]
    fn rejects_bad_config() {
        let ranks: Ranks = [(b"a".to_vec(), 0)].into_iter().collect();
        assert!(matches!(
            CoreBpe::new(ranks, Default::default(), CL100K),
            Err(Error::Config(_))
        ));
        let ranks: Ranks = (0..=255u8).map(|b| (vec![b], b as Rank)).collect();
        let clash = [("<|x|>".to_string(), 3)].into_iter().collect();
        assert!(CoreBpe::new(ranks.clone(), clash, CL100K).is_err());
        assert!(matches!(
            CoreBpe::new(ranks, Default::default(), "("),
            Err(Error::Regex(_))
        ));
    }

    #[test]
    fn unknown_token() {
        assert!(matches!(
            toy().decode_bytes(&[999_999]),
            Err(Error::UnknownToken(999_999))
        ));
    }
}
