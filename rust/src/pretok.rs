//! Pre-tokenization: split text into the pieces BPE runs on.
//!
//! The tiktoken patterns need a backtracking engine (`fancy-regex`) for two features only:
//! - possessive quantifiers (`++`, `?+`, `{1,3}+`): in these patterns they never change the match,
//!   because each one sits between disjoint character classes or before `$` (end of text), so
//!   backtracking into them can never produce a different successful match; they exist for
//!   backtracking speed. Plain greedy quantifiers give identical pieces;
//! - the look-ahead in `\s+(?!\S)`: a whitespace run followed by a non-space keeps its last
//!   whitespace character for the next piece (so " world" gets its leading space). This is
//!   emulated after the match: the regex ends in a plain `\s+`, and when that alternative matched
//!   a run of more than one character that is followed by more text, the last character is
//!   given back.
//!
//! With both gone, the pattern is regular and runs on the `regex` crate's DFA. The known
//! patterns get this fast path; any other pattern uses fancy-regex unchanged. Equivalence is
//! checked by differential tests (here, in Python, and by the fuzz target).

use fancy_regex::Regex as FancyRegex;
use regex_automata::{meta, Anchored, Input};

pub const R50K: &str =
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s";
pub const CL100K: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s";
pub const O200K: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    "|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    "|",
    r"\p{N}{1,3}",
    "|",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
    "|",
    r"\s*[\r\n]+",
    "|",
    r"\s+(?!\S)",
    "|",
    r"\s+",
);

/// Qwen2 / Qwen2.5 (`tokenizer.json`): like cl100k, but single digits and no possessives.
pub const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// (pattern, regular equivalent, whether an earlier alternative already takes whitespace runs
/// containing a newline)
const FAST: [(&str, &str, bool); 4] = [
    (
        R50K,
        r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+",
        false,
    ),
    (
        CL100K,
        r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s+$|\s*[\r\n]|\s+",
        true,
    ),
    (
        O200K,
        concat!(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
            "|",
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
            "|",
            r"\p{N}{1,3}",
            "|",
            r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
            "|",
            r"\s*[\r\n]+",
            "|",
            r"\s+",
        ),
        true,
    ),
    (
        QWEN2,
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+",
        true,
    ),
];

pub struct Scratch(Option<meta::Cache>);

pub enum PreTokenizer {
    Fancy(Box<FancyRegex>),
    Fast { re: meta::Regex, newline_alt: bool },
}

impl PreTokenizer {
    /// Fast path for the known tiktoken patterns, fancy-regex for anything else.
    pub fn new(pattern: &str) -> Result<Self, String> {
        if let Some((_, fast, newline_alt)) = FAST.iter().find(|(p, _, _)| *p == pattern) {
            let re = meta::Regex::new(fast).map_err(|e| e.to_string())?;
            return Ok(Self::Fast {
                re,
                newline_alt: *newline_alt,
            });
        }
        Self::fancy(pattern)
    }

    pub fn fancy(pattern: &str) -> Result<Self, String> {
        Ok(Self::Fancy(Box::new(
            FancyRegex::new(pattern).map_err(|e| e.to_string())?,
        )))
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::Fancy(_) => "fancy",
            Self::Fast { .. } => "fast",
        }
    }

    /// Per-thread scratch space for the fast path. Without one, searches borrow a cache from
    /// the regex's internal pool, which contends when many threads encode at once.
    pub fn scratch(&self) -> Scratch {
        match self {
            Self::Fast { re, .. } => Scratch(Some(re.create_cache())),
            Self::Fancy(_) => Scratch(None),
        }
    }

    /// Call `f` on each piece, in order.
    pub fn for_each<'t>(&self, text: &'t str, f: impl FnMut(&'t str)) -> Result<(), String> {
        self.for_each_with(None, text, f)
    }

    pub fn for_each_with<'t>(
        &self,
        mut scratch: Option<&mut Scratch>,
        text: &'t str,
        mut f: impl FnMut(&'t str),
    ) -> Result<(), String> {
        match self {
            Self::Fancy(re) => {
                for m in re.find_iter(text) {
                    f(m.map_err(|e| e.to_string())?.as_str());
                }
            }
            Self::Fast { re, newline_alt } => {
                let mut pos = 0;
                // The patterns match any character, so every piece starts where the previous
                // one ended: an anchored search skips the work of finding the match start.
                // (The unanchored fallback only runs if that invariant ever fails.)
                let mut next = |pos: usize| {
                    let input = Input::new(text).range(pos..);
                    let anchored = input.clone().anchored(Anchored::Yes);
                    match scratch.as_mut().and_then(|s| s.0.as_mut()) {
                        Some(cache) => re
                            .search_with(cache, &anchored)
                            .or_else(|| re.search_with(cache, &input)),
                        None => re.search(&anchored).or_else(|| re.search(&input)),
                    }
                };
                while pos < text.len() {
                    let Some(m) = next(pos) else { break };
                    let (start, mut end) = (m.start(), m.end());
                    if end < text.len() {
                        let piece = &text[start..end];
                        if is_lookahead_run(piece, *newline_alt) {
                            // \s+(?!\S): give the last whitespace char back (if one remains)
                            let last = piece.char_indices().next_back().map_or(0, |(i, _)| i);
                            if last > 0 {
                                end = start + last;
                            }
                        }
                    }
                    f(&text[start..end]);
                    pos = end;
                }
            }
        }
        Ok(())
    }

    pub fn pieces<'t>(&self, text: &'t str) -> Result<Vec<&'t str>, String> {
        let mut out = Vec::new();
        self.for_each(text, |p| out.push(p))?;
        Ok(out)
    }
}

/// Did this match come from the final `\s+` alternative? It is all whitespace, and (when an
/// earlier alternative handles newlines) contains no newline.
#[inline]
fn is_lookahead_run(piece: &str, newline_alt: bool) -> bool {
    // cheap reject first: most pieces end in a letter, digit or punctuation
    if !piece.chars().next_back().is_some_and(char::is_whitespace) {
        return false;
    }
    piece
        .chars()
        .all(|c| c.is_whitespace() && !(newline_alt && (c == '\n' || c == '\r')))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALPHABET: &[&str] = &[
        "a", "Z", "é", "ß", "東", "\u{301}", "1", "٣", " ", "  ", "\t", "\n", "\r", "\r\n",
        "\u{a0}", "\u{3000}", "\u{2028}", "'", "'s", "'LL", "!", ".", "/", "-", "🙂", "_",
        "\u{200b}", "x\n", " \n ",
    ];

    fn random_text(rnd: &mut impl FnMut(u64) -> u64) -> String {
        (0..rnd(24))
            .map(|_| ALPHABET[rnd(ALPHABET.len() as u64) as usize])
            .collect()
    }

    #[test]
    fn fast_matches_fancy_randomized() {
        let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
        let mut rnd = |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % m
        };
        for pat in [R50K, CL100K, O200K, QWEN2] {
            let fast = PreTokenizer::new(pat).unwrap();
            let fancy = PreTokenizer::fancy(pat).unwrap();
            assert_eq!(fast.kind(), "fast");
            for _ in 0..20_000 {
                let text = random_text(&mut rnd);
                assert_eq!(
                    fast.pieces(&text).unwrap(),
                    fancy.pieces(&text).unwrap(),
                    "{text:?}"
                );
            }
        }
    }

    #[test]
    fn lookahead_examples() {
        let p = PreTokenizer::new(CL100K).unwrap();
        assert_eq!(p.pieces("a   b").unwrap(), vec!["a", "  ", " b"]);
        assert_eq!(
            p.pieces("a \n\n  b").unwrap(),
            vec!["a", " \n\n", " ", " b"]
        );
        assert_eq!(p.pieces("a  ").unwrap(), vec!["a", "  "]);
        let r = PreTokenizer::new(R50K).unwrap();
        assert_eq!(r.pieces("x\n\n y").unwrap(), vec!["x", "\n\n", " y"]);
    }

    #[test]
    fn unknown_pattern_uses_fancy() {
        assert_eq!(PreTokenizer::new(r"\w+(?!x)").unwrap().kind(), "fancy");
        assert!(PreTokenizer::new("(").is_err());
    }
}
