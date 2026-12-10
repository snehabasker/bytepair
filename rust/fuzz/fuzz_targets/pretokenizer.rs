//! Differential: the regular (DFA) pre-tokenizer must split exactly like fancy-regex.
#![no_main]
use bytepair_core::pretok::{PreTokenizer, CL100K, O200K, QWEN2, R50K};
use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;

static PRETOK: OnceLock<Vec<(PreTokenizer, PreTokenizer)>> = OnceLock::new();

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else { return };
    let pairs = PRETOK.get_or_init(|| {
        [R50K, CL100K, O200K, QWEN2]
            .iter()
            .map(|p| (PreTokenizer::new(p).unwrap(), PreTokenizer::fancy(p).unwrap()))
            .collect()
    });
    for (fast, fancy) in pairs {
        let (Ok(a), Ok(b)) = (fast.pieces(text), fancy.pieces(text)) else { continue };
        assert_eq!(a, b, "{text:?}");
        assert_eq!(a.concat(), text); // pieces tile the input
    }
});
