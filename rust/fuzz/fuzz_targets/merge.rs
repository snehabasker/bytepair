//! Differential: the flat-scan and heap BPE merges agree, and parts tile the piece.
#![no_main]
use bytepair_core::bpe::{merge_heap, merge_scan, Ranks};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // first byte: how many vocabulary entries follow; then the entries (length-prefixed),
    // then the piece. Small alphabet so that merges actually happen.
    let Some((&n, mut rest)) = data.split_first() else { return };
    let mut ranks: Ranks = (0..=255u8).map(|b| (vec![b], b as u32)).collect();
    for _ in 0..(n % 48) {
        let Some((&len, tail)) = rest.split_first() else { break };
        let len = 2 + (len % 5) as usize;
        if tail.len() < len {
            break;
        }
        let tok: Vec<u8> = tail[..len].iter().map(|b| b'a' + b % 4).collect();
        let next = ranks.len() as u32;
        ranks.entry(tok).or_insert(next);
        rest = &tail[len..];
    }
    let piece: Vec<u8> = rest.iter().take(512).map(|b| b'a' + b % 4).collect();
    let scan = merge_scan(&piece, &ranks);
    assert_eq!(scan, merge_heap(&piece, &ranks));
    assert_eq!(scan.first(), Some(&0));
    assert_eq!(scan.last(), Some(&piece.len()));
});
