//! The BPE merge rule for one pre-tokenized piece: repeatedly merge the adjacent pair whose
//! concatenation has the lowest rank, leftmost on ties (identical to tiktoken).
//!
//! Two implementations with the same output:
//! - `merge_scan`: a flat vector of parts, rescanned after each merge. O(n·m) but cache-friendly
//!   and allocation-free, so it wins on the short pieces that dominate real text.
//! - `merge_heap`: a min-heap of `(rank, start)` over a linked list, with lazy invalidation.
//!   O(n log n), so a 10k-space piece is not quadratic.

use rustc_hash::FxHashMap;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub type Rank = u32;
pub type Ranks = FxHashMap<Vec<u8>, Rank>;

/// Pieces longer than this use the heap.
pub const HEAP_THRESHOLD: usize = 128;

#[inline]
fn rank_of(ranks: &Ranks, bytes: &[u8]) -> Rank {
    *ranks.get(bytes).unwrap_or(&Rank::MAX)
}

/// Start offsets of the merged parts (plus `piece.len()` as the final boundary).
pub fn merge_scan(piece: &[u8], ranks: &Ranks) -> Vec<usize> {
    let n = piece.len();
    if n < 2 {
        return (0..=n).collect();
    }
    // parts[i] = (start of part i, rank of merging part i with part i+1)
    let mut parts: Vec<(usize, Rank)> = Vec::with_capacity(n + 1);
    for i in 0..n - 1 {
        parts.push((i, rank_of(ranks, &piece[i..i + 2])));
    }
    parts.push((n - 1, Rank::MAX));
    parts.push((n, Rank::MAX));

    // rank of merging part i with part i+1 *after* part i+1 absorbs part i+2
    let pair_rank = |parts: &[(usize, Rank)], i: usize| -> Rank {
        if i + 3 < parts.len() {
            rank_of(ranks, &piece[parts[i].0..parts[i + 3].0])
        } else {
            Rank::MAX
        }
    };

    loop {
        let mut best = (Rank::MAX, usize::MAX);
        for (i, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
            if r < best.0 {
                best = (r, i);
            }
        }
        if best.0 == Rank::MAX {
            break;
        }
        let i = best.1;
        if i > 0 {
            parts[i - 1].1 = pair_rank(&parts, i - 1);
        }
        parts[i].1 = pair_rank(&parts, i);
        parts.remove(i + 1);
    }
    parts.into_iter().map(|(s, _)| s).collect()
}

pub fn merge_heap(piece: &[u8], ranks: &Ranks) -> Vec<usize> {
    let n = piece.len();
    if n < 2 {
        return (0..=n).collect();
    }
    // part i covers piece[i..end[i]]; dead parts have end == usize::MAX
    let mut end: Vec<usize> = (1..=n).collect();
    let mut nxt: Vec<usize> = (1..=n).collect(); // n = no next
    let mut prv: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect(); // MAX = none
    let mut heap: BinaryHeap<Reverse<(Rank, usize, usize, usize)>> = BinaryHeap::new();

    let push = |heap: &mut BinaryHeap<_>, end: &[usize], nxt: &[usize], i: usize| {
        let j = nxt[i];
        if j < n {
            let r = rank_of(ranks, &piece[i..end[j]]);
            if r != Rank::MAX {
                heap.push(Reverse((r, i, j, end[j])));
            }
        }
    };
    for i in 0..n - 1 {
        push(&mut heap, &end, &nxt, i);
    }
    while let Some(Reverse((_, i, j, j_end))) = heap.pop() {
        if end[i] == usize::MAX || nxt[i] != j || end[j] != j_end {
            continue; // stale
        }
        end[i] = end[j];
        end[j] = usize::MAX;
        nxt[i] = nxt[j];
        if nxt[j] < n {
            prv[nxt[j]] = i;
        }
        if prv[i] != usize::MAX {
            push(&mut heap, &end, &nxt, prv[i]);
        }
        push(&mut heap, &end, &nxt, i);
    }
    let mut starts = Vec::new();
    let mut i = 0;
    while i < n {
        starts.push(i);
        i = nxt[i];
    }
    starts.push(n);
    starts
}

/// Append the token ids for one piece to `out`.
/// Panics only if a single byte is missing from `ranks`, which `CoreBpe::new` rules out.
pub fn encode_piece(piece: &[u8], ranks: &Ranks, out: &mut Vec<Rank>) {
    if let Some(&r) = ranks.get(piece) {
        out.push(r);
        return;
    }
    let bounds = if piece.len() > HEAP_THRESHOLD {
        merge_heap(piece, ranks)
    } else {
        merge_scan(piece, ranks)
    };
    out.extend(bounds.windows(2).map(|w| ranks[&piece[w[0]..w[1]]]));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base(extra: &[&[u8]]) -> Ranks {
        let mut r: Ranks = (0..=255u8).map(|b| (vec![b], b as Rank)).collect();
        for (k, e) in extra.iter().enumerate() {
            r.insert(e.to_vec(), 256 + k as Rank);
        }
        r
    }

    fn parts(piece: &[u8], b: &[usize]) -> Vec<Vec<u8>> {
        b.windows(2).map(|w| piece[w[0]..w[1]].to_vec()).collect()
    }

    #[test]
    fn lowest_rank_wins_then_leftmost() {
        let r = base(&[b"bc", b"ab"]);
        assert_eq!(
            parts(b"abc", &merge_scan(b"abc", &r)),
            vec![b"a".to_vec(), b"bc".to_vec()]
        );
        let r = base(&[b"aa"]);
        assert_eq!(
            parts(b"aaa", &merge_heap(b"aaa", &r)),
            vec![b"aa".to_vec(), b"a".to_vec()]
        );
    }

    #[test]
    fn long_run_uses_heap() {
        let r = base(&[b"  ", b"    ", b"        "]);
        let piece = vec![b' '; 20_001];
        let mut out = Vec::new();
        encode_piece(&piece, &r, &mut out);
        assert_eq!(out.iter().filter(|&&t| t == 258).count(), 2_500);
    }

    /// Differential test: scan and heap agree on random vocabularies over a 4-letter alphabet.
    #[test]
    fn scan_matches_heap_randomized() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rnd = |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % m
        };
        for _ in 0..3_000 {
            let mut extra: Vec<Vec<u8>> = Vec::new();
            for _ in 0..rnd(25) {
                let len = 2 + rnd(4) as usize;
                let tok: Vec<u8> = (0..len).map(|_| b'a' + rnd(4) as u8).collect();
                if !extra.contains(&tok) {
                    extra.push(tok);
                }
            }
            let refs: Vec<&[u8]> = extra.iter().map(|v| v.as_slice()).collect();
            let r = base(&refs);
            let piece: Vec<u8> = (0..rnd(60)).map(|_| b'a' + rnd(4) as u8).collect();
            assert_eq!(
                merge_scan(&piece, &r),
                merge_heap(&piece, &r),
                "piece {piece:?}"
            );
        }
    }
}
