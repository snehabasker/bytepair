//! Deterministic byte-level BPE training: a port of `bytepair/train.py` that must produce the
//! identical vocabulary (same merges, same tie-breaks, same stop reason).
//!
//! Tie-break: highest count, then lexicographically smallest (left bytes, right bytes).
//! A pair whose concatenation already exists reuses that token (ranks stay a bijection).

use crate::bpe::Rank;
use crate::pretok::PreTokenizer;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

type Pair = (Rank, Rank);

pub struct TrainOutput {
    /// id -> bytes; ids 0..=255 are the single bytes
    pub vocab: Vec<Vec<u8>>,
    pub merges: Vec<(Vec<u8>, Vec<u8>)>,
    pub stopped_because: String,
}

/// Count distinct pre-tokenized chunks, in parallel over texts (one map per rayon task,
/// merged pairwise).
pub fn count_chunks(
    texts: &[String],
    pretok: &PreTokenizer,
) -> Result<FxHashMap<Vec<u8>, u64>, String> {
    texts
        .par_iter()
        .try_fold(
            FxHashMap::default,
            |mut counts: FxHashMap<Vec<u8>, u64>, text| {
                pretok.for_each(text, |piece| {
                    let bytes = piece.as_bytes();
                    if let Some(c) = counts.get_mut(bytes) {
                        *c += 1;
                    } else {
                        counts.insert(bytes.to_vec(), 1);
                    }
                })?;
                Ok(counts)
            },
        )
        .try_reduce(FxHashMap::default, |mut a, b| {
            let (mut a, b) = if a.len() >= b.len() {
                (a, b)
            } else {
                (b, std::mem::take(&mut a))
            };
            for (k, v) in b {
                *a.entry(k).or_insert(0) += v;
            }
            Ok(a)
        })
}

/// Heap entry: max count first, then smallest (left, right) bytes.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Entry(u64, Reverse<Vec<u8>>, Reverse<Vec<u8>>, Pair);

/// Learn merges until the vocabulary has `target` tokens (excluding special tokens) or no pair
/// occurs `min_frequency` times.
pub fn train(chunks: FxHashMap<Vec<u8>, u64>, target: usize, min_frequency: u64) -> TrainOutput {
    let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let mut ranks: FxHashMap<Vec<u8>, Rank> = vocab
        .iter()
        .enumerate()
        .map(|(i, b)| (b.clone(), i as Rank))
        .collect();

    let mut words: Vec<Vec<Rank>> = Vec::with_capacity(chunks.len());
    let mut freqs: Vec<u64> = Vec::with_capacity(chunks.len());
    for (chunk, f) in chunks {
        words.push(chunk.iter().map(|&b| b as Rank).collect());
        freqs.push(f);
    }

    let mut pair_counts: FxHashMap<Pair, i64> = FxHashMap::default();
    let mut where_: FxHashMap<Pair, FxHashSet<usize>> = FxHashMap::default();
    for (wi, w) in words.iter().enumerate() {
        for p in w.windows(2) {
            let pair = (p[0], p[1]);
            *pair_counts.entry(pair).or_default() += freqs[wi] as i64;
            where_.entry(pair).or_default().insert(wi);
        }
    }

    let entry = |vocab: &[Vec<u8>], pair: Pair, c: i64| {
        Entry(
            c as u64,
            Reverse(vocab[pair.0 as usize].clone()),
            Reverse(vocab[pair.1 as usize].clone()),
            pair,
        )
    };
    let mut heap: BinaryHeap<Entry> = pair_counts
        .iter()
        .filter(|(_, &c)| c > 0)
        .map(|(&p, &c)| entry(&vocab, p, c))
        .collect();

    let mut merges = Vec::new();
    let mut stopped = String::from("vocab_size reached");
    while vocab.len() < target {
        let mut best: Option<(Pair, u64)> = None;
        while let Some(Entry(c, _, _, pair)) = heap.pop() {
            if pair_counts.get(&pair).copied().unwrap_or(0) == c as i64 {
                best = Some((pair, c));
                break;
            }
        }
        let Some(((a, b), count)) = best else {
            stopped = "no pairs left".into();
            break;
        };
        if count < min_frequency {
            stopped = format!("best pair count {count} < min_frequency");
            break;
        }

        let mut merged = vocab[a as usize].clone();
        merged.extend_from_slice(&vocab[b as usize]);
        let new_id = match ranks.get(&merged) {
            Some(&id) => id,
            None => {
                let id = vocab.len() as Rank;
                ranks.insert(merged.clone(), id);
                vocab.push(merged);
                id
            }
        };
        merges.push((vocab[a as usize].clone(), vocab[b as usize].clone()));

        let mut changed: FxHashSet<Pair> = FxHashSet::default();
        let mut touched: Vec<usize> = where_
            .remove(&(a, b))
            .map(|s| s.into_iter().collect())
            .unwrap_or_default();
        touched.sort_unstable();
        for wi in touched {
            let old = &words[wi];
            let Some(new) = merge_word(old, a, b, new_id) else {
                continue;
            };
            let f = freqs[wi] as i64;
            for p in old.windows(2) {
                let pair = (p[0], p[1]);
                *pair_counts.entry(pair).or_default() -= f;
                changed.insert(pair);
            }
            let new_pairs: FxHashSet<Pair> = new.windows(2).map(|p| (p[0], p[1])).collect();
            for p in new.windows(2) {
                let pair = (p[0], p[1]);
                *pair_counts.entry(pair).or_default() += f;
                changed.insert(pair);
            }
            for p in old.windows(2) {
                let pair = (p[0], p[1]);
                if !new_pairs.contains(&pair) {
                    if let Some(s) = where_.get_mut(&pair) {
                        s.remove(&wi);
                    }
                }
            }
            for pair in &new_pairs {
                where_.entry(*pair).or_default().insert(wi);
            }
            words[wi] = new;
        }
        pair_counts.remove(&(a, b));
        for pair in changed {
            let c = pair_counts.get(&pair).copied().unwrap_or(0);
            if c <= 0 {
                pair_counts.remove(&pair);
                where_.remove(&pair);
            } else {
                heap.push(entry(&vocab, pair, c));
            }
        }
    }
    TrainOutput {
        vocab,
        merges,
        stopped_because: stopped,
    }
}

/// Replace non-overlapping (a, b) left to right; None if the word does not change.
fn merge_word(w: &[Rank], a: Rank, b: Rank, new_id: Rank) -> Option<Vec<Rank>> {
    let mut out = Vec::with_capacity(w.len());
    let (mut i, mut hit) = (0, false);
    while i < w.len() {
        if i + 1 < w.len() && w[i] == a && w[i + 1] == b {
            out.push(new_id);
            i += 2;
            hit = true;
        } else {
            out.push(w[i]);
            i += 1;
        }
    }
    hit.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(items: &[(&[u8], u64)]) -> FxHashMap<Vec<u8>, u64> {
        items.iter().map(|(k, v)| (k.to_vec(), *v)).collect()
    }

    #[test]
    fn most_frequent_then_lexicographic() {
        let out = train(counts(&[(b"xy", 2), (b"ab", 2), (b"q", 1)]), 258, 1);
        assert_eq!(
            out.merges,
            vec![
                (b"a".to_vec(), b"b".to_vec()),
                (b"x".to_vec(), b"y".to_vec())
            ]
        );
        assert_eq!(out.stopped_because, "vocab_size reached");
    }

    #[test]
    fn stop_reasons() {
        assert_eq!(
            train(counts(&[(b"ab", 1)]), 1000, 2).stopped_because,
            "best pair count 1 < min_frequency"
        );
        assert_eq!(
            train(counts(&[(b"aa", 1)]), 1000, 1).stopped_because,
            "no pairs left"
        );
    }

    #[test]
    fn duplicate_merge_reuses_token() {
        let out = train(counts(&[(b"abx", 10), (b"bcy", 9), (b"abc", 5)]), 270, 1);
        let mut seen = FxHashSet::default();
        assert!(out.vocab.iter().all(|t| seen.insert(t.clone())));
    }

    #[test]
    fn merge_word_non_overlapping() {
        assert_eq!(merge_word(&[1, 1, 1], 1, 1, 9), Some(vec![9, 1]));
        assert_eq!(merge_word(&[1, 2], 3, 4, 9), None);
    }
}
