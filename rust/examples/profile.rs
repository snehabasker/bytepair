//! Where does encode time go? Times pre-tokenization and BPE separately, in pure Rust.
//!
//! cargo run --release --example profile -- <rank file> <r50k|cl100k|o200k> <text file> [--fancy]
//!
//! The rank file is a `.tiktoken` file, e.g. from ~/.cache/bytepair after `get_encoding`.

use bytepair_core::bpe::{encode_piece, Ranks};
use bytepair_core::pretok::{PreTokenizer, CL100K, O200K, R50K};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ranks: Ranks = std::fs::read_to_string(&args[1])
        .unwrap()
        .lines()
        .map(|l| {
            let (b, r) = l.split_once(' ').unwrap();
            (b64(b), r.parse().unwrap())
        })
        .collect();
    let pat = match args[2].as_str() {
        "r50k" => R50K,
        "o200k" => O200K,
        _ => CL100K,
    };
    let fancy = args.get(4).is_some_and(|a| a == "--fancy");
    let pretok = if fancy {
        PreTokenizer::fancy(pat)
    } else {
        PreTokenizer::new(pat)
    }
    .unwrap();
    let text = std::fs::read_to_string(&args[3]).unwrap();

    let t = Instant::now();
    let mut pieces: Vec<&str> = Vec::new();
    pretok.for_each(&text, |p| pieces.push(p)).unwrap();
    let t_pre = t.elapsed();

    let t = Instant::now();
    let mut out = Vec::new();
    for p in &pieces {
        encode_piece(p.as_bytes(), &ranks, &mut out);
    }
    let t_bpe = t.elapsed();
    println!(
        "{:.1} MB, {} pieces, {} tokens; pre-tokenize ({}) {:?}, bpe {:?}",
        text.len() as f64 / 1e6,
        pieces.len(),
        out.len(),
        pretok.kind(),
        t_pre,
        t_bpe
    );
}

fn b64(s: &str) -> Vec<u8> {
    let val = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        _ => 63,
    };
    let s: Vec<u8> = s.bytes().filter(|&c| c != b'=').collect();
    let mut out = Vec::new();
    for ch in s.chunks(4) {
        let mut n = 0u32;
        for (i, &c) in ch.iter().enumerate() {
            n |= (val(c) as u32) << (18 - 6 * i);
        }
        for i in 0..ch.len() - 1 {
            out.push((n >> (16 - 8 * i)) as u8);
        }
    }
    out
}
