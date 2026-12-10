//! cargo run --release --example profile -- <rank file> <pattern name> <text files...>
use bytepair_core::bpe::{encode_piece, Ranks};
use fancy_regex::Regex;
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
        "r50k" => {
            r"'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"
        }
        _ => {
            r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"
        }
    };
    let re = Regex::new(pat).unwrap();
    let texts: Vec<String> = args[3..]
        .iter()
        .map(|p| std::fs::read_to_string(p).unwrap())
        .collect();
    let t = Instant::now();
    let mut pieces: Vec<&str> = Vec::new();
    for s in &texts {
        for m in re.find_iter(s) {
            pieces.push(m.unwrap().as_str());
        }
    }
    let t_re = t.elapsed();
    let t = Instant::now();
    let mut out = Vec::new();
    let mut long = 0usize;
    for p in &pieces {
        if p.len() > 128 {
            long += 1;
        }
        encode_piece(p.as_bytes(), &ranks, &mut out);
    }
    let t_bpe = t.elapsed();
    let mb: usize = texts.iter().map(|s| s.len()).sum();
    println!(
        "{:.1} MB, {} pieces ({} >128B), {} tokens; regex {:?}, bpe {:?}",
        mb as f64 / 1e6,
        pieces.len(),
        long,
        out.len(),
        t_re,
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
