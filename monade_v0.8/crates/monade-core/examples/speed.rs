//! Speed of learning (a measurement, not a test): `cargo run --release --example speed -- FILE`.
use monade_core::mind::{context_key, units, Mind};
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("a text file");
    let text = std::fs::read_to_string(path).expect("readable UTF-8");
    let t = Instant::now();
    let us = units(&text);
    println!("units: {} in {:?}", us.len(), t.elapsed());
    let t = Instant::now();
    let mut h: Vec<u32> = Vec::new();
    let mut acc = 0u64;
    for (i, _) in us.iter().enumerate() {
        h.push(i as u32 % 50_000);
        if h.len() > 8 {
            h.remove(0);
        }
        for o in 1..=h.len().min(8) {
            acc ^= context_key(&h, o);
        }
    }
    println!("keys: {:?} ({acc})", t.elapsed());
    let mut m = Mind::with_memory(64 << 20);
    let t = Instant::now();
    m.learn_bulk(&text);
    println!("learn_bulk: {:?}", t.elapsed());
}
