//! The oracle: slow, obvious reference implementations, for tests only.
//!
//! Every fast kernel is checked against its twin here on random inputs.
//! Compiled only in tests or with the `oracle` feature; the engine never uses it.

use crate::size::Size;
use crate::word::Word;

/// The 64 bits of a word, least significant first.
pub fn to_bools(w: Word) -> [bool; 64] {
    let mut out = [false; 64];
    for (i, b) in out.iter_mut().enumerate() {
        *b = (w.bits() >> i) & 1 == 1;
    }
    out
}

/// The word with the given 64 bits, least significant first.
pub fn from_bools(bits: [bool; 64]) -> Word {
    let mut v = 0u64;
    for (i, b) in bits.iter().enumerate() {
        if *b {
            v |= 1 << i;
        }
    }
    Word::new(v)
}

fn zip_bits(a: Word, b: Word, f: impl Fn(bool, bool) -> bool) -> Word {
    let (x, y) = (to_bools(a), to_bools(b));
    let mut out = [false; 64];
    for i in 0..64 {
        out[i] = f(x[i], y[i]);
    }
    from_bools(out)
}

/// XOR, bit by bit.
pub fn xor_word(a: Word, b: Word) -> Word {
    zip_bits(a, b, |x, y| x != y)
}

/// AND, bit by bit.
pub fn and_word(a: Word, b: Word) -> Word {
    zip_bits(a, b, |x, y| x && y)
}

/// Popcount, bit by bit.
pub fn popcount_word(a: Word) -> u64 {
    to_bools(a).iter().filter(|b| **b).count() as u64
}

/// Hamming distance, bit by bit.
pub fn hamming_word(a: Word, b: Word) -> u64 {
    let (x, y) = (to_bools(a), to_bools(b));
    (0..64).filter(|&i| x[i] != y[i]).count() as u64
}

/// XOR of two runs of words (assumes equal length).
pub fn xor(a: &[Word], b: &[Word]) -> Vec<Word> {
    a.iter().zip(b).map(|(x, y)| xor_word(*x, *y)).collect()
}

/// AND of two runs of words (assumes equal length).
pub fn and(a: &[Word], b: &[Word]) -> Vec<Word> {
    a.iter().zip(b).map(|(x, y)| and_word(*x, *y)).collect()
}

/// Popcount of a run of words.
pub fn popcount(a: &[Word]) -> u64 {
    a.iter().map(|w| popcount_word(*w)).sum()
}

/// Hamming distance of two runs of words (assumes equal length).
pub fn hamming(a: &[Word], b: &[Word]) -> u64 {
    a.iter().zip(b).map(|(x, y)| hamming_word(*x, *y)).sum()
}

/// Bit-wise majority: set when more than half of the inputs are set; tie gives 0.
pub fn majority(inputs: &[&[Word]]) -> Vec<Word> {
    let n = inputs.len();
    let len = inputs.first().map_or(0, |v| v.len());
    (0..len)
        .map(|i| {
            let mut bits = [false; 64];
            for (b, bit) in bits.iter_mut().enumerate() {
                let ones = inputs.iter().filter(|v| to_bools(v[i])[b]).count();
                *bit = 2 * ones > n;
            }
            from_bools(bits)
        })
        .collect()
}

/// Words in a size, by the definition: one word, or 8 of the size below.
pub fn size_words(s: Size) -> usize {
    match s.smaller() {
        None => 1,
        Some(below) => 8 * size_words(below),
    }
}

/// The size with this many bits, by walking up from the word.
pub fn size_from_bits(bits: u64) -> Option<Size> {
    let mut s = Size::WORD;
    loop {
        if s.bits() == bits {
            return Some(s);
        }
        s = s.larger()?;
    }
}

/// Offset of an octal path, by recursion: split the range of `8^e` bits into 8
/// equal parts, take part `digit`, repeat on it with the rest of the path.
pub fn address_offset(e: u8, digits: &[u8]) -> u64 {
    fn split(start: u64, len: u64, digits: &[u8]) -> u64 {
        match digits.split_first() {
            None => start,
            Some((d, rest)) => {
                let part = len / 8;
                split(start + u64::from(*d) * part, part, rest)
            }
        }
    }
    split(0, 1u64 << (3 * u32::from(e)), digits)
}

/// Morton point of a bit offset in a cube of side `2^e`, by de-interleaving
/// the offset bit by bit: bit `3k` → x, `3k + 1` → y, `3k + 2` → z.
pub fn morton_point(offset: u64, e: u8) -> (u32, u32, u32) {
    let (mut x, mut y, mut z) = (0u32, 0u32, 0u32);
    for k in 0..u32::from(e) {
        x |= (((offset >> (3 * k)) & 1) as u32) << k;
        y |= (((offset >> (3 * k + 1)) & 1) as u32) << k;
        z |= (((offset >> (3 * k + 2)) & 1) as u32) << k;
    }
    (x, y, z)
}

/// The generated vector of `id`, the slow way: re-derive the key from the seed,
/// read the output one byte at a time from the start, assemble words by shifts.
pub fn generate(space: &crate::space::Space, id: u64, words: usize) -> Vec<Word> {
    let key = blake3::derive_key(crate::space::CONTEXT_V1, &space.seed().to_le_bytes());
    let mut h = blake3::Hasher::new_keyed(&key);
    h.update(&[0u8]);
    h.update(&id.to_le_bytes());
    let mut r = h.finalize_xof();
    let mut out = Vec::new();
    for _ in 0..words {
        let mut w = 0u64;
        for i in 0..8 {
            let mut byte = [0u8; 1];
            r.fill(&mut byte);
            w |= u64::from(byte[0]) << (8 * i);
        }
        out.push(Word::new(w));
    }
    out
}

/// Counters per bit, the slow way: votes applied one by one, bit by bit, with
/// wide integers; after each vote every counter is clamped to ±127. A step
/// `(v, w)` adds `w` on the 1-bits of `v` and `-w` on its 0-bits (a negative `w`
/// subtracts). Counter `64 · i + b` belongs to bit `b` of word `i`.
pub fn tally(words: usize, steps: &[(&[Word], i64)]) -> Vec<i64> {
    let mut counts = vec![0i64; words * 64];
    for (v, w) in steps {
        for (i, word) in v.iter().enumerate() {
            for (b, bit) in to_bools(*word).iter().enumerate() {
                let c = &mut counts[64 * i + b];
                *c += if *bit { *w } else { -*w };
                *c = (*c).clamp(-127, 127);
            }
        }
    }
    counts
}

/// Reading of counters, bit by bit: set where the counter is positive.
pub fn tally_read(counts: &[i64]) -> Vec<Word> {
    counts
        .chunks(64)
        .map(|c| {
            let mut bits = [false; 64];
            for (b, x) in c.iter().enumerate() {
                bits[b] = *x > 0;
            }
            from_bools(bits)
        })
        .collect()
}

/// Uncertain mask, bit by bit: set where `|counter| < threshold`.
pub fn tally_uncertain(counts: &[i64], threshold: i64) -> Vec<Word> {
    counts
        .chunks(64)
        .map(|c| {
            let mut bits = [false; 64];
            for (b, x) in c.iter().enumerate() {
                bits[b] = x.abs() < threshold;
            }
            from_bools(bits)
        })
        .collect()
}

/// Hash of the counters of a tally: FNV-1a over their bytes (two's complement),
/// in order. For checking that two runs reached the same tally.
pub fn counts_hash(counts: &[i8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for c in counts {
        h ^= u64::from(c.to_le_bytes()[0]);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Hash of a state: FNV-1a over the little-endian bytes of every word.
///
/// For checking that two runs reached the same state; not cryptographic.
pub fn state_hash(words: &[Word]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for w in words {
        for byte in w.to_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The counts of the units `(id, count)` whose tag ([`crate::table`]) has the bits `0 … j-1`
/// of `prefix`, split by bit `j` (0, 1): one unit at a time, bit by bit.
pub fn prefix_split(units: &[(u32, u64)], j: usize, prefix: u64) -> (u64, u64) {
    let (mut n0, mut n1) = (0, 0);
    for &(id, c) in units {
        let t = crate::table::tag(id);
        if (0..j).all(|b| (t >> b) & 1 == (prefix >> b) & 1) {
            if (t >> j) & 1 == 0 {
                n0 += c;
            } else {
                n1 += c;
            }
        }
    }
    (n0, n1)
}

/// The stretch of a 12-bit probability, by search: the smallest `x` in `-2047 … 2047` whose
/// squash reaches `p` (2047 if none).
pub fn stretch(p: i32) -> i32 {
    (-2047..=2047)
        .find(|&x| crate::mixer::squash(x) >= p)
        .unwrap_or(2047)
}

/// The 512 bits of a block, bit `i` = bit `i mod 64` of word `i / 64`.
fn block_bits(b: &crate::word::Block) -> [bool; 512] {
    let mut out = [false; 512];
    for (i, w) in b.0.iter().enumerate() {
        out[i * 64..i * 64 + 64].copy_from_slice(&to_bools(*w));
    }
    out
}

/// The block of 512 bits.
fn bits_block(bits: &[bool; 512]) -> crate::word::Block {
    let mut b = crate::word::Block::ZERO;
    for (i, w) in b.0.iter_mut().enumerate() {
        let mut part = [false; 64];
        part.copy_from_slice(&bits[i * 64..i * 64 + 64]);
        *w = from_bools(part);
    }
    b
}

/// A block turned left by `r` bits, bit by bit: bit `i` goes to `(i + r) mod 512`.
pub fn rotate_block(b: &crate::word::Block, r: u32) -> crate::word::Block {
    let x = block_bits(b);
    let mut out = [false; 512];
    for (i, bit) in x.iter().enumerate() {
        out[(i + r as usize) % 512] = *bit;
    }
    bits_block(&out)
}

/// Signatures learned from texts (streams of ids; ids `>= index.len()` are outside the
/// dictionary), bit by bit with wide counters: for each pair (unit, neighbour at position
/// `p`), +1 or −1 per bit of the neighbour's index turned by `p` (or not turned); after
/// `halve_after` adds a unit's counters and adds are halved toward 0; the bit is the sign
/// (or, centered, `c·T > m·G`).
pub fn signatures(
    texts: &[&[Option<u32>]],
    index: &[crate::word::Block],
    window: u8,
    positions: bool,
    center: bool,
    halve_after: u16,
) -> Vec<crate::word::Block> {
    let n = index.len();
    let mut c = vec![[0i64; 512]; n];
    let mut since = vec![0u64; n];
    let mut mass = vec![0i64; n];
    let mut g = [0i64; 512];
    let mut total = 0i64;
    let known = |x: Option<u32>| x.filter(|v| (*v as usize) < n).map(|v| v as usize);
    for ids in texts {
        for i in 0..ids.len() {
            let Some(t) = known(ids[i]) else { continue };
            for j in 0..ids.len() {
                let p = j as i64 - i as i64;
                if p == 0 || p.abs() > i64::from(window) {
                    continue;
                }
                let Some(nb) = known(ids[j]) else { continue };
                if since[t] == u64::from(halve_after) {
                    for x in c[t].iter_mut() {
                        *x /= 2;
                    }
                    mass[t] /= 2;
                    since[t] = 0;
                }
                since[t] += 1;
                mass[t] += 1;
                total += 1;
                let r = if positions {
                    p.rem_euclid(512) as u32
                } else {
                    0
                };
                let v = block_bits(&rotate_block(&index[nb], r));
                for k in 0..512 {
                    let d = if v[k] { 1 } else { -1 };
                    c[t][k] += d;
                    g[k] += d;
                }
            }
        }
    }
    (0..n)
        .map(|t| {
            let mut out = [false; 512];
            for k in 0..512 {
                out[k] = if center {
                    i128::from(c[t][k]) * i128::from(total) > i128::from(mass[t]) * i128::from(g[k])
                } else {
                    c[t][k] > 0
                };
            }
            bits_block(&out)
        })
        .collect()
}

/// The `n` candidates nearest to `query` by a full sort on (distance, id), `skip` left out.
pub fn nearest(
    sigs: &[crate::word::Block],
    query: &crate::word::Block,
    candidates: &[u32],
    n: usize,
    skip: Option<u32>,
) -> Vec<(u32, u64)> {
    let mut all: Vec<(u64, u32)> = Vec::new();
    for &c in candidates {
        if Some(c) == skip || c as usize >= sigs.len() {
            continue;
        }
        let d = hamming(&sigs[c as usize].0, &query.0);
        all.push((d, c));
    }
    all.sort();
    all.into_iter().take(n).map(|(d, c)| (c, d)).collect()
}

/// A bundle of 1 to 8 parts, bit by bit: part `k` XOR role `k`, plus `tie` when the number
/// of parts is even; a bit is set when more than half of them have it set.
pub fn bundle(
    parts: &[crate::word::Block],
    roles: &[crate::word::Block],
    tie: &crate::word::Block,
) -> crate::word::Block {
    let mut inputs: Vec<[bool; 512]> = parts
        .iter()
        .zip(roles)
        .map(|(p, r)| {
            let (a, b) = (block_bits(p), block_bits(r));
            let mut x = [false; 512];
            for i in 0..512 {
                x[i] = a[i] != b[i];
            }
            x
        })
        .collect();
    if parts.len().is_multiple_of(2) {
        inputs.push(block_bits(tie));
    }
    let mut out = [false; 512];
    for (i, o) in out.iter_mut().enumerate() {
        let ones = inputs.iter().filter(|v| v[i]).count();
        *o = 2 * ones > inputs.len();
    }
    bits_block(&out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_hash_is_stable() {
        // Known FNV-1a value of eight zero bytes; this number must never change.
        assert_eq!(state_hash(&[Word::ZERO]), 0xa8c7_f832_281a_39c5);
        assert_eq!(state_hash(&[]), 0xcbf2_9ce4_8422_2325);
        assert_ne!(state_hash(&[Word::new(1)]), state_hash(&[Word::ZERO]));
    }

    #[test]
    fn bools_round_trip() {
        let w = Word::new(0xDEAD_BEEF_0123_4567);
        assert_eq!(from_bools(to_bools(w)), w);
    }
}
