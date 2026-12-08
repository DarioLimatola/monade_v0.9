//! Parallel corpora (0.9.13): do the forms of one concept in different languages ("cane",
//! "dog", "Hund") meet?
//!
//! Text alone cannot make them meet: "cane" and "dog" never occur together and share no
//! neighbours ("il" against "the"). The bridge is the alignment of a parallel corpus (Tatoeba:
//! the same sentence in Italian, English, German), declared as a teaching signal: the
//! cross-lingual signature of a word is the bitwise majority of the vectors of the aligned
//! sentences it occurs in. Two forms of one concept occur in the same aligned sentences, so
//! their signatures are close (Hamming).
//!
//! The measure, on a gold list of translations written by hand (common words, no cognates,
//! no names, no numbers): for every gold word, where its translation ranks among the words of
//! the other language, by Hamming distance (hit@1, hit@8), against chance and against the
//! word of the nearest frequency. The control rearranges the alignment (each English and
//! German sentence goes with another Italian one): the hits must fall to chance.

use monade_core::mix::{fixed_map, mix64, FixedMap};
use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

/// Words kept per language (the most frequent).
const TOP: usize = 3000;
/// Bits of a signature.
const BITS: usize = 512;

/// The gold list: Italian, English, German (common words, no cognates, no names).
const GOLD: &[(&str, &str, &str)] = &[
    ("cane", "dog", "hund"),
    ("gatto", "cat", "katze"),
    ("casa", "house", "haus"),
    ("acqua", "water", "wasser"),
    ("libro", "book", "buch"),
    ("albero", "tree", "baum"),
    ("uomo", "man", "mann"),
    ("donna", "woman", "frau"),
    ("bambino", "child", "kind"),
    ("giorno", "day", "tag"),
    ("notte", "night", "nacht"),
    ("mangiare", "eat", "essen"),
    ("bere", "drink", "trinken"),
    ("dormire", "sleep", "schlafen"),
    ("parlare", "speak", "sprechen"),
    ("vedere", "see", "sehen"),
    ("sapere", "know", "wissen"),
    ("volere", "want", "wollen"),
    ("andare", "go", "gehen"),
    ("venire", "come", "kommen"),
    ("lavoro", "work", "arbeit"),
    ("tempo", "time", "zeit"),
    ("anno", "year", "jahr"),
    ("città", "city", "stadt"),
    ("strada", "street", "straße"),
    ("macchina", "car", "auto"),
    ("soldi", "money", "geld"),
    ("amico", "friend", "freund"),
    ("padre", "father", "vater"),
    ("madre", "mother", "mutter"),
    ("fratello", "brother", "bruder"),
    ("sorella", "sister", "schwester"),
    ("scuola", "school", "schule"),
    ("finestra", "window", "fenster"),
    ("porta", "door", "tür"),
    ("tavolo", "table", "tisch"),
    ("sedia", "chair", "stuhl"),
    ("letto", "bed", "bett"),
    ("pane", "bread", "brot"),
    ("latte", "milk", "milch"),
    ("mela", "apple", "apfel"),
    ("pioggia", "rain", "regen"),
    ("neve", "snow", "schnee"),
    ("sole", "sun", "sonne"),
    ("luna", "moon", "mond"),
    ("mare", "sea", "meer"),
    ("fiume", "river", "fluss"),
    ("montagna", "mountain", "berg"),
    ("cielo", "sky", "himmel"),
    ("mano", "hand", "hand"),
    ("occhio", "eye", "auge"),
    ("testa", "head", "kopf"),
    ("cuore", "heart", "herz"),
    ("lingua", "language", "sprache"),
    ("parola", "word", "wort"),
    ("domanda", "question", "frage"),
    ("risposta", "answer", "antwort"),
    ("guerra", "war", "krieg"),
    ("pace", "peace", "frieden"),
    ("vita", "life", "leben"),
    ("morte", "death", "tod"),
    ("bello", "beautiful", "schön"),
    ("grande", "big", "groß"),
    ("piccolo", "small", "klein"),
    ("vecchio", "old", "alt"),
    ("nuovo", "new", "neu"),
    ("buono", "good", "gut"),
    ("felice", "happy", "glücklich"),
    ("stanco", "tired", "müde"),
    ("veloce", "fast", "schnell"),
    ("sempre", "always", "immer"),
    ("mai", "never", "nie"),
    ("oggi", "today", "heute"),
    ("domani", "tomorrow", "morgen"),
    ("ieri", "yesterday", "gestern"),
    ("adesso", "now", "jetzt"),
    ("qui", "here", "hier"),
    ("molto", "very", "sehr"),
    ("perché", "why", "warum"),
    ("dove", "where", "wo"),
    ("quando", "when", "wann"),
    ("chi", "who", "wer"),
    ("niente", "nothing", "nichts"),
    ("tutto", "everything", "alles"),
    ("aiutare", "help", "helfen"),
    ("comprare", "buy", "kaufen"),
    ("aspettare", "wait", "warten"),
    ("cercare", "look", "suchen"),
    ("trovare", "find", "finden"),
    ("leggere", "read", "lesen"),
    ("scrivere", "write", "schreiben"),
    ("giocare", "play", "spielen"),
    ("ridere", "laugh", "lachen"),
    ("piangere", "cry", "weinen"),
    ("chiave", "key", "schlüssel"),
    ("treno", "train", "zug"),
    ("cibo", "food", "essen"),
    ("lettera", "letter", "brief"),
    ("medico", "doctor", "arzt"),
    ("ragazza", "girl", "mädchen"),
    ("ragazzo", "boy", "junge"),
];

/// One language: its sentences (id → words) and its words.
struct Lang {
    sentences: FixedMap<u64, Vec<String>>,
}

/// The words of a sentence: lower case, runs of letters (no digits).
fn tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphabetic())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn read_sentences(path: &Path) -> io::Result<Lang> {
    let mut sentences = fixed_map();
    for line in BufReader::new(std::fs::File::open(path)?).lines() {
        let line = line?;
        let mut f = line.splitn(3, '\t');
        let (Some(id), Some(_), Some(text)) = (f.next(), f.next(), f.next()) else {
            continue;
        };
        if let Ok(id) = id.parse::<u64>() {
            sentences.insert(id, tokens(text));
        }
    }
    Ok(Lang { sentences })
}

fn read_links(path: &Path) -> io::Result<Vec<(u64, u64)>> {
    let mut out = Vec::new();
    for line in BufReader::new(std::fs::File::open(path)?).lines() {
        let line = line?;
        let mut f = line.split('\t');
        if let (Some(Ok(a)), Some(Ok(b))) = (
            f.next().map(str::parse::<u64>),
            f.next().map(str::parse::<u64>),
        ) {
            out.push((a, b));
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Signatures of the most frequent words of one language from the groups (aligned sentences)
/// they occur in: per bit a counter of the vectors of the groups, then the majority.
struct Signs {
    words: Vec<String>,
    freq: Vec<u64>,
    sig: Vec<[u64; BITS / 64]>,
}

fn signatures(occ: &[(u64, &Vec<String>)]) -> Signs {
    let mut freq: FixedMap<&str, u64> = fixed_map();
    for (_, ws) in occ {
        for w in ws.iter() {
            *freq.entry(w.as_str()).or_insert(0) += 1;
        }
    }
    let mut words: Vec<(&str, u64)> = freq.into_iter().collect();
    words.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    words.truncate(TOP);
    let index: FixedMap<&str, usize> = words.iter().enumerate().map(|(i, w)| (w.0, i)).collect();
    let mut counts = vec![[0i32; BITS]; words.len()];
    let mut seen = vec![0i32; words.len()];
    for &(g, ws) in occ {
        let mut v = [0u64; BITS / 64];
        for (k, x) in v.iter_mut().enumerate() {
            *x = mix64(g.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ k as u64);
        }
        let mut done: Vec<usize> = Vec::new();
        for w in ws.iter() {
            let Some(&i) = index.get(w.as_str()) else {
                continue;
            };
            if done.contains(&i) {
                continue;
            }
            done.push(i);
            seen[i] += 1;
            for (b, c) in counts[i].iter_mut().enumerate() {
                *c += i32::from((v[b / 64] >> (b % 64)) & 1 == 1);
            }
        }
    }
    let sig = counts
        .iter()
        .zip(&seen)
        .map(|(c, &n)| {
            let mut s = [0u64; BITS / 64];
            for (b, &x) in c.iter().enumerate() {
                if 2 * x > n {
                    s[b / 64] |= 1 << (b % 64);
                }
            }
            s
        })
        .collect();
    Signs {
        words: words.iter().map(|w| w.0.to_string()).collect(),
        freq: words.iter().map(|w| w.1).collect(),
        sig,
    }
}

fn hamming(a: &[u64; BITS / 64], b: &[u64; BITS / 64]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// hit@1, hit@8 by Hamming, hit@1 by nearest frequency, and the gold pairs found in both.
fn score(a: &Signs, b: &Signs, pairs: &[(&str, &str)]) -> (usize, usize, usize, usize) {
    let (mut h1, mut h8, mut f1, mut n) = (0, 0, 0, 0);
    for &(x, y) in pairs {
        let (Some(i), Some(j)) = (
            a.words.iter().position(|w| w == x),
            b.words.iter().position(|w| w == y),
        ) else {
            continue;
        };
        n += 1;
        let mut ranked: Vec<(u32, usize)> = (0..b.words.len())
            .map(|k| (hamming(&a.sig[i], &b.sig[k]), k))
            .collect();
        ranked.sort_unstable();
        let pos = ranked.iter().position(|r| r.1 == j).unwrap_or(usize::MAX);
        h1 += usize::from(pos == 0);
        h8 += usize::from(pos < 8);
        let near = (0..b.words.len())
            .min_by_key(|&k| (a.freq[i].abs_diff(b.freq[k]), k))
            .unwrap_or(0);
        f1 += usize::from(near == j);
    }
    (h1, h8, f1, n)
}

/// The report of `monade-run parallel`.
pub fn run(dir: &Path, control: bool) -> io::Result<String> {
    let it = read_sentences(&dir.join("ita_sentences.tsv"))?;
    let en = read_sentences(&dir.join("eng_sentences.tsv"))?;
    let de = read_sentences(&dir.join("deu_sentences.tsv"))?;
    // Each pair of languages learns from its own links: every link is a group of two sentences
    // (no union-find: chained links join most of Tatoeba into one giant group). Without the
    // English-German file, English and German meet through the Italian sentence (pivot).
    let le = read_links(&dir.join("ita-eng_links.tsv"))?;
    let ld = read_links(&dir.join("ita-deu_links.tsv"))?;
    let ed_path = dir.join("eng-deu_links.tsv");
    let direct = ed_path.exists();
    let by_link = |i: usize, _: u64| i as u64;
    let by_other = |_: usize, other: u64| other;
    let pairs: [(&str, Signs, Signs, usize); 3] = {
        let (a, b) = (side(&le, &it, by_link), side(&le, &en, by_link));
        let n_ie = a.len();
        let ie = (signatures(&a), signatures(&rearrange(b, control)));
        let (a, b) = (side(&ld, &it, by_link), side(&ld, &de, by_link));
        let n_id = a.len();
        let id = (signatures(&a), signatures(&rearrange(b, control)));
        let (a, b) = if direct {
            let l = read_links(&ed_path)?;
            (side(&l, &en, by_link), side(&l, &de, by_link))
        } else {
            (side(&le, &en, by_other), side(&ld, &de, by_other))
        };
        let n_ed = a.len().min(b.len());
        let ed = (signatures(&a), signatures(&rearrange(b, control)));
        [
            ("it → en", ie.0, ie.1, n_ie),
            ("it → de", id.0, id.1, n_id),
            ("en → de", ed.0, ed.1, n_ed),
        ]
    };
    let mut out = String::new();
    let _ =
        writeln!(
        out,
        "PARALLEL  {}aligned pairs: {} it-en · {} it-de · {} en-de ({}) · {} words per language",
        if control { "CONTROL (alignment rearranged) · " } else { "" },
        pairs[0].3,
        pairs[1].3,
        pairs[2].3,
        if direct { "direct links" } else { "through the Italian sentence" },
        TOP
    );
    let _ = writeln!(
        out,
        "measure   for each gold word, its translation among the {TOP} most frequent words of the other language, by Hamming distance of the cross-lingual signatures (512 bits)"
    );
    for (pick, (name, a, b, _)) in pairs.iter().enumerate() {
        let gold: Vec<(&str, &str)> = GOLD
            .iter()
            .map(|g| match pick {
                0 => (g.0, g.1),
                1 => (g.0, g.2),
                _ => (g.1, g.2),
            })
            .collect();
        let (h1, h8, f1, n) = score(a, b, &gold);
        let pc = |x: usize| (100 * x).checked_div(n).unwrap_or(0);
        let _ = writeln!(
            out,
            "{name}   {n} gold pairs · hit@1 {}% · hit@8 {}% · nearest frequency {}% · chance 1 in {}",
            pc(h1),
            pc(h8),
            pc(f1),
            b.words.len()
        );
    }
    let _ = writeln!(
        out,
        "pass      hit@8 ≥ 50% and above the nearest frequency on every pair of languages; the control must fall to chance (≤ 2%)"
    );
    Ok(out)
}

/// The sentences of one language found in the links, as (group key, words), sorted by key.
/// `key` gets the link's position and the id at the other end.
fn side<'a>(
    links: &[(u64, u64)],
    lang: &'a Lang,
    key: impl Fn(usize, u64) -> u64,
) -> Vec<(u64, &'a Vec<String>)> {
    let mut v: Vec<(u64, &Vec<String>)> = links
        .iter()
        .enumerate()
        .filter_map(|(i, &(x, y))| {
            let (own, other) = if lang.sentences.contains_key(&x) {
                (x, y)
            } else {
                (y, x)
            };
            let ws = lang.sentences.get(&own)?;
            Some((key(i, other), ws))
        })
        .collect();
    v.sort_by_key(|x| x.0);
    v
}

/// The control: with `on`, the group keys of one side are permuted (a fixed permutation by
/// hash), so that the sentences meet the wrong translations.
fn rearrange(v: Vec<(u64, &Vec<String>)>, on: bool) -> Vec<(u64, &Vec<String>)> {
    if !on {
        return v;
    }
    let mut keys: Vec<u64> = v.iter().map(|x| x.0).collect();
    keys.dedup();
    let mut moved = keys.clone();
    moved.sort_by_key(|&k| (mix64(k ^ 0x5eed), k));
    let map: FixedMap<u64, u64> = keys.into_iter().zip(moved).collect();
    let mut out: Vec<(u64, &Vec<String>)> = v.into_iter().map(|(k, w)| (map[&k], w)).collect();
    out.sort_by_key(|x| x.0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny parallel corpus: the translations meet, the rearranged control does not.
    #[test]
    fn translations_meet_and_the_control_does_not() {
        let dir = std::env::temp_dir().join(format!("monade-parallel-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let triples = [
            ("cane", "dog", "hund"),
            ("gatto", "cat", "katze"),
            ("casa", "house", "haus"),
            ("libro", "book", "buch"),
            ("acqua", "water", "wasser"),
            ("albero", "tree", "baum"),
            ("pane", "bread", "brot"),
        ];
        let (mut it, mut en, mut de, mut le, mut ld) = (
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
        );
        let mut id = 1u64;
        for rep in 0..40 {
            for (k, t) in triples.iter().enumerate() {
                if (rep + k) % 3 == 0 {
                    continue;
                }
                let (a, b, c) = (id, id + 1, id + 2);
                id += 3;
                let _ = writeln!(it, "{a}\tita\t{}", t.0);
                let _ = writeln!(en, "{b}\teng\t{}", t.1);
                let _ = writeln!(de, "{c}\tdeu\t{}", t.2);
                let _ = writeln!(le, "{a}\t{b}");
                let _ = writeln!(ld, "{a}\t{c}");
            }
        }
        for (f, s) in [
            ("ita_sentences.tsv", &it),
            ("eng_sentences.tsv", &en),
            ("deu_sentences.tsv", &de),
            ("ita-eng_links.tsv", &le),
            ("ita-deu_links.tsv", &ld),
        ] {
            std::fs::write(dir.join(f), s).unwrap();
        }
        let r = run(&dir, false).unwrap();
        assert!(r.contains("it → en   7 gold pairs · hit@1 100%"), "{r}");
        assert!(r.contains("it → de   7 gold pairs · hit@1 100%"), "{r}");
        assert!(r.contains("en → de   7 gold pairs · hit@1 100%"), "{r}");
        assert!(r.contains("through the Italian sentence"), "{r}");
        let c = run(&dir, true).unwrap();
        assert!(!c.contains("it → en   7 gold pairs · hit@1 100%"), "{c}");
        // Direct English-German links, chained to the others: still one group per link.
        let mut l = String::new();
        let mut id = 1u64;
        while id + 2 < 3 * 7 * 40 {
            let _ = writeln!(l, "{}\t{}", id + 1, id + 2);
            id += 3;
        }
        std::fs::write(dir.join("eng-deu_links.tsv"), l).unwrap();
        let r = run(&dir, false).unwrap();
        assert!(r.contains("direct links"), "{r}");
        assert!(r.contains("en → de   7 gold pairs · hit@1 100%"), "{r}");
        let c = run(&dir, true).unwrap();
        assert!(!c.contains("en → de   7 gold pairs · hit@1 100%"), "{c}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
