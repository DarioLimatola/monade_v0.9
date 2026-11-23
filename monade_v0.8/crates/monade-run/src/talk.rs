//! The text of a prediction, shared by `predict` and Specchio: candidates with their
//! probability, the continuation, and how much of it is copied from what the mind read.

use monade_core::mind::{Mind, MAX_ORDER};
use std::fmt::Write as _;

fn from(order: i8) -> String {
    match order {
        -1 => "nearest context".into(),
        0 => "dictionary".into(),
        k => format!("context of {k}"),
    }
}

/// Candidates for what follows `prompt` and, if `n > 0`, the continuation of `n` units.
pub fn prediction(mind: &Mind, prompt: &str, n: usize) -> String {
    let cands = mind.predict(prompt);
    if cands.is_empty() {
        return "the mind knows nothing yet: read a text or learn from the corpus first\n".into();
    }
    let mut out = String::from("next unit (probability):\n");
    for (i, c) in cands.iter().enumerate() {
        let _ = writeln!(
            out,
            "  {}. {:?}  {}.{}% · {} · count {}",
            i + 1,
            c.unit,
            c.permille / 10,
            c.permille % 10,
            from(c.order),
            c.count
        );
    }
    if n == 0 {
        return out;
    }
    let (cont, orders) = mind.continue_with_orders(prompt, n);
    let longest = orders.iter().filter(|&&o| o as usize == MAX_ORDER).count();
    let list: Vec<String> = orders.iter().map(|o| o.to_string()).collect();
    let verdict = match (longest * 100).checked_div(orders.len()).unwrap_or(0) {
        75.. => "mostly recalled: it repeats sequences it has read",
        25..=74 => "mixed: recalled pieces joined by shorter contexts",
        _ => "composed from short contexts (no long sequence recalled)",
    };
    let _ = writeln!(
        out,
        "\ncontinuation of {} units (most probable each time):\n{prompt}{cont}\n\ncontext order of each unit: {}\ncopy indicator: {longest} of {} units from the longest context ({MAX_ORDER}) · {verdict}",
        orders.len(),
        list.join(" "),
        orders.len()
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prediction_shows_probability_and_copying() {
        let mut m = Mind::new();
        let t = "nel mezzo del cammin di nostra vita mi ritrovai per una selva oscura ";
        for _ in 0..4 {
            m.read(t);
        }
        let out = prediction(&m, "nel mezzo del ", 12);
        assert!(out.contains("1. \"cammin\""), "{out}");
        assert!(out.contains('%') && out.contains("copy indicator"), "{out}");
        assert!(prediction(&Mind::new(), "x", 3).contains("knows nothing"));
    }
}
