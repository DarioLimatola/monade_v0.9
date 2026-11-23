//! The atom (recursion 0): the synapse, one byte of data with one byte of score.
//!
//! The first 3 bits of every structure are its recursion level; for the atom
//! they are `000`. Then 2 bits of logical function and 3 bits of quantity (one
//! octal digit). An atom has no meaning outside a word: inside a word it selects
//! one of the 8 neighbours and acts on it.
//!
//! ```text
//! bit   7 6 5 | 4 3   | 2 1 0
//!       0 0 0 | logic | quantity
//! ```
//!
//! # Example
//!
//! ```
//! use monade_core::atom::{Atom, Logic};
//! let a = Atom::new(Logic::And, 3).unwrap();
//! assert_eq!(a.byte(), 0x03);
//! assert_eq!(Atom::new(Logic::Not, 5).unwrap().byte(), 0x1d);
//! ```

use core::fmt;

/// The four logical functions of an atom: functionally complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Logic {
    /// `00`: both the own lane and the neighbour.
    And,
    /// `01`: the own lane or the neighbour.
    Or,
    /// `10`: the own lane differs from the neighbour.
    Xor,
    /// `11`: the neighbour negated (inhibition).
    Not,
}

impl Logic {
    /// The 2-bit code.
    pub const fn code(self) -> u8 {
        match self {
            Logic::And => 0,
            Logic::Or => 1,
            Logic::Xor => 2,
            Logic::Not => 3,
        }
    }

    /// The function of a 2-bit code (only the low 2 bits are read).
    pub const fn from_code(code: u8) -> Logic {
        match code & 3 {
            0 => Logic::And,
            1 => Logic::Or,
            2 => Logic::Xor,
            _ => Logic::Not,
        }
    }

    /// Applies the function to the own lane `own` and the neighbour `other` (bits).
    pub const fn apply(self, own: bool, other: bool) -> bool {
        match self {
            Logic::And => own & other,
            Logic::Or => own | other,
            Logic::Xor => own ^ other,
            Logic::Not => !other,
        }
    }
}

/// Errors of atoms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomError {
    /// The quantity is not an octal digit (0–7).
    Quantity(u8),
    /// The byte does not begin with `000`: it is not an atom.
    NotAnAtom(u8),
}

impl fmt::Display for AtomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AtomError::Quantity(q) => write!(f, "quantity {q} is not an octal digit"),
            AtomError::NotAnAtom(b) => write!(f, "byte {b:#04x} does not begin with 000"),
        }
    }
}

impl std::error::Error for AtomError {}

/// One atom: recursion `000`, a logical function and a quantity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Atom(u8);

impl Atom {
    /// An atom from its function and its quantity (0–7).
    pub const fn new(logic: Logic, quantity: u8) -> Result<Atom, AtomError> {
        if quantity > 7 {
            return Err(AtomError::Quantity(quantity));
        }
        Ok(Atom((logic.code() << 3) | quantity))
    }

    /// Reads a byte; it must begin with `000`.
    pub const fn from_byte(b: u8) -> Result<Atom, AtomError> {
        if b >> 5 != 0 {
            return Err(AtomError::NotAnAtom(b));
        }
        Ok(Atom(b))
    }

    /// The byte.
    pub const fn byte(self) -> u8 {
        self.0
    }

    /// The recursion level: always 0.
    pub const fn recursion(self) -> u8 {
        self.0 >> 5
    }

    /// The logical function.
    pub const fn logic(self) -> Logic {
        Logic::from_code(self.0 >> 3)
    }

    /// The quantity: one octal digit.
    pub const fn quantity(self) -> u8 {
        self.0 & 7
    }
}

/// A word read as 8 atoms: a tensor of 8 synapses.
///
/// Atom `k` reads its own lane `k` and the lane of the neighbour named by its
/// quantity, and applies its function. One step maps 8 input bits to 8 output bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tensor8(pub [Atom; 8]);

impl Tensor8 {
    /// Reads 8 bytes; each must be an atom.
    pub fn from_bytes(b: [u8; 8]) -> Result<Tensor8, AtomError> {
        let mut atoms = [Atom(0); 8];
        for (a, &x) in atoms.iter_mut().zip(b.iter()) {
            *a = Atom::from_byte(x)?;
        }
        Ok(Tensor8(atoms))
    }

    /// The 8 bytes.
    pub fn bytes(&self) -> [u8; 8] {
        let mut b = [0u8; 8];
        for (x, a) in b.iter_mut().zip(self.0.iter()) {
            *x = a.byte();
        }
        b
    }

    /// One step: output lane `k` = function of atom `k` on (lane `k`, lane `quantity`).
    pub fn step(&self, input: u8) -> u8 {
        let mut out = 0u8;
        for (k, a) in self.0.iter().enumerate() {
            let own = (input >> k) & 1 == 1;
            let other = (input >> a.quantity()) & 1 == 1;
            if a.logic().apply(own, other) {
                out |= 1 << k;
            }
        }
        out
    }

    /// Activation: the sum of the scores of the synapses whose output is 1.
    pub fn activation(&self, input: u8, scores: [u8; 8]) -> u32 {
        let out = self.step(input);
        (0..8)
            .filter(|k| (out >> k) & 1 == 1)
            .map(|k| u32::from(scores[k]))
            .sum()
    }
}

/// Classes of characters used by the input gates (the quantity of a gate atom).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CharClass {
    /// Letters (any script).
    Letter = 1,
    /// Digits.
    Digit = 2,
    /// Spaces and tabs.
    Space = 3,
    /// Line breaks.
    Newline = 4,
    /// Punctuation and symbols.
    Mark = 5,
    /// Anything else.
    Other = 6,
}

impl CharClass {
    /// The class of a character.
    pub fn of(c: char) -> CharClass {
        if c.is_alphabetic() {
            CharClass::Letter
        } else if c.is_numeric() {
            CharClass::Digit
        } else if c == '\n' || c == '\r' {
            CharClass::Newline
        } else if c.is_whitespace() {
            CharClass::Space
        } else if c.is_ascii_punctuation() || (!c.is_control() && !c.is_alphanumeric()) {
            CharClass::Mark
        } else {
            CharClass::Other
        }
    }

    /// Letters and digits join into words; every other character is a unit alone.
    pub fn joins(self) -> bool {
        matches!(self, CharClass::Letter | CharClass::Digit)
    }
}

/// The input gates: 8 atoms, one per class, whose quantity is the way the class
/// is routed to. In 0.8.0 every class keeps its own way (identity routing).
pub fn input_gates() -> Tensor8 {
    let mut atoms = [Atom(0); 8];
    for (k, a) in atoms.iter_mut().enumerate() {
        // k < 8, so the quantity is always an octal digit.
        *a = Atom((Logic::Or.code() << 3) | (k as u8));
    }
    Tensor8(atoms)
}

/// The way a character takes through the input gates.
pub fn route(gates: &Tensor8, c: char) -> u8 {
    gates.0[CharClass::of(c) as usize].quantity()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn golden_atoms() {
        assert_eq!(Atom::new(Logic::And, 3).unwrap().byte(), 0x03);
        assert_eq!(Atom::new(Logic::Not, 5).unwrap().byte(), 0x1d);
        assert_eq!(Atom::new(Logic::And, 8), Err(AtomError::Quantity(8)));
        assert_eq!(Atom::from_byte(0x20), Err(AtomError::NotAnAtom(0x20)));
    }

    #[test]
    fn gates_route_by_class() {
        let g = input_gates();
        assert_eq!(route(&g, 'a'), CharClass::Letter as u8);
        assert_eq!(route(&g, '7'), CharClass::Digit as u8);
        assert_eq!(route(&g, ' '), CharClass::Space as u8);
        assert_eq!(route(&g, '\n'), CharClass::Newline as u8);
        assert_eq!(route(&g, ','), CharClass::Mark as u8);
        assert!(CharClass::of('è').joins());
    }

    /// The slow reference of one step: bit by bit, from the definition.
    fn step_oracle(t: &Tensor8, input: u8) -> u8 {
        let bit = |i: u8| (input >> i) & 1 == 1;
        let mut out = 0;
        for k in 0..8u8 {
            let a = t.0[k as usize];
            let v = match a.logic() {
                Logic::And => bit(k) && bit(a.quantity()),
                Logic::Or => bit(k) || bit(a.quantity()),
                Logic::Xor => bit(k) != bit(a.quantity()),
                Logic::Not => !bit(a.quantity()),
            };
            if v {
                out |= 1 << k;
            }
        }
        out
    }

    proptest! {
        #[test]
        fn atom_round_trip(code in 0u8..4, q in 0u8..8) {
            let a = Atom::new(Logic::from_code(code), q).unwrap();
            prop_assert_eq!(a.recursion(), 0);
            prop_assert_eq!(a.logic().code(), code);
            prop_assert_eq!(a.quantity(), q);
            prop_assert_eq!(Atom::from_byte(a.byte()), Ok(a));
        }

        #[test]
        fn step_equals_oracle(bytes in proptest::array::uniform8(0u8..32), input: u8) {
            let t = Tensor8::from_bytes(bytes).unwrap();
            prop_assert_eq!(t.step(input), step_oracle(&t, input));
            prop_assert_eq!(t.bytes(), bytes);
        }
    }
}
