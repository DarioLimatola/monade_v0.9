//! The word (recursion 1 to 7) and the dimensional vector, format D34.
//!
//! A word is polymorphic: its first 3 bits are its recursion `r` and say how to read it.
//!
//! - `000`: a tensor of 8 atoms ([`crate::atom::Tensor8`]), the zero word included;
//! - `001`–`111`: a dimensional vector of recursion 1–7.
//!
//! The dimensional vector (`docs/spec/bits-v1.md`, section "Word, format D34"):
//!
//! ```text
//! byte 0          | byte 1 2 3                          | byte 4 5 6 7
//! r[7:5] | F[4:0] | D0 D1 … D7 (3 bits each, MSB-first)  | V, u32 little-endian
//! ```
//!
//! - `r`: the recursion, in the same 3 bits as every other structure.
//! - `F` (5 bits): the function, polymorphic: its meaning depends on the dimension and on `r`.
//!   In Logos, `F = opcode (3) | mode (2)`.
//! - `D0 … D7`: 8 true dimensions, coordinates 0–7.
//! - `V`: the value (quantity, mask, code point, handle), read according to the address.
//!
//! Point 0 and the foundations (constitution, Logos, primitives, memory addresses, scores, the
//! author) are not in the space: they live in the kernel memory, so every 64-bit word is valid.
//!
//! # Example
//!
//! ```
//! use monade_core::vector::{logos_function, Address, LogosOp, Vector};
//! let f = logos_function(LogosOp::And, 3).unwrap();
//! let v = Vector::new(1, f, Address::ZERO, 0xff).unwrap();
//! assert_eq!(v.to_bytes(), [0x3b, 0, 0, 0, 0xff, 0, 0, 0]);
//! ```

use crate::atom::Tensor8;
use core::fmt;

/// Errors of words and vectors. Never a panic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorError {
    /// A coordinate is not octal (0–7).
    Digit(u8),
    /// The recursion of a vector must be 1–7 (0 is a tensor of atoms).
    Recursion(u8),
    /// The function takes 5 bits (0–31).
    Function(u8),
    /// A Logos mode takes 2 bits (0–3).
    Mode(u8),
    /// A word beginning with `000` whose bytes are not all atoms.
    Atom(crate::atom::AtomError),
}

impl fmt::Display for VectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VectorError::Digit(d) => write!(f, "coordinate {d} is not octal"),
            VectorError::Recursion(r) => write!(f, "recursion {r} is not a vector (1-7)"),
            VectorError::Function(x) => write!(f, "function {x} is beyond 31"),
            VectorError::Mode(m) => write!(f, "Logos mode {m} is beyond 3"),
            VectorError::Atom(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for VectorError {}

/// The 8 operators of Logos (the 3 high bits of the function, in Logos).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LogosOp {
    /// 0: generate a vector from the space.
    Gen,
    /// 1: load.
    Load,
    /// 2: bind (XOR).
    Bind,
    /// 3: permute.
    Perm,
    /// 4: bundle (majority).
    Bundle,
    /// 5: match (Hamming).
    Match,
    /// 6: and (overlap).
    And,
    /// 7: call.
    Call,
}

impl LogosOp {
    /// The operator of a 3-bit code.
    pub const fn from_code(c: u8) -> LogosOp {
        match c & 7 {
            0 => LogosOp::Gen,
            1 => LogosOp::Load,
            2 => LogosOp::Bind,
            3 => LogosOp::Perm,
            4 => LogosOp::Bundle,
            5 => LogosOp::Match,
            6 => LogosOp::And,
            _ => LogosOp::Call,
        }
    }
}

/// The address: 8 coordinates `D0 … D7` (8 true dimensions), 24 bits, `D0` the highest 3.
///
/// Coordinates, object identity, composition path and memory address are distinct things.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Address(u32);

impl Address {
    /// Largest coordinates + 1.
    pub const LIMIT: u32 = 1 << 24;

    /// All coordinates 0: an ordinary place, not point 0.
    pub const ZERO: Address = Address(0);

    /// From the 8 coordinates; `D0` first.
    pub fn from_digits(d: [u8; 8]) -> Result<Address, VectorError> {
        let mut n = 0u32;
        for &x in &d {
            if x > 7 {
                return Err(VectorError::Digit(x));
            }
            n = (n << 3) | u32::from(x);
        }
        Ok(Address(n))
    }

    /// The 8 coordinates; `D0` first.
    pub fn digits(self) -> [u8; 8] {
        let mut d = [0u8; 8];
        for (k, x) in d.iter_mut().enumerate() {
            *x = ((self.0 >> (21 - 3 * k)) & 7) as u8;
        }
        d
    }

    /// The 24-bit number.
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// From the low 24 bits of a number.
    pub const fn from_bits(n: u32) -> Address {
        Address(n & (Self::LIMIT - 1))
    }

    /// The three bytes, big-endian.
    pub const fn to_bytes(self) -> [u8; 3] {
        [(self.0 >> 16) as u8, (self.0 >> 8) as u8, self.0 as u8]
    }

    /// From three bytes, big-endian.
    pub const fn from_bytes(b: [u8; 3]) -> Address {
        Address(((b[0] as u32) << 16) | ((b[1] as u32) << 8) | (b[2] as u32))
    }

    /// The number of equal leading coordinates (0–8).
    pub const fn common(self, other: Address) -> u8 {
        let x = (self.0 ^ other.0) << 8;
        if x == 0 {
            8
        } else {
            (x.leading_zeros() / 3) as u8
        }
    }
}

/// A dimensional vector: recursion, function, coordinates, value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Vector {
    r: u8,
    function: u8,
    /// Where it is.
    pub coords: Address,
    /// The value, read according to the address.
    pub value: u32,
}

impl Vector {
    /// A vector: recursion 1–7, function 0–31.
    pub fn new(r: u8, function: u8, coords: Address, value: u32) -> Result<Vector, VectorError> {
        if r == 0 || r > 7 {
            return Err(VectorError::Recursion(r));
        }
        if function > 31 {
            return Err(VectorError::Function(function));
        }
        Ok(Vector {
            r,
            function,
            coords,
            value,
        })
    }

    /// The recursion (1–7).
    pub const fn recursion(&self) -> u8 {
        self.r
    }

    /// The function (5 bits); its meaning depends on the dimension and on the recursion.
    pub const fn function(&self) -> u8 {
        self.function
    }

    /// The 8 bytes, in memory order.
    pub fn to_bytes(&self) -> [u8; 8] {
        let c = self.coords.to_bytes();
        let v = self.value.to_le_bytes();
        [
            (self.r << 5) | self.function,
            c[0],
            c[1],
            c[2],
            v[0],
            v[1],
            v[2],
            v[3],
        ]
    }

    /// From 8 bytes; the first 3 bits must not be `000` (atoms).
    pub fn from_bytes(b: [u8; 8]) -> Result<Vector, VectorError> {
        Vector::new(
            b[0] >> 5,
            b[0] & 31,
            Address::from_bytes([b[1], b[2], b[3]]),
            u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        )
    }
}

/// The Logos function: `opcode (3) | mode (2)`.
pub fn logos_function(op: LogosOp, mode: u8) -> Result<u8, VectorError> {
    if mode > 3 {
        return Err(VectorError::Mode(mode));
    }
    Ok(((op as u8) << 2) | mode)
}

/// Opcode and mode of a function read as Logos (its low 5 bits).
pub const fn logos_parts(function: u8) -> (LogosOp, u8) {
    (LogosOp::from_code((function >> 2) & 7), function & 3)
}

/// The two readings of a word, by its first 3 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading {
    /// `000`: a tensor of 8 atoms (the zero word included).
    Atoms(Tensor8),
    /// `001`–`111`: a dimensional vector of recursion 1–7.
    Vector(Vector),
}

impl Reading {
    /// Reads a word.
    pub fn of(b: [u8; 8]) -> Result<Reading, VectorError> {
        if b[0] >> 5 == 0 {
            // Every byte must begin with 000 to be an atom.
            Tensor8::from_bytes(b)
                .map(Reading::Atoms)
                .map_err(VectorError::Atom)
        } else {
            Vector::from_bytes(b).map(Reading::Vector)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom::{Atom, Logic};
    use proptest::prelude::*;

    #[test]
    fn golden_words() {
        // The example of the specification.
        let f = logos_function(LogosOp::And, 3).unwrap();
        assert_eq!(f, 27);
        let v = Vector::new(1, f, Address::ZERO, 0xff).unwrap();
        assert_eq!(v.to_bytes(), [0x3b, 0, 0, 0, 0xff, 0, 0, 0]);
        assert_eq!(logos_parts(v.function()), (LogosOp::And, 3));
        // Every coordinate 7, recursion 7, function 31.
        let top = Address::from_digits([7; 8]).unwrap();
        let w = Vector::new(7, 31, top, 0x0403_0201).unwrap();
        assert_eq!(w.to_bytes(), [0xff, 0xff, 0xff, 0xff, 1, 2, 3, 4]);
        // The zero word is an ordinary word: 8 atoms 00, not point 0.
        assert!(matches!(Reading::of([0; 8]), Ok(Reading::Atoms(_))));
    }

    #[test]
    fn readings_by_first_bits() {
        let atoms = [Atom::new(Logic::And, 3).unwrap().byte(); 8];
        assert!(matches!(Reading::of(atoms), Ok(Reading::Atoms(_))));
        let v = Vector::new(2, 5, Address::from_bits(0o1234_5670), 'é' as u32).unwrap();
        assert_eq!(Reading::of(v.to_bytes()), Ok(Reading::Vector(v)));
        // A tensor whose later byte is not an atom is refused.
        assert!(Reading::of([0x03, 0x20, 0, 0, 0, 0, 0, 0]).is_err());
    }

    #[test]
    fn refusals() {
        assert_eq!(
            Vector::new(0, 0, Address::ZERO, 0),
            Err(VectorError::Recursion(0))
        );
        assert_eq!(
            Vector::new(8, 0, Address::ZERO, 0),
            Err(VectorError::Recursion(8))
        );
        assert_eq!(
            Vector::new(1, 32, Address::ZERO, 0),
            Err(VectorError::Function(32))
        );
        assert_eq!(logos_function(LogosOp::Gen, 4), Err(VectorError::Mode(4)));
        assert_eq!(
            Address::from_digits([0, 8, 0, 0, 0, 0, 0, 0]),
            Err(VectorError::Digit(8))
        );
    }

    #[test]
    fn common_ancestor() {
        let a = Address::from_digits([1, 2, 3, 4, 5, 6, 7, 0]).unwrap();
        let b = Address::from_digits([1, 2, 3, 0, 5, 6, 7, 0]).unwrap();
        assert_eq!(a.common(a), 8);
        assert_eq!(a.common(b), 3);
    }

    proptest! {
        #[test]
        fn address_round_trip(d in proptest::array::uniform8(0u8..8)) {
            let a = Address::from_digits(d).unwrap();
            prop_assert_eq!(a.digits(), d);
            prop_assert_eq!(Address::from_bytes(a.to_bytes()), a);
            prop_assert_eq!(Address::from_bits(a.bits()), a);
        }

        #[test]
        fn vector_round_trip(r in 1u8..8, f in 0u8..32, c in 0u32..(1 << 24), v: u32) {
            let x = Vector::new(r, f, Address::from_bits(c), v).unwrap();
            prop_assert_eq!(Vector::from_bytes(x.to_bytes()), Ok(x));
            prop_assert_eq!(Reading::of(x.to_bytes()), Ok(Reading::Vector(x)));
        }

        #[test]
        fn every_word_has_a_reading_or_a_clear_error(b: [u8; 8]) {
            let ok = Reading::of(b).is_ok();
            let atoms = b.iter().all(|x| x >> 5 == 0);
            prop_assert_eq!(ok, b[0] >> 5 != 0 || atoms);
        }

        #[test]
        fn logos_round_trip(op in 0u8..8, mode in 0u8..4) {
            let f = logos_function(LogosOp::from_code(op), mode).unwrap();
            prop_assert_eq!(logos_parts(f), (LogosOp::from_code(op), mode));
        }
    }
}
