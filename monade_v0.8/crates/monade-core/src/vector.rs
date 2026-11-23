//! The word (recursion 1) and the dimensional vector.
//!
//! A word is polymorphic: its first 3 bits say how to read it.
//!
//! - all zeros: point 0, the void;
//! - `000`: a tensor of 8 atoms ([`crate::atom::Tensor8`]);
//! - `001`: a dimensional vector.
//!
//! The dimensional vector is byte-aligned:
//!
//! ```text
//! byte  0 1 2             | 3        | 4 5 6 7
//!       address (24 bits) | function | value (u32, little-endian)
//! ```
//!
//! The address is a 24-bit big-endian number of 8 octal digits `d0 … d7`;
//! `d0` is the recursion level (1 for a vector). The address decides how bytes
//! 3–7 are read (polymorphism by address). Addresses whose digits `d1` and `d2`
//! are 0 form the reserved zone: the system dimensions, chosen by `d3`.
//!
//! # Example
//!
//! ```
//! use monade_core::vector::{LogosOp, Vector};
//! let v = Vector::logos(LogosOp::And, 3, 0xff).unwrap();
//! assert_eq!(v.to_bytes(), [0x20, 0x10, 0x00, 0xc3, 0xff, 0, 0, 0]);
//! ```

use crate::atom::{AtomError, Tensor8};
use core::fmt;

/// Errors of addresses and vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorError {
    /// A digit is not octal (0–7).
    Digit(u8),
    /// The first digit is not the recursion level of a vector (1).
    Recursion(u8),
    /// A position of the input window is beyond 4095.
    Position(u16),
    /// A local argument of Logos is beyond 31.
    Argument(u8),
    /// The word is neither point 0, nor a tensor of atoms, nor a vector.
    Word(u8),
    /// A byte of a tensor of atoms is not an atom.
    Atom(AtomError),
}

impl fmt::Display for VectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VectorError::Digit(d) => write!(f, "digit {d} is not octal"),
            VectorError::Recursion(r) => write!(f, "recursion {r} is not a vector (1)"),
            VectorError::Position(p) => write!(f, "position {p} is beyond 4095"),
            VectorError::Argument(a) => write!(f, "Logos argument {a} is beyond 31"),
            VectorError::Word(b) => write!(f, "a word cannot begin with {:03b}", b >> 5),
            VectorError::Atom(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for VectorError {}

/// The system dimensions of the reserved zone, chosen by digit `d3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SystemDim {
    /// 0: the input (UTF-8), next to point 0, where every input passes.
    Input,
    /// 1: Logos, the inner language.
    Logos,
    /// 2: links (the type of a container of links).
    Links,
    /// 3: the level of abstraction.
    Abstraction,
    /// 4: memory addresses (addresses are dimensions).
    Memory,
    /// 5: scores and metadata.
    Scores,
    /// 6: order and time.
    Order,
    /// 7: reserved for the author.
    Author,
}

impl SystemDim {
    /// The digit `d3` of the dimension.
    pub const fn digit(self) -> u8 {
        self as u8
    }

    /// The dimension of a digit.
    pub const fn from_digit(d: u8) -> SystemDim {
        match d & 7 {
            0 => SystemDim::Input,
            1 => SystemDim::Logos,
            2 => SystemDim::Links,
            3 => SystemDim::Abstraction,
            4 => SystemDim::Memory,
            5 => SystemDim::Scores,
            6 => SystemDim::Order,
            _ => SystemDim::Author,
        }
    }
}

/// A 24-bit dimensional address: 8 octal digits, the first is the recursion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Address(u32);

impl Address {
    /// Largest address + 1.
    pub const LIMIT: u32 = 1 << 24;

    /// An address from its 8 digits.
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

    /// The 8 digits; `d0` first.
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

    /// An address from the low 24 bits of a number.
    pub const fn from_bits(n: u32) -> Address {
        Address(n & (Self::LIMIT - 1))
    }

    /// The recursion level (digit `d0`).
    pub const fn recursion(self) -> u8 {
        (self.0 >> 21) as u8
    }

    /// In the reserved zone: digits `d1` and `d2` are 0.
    pub const fn is_reserved(self) -> bool {
        (self.0 >> 15) & 0o77 == 0
    }

    /// The system dimension, when the address is reserved.
    pub const fn system(self) -> Option<SystemDim> {
        if self.is_reserved() {
            Some(SystemDim::from_digit(((self.0 >> 12) & 7) as u8))
        } else {
            None
        }
    }

    /// The address of a position (0–4095) of the input window: `1 0 0 0 p p p p`.
    pub fn input(position: u16) -> Result<Address, VectorError> {
        if position > 0o7777 {
            return Err(VectorError::Position(position));
        }
        Ok(Address((1 << 21) | u32::from(position)))
    }

    /// The address of Logos: `1 0 0 1 0 0 0 0`.
    pub const fn logos() -> Address {
        Address((1 << 21) | (1 << 12))
    }

    /// The three bytes, big-endian.
    pub const fn to_bytes(self) -> [u8; 3] {
        [(self.0 >> 16) as u8, (self.0 >> 8) as u8, self.0 as u8]
    }

    /// From three bytes, big-endian.
    pub const fn from_bytes(b: [u8; 3]) -> Address {
        Address(((b[0] as u32) << 16) | ((b[1] as u32) << 8) | (b[2] as u32))
    }

    /// Level of the common ancestor of two addresses: the number of equal
    /// leading digits (0–8). The hierarchical distance is `8 - common`.
    pub const fn common(self, other: Address) -> u8 {
        let x = (self.0 ^ other.0) << 8;
        if x == 0 {
            8
        } else {
            (x.leading_zeros() / 3) as u8
        }
    }
}

/// The 8 operators of Logos (the 3 high bits of the function byte).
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

/// A dimensional vector: address, function, value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Vector {
    /// Where it is, and how it is read.
    pub address: Address,
    /// The function (8 bits).
    pub function: u8,
    /// The value (32 bits): a quantity, a mask, a code point, depending on the address.
    pub value: u32,
}

impl Vector {
    /// A vector; the address must have recursion 1.
    pub fn new(address: Address, function: u8, value: u32) -> Result<Vector, VectorError> {
        if address.recursion() != 1 {
            return Err(VectorError::Recursion(address.recursion()));
        }
        Ok(Vector {
            address,
            function,
            value,
        })
    }

    /// A character of the input at a position of the input window.
    pub fn input(position: u16, function: u8, c: char) -> Result<Vector, VectorError> {
        Vector::new(Address::input(position)?, function, u32::from(c))
    }

    /// A Logos instruction: operator, local argument (0–31), value.
    pub fn logos(op: LogosOp, argument: u8, value: u32) -> Result<Vector, VectorError> {
        if argument > 31 {
            return Err(VectorError::Argument(argument));
        }
        Vector::new(Address::logos(), ((op as u8) << 5) | argument, value)
    }

    /// The Logos operator and argument, when the vector is in the Logos dimension.
    pub fn logos_parts(&self) -> Option<(LogosOp, u8)> {
        (self.address.system() == Some(SystemDim::Logos))
            .then(|| (LogosOp::from_code(self.function >> 5), self.function & 31))
    }

    /// The 8 bytes, in memory order.
    pub fn to_bytes(&self) -> [u8; 8] {
        let a = self.address.to_bytes();
        let v = self.value.to_le_bytes();
        [a[0], a[1], a[2], self.function, v[0], v[1], v[2], v[3]]
    }

    /// From 8 bytes; the first 3 bits must be `001`.
    pub fn from_bytes(b: [u8; 8]) -> Result<Vector, VectorError> {
        let address = Address::from_bytes([b[0], b[1], b[2]]);
        Vector::new(address, b[3], u32::from_le_bytes([b[4], b[5], b[6], b[7]]))
    }
}

/// The three readings of a word, decided by its first 3 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading {
    /// All zeros: point 0, the void.
    Void,
    /// `000`: a tensor of 8 atoms.
    Atoms(Tensor8),
    /// `001`: a dimensional vector.
    Vector(Vector),
}

impl Reading {
    /// Reads a word.
    pub fn of(b: [u8; 8]) -> Result<Reading, VectorError> {
        if b == [0; 8] {
            return Ok(Reading::Void);
        }
        match b[0] >> 5 {
            0 => Tensor8::from_bytes(b)
                .map(Reading::Atoms)
                .map_err(VectorError::Atom),
            1 => Vector::from_bytes(b).map(Reading::Vector),
            _ => Err(VectorError::Word(b[0])),
        }
    }
}

/// A link: a child of its start dimension. Start and arrival addresses, and a quantity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Link {
    /// The start (also the address of the container: a check).
    pub start: Address,
    /// The arrival.
    pub arrival: Address,
    /// The quantity (16 bits).
    pub quantity: u16,
}

impl Link {
    /// The 8 bytes: start (3), arrival (3), quantity (2, little-endian).
    pub fn to_bytes(&self) -> [u8; 8] {
        let s = self.start.to_bytes();
        let a = self.arrival.to_bytes();
        let q = self.quantity.to_le_bytes();
        [s[0], s[1], s[2], a[0], a[1], a[2], q[0], q[1]]
    }

    /// From 8 bytes.
    pub fn from_bytes(b: [u8; 8]) -> Link {
        Link {
            start: Address::from_bytes([b[0], b[1], b[2]]),
            arrival: Address::from_bytes([b[3], b[4], b[5]]),
            quantity: u16::from_le_bytes([b[6], b[7]]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom::{Atom, Logic};
    use proptest::prelude::*;

    #[test]
    fn golden_vectors() {
        assert_eq!(Reading::of([0; 8]), Ok(Reading::Void));
        let input = Vector::input(0, 0, 'a').unwrap();
        assert_eq!(input.to_bytes(), [0x20, 0, 0, 0, 0x61, 0, 0, 0]);
        assert_eq!(input.address.system(), Some(SystemDim::Input));
        let logos = Vector::logos(LogosOp::And, 3, 0xff).unwrap();
        assert_eq!(logos.to_bytes(), [0x20, 0x10, 0x00, 0xc3, 0xff, 0, 0, 0]);
        assert_eq!(logos.logos_parts(), Some((LogosOp::And, 3)));
        assert_eq!(Address::logos().digits(), [1, 0, 0, 1, 0, 0, 0, 0]);
    }

    #[test]
    fn readings_by_first_bits() {
        let atoms = [Atom::new(Logic::And, 3).unwrap().byte(); 8];
        assert!(matches!(Reading::of(atoms), Ok(Reading::Atoms(_))));
        let v = Vector::input(7, 1, 'é').unwrap().to_bytes();
        assert!(matches!(Reading::of(v), Ok(Reading::Vector(_))));
        assert_eq!(
            Reading::of([0x40, 0, 0, 0, 0, 0, 0, 0]),
            Err(VectorError::Word(0x40))
        );
        // A tensor whose later byte is not an atom is refused.
        assert!(Reading::of([0x03, 0x20, 0, 0, 0, 0, 0, 0]).is_err());
    }

    #[test]
    fn reserved_zone_and_errors() {
        assert!(Address::logos().is_reserved());
        let free = Address::from_digits([1, 0, 1, 0, 0, 0, 0, 0]).unwrap();
        assert!(!free.is_reserved());
        assert_eq!(free.system(), None);
        assert_eq!(Address::input(4096), Err(VectorError::Position(4096)));
        assert_eq!(
            Vector::logos(LogosOp::Gen, 32, 0),
            Err(VectorError::Argument(32))
        );
        assert_eq!(
            Address::from_digits([1, 8, 0, 0, 0, 0, 0, 0]),
            Err(VectorError::Digit(8))
        );
        let rec0 = Address::from_digits([0; 8]).unwrap();
        assert_eq!(Vector::new(rec0, 0, 0), Err(VectorError::Recursion(0)));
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
        fn vector_round_trip(d in proptest::array::uniform7(0u8..8), f: u8, v: u32) {
            let mut digits = [1u8; 8];
            digits[1..].copy_from_slice(&d);
            let x = Vector::new(Address::from_digits(digits).unwrap(), f, v).unwrap();
            prop_assert_eq!(Vector::from_bytes(x.to_bytes()), Ok(x));
            prop_assert_eq!(Reading::of(x.to_bytes()), Ok(Reading::Vector(x)));
        }

        #[test]
        fn link_round_trip(s in 0u32..(1 << 24), a in 0u32..(1 << 24), q: u16) {
            let l = Link { start: Address::from_bits(s), arrival: Address::from_bits(a), quantity: q };
            prop_assert_eq!(Link::from_bytes(l.to_bytes()), l);
        }
    }
}
