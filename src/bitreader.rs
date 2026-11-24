//! MSB-first bitstream reader used by both ATRAC decoders.

use crate::{Error, Result};

/// MSB-first bit reader over a byte slice.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    /// Create a reader over `data`.
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }
    /// Total bits available.
    pub fn len_bits(&self) -> usize {
        self.data.len() * 8
    }
    /// Bits consumed so far.
    pub fn position(&self) -> usize {
        self.bit_pos
    }
    /// Bits remaining.
    pub fn remaining(&self) -> usize {
        self.len_bits().saturating_sub(self.bit_pos)
    }
    /// Whether the reader is at the start.
    pub fn is_empty(&self) -> bool {
        self.remaining() == 0
    }
    /// Read `n` (0..=32) bits as an unsigned value.
    pub fn read(&mut self, n: u32) -> Result<u32> {
        if n > 32 {
            return Err(Error::InvalidField {
                what: "bit count",
                value: n as u64,
            });
        }
        if n == 0 {
            return Ok(0);
        }
        if self.remaining() < n as usize {
            return Err(Error::UnexpectedEof);
        }
        let mut v: u32 = 0;
        for _ in 0..n {
            let byte = self.data[self.bit_pos / 8];
            let bit = (byte >> (7 - (self.bit_pos % 8))) & 1;
            v = (v << 1) | bit as u32;
            self.bit_pos += 1;
        }
        Ok(v)
    }
    /// Read a single bit.
    pub fn read_bit(&mut self) -> Result<bool> {
        Ok(self.read(1)? == 1)
    }
    /// Read `n` bits as a signed two's-complement value of `n` bits.
    pub fn read_signed(&mut self, n: u32) -> Result<i32> {
        if n == 0 || n > 32 {
            return Err(Error::InvalidField {
                what: "signed bit count",
                value: n as u64,
            });
        }
        let v = self.read(n)? as i32;
        let shift = 32 - n;
        Ok((v << shift) >> shift)
    }
    /// Peek `n` bits without consuming.
    pub fn peek(&self, n: u32) -> Result<u32> {
        let mut c = self.clone();
        c.read(n)
    }
    /// Skip `n` bits.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        if self.remaining() < n {
            return Err(Error::UnexpectedEof);
        }
        self.bit_pos += n;
        Ok(())
    }
    /// Align to the next byte boundary.
    pub fn align_byte(&mut self) {
        self.bit_pos = (self.bit_pos + 7) / 8 * 8;
    }
}

/// MSB-first bit writer (used by tests to synthesise frames).
#[cfg(feature = "alloc")]
#[derive(Debug, Default)]
pub struct BitWriter {
    /// Accumulated bytes.
    pub bytes: alloc::vec::Vec<u8>,
    cur: u32,
    nbits: u32,
}

#[cfg(feature = "alloc")]
impl BitWriter {
    /// Create an empty writer.
    pub fn new() -> Self {
        Self::default()
    }
    /// Write the low `n` bits of `v`.
    pub fn write(&mut self, v: u32, n: u32) {
        for i in (0..n).rev() {
            let bit = (v >> i) & 1;
            self.cur = (self.cur << 1) | bit;
            self.nbits += 1;
            if self.nbits == 8 {
                self.bytes.push(self.cur as u8);
                self.cur = 0;
                self.nbits = 0;
            }
        }
    }
    /// Flush, padding with zero bits to a byte boundary.
    pub fn finish(mut self) -> alloc::vec::Vec<u8> {
        if self.nbits > 0 {
            self.bytes.push((self.cur << (8 - self.nbits)) as u8);
        }
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn msb_first_read() {
        let mut r = BitReader::new(&[0b1011_0011]);
        assert_eq!(r.read(4).unwrap(), 0b1011);
        assert_eq!(r.read_signed(4).unwrap(), 3);
        assert_eq!(r.remaining(), 0);
        assert_eq!(r.read(1), Err(Error::UnexpectedEof));
    }
    #[cfg(feature = "alloc")]
    #[test]
    fn writer_roundtrip() {
        let mut w = BitWriter::new();
        w.write(0b101, 3);
        w.write(0xAB, 8);
        let b = w.finish();
        let mut r = BitReader::new(&b);
        assert_eq!(r.read(3).unwrap(), 0b101);
        assert_eq!(r.read(8).unwrap(), 0xAB);
    }
}
