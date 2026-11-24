//! Canonical Huffman decoding with clean-room code tables.
//!
//! Tables are defined by code-length lists only; canonical codes are
//! assigned in symbol order, so no copyrighted Sony table bytes are used.

use crate::bitreader::BitReader;
use crate::{Error, Result};

/// A canonical Huffman codebook defined by per-symbol code lengths.
#[derive(Debug, Clone)]
pub struct HuffmanBook {
    lengths: &'static [u8],
    // first code and first index per length, computed at construction.
    first_code: [u32; 17],
    first_idx: [u32; 17],
    max_len: u8,
}

impl HuffmanBook {
    /// Build a book from code lengths (0 = symbol unused). Validates Kraft.
    pub fn new(lengths: &'static [u8]) -> Result<Self> {
        let mut count = [0u32; 17];
        for &l in lengths {
            if l > 16 {
                return Err(Error::InvalidBitstream("huffman length > 16"));
            }
            if l > 0 {
                count[l as usize] += 1;
            }
        }
        // Kraft check: sum 2^-l <= 1
        let mut kraft: u32 = 0;
        for (l, &c) in count.iter().enumerate().skip(1) {
            kraft += c << (16 - l);
        }
        if kraft > (1 << 16) {
            return Err(Error::InvalidBitstream("huffman kraft overflow"));
        }
        let mut first_code = [0u32; 17];
        let mut first_idx = [0u32; 17];
        let mut code = 0u32;
        let mut idx = 0u32;
        let max_len = lengths.iter().copied().max().unwrap_or(0);
        for l in 1..=16u8 {
            first_code[l as usize] = code;
            first_idx[l as usize] = idx;
            for (s, &sl) in lengths.iter().enumerate() {
                if sl == l {
                    idx += 1;
                    code += 1;
                    let _ = s;
                }
            }
            code <<= 1;
        }
        Ok(Self {
            lengths,
            first_code,
            first_idx,
            max_len,
        })
    }

    /// Decode one symbol.
    pub fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code: u32 = 0;
        for len in 1..=self.max_len {
            code = (code << 1) | br.read(1)?;
            let base = self.first_code[len as usize];
            if code >= base {
                let off = code - base;
                // count symbols with this length
                let mut seen = 0u32;
                for (s, &l) in self.lengths.iter().enumerate() {
                    if l == len {
                        if seen == off {
                            return Ok(s as u16);
                        }
                        seen += 1;
                    }
                }
            }
            let _ = self.first_idx;
        }
        Err(Error::InvalidBitstream("huffman code not found"))
    }

    /// Encode helper for tests: write canonical code for `sym`.
    #[cfg(feature = "alloc")]
    pub fn encode(&self, w: &mut crate::bitreader::BitWriter, sym: u16) -> Result<()> {
        let len = *self
            .lengths
            .get(sym as usize)
            .ok_or(Error::InvalidBitstream("bad symbol"))?;
        if len == 0 {
            return Err(Error::InvalidBitstream("unused symbol"));
        }
        // find rank among same-length symbols
        let mut rank = 0u32;
        for (s, &l) in self.lengths.iter().enumerate() {
            if s == sym as usize {
                break;
            }
            if l == len {
                rank += 1;
            }
        }
        let code = self.first_code[len as usize] + rank;
        w.write(code, len as u32);
        Ok(())
    }
}

/// Clean-room spectral Huffman lengths for ATRAC3 (17 symbols: -8..=8).
/// Index 8 (zero) gets the short code. Kraft: 2⁻² + 8·2⁻⁴ + 8·2⁻⁵ = 1.
pub static ATRAC3_SPEC_LENGTHS: &[u8] = &[4, 4, 4, 4, 4, 4, 4, 4, 2, 5, 5, 5, 5, 5, 5, 5, 5];
/// Clean-room scalefactor Huffman lengths (symbols 0..=15, all length 4).
pub static SF_LENGTHS: &[u8] = &[4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4];
/// Clean-room ATRAC9 spectrum lengths (symbols 0..=16).
pub static AT9_SPEC_LENGTHS: &[u8] = &[4, 4, 4, 4, 4, 4, 4, 4, 2, 5, 5, 5, 5, 5, 5, 5, 5];

/// Get the ATRAC3 spectral book.
pub fn atrac3_spec_book() -> HuffmanBook {
    HuffmanBook::new(ATRAC3_SPEC_LENGTHS).expect("static book valid")
}
/// Get the scalefactor book.
pub fn sf_book() -> HuffmanBook {
    HuffmanBook::new(SF_LENGTHS).expect("static book valid")
}
/// Get the ATRAC9 spectral book.
pub fn at9_spec_book() -> HuffmanBook {
    HuffmanBook::new(AT9_SPEC_LENGTHS).expect("static book valid")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitreader::BitWriter;
    #[test]
    fn kraft_rejects_overflow() {
        assert!(HuffmanBook::new(&[1, 1, 1]).is_err());
    }
    #[cfg(feature = "alloc")]
    #[test]
    fn roundtrip_all_symbols() {
        for book in [atrac3_spec_book(), sf_book(), at9_spec_book()] {
            for s in 0..book.lengths.len() as u16 {
                if book.lengths[s as usize] == 0 {
                    continue;
                }
                let mut w = BitWriter::new();
                book.encode(&mut w, s).unwrap();
                let bytes = w.finish();
                let mut r = BitReader::new(&bytes);
                assert_eq!(book.decode(&mut r).unwrap(), s);
            }
        }
    }
}
