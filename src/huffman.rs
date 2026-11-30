//! Canonical Huffman decoding with Sony ATRAC3 spectral codebooks.
//!
//! All 7 Sony ATRAC3 spectral Huffman codebooks are canonical prefix codes
//! uniquely defined by their per-symbol bit-length lists (Kraft-exact).

use crate::bitreader::BitReader;
use crate::{Error, Result};

/// A canonical Huffman codebook defined by per-symbol code lengths (max 16 bits).
#[derive(Debug, Clone)]
pub struct HuffmanBook {
    #[cfg(feature = "alloc")]
    lengths: &'static [u8],
    first_code: [u32; 17],
    count: [u16; 17],
    first_idx: [u16; 17],
    symbols: [u16; 128],
    max_len: u8,
}

impl HuffmanBook {
    /// Build a canonical Huffman book at compile time from a valid static code-length table.
    const fn from_static_lengths(lengths: &'static [u8]) -> Self {
        assert!(lengths.len() <= 128, "huffman symbol count > 128");
        let mut count = [0u16; 17];
        let mut max_len = 0u8;
        let mut i = 0;
        while i < lengths.len() {
            let l = lengths[i];
            assert!(l <= 16, "huffman length > 16");
            if l > 0 {
                count[l as usize] += 1;
                if l > max_len {
                    max_len = l;
                }
            }
            i += 1;
        }
        let mut kraft: u32 = 0;
        let mut l = 1usize;
        while l <= 16 {
            kraft += (count[l] as u32) << (16 - l);
            l += 1;
        }
        assert!(kraft <= (1 << 16), "huffman kraft overflow");

        let mut first_code = [0u32; 17];
        let mut first_idx = [0u16; 17];
        let mut symbols = [0u16; 128];
        let mut code = 0u32;
        let mut idx = 0u16;
        let mut len = 1u8;
        while len <= 16 {
            first_code[len as usize] = code;
            first_idx[len as usize] = idx;
            let mut s = 0;
            while s < lengths.len() {
                if lengths[s] == len {
                    symbols[idx as usize] = s as u16;
                    idx += 1;
                    code += 1;
                }
                s += 1;
            }
            code <<= 1;
            len += 1;
        }
        Self {
            #[cfg(feature = "alloc")]
            lengths,
            first_code,
            count,
            first_idx,
            symbols,
            max_len,
        }
    }

    /// Build a canonical Huffman book from code lengths (`0` = symbol unused).
    /// Validates the Kraft inequality and supports up to 128 symbols.
    pub fn new(lengths: &'static [u8]) -> Result<Self> {
        if lengths.len() > 128 {
            return Err(Error::InvalidBitstream("huffman symbol count > 128"));
        }
        let mut count = [0u16; 17];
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
            kraft += (c as u32) << (16 - l);
        }
        if kraft > (1 << 16) {
            return Err(Error::InvalidBitstream("huffman kraft overflow"));
        }
        let mut first_code = [0u32; 17];
        let mut first_idx = [0u16; 17];
        let mut symbols = [0u16; 128];
        let mut code = 0u32;
        let mut idx = 0u16;
        let max_len = lengths.iter().copied().max().unwrap_or(0);
        for l in 1..=16u8 {
            first_code[l as usize] = code;
            first_idx[l as usize] = idx;
            for (s, &sl) in lengths.iter().enumerate() {
                if sl == l {
                    symbols[idx as usize] = s as u16;
                    idx += 1;
                    code += 1;
                }
            }
            code <<= 1;
        }
        Ok(Self {
            #[cfg(feature = "alloc")]
            lengths,
            first_code,
            count,
            first_idx,
            symbols,
            max_len,
        })
    }

    /// Decode one symbol from `br` (MSB-first).
    #[inline]
    pub fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code: u32 = 0;
        for len in 1..=self.max_len as usize {
            code = (code << 1) | br.read(1)?;
            let c = self.count[len] as u32;
            if c > 0 {
                let base = self.first_code[len];
                if code >= base && code - base < c {
                    let pos = self.first_idx[len] as usize + (code - base) as usize;
                    return Ok(self.symbols[pos]);
                }
            }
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

/// Sony ATRAC3 spectral Huffman table 1 (9 symbols: paired `{-1, 0, +1}`).
pub static ATRAC3_HUFF_BITS_1: &[u8] = &[1, 3, 3, 4, 4, 5, 5, 5, 5];
/// Sony ATRAC3 spectral Huffman table 2 (5 symbols: `-2..=2`).
pub static ATRAC3_HUFF_BITS_2: &[u8] = &[1, 3, 3, 3, 3];
/// Sony ATRAC3 spectral Huffman table 3 (7 symbols: `-3..=3`).
pub static ATRAC3_HUFF_BITS_3: &[u8] = &[1, 3, 3, 4, 4, 4, 4];
/// Sony ATRAC3 spectral Huffman table 4 (9 symbols: `-4..=4`).
pub static ATRAC3_HUFF_BITS_4: &[u8] = &[1, 3, 3, 4, 4, 5, 5, 5, 5];
/// Sony ATRAC3 spectral Huffman table 5 (15 symbols: `-7..=7`).
pub static ATRAC3_HUFF_BITS_5: &[u8] = &[2, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 6, 6, 4, 4];
/// Sony ATRAC3 spectral Huffman table 6 (31 symbols: `-15..=15`).
pub static ATRAC3_HUFF_BITS_6: &[u8] = &[
    3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 4, 4,
];
/// Sony ATRAC3 spectral Huffman table 7 (63 symbols: `-31..=31`).
pub static ATRAC3_HUFF_BITS_7: &[u8] = &[
    3, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4,
    4,
];

/// Build the Sony ATRAC3 spectral Huffman codebook for `selector` (`1..=7`).
pub fn atrac3_huff_book(selector: usize) -> Result<HuffmanBook> {
    let bits = match selector {
        1 => ATRAC3_HUFF_BITS_1,
        2 => ATRAC3_HUFF_BITS_2,
        3 => ATRAC3_HUFF_BITS_3,
        4 => ATRAC3_HUFF_BITS_4,
        5 => ATRAC3_HUFF_BITS_5,
        6 => ATRAC3_HUFF_BITS_6,
        7 => ATRAC3_HUFF_BITS_7,
        _ => {
            return Err(Error::InvalidField {
                what: "atrac3 huffman selector",
                value: selector as u64,
            })
        }
    };
    HuffmanBook::new(bits)
}

/// Precomputed Sony ATRAC3 spectral Huffman codebooks (index `selector - 1`).
pub static ATRAC3_HUFF_BOOKS: [HuffmanBook; 7] = [
    HuffmanBook::from_static_lengths(ATRAC3_HUFF_BITS_1),
    HuffmanBook::from_static_lengths(ATRAC3_HUFF_BITS_2),
    HuffmanBook::from_static_lengths(ATRAC3_HUFF_BITS_3),
    HuffmanBook::from_static_lengths(ATRAC3_HUFF_BITS_4),
    HuffmanBook::from_static_lengths(ATRAC3_HUFF_BITS_5),
    HuffmanBook::from_static_lengths(ATRAC3_HUFF_BITS_6),
    HuffmanBook::from_static_lengths(ATRAC3_HUFF_BITS_7),
];

/// All 7 Sony ATRAC3 spectral Huffman codebooks (index `selector - 1`).
pub fn atrac3_huff_books() -> [HuffmanBook; 7] {
    ATRAC3_HUFF_BOOKS.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kraft_rejects_overflow() {
        assert!(HuffmanBook::new(&[1, 1, 1]).is_err());
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn roundtrip_all_atrac3_books() {
        use crate::bitreader::BitWriter;
        for sel in 1..=7 {
            let book = atrac3_huff_book(sel).unwrap();
            for s in 0..book.lengths.len() as u16 {
                let mut w = BitWriter::new();
                book.encode(&mut w, s).unwrap();
                let bytes = w.finish();
                let mut r = BitReader::new(&bytes);
                assert_eq!(book.decode(&mut r).unwrap(), s, "sel={sel} sym={s}");
            }
        }
    }
}
