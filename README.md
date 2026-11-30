# libatrac

Standalone pure-Rust Sony ATRAC3 / ATRAC3+ audio decoder and ATRAC RIFF/WAVE container parser (clean-room).

## Features

- **Zero runtime dependencies**, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, `Send + Sync`, `#![no_std]` compatible, MSRV 1.70
- **RIFF/WAVE container parsing** (zero-alloc borrowed views): ATRAC3 (`0x0270`), ATRAC3+ and ATRAC9 (`0xFFFE` WAVEFORMATEXTENSIBLE) header/metadata parsing, `fact` chunk, `smpl` loop points, ATRAC3+ big-endian `AtsConfig` word, and ATRAC9 4-byte `At9Config` word
- **ATRAC3 decoder** (LP2 132 kbps / LP4 66 kbps joint stereo / 105 kbps / Mono): MSB-first bitstream reader, canonical Huffman spectral decoding, tonal components, gain-control compensation, 256-point IMDCT with overlap-add, 48-tap symmetric 4-band QMF synthesis
- **ATRAC3+ decoder** (16-band, 2048 samples/frame): mono & stereo channel units, quantization-unit word lengths & scale factors, all 112 canonical Huffman spectral codebooks, power compensation / noise dithering, joint-stereo subband swapping & sign inversion, GHA tonal sine-wave synthesis, 128-point IMDCT with dual sine/steep windowing, gain control interpolation, and 16-band IPQF synthesis
- **Streaming API**: `Atrac3Decoder` and `Atrac3PlusDecoder` with `decode_i16`, `decode_f32_planar`, and `reset()`

All Huffman tables and test fixtures are clean-room syntheses — the repository contains zero copyrighted bytes.

## Usage

```rust
use libatrac::{Atrac3Decoder, Atrac3PlusDecoder};

# fn main() -> libatrac::Result<()> {
// ATRAC3 LP2 (stereo, 384 bytes/frame -> 1024 samples/ch)
let mut dec3 = Atrac3Decoder::new(2, 384)?;
let mut pcm3 = [0i16; 2048];
// dec3.decode_i16(frame, &mut pcm3)?;
let _ = (&mut dec3, &mut pcm3);

// ATRAC3+ (stereo, 280 bytes/frame -> 2048 samples/ch)
let mut dec3p = Atrac3PlusDecoder::new(2, 280)?;
let mut pcm3p = [0i16; 4096];
// dec3p.decode_i16(frame, &mut pcm3p)?;
let _ = (&mut dec3p, &mut pcm3p);
# Ok(())
# }
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
