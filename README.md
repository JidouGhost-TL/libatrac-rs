# libatrac

Standalone pure-Rust Sony ATRAC3 / ATRAC3+ / ATRAC9 audio decoder (clean-room).

## Features

- **Zero runtime dependencies**, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, `Send + Sync`, MSRV 1.70
- **RIFF/WAVE parsing** (zero-alloc borrowed views): ATRAC3 `0x0270`, ATRAC3+ and ATRAC9 `0xFFFE` WAVEFORMATEXTENSIBLE, `fact` chunk, `smpl` loop points, ATRAC9 4-byte config word, ATRAC3+ big-endian `AtsConfig` word
- **ATRAC3 decoder** (LP2 132 kbps / LP4 66 kbps joint stereo / 105 kbps): MSB-first bitstream reader, canonical Huffman spectral decoding, tonal components, gain-control compensation, 256-point IMDCT with overlap-add, 48-tap symmetric 4-band QMF synthesis
- **ATRAC9 decoder** (PS Vita / PS4): full config-word parser (sample-rate index, 1–8 channel layouts, frame/superframe geometry, quant-unit tables), Huffman scalefactor + spectrum unpacking, band extension (BEX), joint / intensity / M-S stereo, IMDCT 64/128/256 + overlap-add
- **ATRAC3+ decoder** (16-band, 2048 samples/frame): mono & stereo channel units, quantization-unit word lengths & scale factors, all 112 canonical Huffman spectral codebooks, power compensation / noise dithering, joint-stereo subband swapping & sign inversion, GHA tonal sine-wave synthesis, 128-point IMDCT with dual sine/steep windowing, gain control interpolation, and 16-band IPQF synthesis
- **Streaming API**: `Atrac3Decoder`, `Atrac3PlusDecoder`, `Atrac9Decoder` with `decode_i16`, `decode_f32_planar`, `reset()`

All Huffman tables and test fixtures are clean-room syntheses — the repository contains zero copyrighted bytes.

## Usage

```rust
use libatrac::{At9Config, Atrac9Decoder};

let cfg = At9Config::parse([0xFE, 0x74, 0x07, 0xF0])?; // 48 kHz stereo
let mut dec = Atrac9Decoder::new(cfg)?;
let mut pcm = vec![0.0f32; 512];
// dec.decode_f32_planar(frame, &mut pcm)?;
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
