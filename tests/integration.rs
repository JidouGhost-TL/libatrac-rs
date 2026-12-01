//! Integration tests: containers, streaming decode, malformed rejection.
//! All fixtures are synthesised in-test (zero copyrighted bytes).

use libatrac::{At9Config, Atrac3Decoder, Atrac3PlusDecoder, AtracWave, Error};

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    cur: u32,
    nbits: u32,
}

impl BitWriter {
    fn write(&mut self, v: u32, n: u32) {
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
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.bytes.push((self.cur << (8 - self.nbits)) as u8);
        }
        self.bytes
    }
}

/// Synthesise a valid clean-room Sony ATRAC3 LP2 stereo frame (384 bytes).
fn synth_atrac3_lp2(seed: u32) -> Vec<u8> {
    // Canonical codes for ATRAC3 Huffman book 2 (lengths [1, 3, 3, 3, 3]):
    // sym 0 -> 0 (1b), 1 -> 100 (3b), 2 -> 101 (3b), 3 -> 110 (3b), 4 -> 111 (3b)
    const BOOK2: [(u32, u32); 5] = [(0, 1), (0b100, 3), (0b101, 3), (0b110, 3), (0b111, 3)];
    let mut state = seed.wrapping_add(1);
    let mut next_u32 = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 24
    };
    let mut build_su = || {
        let mut w = BitWriter::default();
        w.write(0x28, 6);
        w.write(0, 2); // 1 active QMF band
        w.write(0, 3); // 0 gain control points
        w.write(0, 5); // 0 tonal components
        w.write(3, 5); // 4 coding units
        w.write(0, 1); // VLC mode
        w.write(2, 3);
        w.write(2, 3);
        w.write(0, 3);
        w.write(0, 3);
        w.write(24, 6);
        w.write(20, 6);
        for _ in 0..16 {
            let (code, len) = BOOK2[(next_u32() % 5) as usize];
            w.write(code, len);
        }
        w.finish()
    };
    let mut frame = vec![0u8; 384];
    let su1 = build_su();
    let su2 = build_su();
    frame[..su1.len()].copy_from_slice(&su1);
    frame[192..192 + su2.len()].copy_from_slice(&su2);
    frame
}

#[test]
fn atrac3_streaming_reset_and_errors() {
    let frame = synth_atrac3_lp2(9);
    let mut d = Atrac3Decoder::new(2, 384).unwrap();
    let mut a = vec![0.0f32; 2048];
    d.decode_f32_planar(&frame, &mut a).unwrap();
    d.decode_f32_planar(&frame, &mut a).unwrap();
    assert_eq!(d.frame_index(), 2);
    d.reset();
    assert_eq!(d.frame_index(), 0);
    let mut b = vec![0.0f32; 2048];
    d.decode_f32_planar(&frame, &mut b).unwrap();
    // first frame after reset must equal fresh decoder output
    let mut fresh = Atrac3Decoder::new(2, 384).unwrap();
    let mut c = vec![0.0f32; 2048];
    fresh.decode_f32_planar(&frame, &mut c).unwrap();
    assert_eq!(b, c);
    assert_eq!(
        d.decode_f32_planar(&frame[..3], &mut b),
        Err(Error::UnexpectedEof)
    );
    let mut small = vec![0.0f32; 4];
    assert!(matches!(
        d.decode_f32_planar(&frame, &mut small),
        Err(Error::OutputTooSmall { .. })
    ));
    // garbage frame must not panic (may decode noise or error)
    let junk = vec![0xFFu8; 384];
    let _ = d.decode_f32_planar(&junk, &mut b);
}

#[test]
fn at9_config_header_parsing() {
    let cfg = At9Config::parse([0xFE, 0x74, 0x3F, 0xF0]).unwrap();
    assert_eq!(cfg.channel_config.channels(), 2);
    assert_eq!(cfg.frame_bytes(), 512);
    assert!(At9Config::parse([0x00, 0x74, 0x07, 0xF0]).is_err());
    assert!(At9Config::parse([0xFE, 0x74, 0x07, 0xF8]).is_err()); // superframe idx 3
    let mono = At9Config::parse([0xFE, 0x70, 0x3F, 0xF0]).unwrap();
    assert_eq!(mono.channel_config.channels(), 1);
}

#[test]
fn wave_atrac3_parse_and_packets() {
    // Build minimal ATRAC3 (0x0270) WAVE with 2 packets of 192 bytes.
    let mut fmt = vec![0u8; 18];
    fmt[0..2].copy_from_slice(&0x0270u16.to_le_bytes());
    fmt[2..4].copy_from_slice(&2u16.to_le_bytes());
    fmt[4..8].copy_from_slice(&44100u32.to_le_bytes());
    fmt[8..12].copy_from_slice(&8000u32.to_le_bytes());
    fmt[12..14].copy_from_slice(&192u16.to_le_bytes());
    let mut body = Vec::new();
    body.extend_from_slice(b"WAVE");
    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    body.extend_from_slice(&fmt);
    body.extend_from_slice(b"data");
    body.extend_from_slice(&384u32.to_le_bytes());
    body.extend(vec![7u8; 384]);
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(body.len() as u32).to_le_bytes());
    wav.extend_from_slice(&body);
    let w = AtracWave::parse(&wav).unwrap();
    assert_eq!(w.codec(), libatrac::AtracCodec::Atrac3);
    assert_eq!(w.packet_count(), 2);
    assert_eq!(w.packets().count(), 2);
    // truncated / bad magic
    assert!(matches!(AtracWave::parse(&wav[..8]), Err(Error::BadMagic)));
    assert!(AtracWave::parse(&wav[..20]).is_err());
}

#[test]
fn decoders_are_send_sync() {
    fn assert_ss<T: Send + Sync>() {}
    assert_ss::<Atrac3Decoder>();
    assert_ss::<Atrac3PlusDecoder>();
}

#[test]
fn atrac3plus_streaming_reset_and_errors() {
    let mut dec = libatrac::Atrac3PlusDecoder::new(2, 280).unwrap();
    let mut pkt = vec![0u8; 280];
    pkt[0] = 0b0110_0000; // start=0, Terminator=11
    let mut out = vec![0i16; 2 * libatrac::atrac3plus::FRAME_SAMPLES];
    assert_eq!(
        dec.decode_i16(&pkt, &mut out).unwrap(),
        libatrac::atrac3plus::FRAME_SAMPLES
    );
    assert_eq!(dec.frame_index(), 1);
    dec.reset();
    assert_eq!(dec.frame_index(), 0);
    assert_eq!(
        dec.decode_i16(&pkt[..10], &mut out),
        Err(Error::UnexpectedEof)
    );
    let mut small = vec![0i16; 16];
    assert!(matches!(
        dec.decode_i16(&pkt, &mut small),
        Err(Error::OutputTooSmall { .. })
    ));
}
