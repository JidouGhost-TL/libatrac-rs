//! Integration tests: containers, streaming decode, malformed rejection.
//! All fixtures are synthesised in-test (zero copyrighted bytes).

use libatrac::atrac3::synth_frame as synth3;
use libatrac::atrac9::synth_frame as synth9;
use libatrac::{At9Config, Atrac3Decoder, Atrac9Decoder, AtracWave, Error};

fn pad(raw: Vec<u8>, n: usize) -> Vec<u8> {
    let mut f = vec![0u8; n];
    f[..raw.len().min(n)].copy_from_slice(&raw[..raw.len().min(n)]);
    f
}

#[test]
fn atrac3_streaming_reset_and_errors() {
    let frame = pad(synth3(2, false, 9), 384);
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
fn atrac9_multichannel_and_superframe() {
    // 7.1 config: rate 7, ch idx 4 → byte1: 0x70 | (4<<1)=0x78? build via parse-check
    let cfg = At9Config::parse([0xFE, 0x74, 0x3F, 0xF0]).unwrap();
    assert_eq!(cfg.channel_config.channels(), 2);
    let frame = synth9(cfg, 5);
    assert_eq!(frame.len(), 512);
    let mut d = Atrac9Decoder::new(cfg).unwrap();
    let mut out = vec![0.0f32; 512];
    d.decode_f32_planar(&frame, &mut out).unwrap();
    assert_eq!(
        d.decode_f32_planar(&[], &mut out),
        Err(Error::UnexpectedEof)
    );
    // truncated superframe
    let mut sout = vec![0.0f32; 2048];
    assert_eq!(
        d.decode_superframe_f32_planar(&frame, &mut sout),
        Err(Error::UnexpectedEof)
    );
}

#[test]
fn atrac9_config_rejections() {
    assert!(At9Config::parse([0x00, 0x74, 0x07, 0xF0]).is_err());
    assert!(At9Config::parse([0xFE, 0x74, 0x07, 0xF8]).is_err()); // superframe idx 3
    let mono = At9Config::parse([0xFE, 0x70, 0x3F, 0xF0]).unwrap();
    assert_eq!(mono.channel_config.channels(), 1);
    let f = synth9(mono, 1);
    let mut d = Atrac9Decoder::new(mono).unwrap();
    let mut o = vec![0.0f32; 256];
    d.decode_f32_planar(&f, &mut o).unwrap();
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
    assert_ss::<libatrac::Atrac3PlusDecoder>();
    assert_ss::<Atrac9Decoder>();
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
