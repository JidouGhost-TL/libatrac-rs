// SPDX-License-Identifier: MIT OR Apache-2.0
//! ATRAC decode throughput benchmark (`harness = false`). Prints MSamples/sec.

use std::hint::black_box;
use std::time::Instant;

use libatrac::atrac3::synth_frame as synth3;
use libatrac::atrac9::synth_frame as synth9;
use libatrac::{At9Config, Atrac3Decoder, Atrac9Decoder};

fn bench<F: FnMut()>(name: &str, samples: usize, secs: f64, mut f: F) {
    let t0 = Instant::now();
    let mut n = 0usize;
    while t0.elapsed().as_secs_f64() < secs {
        f();
        n += 1;
    }
    let el = t0.elapsed().as_secs_f64();
    let total = samples as f64 * n as f64;
    println!(
        "{name}: {:.3} MSamples/sec ({} iters, {:.2}s)",
        total / el / 1e6,
        n,
        el
    );
}

fn main() {
    // ATRAC3 LP2 stereo
    let raw = synth3(2, false, 1);
    let mut frame3 = vec![0u8; 384];
    frame3[..raw.len().min(384)].copy_from_slice(&raw[..raw.len().min(384)]);
    let mut d3 = Atrac3Decoder::new(2, 384).unwrap();
    let mut out3 = vec![0.0f32; 2048];
    bench("atrac3 decode_f32_planar", 2048, 2.0, || {
        d3.decode_f32_planar(black_box(&frame3), black_box(&mut out3))
            .unwrap();
    });
    let mut o16 = vec![0i16; 2048];
    bench("atrac3 decode_i16", 2048, 2.0, || {
        d3.decode_i16(black_box(&frame3), black_box(&mut o16))
            .unwrap();
    });
    // ATRAC9 48k stereo
    let cfg = At9Config::parse([0xFE, 0x74, 0x3F, 0xF0]).unwrap();
    let frame9 = synth9(cfg, 1);
    let mut d9 = Atrac9Decoder::new(cfg).unwrap();
    let mut out9 = vec![0.0f32; 512];
    bench("atrac9 decode_f32_planar", 512, 2.0, || {
        d9.decode_f32_planar(black_box(&frame9), black_box(&mut out9))
            .unwrap();
    });
    let mut sf = Vec::new();
    for _ in 0..4 {
        sf.extend_from_slice(&frame9);
    }
    let mut sout = vec![0.0f32; 2048];
    bench("atrac9 superframe", 2048, 2.0, || {
        d9.decode_superframe_f32_planar(black_box(&sf), black_box(&mut sout))
            .unwrap();
    });
    // QMF + IMDCT primitives
    let bands = [[0.5f32; 256]; 4];
    let mut pcm = [0.0f32; 1024];
    bench("qmf_synthesis", 1024, 1.0, || {
        libatrac::qmf::qmf_synthesis(black_box(&bands), black_box(&mut pcm));
    });
}
