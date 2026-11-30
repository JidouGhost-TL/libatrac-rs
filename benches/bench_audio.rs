// SPDX-License-Identifier: MIT OR Apache-2.0
//! ATRAC3 & ATRAC3+ decode throughput benchmark (`harness = false`).
//! Prints MSamples/sec and realtime multiplier (at 44.1 kHz).

use std::hint::black_box;
use std::time::Instant;

use libatrac::atrac3::synth_frame as synth3;
use libatrac::bitreader::BitWriter;
use libatrac::qmf::SonyQmf4Band;
use libatrac::{Atrac3Decoder, Atrac3PlusDecoder};

fn bench<F: FnMut()>(name: &str, samples_per_iter: usize, channels: usize, secs: f64, mut f: F) {
    let t0 = Instant::now();
    let mut n = 0usize;
    while t0.elapsed().as_secs_f64() < secs {
        f();
        n += 1;
    }
    let el = t0.elapsed().as_secs_f64();
    let total_samples = samples_per_iter as f64 * n as f64;
    let msps = total_samples / el / 1e6;
    let frames_per_ch_per_sec = (total_samples / channels as f64) / el;
    let realtime_44k1 = frames_per_ch_per_sec / 44_100.0;
    println!(
        "{name}: {msps:.3} MSamples/sec ({realtime_44k1:.1}x realtime @ 44.1 kHz, {n} iters, {el:.2}s)"
    );
}

/// Synthesize a valid clean-room stereo ATRAC3+ frame (all 16 subbands active,
/// spectral VLCs, gain control, and GHA tones) for benchmarking.
fn synth_atrac3plus_stereo_frame(frame_bytes: usize) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write(0, 1); // start_bit = 0
    w.write(1, 2); // Stereo channel unit
    w.write(27, 5); // nqu = 28 -> all 16 subbands active
    w.write(0, 1); // mute = 0

    // Word lengths: mode 0 (direct 3-bit) for ch 0 and ch 1
    // First 16 QUs active (wl=1, 384 spectral lines), remaining 12 QUs zero
    for _ch in 0..2 {
        w.write(0, 2); // mode 0
        for qu in 0..28 {
            w.write(if qu < 16 { 1 } else { 0 }, 3);
        }
    }

    // Scale factors: mode 0 (direct 6-bit) for ch 0 and ch 1 (used_quant_units = 16)
    for _ch in 0..2 {
        w.write(0, 2); // mode 0
        for _qu in 0..16 {
            w.write(30, 6);
        }
    }

    // Code table indexes: use_full_table = 0, then per channel: table_type = 0, mode = 0
    w.write(0, 1);
    for _ch in 0..2 {
        w.write(0, 1); // table_type = 0
        w.write(0, 2); // mode = 0 (direct 2-bit)
        w.write(0, 1); // num_vals_flag = 0 (all used_quant_units = 16)
        for _qu in 0..16 {
            w.write(0, 2); // tab_index = 0
        }
    }

    // Spectral coefficients + power compensation levels for ch 0 and ch 1:
    // First 16 QUs cover 384 spectral lines (96 groups of 4 for tab_index = 0) across 3 subbands.
    // Code 0b0 (1 bit) = all zeros, 0b1000 (4 bits) = non-zero symbol.
    for _ch in 0..2 {
        for g in 0..96 {
            if g % 4 == 0 {
                w.write(0b1000, 4);
            } else {
                w.write(0, 1);
            }
        }
        // used_quant_units=16 -> num_coded_subbands=3 -> SUBBAND_TO_NUM_POWGRPS[2] = 2 power groups
        w.write(15, 4);
        w.write(15, 4);
    }

    // Joint-stereo subband flags (read_subband_flags: 1-bit present = 0 each)
    w.write(0, 1); // swap_channels present = 0
    w.write(0, 1); // negate_coeffs present = 0

    // Window shape (read_subband_flags: 1-bit present = 0 per channel)
    w.write(0, 1); // ch 0
    w.write(0, 1); // ch 1

    // Gain control: present = 0 per channel
    w.write(0, 1); // ch 0
    w.write(0, 1); // ch 1

    // GHA tones: present = 0
    w.write(0, 1);

    // Global noise: present = 0
    w.write(0, 1);

    // Terminator = 11
    w.write(3, 2);

    let mut pkt = w.finish();
    assert!(
        pkt.len() <= frame_bytes,
        "synth ATRAC3+ frame ({} B) exceeds frame_bytes ({frame_bytes})",
        pkt.len()
    );
    pkt.resize(frame_bytes, 0);
    pkt
}

fn main() {
    // ATRAC3 LP2 stereo (384 bytes/frame -> 1024 samples/ch)
    let raw_lp2 = synth3(2, false, 1);
    let mut frame_lp2 = vec![0u8; 384];
    frame_lp2[..raw_lp2.len().min(384)].copy_from_slice(&raw_lp2[..raw_lp2.len().min(384)]);
    let mut d3_lp2 = Atrac3Decoder::new(2, 384).unwrap();
    let mut out3 = vec![0.0f32; 2048];
    bench("atrac3 lp2 decode_f32_planar", 2048, 2, 1.5, || {
        d3_lp2
            .decode_f32_planar(black_box(&frame_lp2), black_box(&mut out3))
            .unwrap();
    });
    let mut o16_3 = vec![0i16; 2048];
    bench("atrac3 lp2 decode_i16", 2048, 2, 1.5, || {
        d3_lp2
            .decode_i16(black_box(&frame_lp2), black_box(&mut o16_3))
            .unwrap();
    });

    // ATRAC3 LP4 joint stereo (192 bytes/frame -> 1024 samples/ch)
    let raw_lp4 = synth3(2, true, 7);
    let mut frame_lp4 = vec![0u8; 192];
    frame_lp4[..raw_lp4.len().min(192)].copy_from_slice(&raw_lp4[..raw_lp4.len().min(192)]);
    let mut d3_lp4 = Atrac3Decoder::new(2, 192).unwrap();
    bench("atrac3 lp4 joint decode_i16", 2048, 2, 1.5, || {
        d3_lp4
            .decode_i16(black_box(&frame_lp4), black_box(&mut o16_3))
            .unwrap();
    });

    // ATRAC3+ stereo (280 bytes/frame -> 2048 samples/ch, 16-band IPQF)
    let frame_3p = synth_atrac3plus_stereo_frame(280);
    let mut d3p = Atrac3PlusDecoder::new(2, 280).unwrap();
    let mut out3p = vec![0.0f32; 4096];
    bench("atrac3+ stereo decode_f32_planar", 4096, 2, 1.5, || {
        d3p.decode_f32_planar(black_box(&frame_3p), black_box(&mut out3p))
            .unwrap();
    });
    let mut o16_3p = vec![0i16; 4096];
    bench("atrac3+ stereo decode_i16", 4096, 2, 1.5, || {
        d3p.decode_i16(black_box(&frame_3p), black_box(&mut o16_3p))
            .unwrap();
    });

    // Sony 4-band QMF synthesis filterbank
    let bands = [[0.5f32; 256]; 4];
    let mut pcm = [0.0f32; 1024];
    let mut qmf = SonyQmf4Band::new();
    bench("sony_qmf_4band synthesize", 1024, 1, 1.0, || {
        qmf.synthesize(black_box(&bands), black_box(&mut pcm));
    });
}
