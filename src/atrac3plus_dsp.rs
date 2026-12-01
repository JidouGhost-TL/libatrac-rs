//! DSP primitives for Sony ATRAC3+ (16-band, 2048 samples/frame):
//! gain compensation, 128-point IMDCT with dual sine/steep windowing,
//! power compensation (noise dithering), GHA tonal sine synthesis,
//! and 16-band IPQF synthesis filter bank.

use crate::atrac3plus::{FRAME_SAMPLES, QU_TO_SPEC_POS, SUBBANDS, SUBBAND_SAMPLES};
use crate::atrac3plus_tables::{
    AMP_SF_TAB, GAIN_TAB1, GAIN_TAB2, HANN_WINDOW, IPQF_COEFFS1, IPQF_COEFFS2, MANT_TAB, NOISE_TAB,
    PWC_LEVS, SF_TAB, SINE_WIN_128, SINE_WIN_64, SUBBAND_TO_POWGRP, SUBBAND_TO_QU,
};
use crate::imdct::{imdct_half_fast, imdct_unwindowed_fast, sin_f64};

/// Number of polyphase FIR taps per half-bank in the 16-band IPQF.
pub(crate) const PQF_FIR_LEN: usize = 12;
/// Power compensation disabled sentinel.
pub(crate) const POWER_COMP_OFF: u8 = 15;

const TWO_PI_F64: f64 = 2.0 * core::f64::consts::PI;

/// Per-subband gain control curve (up to 7 control points).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GainInfo {
    pub(crate) num_points: u8,
    pub(crate) lev_code: [u8; 7],
    pub(crate) loc_code: [u8; 7],
}

/// Amplitude envelope for a group of GHA sine waves.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WaveEnvelope {
    pub(crate) has_start_point: bool,
    pub(crate) has_stop_point: bool,
    pub(crate) start_pos: i32,
    pub(crate) stop_pos: i32,
}

/// Per-subband GHA sine wave group descriptor.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WavesData {
    pub(crate) pend_env: WaveEnvelope,
    pub(crate) curr_env: WaveEnvelope,
    pub(crate) num_wavs: u8,
    pub(crate) start_index: u8,
}

/// Single GHA sine wave component.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WaveParam {
    pub(crate) freq_index: u16,
    pub(crate) amp_sf: u8,
    pub(crate) amp_index: u8,
    pub(crate) phase_index: u8,
}

/// Per-channel-unit GHA synthesis parameters for one frame.
#[derive(Debug, Clone)]
pub(crate) struct WaveSynthParams {
    pub(crate) tones_present: bool,
    pub(crate) amplitude_mode: bool,
    pub(crate) num_tone_bands: usize,
    pub(crate) tone_sharing: [u8; SUBBANDS],
    pub(crate) tone_master: [u8; SUBBANDS],
    pub(crate) invert_phase: [u8; SUBBANDS],
    pub(crate) tones_index: usize,
    pub(crate) waves: [WaveParam; 48],
}

impl Default for WaveSynthParams {
    fn default() -> Self {
        Self {
            tones_present: false,
            amplitude_mode: false,
            num_tone_bands: 0,
            tone_sharing: [0; SUBBANDS],
            tone_master: [0; SUBBANDS],
            invert_phase: [0; SUBBANDS],
            tones_index: 0,
            waves: [WaveParam::default(); 48],
        }
    }
}

/// Per-channel 16-band IPQF cyclic delay state.
#[derive(Debug, Clone)]
pub(crate) struct IpqfState {
    buf1: [[f32; 8]; PQF_FIR_LEN * 2],
    buf2: [[f32; 8]; PQF_FIR_LEN * 2],
    pos: usize,
}

impl Default for IpqfState {
    fn default() -> Self {
        Self {
            buf1: [[0.0; 8]; PQF_FIR_LEN * 2],
            buf2: [[0.0; 8]; PQF_FIR_LEN * 2],
            pos: 0,
        }
    }
}

impl IpqfState {
    pub(crate) fn reset(&mut self) {
        self.buf1 = [[0.0; 8]; PQF_FIR_LEN * 2];
        self.buf2 = [[0.0; 8]; PQF_FIR_LEN * 2];
        self.pos = 0;
    }
}

/// Per-channel decoded parameters and double-buffered overlap history.
#[derive(Debug, Clone)]
pub(crate) struct ChannelParams {
    pub(crate) ch_num: usize,
    pub(crate) num_coded_vals: usize,
    pub(crate) fill_mode: u8,
    pub(crate) split_point: usize,
    pub(crate) table_type: usize,
    pub(crate) qu_wordlen: [u8; 32],
    pub(crate) qu_sf_idx: [u8; 32],
    pub(crate) qu_tab_idx: [u8; 32],
    pub(crate) spectrum: [i16; FRAME_SAMPLES],
    pub(crate) power_levs: [u8; 5],
    pub(crate) wnd_shape_hist: [[u8; SUBBANDS]; 2],
    pub(crate) gain_data_hist: [[GainInfo; SUBBANDS]; 2],
    pub(crate) num_gain_subbands: usize,
    pub(crate) tones_info_hist: [[WavesData; SUBBANDS]; 2],
}

impl ChannelParams {
    pub(crate) fn new(ch_num: usize) -> Self {
        Self {
            ch_num,
            num_coded_vals: 0,
            fill_mode: 0,
            split_point: 0,
            table_type: 0,
            qu_wordlen: [0; 32],
            qu_sf_idx: [0; 32],
            qu_tab_idx: [0; 32],
            spectrum: [0; FRAME_SAMPLES],
            power_levs: [POWER_COMP_OFF; 5],
            wnd_shape_hist: [[0; SUBBANDS]; 2],
            gain_data_hist: [[GainInfo::default(); SUBBANDS]; 2],
            num_gain_subbands: 0,
            tones_info_hist: [[WavesData::default(); SUBBANDS]; 2],
        }
    }

    pub(crate) fn reset(&mut self) {
        let ch_num = self.ch_num;
        *self = Self::new(ch_num);
    }
}

/// Full state for one ATRAC3+ channel unit (mono or stereo).
#[derive(Debug, Clone)]
pub(crate) struct ChannelUnitState {
    pub(crate) is_stereo: bool,
    pub(crate) num_quant_units: usize,
    pub(crate) num_subbands: usize,
    pub(crate) used_quant_units: usize,
    pub(crate) num_coded_subbands: usize,
    pub(crate) mute_flag: bool,
    pub(crate) use_full_table: bool,
    pub(crate) noise_present: bool,
    pub(crate) noise_level_index: u8,
    pub(crate) noise_table_index: u8,
    pub(crate) swap_channels: [u8; SUBBANDS],
    pub(crate) negate_coeffs: [u8; SUBBANDS],
    pub(crate) channels: [ChannelParams; 2],
    pub(crate) wave_synth_hist: [WaveSynthParams; 2],
    pub(crate) cur_idx: usize,
    pub(crate) ipqf: [IpqfState; 2],
    pub(crate) prev_buf: [[f32; FRAME_SAMPLES]; 2],
}

impl ChannelUnitState {
    pub(crate) fn new() -> Self {
        Self {
            is_stereo: false,
            num_quant_units: 0,
            num_subbands: 0,
            used_quant_units: 0,
            num_coded_subbands: 0,
            mute_flag: false,
            use_full_table: false,
            noise_present: false,
            noise_level_index: 0,
            noise_table_index: 0,
            swap_channels: [0; SUBBANDS],
            negate_coeffs: [0; SUBBANDS],
            channels: [ChannelParams::new(0), ChannelParams::new(1)],
            wave_synth_hist: [WaveSynthParams::default(), WaveSynthParams::default()],
            cur_idx: 0,
            ipqf: [IpqfState::default(), IpqfState::default()],
            prev_buf: [[0.0; FRAME_SAMPLES]; 2],
        }
    }

    pub(crate) fn reset(&mut self) {
        self.is_stereo = false;
        self.num_quant_units = 0;
        self.num_subbands = 0;
        self.used_quant_units = 0;
        self.num_coded_subbands = 0;
        self.mute_flag = false;
        self.use_full_table = false;
        self.noise_present = false;
        self.noise_level_index = 0;
        self.noise_table_index = 0;
        self.swap_channels = [0; SUBBANDS];
        self.negate_coeffs = [0; SUBBANDS];
        self.channels[0].reset();
        self.channels[1].reset();
        self.wave_synth_hist[0] = WaveSynthParams::default();
        self.wave_synth_hist[1] = WaveSynthParams::default();
        self.cur_idx = 0;
        self.ipqf[0].reset();
        self.ipqf[1].reset();
        self.prev_buf = [[0.0; FRAME_SAMPLES]; 2];
    }

    #[inline]
    pub(crate) fn prev_idx(&self) -> usize {
        self.cur_idx ^ 1
    }

    #[inline]
    pub(crate) fn swap_history(&mut self) {
        self.cur_idx ^= 1;
    }
}

/// Apply subband gain compensation and overlap-add (`loc_scale = 2`, `loc_size = 4`,
/// `id2exp_offset = 6`, `num_samples = 128`).
pub(crate) fn gain_compensation(
    in_buf: &[f32; SUBBAND_SAMPLES * 2],
    prev: &mut [f32],
    gc_now: &GainInfo,
    gc_next: &GainInfo,
    out: &mut [f32],
) {
    let gc_scale = if gc_next.num_points > 0 {
        GAIN_TAB1[gc_next.lev_code[0] as usize & 0xF]
    } else {
        1.0
    };

    if gc_now.num_points == 0 {
        for pos in 0..SUBBAND_SAMPLES {
            out[pos] = in_buf[pos] * gc_scale + prev[pos];
        }
    } else {
        let mut pos = 0usize;
        let npts = gc_now.num_points as usize;
        for i in 0..npts {
            let lastpos = ((gc_now.loc_code[i] as usize) << 2).min(SUBBAND_SAMPLES);
            let cur_lev_code = gc_now.lev_code[i] as usize & 0xF;
            let mut lev = GAIN_TAB1[cur_lev_code];
            let next_lev_code = if i + 1 < npts {
                gc_now.lev_code[i + 1] as i32
            } else {
                6
            };
            let inc_idx = (next_lev_code - cur_lev_code as i32 + 15).clamp(0, 30) as usize;
            let gain_inc = GAIN_TAB2[inc_idx];

            while pos < lastpos {
                out[pos] = (in_buf[pos] * gc_scale + prev[pos]) * lev;
                pos += 1;
            }
            let interp_end = (lastpos + 4).min(SUBBAND_SAMPLES);
            while pos < interp_end {
                out[pos] = (in_buf[pos] * gc_scale + prev[pos]) * lev;
                lev *= gain_inc;
                pos += 1;
            }
        }
        while pos < SUBBAND_SAMPLES {
            out[pos] = in_buf[pos] * gc_scale + prev[pos];
            pos += 1;
        }
    }

    prev[..SUBBAND_SAMPLES].copy_from_slice(&in_buf[SUBBAND_SAMPLES..SUBBAND_SAMPLES * 2]);
}

/// 128-point IMDCT with odd-subband spectrum reversal and dual sine/steep windowing.
pub(crate) fn imdct_subband(
    spec: &mut [f32],
    out: &mut [f32; SUBBAND_SAMPLES * 2],
    wind_id: u8,
    sb: usize,
) {
    if sb & 1 != 0 {
        spec[..SUBBAND_SAMPLES].reverse();
    }

    imdct_unwindowed_fast(&spec[..SUBBAND_SAMPLES], out, 1.0);

    if wind_id & 2 != 0 {
        out[..32].fill(0.0);
        for i in 0..64 {
            out[32 + i] *= SINE_WIN_64[i];
        }
    } else {
        for i in 0..128 {
            out[i] *= SINE_WIN_128[i];
        }
    }

    if wind_id & 1 != 0 {
        for i in 0..64 {
            out[160 + i] *= SINE_WIN_64[63 - i];
        }
        out[224..256].fill(0.0);
    } else {
        for i in 0..128 {
            out[128 + i] *= SINE_WIN_128[127 - i];
        }
    }
}

/// Power compensation (spectral noise dithering) for one subband.
pub(crate) fn power_compensation(
    ctx: &ChannelUnitState,
    ch_index: usize,
    sp: &mut [f32],
    rng_index: usize,
    sb: usize,
) {
    let swap_ch = usize::from(ctx.is_stereo && ctx.swap_channels[sb] != 0);
    let pw_ch = ch_index ^ swap_ch;
    let pw_lev = ctx.channels[pw_ch].power_levs[SUBBAND_TO_POWGRP[sb] as usize];
    if pw_lev == POWER_COMP_OFF {
        return;
    }

    let mut pwcsp = [0.0f32; SUBBAND_SAMPLES];
    for (i, dst) in pwcsp.iter_mut().enumerate() {
        *dst = NOISE_TAB[(rng_index + i) & 0x3FF];
    }

    let g1 = &ctx.channels[pw_ch].gain_data_hist[ctx.cur_idx][sb];
    let g2 = &ctx.channels[pw_ch].gain_data_hist[ctx.prev_idx()][sb];

    let gain_lev = if g1.num_points > 0 {
        6 - g1.lev_code[0] as i32
    } else {
        0
    };

    let mut gcv = 0i32;
    for i in 0..g2.num_points as usize {
        let v = gain_lev - (g2.lev_code[i] as i32 - 6);
        if v > gcv {
            gcv = v;
        }
    }
    for i in 0..g1.num_points as usize {
        let v = 6 - g1.lev_code[i] as i32;
        if v > gcv {
            gcv = v;
        }
    }

    let shift = gcv.clamp(0, 30) as u32;
    let grp_lev = PWC_LEVS[pw_lev as usize & 0xF] / ((1u32 << shift) as f32);

    let start_qu = SUBBAND_TO_QU[sb] as usize + usize::from(sb == 0) * 2;
    let end_qu = SUBBAND_TO_QU[sb + 1] as usize;

    for qu in start_qu..end_qu {
        let wl = ctx.channels[ch_index].qu_wordlen[qu];
        if wl == 0 {
            continue;
        }
        let sf = ctx.channels[ch_index].qu_sf_idx[qu] as usize & 0x3F;
        let qu_lev = SF_TAB[sf] * MANT_TAB[wl as usize & 7] / ((1u32 << wl) as f32) * grp_lev;
        let p0 = QU_TO_SPEC_POS[qu] as usize;
        let p1 = QU_TO_SPEC_POS[qu + 1] as usize;
        let nsp = p1 - p0;
        // Per ATRAC3+ power-compensation spec, each QU adds noise starting from `pwcsp[0..nsp]`.
        for k in 0..nsp {
            sp[p0 + k] += pwcsp[k] * qu_lev;
        }
    }
}

/// Synthesize one half-window of GHA sine waves for a subband.
fn waves_synth(
    synth_param: &WaveSynthParams,
    waves_info: &WavesData,
    envelope: &WaveEnvelope,
    invert_phase: bool,
    reg_offset: i32,
    out: &mut [f32; SUBBAND_SAMPLES],
) {
    let start = waves_info.start_index as usize;
    let count = waves_info.num_wavs as usize;
    for wn in 0..count {
        let idx = start + wn;
        if idx >= synth_param.waves.len() {
            break;
        }
        let wp = &synth_param.waves[idx];
        let amp = AMP_SF_TAB[wp.amp_sf as usize & 0x3F] as f64
            * if !synth_param.amplitude_mode {
                (wp.amp_index as f64 + 1.0) / 15.13
            } else {
                1.0
            };

        let inc = wp.freq_index as i32;
        let phase = ((wp.phase_index as i32) & 0x1F) << 6;
        let mut pos = (phase - (reg_offset ^ 128) * inc) & 2047;

        for sample in out.iter_mut() {
            let s = sin_f64(TWO_PI_F64 * (pos as f64) / 2048.0) as f32;
            *sample += (s as f64 * amp) as f32;
            pos = (pos + inc) & 2047;
        }
    }

    if invert_phase {
        for sample in out.iter_mut() {
            *sample = -*sample;
        }
    }

    if envelope.has_start_point {
        let pos = (envelope.start_pos << 2) - reg_offset;
        if pos > 0 && pos <= 128 {
            let p = pos as usize;
            out[..p].fill(0.0);
            if (!envelope.has_stop_point || envelope.start_pos != envelope.stop_pos) && p + 3 < 128
            {
                out[p] *= HANN_WINDOW[0];
                out[p + 1] *= HANN_WINDOW[32];
                out[p + 2] *= HANN_WINDOW[64];
                out[p + 3] *= HANN_WINDOW[96];
            }
        }
    }

    if envelope.has_stop_point {
        let pos = ((envelope.stop_pos + 1) << 2) - reg_offset;
        if pos > 0 && pos <= 128 {
            let p = pos as usize;
            if p >= 4 {
                out[p - 4] *= HANN_WINDOW[96];
                out[p - 3] *= HANN_WINDOW[64];
                out[p - 2] *= HANN_WINDOW[32];
                out[p - 1] *= HANN_WINDOW[0];
            }
            out[p..].fill(0.0);
        }
    }
}

/// Reconstruct overlapping GHA tonal envelopes and add synthesized sine waves to `out`.
pub(crate) fn generate_tones(
    ctx: &mut ChannelUnitState,
    ch_num: usize,
    sb: usize,
    out: &mut [f32],
) {
    let cur = ctx.cur_idx;
    let prev = ctx.prev_idx();

    let tones_now = ctx.channels[ch_num].tones_info_hist[prev][sb];
    let mut tones_next = ctx.channels[ch_num].tones_info_hist[cur][sb];

    if tones_next.pend_env.has_start_point
        && tones_next.pend_env.start_pos < tones_next.pend_env.stop_pos
    {
        tones_next.curr_env.has_start_point = true;
        tones_next.curr_env.start_pos = tones_next.pend_env.start_pos + 32;
    } else if tones_now.pend_env.has_start_point {
        tones_next.curr_env.has_start_point = true;
        tones_next.curr_env.start_pos = tones_now.pend_env.start_pos;
    } else {
        tones_next.curr_env.has_start_point = false;
        tones_next.curr_env.start_pos = 0;
    }

    if tones_now.pend_env.has_stop_point
        && tones_now.pend_env.stop_pos >= tones_next.curr_env.start_pos
    {
        tones_next.curr_env.has_stop_point = true;
        tones_next.curr_env.stop_pos = tones_now.pend_env.stop_pos;
    } else if tones_next.pend_env.has_stop_point {
        tones_next.curr_env.has_stop_point = true;
        tones_next.curr_env.stop_pos = tones_next.pend_env.stop_pos + 32;
    } else {
        tones_next.curr_env.has_stop_point = false;
        tones_next.curr_env.stop_pos = 64;
    }

    ctx.channels[ch_num].tones_info_hist[cur][sb] = tones_next;

    let reg1_env_nonzero = tones_now.curr_env.stop_pos >= 32;
    let reg2_env_nonzero = tones_next.curr_env.start_pos < 32;

    let mut wavreg1 = [0.0f32; SUBBAND_SAMPLES];
    let mut wavreg2 = [0.0f32; SUBBAND_SAMPLES];

    if tones_now.num_wavs > 0 && reg1_env_nonzero {
        let inv = (ctx.wave_synth_hist[prev].invert_phase[sb] as usize & ch_num) != 0;
        waves_synth(
            &ctx.wave_synth_hist[prev],
            &tones_now,
            &tones_now.curr_env,
            inv,
            128,
            &mut wavreg1,
        );
    }

    if tones_next.num_wavs > 0 && reg2_env_nonzero {
        let inv = (ctx.wave_synth_hist[cur].invert_phase[sb] as usize & ch_num) != 0;
        waves_synth(
            &ctx.wave_synth_hist[cur],
            &tones_next,
            &tones_next.curr_env,
            inv,
            0,
            &mut wavreg2,
        );
    }

    if tones_now.num_wavs > 0 && tones_next.num_wavs > 0 && reg1_env_nonzero && reg2_env_nonzero {
        for i in 0..SUBBAND_SAMPLES {
            wavreg1[i] *= HANN_WINDOW[128 + i];
            wavreg2[i] *= HANN_WINDOW[i];
        }
    } else {
        if tones_now.num_wavs > 0 && !tones_now.curr_env.has_stop_point {
            for i in 0..SUBBAND_SAMPLES {
                wavreg1[i] *= HANN_WINDOW[128 + i];
            }
        }
        if tones_next.num_wavs > 0 && !tones_next.curr_env.has_start_point {
            for i in 0..SUBBAND_SAMPLES {
                wavreg2[i] *= HANN_WINDOW[i];
            }
        }
    }

    for i in 0..SUBBAND_SAMPLES {
        out[i] += wavreg1[i] + wavreg2[i];
    }
}

/// 16-band Inverse Polyphase Quadrature Filter (IPQF) synthesis.
///
/// Recombines `16 × 128` subband samples into `2048` full-band PCM samples.
pub(crate) fn ipqf_synthesize(
    hist: &mut IpqfState,
    input: &[f32; FRAME_SAMPLES],
    out: &mut [f32],
) {
    let mut idct_in = [0.0f32; SUBBANDS];
    let mut idct_out = [0.0f32; SUBBANDS];
    let scale = -32.0f32 / 32768.0f32;

    for s in 0..SUBBAND_SAMPLES {
        for sb in 0..SUBBANDS {
            idct_in[sb] = input[sb * SUBBAND_SAMPLES + s];
        }

        imdct_half_fast(&idct_in, &mut idct_out, scale);

        for i in 0..8 {
            hist.buf1[hist.pos][i] = idct_out[i + 8];
            hist.buf2[hist.pos][i] = idct_out[7 - i];
        }

        let mut pos_now = hist.pos;
        let mut pos_next = (pos_now + 1) % 24;

        let mut acc = [0.0f32; SUBBANDS];
        for t in 0..PQF_FIR_LEN {
            let b1 = &hist.buf1[pos_now];
            let b2 = &hist.buf2[pos_next];
            let c1 = &IPQF_COEFFS1[t];
            let c2 = &IPQF_COEFFS2[t];
            for i in 0..8 {
                acc[i] += b1[i] * c1[i] + b2[i] * c2[i];
                acc[i + 8] += b1[7 - i] * c1[i + 8] + b2[7 - i] * c2[i + 8];
            }
            pos_now = (pos_next + 1) % 24;
            pos_next = (pos_now + 1) % 24;
        }

        let base = s * SUBBANDS;
        out[base..base + SUBBANDS].copy_from_slice(&acc);

        hist.pos = (hist.pos + 23) % 24;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_compensation_multi_qu_subbands_0_to_5() {
        let mut ctx = ChannelUnitState::new();
        ctx.is_stereo = false;
        ctx.channels[0].power_levs = [0; 5]; // maximum power compensation (enabled)

        let qu_end = SUBBAND_TO_QU[6] as usize;
        for qu in 0..qu_end {
            ctx.channels[0].qu_wordlen[qu] = 1;
            ctx.channels[0].qu_sf_idx[qu] = 30;
        }

        let rng_index = 17usize;
        let mut sp = [0.0f32; FRAME_SAMPLES];
        for sb in 0..6 {
            power_compensation(&ctx, 0, &mut sp, rng_index, sb);
        }

        let grp_lev = PWC_LEVS[0];
        let qu_lev = SF_TAB[30] * MANT_TAB[1] / 2.0 * grp_lev;

        for sb in 0..6 {
            let start_qu = SUBBAND_TO_QU[sb] as usize + usize::from(sb == 0) * 2;
            let end_qu = SUBBAND_TO_QU[sb + 1] as usize;
            assert!(
                end_qu - start_qu >= 2,
                "subband {sb} should exercise multiple QUs"
            );

            for qu in start_qu..end_qu {
                let p0 = QU_TO_SPEC_POS[qu] as usize;
                let p1 = QU_TO_SPEC_POS[qu + 1] as usize;
                for k in 0..(p1 - p0) {
                    let expected = NOISE_TAB[(rng_index + k) & 0x3FF] * qu_lev;
                    assert!(
                        (sp[p0 + k] - expected).abs() < 1e-7,
                        "sb={sb} qu={qu} k={k}: got {}, expected {expected}",
                        sp[p0 + k]
                    );
                }
            }
        }
    }
}
