//! WAV reading, resampling and Whisper's log-mel front end.
use rustfft::{num_complex::Complex32, FftPlanner};

pub const SAMPLE_RATE: usize = 16_000;
pub const CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
pub const N_FRAMES: usize = CHUNK_SAMPLES / HOP; // 3000

/// Reads a PCM WAV file (16-bit int or 32-bit float) as 16 kHz mono f32.
pub fn read_wav(path: &str) -> Result<Vec<f32>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err(format!("{path}: not a WAV file"));
    }
    let u16le = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    let u32le = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let (mut fmt, mut data) = (None, None);
    let mut o = 12;
    while o + 8 <= b.len() {
        let size = u32le(o + 4) as usize;
        let body = o + 8;
        match &b[o..o + 4] {
            b"fmt " if body + 16 <= b.len() => fmt = Some((u16le(body), u16le(body + 2) as usize, u32le(body + 4) as usize, u16le(body + 14))),
            // pw-record leaves the size field unset when stopped with Ctrl+C
            b"data" => data = Some(&b[body..(body + size).min(b.len()).max(body)]),
            _ => {}
        }
        if &b[o..o + 4] == b"data" && (size == 0 || size >= 0xffff_fff0 || body + size > b.len()) {
            data = Some(&b[body..]);
            break;
        }
        o = body + size + (size & 1);
    }
    let (format, channels, rate, bits) = fmt.ok_or("WAV: no fmt chunk")?;
    let data = data.ok_or("WAV: no data chunk")?;
    let sample: Box<dyn Fn(&[u8]) -> f32> = match (format, bits) {
        (1, 16) | (0xfffe, 16) => Box::new(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0),
        (1, 24) | (0xfffe, 24) => Box::new(|s| (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0),
        (1, 32) | (0xfffe, 32) => Box::new(|s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0),
        (3, 32) => Box::new(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]])),
        _ => return Err(format!("WAV: unsupported format {format} with {bits} bits")),
    };
    let width = bits as usize / 8;
    let mono: Vec<f32> = data
        .chunks_exact(width * channels)
        .map(|f| f.chunks_exact(width).map(|s| sample(s)).sum::<f32>() / channels as f32)
        .collect();
    Ok(resample(&mono, rate, SAMPLE_RATE))
}

/// Linear-interpolation resampler with a simple box low-pass when downsampling.
pub fn resample(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let ratio = from as f64 / to as f64;
    let n = (x.len() as f64 / ratio) as usize;
    let half = (ratio / 2.0).max(0.0);
    (0..n)
        .map(|i| {
            let c = i as f64 * ratio;
            if ratio > 1.0 {
                let (a, b) = ((c - half).max(0.0) as usize, ((c + half) as usize).min(x.len() - 1));
                x[a..=b].iter().sum::<f32>() / (b - a + 1) as f32
            } else {
                let j = c as usize;
                let t = (c - j as f64) as f32;
                x[j] * (1.0 - t) + x[(j + 1).min(x.len() - 1)] * t
            }
        })
        .collect()
}

/// Splits audio into pieces of at most `max` samples, cutting at the quietest
/// 100 ms found in the last third of each window so words are not split.
pub fn split_at_pauses(pcm: &[f32], max: usize) -> Vec<&[f32]> {
    let block = SAMPLE_RATE / 10;
    let mut parts = Vec::new();
    let mut rest = pcm;
    while rest.len() > max {
        let from = max - max / 3;
        let mut best = (max, f32::MAX);
        let mut start = from;
        while start + block <= max {
            let energy: f32 = rest[start..start + block].iter().map(|v| v * v).sum();
            if energy < best.1 {
                best = (start + block / 2, energy);
            }
            start += block / 2;
        }
        let (head, tail) = rest.split_at(best.0);
        parts.push(head);
        rest = tail;
    }
    if !rest.is_empty() {
        parts.push(rest);
    }
    parts
}

fn hz_to_mel(f: f64) -> f64 {
    if f < 1000.0 { f / (200.0 / 3.0) } else { 15.0 + (f / 1000.0).ln() / (6.4f64.ln() / 27.0) }
}

fn mel_to_hz(m: f64) -> f64 {
    if m < 15.0 { m * 200.0 / 3.0 } else { 1000.0 * ((m - 15.0) * (6.4f64.ln() / 27.0)).exp() }
}

/// Slaney-normalised mel filterbank, `n_mels` rows of `n_fft/2 + 1` weights.
pub fn mel_filters(n_mels: usize, n_fft: usize) -> Vec<Vec<f32>> {
    let bins = n_fft / 2 + 1;
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(SAMPLE_RATE as f64 / 2.0));
    let pts: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n_mels + 1) as f64)).collect();
    (0..n_mels)
        .map(|m| {
            let (a, b, c) = (pts[m], pts[m + 1], pts[m + 2]);
            (0..bins)
                .map(|k| {
                    let f = k as f64 * SAMPLE_RATE as f64 / n_fft as f64;
                    let w = ((f - a) / (b - a)).min((c - f) / (c - b)).max(0.0);
                    (w * 2.0 / (c - a)) as f32
                })
                .collect()
        })
        .collect()
}

pub struct MelFrontEnd {
    /// (first bin, non-zero weights) per mel filter: the triangles are narrow
    filters: Vec<(usize, Vec<f32>)>,
    window: Vec<f32>,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
}

impl MelFrontEnd {
    /// `n_mels` is 80 for most Whisper models and 128 for large-v3.
    pub fn new(n_mels: usize) -> Self {
        let window = (0..N_FFT).map(|n| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * n as f32 / N_FFT as f32).cos()).collect();
        let filters = mel_filters(n_mels, N_FFT)
            .into_iter()
            .map(|row| {
                let a = row.iter().position(|&w| w > 0.0).unwrap_or(0);
                let b = row.iter().rposition(|&w| w > 0.0).map_or(a, |b| b + 1);
                (a, row[a..b].to_vec())
            })
            .collect();
        MelFrontEnd { filters, window, fft: FftPlanner::new().plan_fft_forward(N_FFT) }
    }

    /// Whisper input features for up to 30 s of audio: `n_mels` x `N_FRAMES`, row-major by mel bin.
    pub fn log_mel(&self, audio: &[f32]) -> Vec<f32> {
        let mut x = vec![0f32; CHUNK_SAMPLES];
        let n = audio.len().min(CHUNK_SAMPLES);
        x[..n].copy_from_slice(&audio[..n]);
        let pad = N_FFT / 2;
        let at = |i: isize| -> f32 {
            let len = x.len() as isize; // reflect padding
            let j = if i < 0 { -i } else if i >= len { 2 * (len - 1) - i } else { i };
            x[j as usize]
        };
        let bins = N_FFT / 2 + 1;
        // Frames that only see the zero padding are silent: skip their FFTs.
        let live = if n == 0 { 0 } else { ((n + pad) / HOP + 1).min(N_FRAMES) };
        let mut out = vec![-10f32; self.filters.len() * N_FRAMES]; // log10 of the 1e-10 floor
        let mut buf = vec![Complex32::new(0.0, 0.0); N_FFT];
        let mut power = vec![0f32; bins];
        for t in 0..live {
            let start = (t * HOP) as isize - pad as isize;
            for (k, b) in buf.iter_mut().enumerate() {
                *b = Complex32::new(at(start + k as isize) * self.window[k], 0.0);
            }
            self.fft.process(&mut buf);
            for k in 0..bins {
                power[k] = buf[k].norm_sqr();
            }
            for (m, (first, weights)) in self.filters.iter().enumerate() {
                let e: f32 = weights.iter().zip(&power[*first..]).map(|(w, p)| w * p).sum();
                out[m * N_FRAMES + t] = e.max(1e-10).log10();
            }
        }
        let floor = out.iter().cloned().fold(f32::MIN, f32::max) - 8.0;
        for v in out.iter_mut() {
            *v = (v.max(floor) + 4.0) / 4.0;
        }
        out
    }
}

pub fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - e);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    // round to nearest; a mantissa carry correctly bumps the exponent
    (sign as u32 | (((e as u32) << 10) | (man >> 13)) + ((man >> 12) & 1)) as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            let shift = man.leading_zeros() - 21; // normalise the subnormal
            sign | ((113 - shift) << 23) | ((man << (shift + 13)) & 0x7f_ffff)
        }
        (31, _) => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trips() {
        for v in [0.0f32, 1.0, -1.0, 0.5, -100.0, 3.14159, 65504.0, 1e-5, -2.5e-6, 6.1e-5] {
            let back = f16_to_f32(f32_to_f16(v));
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-7, "{v} -> {back}");
        }
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-100.0), 0xd640);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f32_to_f16(1e9), 0x7c00);
    }

    #[test]
    fn mel_filters_have_expected_shape() {
        let f = mel_filters(80, N_FFT);
        assert_eq!(f.len(), 80);
        assert_eq!(mel_filters(128, 512)[0].len(), 257);
        assert_eq!(f[0].len(), 201);
        // every filter is a non-empty triangle and peaks move upward
        let peaks: Vec<usize> = f.iter().map(|r| r.iter().enumerate().fold((0, 0f32), |a, (i, &w)| if w > a.1 { (i, w) } else { a }).0).collect();
        assert!(peaks.windows(2).all(|p| p[1] >= p[0]));
        assert!(f.iter().all(|r| r.iter().any(|&w| w > 0.0)));
        // librosa's slaney filterbank: first filter peaks at bin 1 with weight ~0.0249
        assert_eq!(peaks[0], 1);
        assert!((f[0][1] - 0.02486).abs() < 1e-3, "{}", f[0][1]);
    }

    #[test]
    fn silence_gives_flat_features() {
        let m = MelFrontEnd::new(80).log_mel(&[]);
        assert_eq!(m.len(), 80 * N_FRAMES);
        // log10(1e-10) = -10 everywhere -> (-10 + 4) / 4
        assert!(m.iter().all(|&v| (v + 1.5).abs() < 1e-6));
    }

    #[test]
    fn splits_in_the_pause_not_mid_word() {
        // 25 s of tone with a silent gap at 12.0-12.5 s; windows of 15 s
        let mut x: Vec<f32> = (0..25 * SAMPLE_RATE).map(|i| (i as f32 * 0.3).sin()).collect();
        for v in &mut x[12 * SAMPLE_RATE..12 * SAMPLE_RATE + SAMPLE_RATE / 2] {
            *v = 0.0;
        }
        let parts = split_at_pauses(&x, 15 * SAMPLE_RATE);
        assert_eq!(parts.len(), 2);
        let cut = parts[0].len();
        assert!(cut >= 12 * SAMPLE_RATE && cut <= 12 * SAMPLE_RATE + SAMPLE_RATE / 2, "cut at {cut}");
        assert_eq!(parts.iter().map(|p| p.len()).sum::<usize>(), x.len());
        assert!(parts.iter().all(|p| p.len() <= 15 * SAMPLE_RATE));
        assert_eq!(split_at_pauses(&x[..1000], 15 * SAMPLE_RATE).len(), 1);
        assert!(split_at_pauses(&[], 100).is_empty());
    }

    #[test]
    fn resample_halves_length() {
        let x: Vec<f32> = (0..48_000).map(|i| (i as f32 * 0.01).sin()).collect();
        assert_eq!(resample(&x, 48_000, 16_000).len(), 16_000);
        assert_eq!(resample(&x, 16_000, 16_000).len(), 48_000);
    }
}
