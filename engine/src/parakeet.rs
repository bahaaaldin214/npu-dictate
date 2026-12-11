//! NVIDIA Parakeet TDT (FastConformer encoder + token-and-duration transducer)
//! on the NPU. Front end and greedy decoding follow NeMo / onnx-asr.
use crate::{audio, find, qnn, Timing};
use rustfft::{num_complex::Complex32, FftPlanner};
use std::{path::PathBuf, time::Instant};

const N_FFT: usize = 512;
const WIN: usize = 400;
const HOP: usize = 160;
const PREEMPHASIS: f32 = 0.97;
const LOG_GUARD: f32 = 5.960_464_5e-8; // 2^-24
const DURATIONS: usize = 5; // duration logits for 0..=4 frames
const MAX_TOKENS_PER_FRAME: usize = 10;

pub struct Parakeet {
    encoder: qnn::Model,
    decoder: qnn::Model,
    filters: Vec<(usize, Vec<f32>)>,
    window: Vec<f32>,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    vocab: Vec<String>,
    n_mels: usize,
    frames: usize,     // mel frames per encoder window
    enc_frames: usize, // encoder output frames per window
    enc_dim: usize,
}

/// Number of encoder frames produced from `t` mel frames (three stride-2 convolutions).
pub fn subsampled(t: usize) -> usize {
    (0..3).fold(t, |n, _| if n == 0 { 0 } else { (n - 1) / 2 + 1 })
}

/// Normalised log-mel features, `n_mels` rows of `T = N / 160 + 1` frames.
fn features(p: &Parakeet, pcm: &[f32]) -> (Vec<f32>, usize) {
    let n = pcm.len();
    let t_valid = n / HOP + 1;
    let mut x = Vec::with_capacity(n);
    for i in 0..n {
        x.push(if i == 0 { pcm[0] } else { pcm[i] - PREEMPHASIS * pcm[i - 1] });
    }
    let pad = (N_FFT / 2) as isize;
    let len = n as isize;
    let at = |i: isize| -> f32 {
        let j = if i < 0 { -i } else if i >= len { 2 * (len - 1) - i } else { i };
        if j < 0 || j >= len { 0.0 } else { x[j as usize] }
    };
    let bins = N_FFT / 2 + 1;
    let mut out = vec![0f32; p.n_mels * t_valid];
    let mut buf = vec![Complex32::new(0.0, 0.0); N_FFT];
    let mut power = vec![0f32; bins];
    for t in 0..t_valid {
        let start = (t * HOP) as isize - pad;
        for (k, b) in buf.iter_mut().enumerate() {
            *b = Complex32::new(at(start + k as isize) * p.window[k], 0.0);
        }
        p.fft.process(&mut buf);
        for k in 0..bins {
            power[k] = buf[k].norm_sqr();
        }
        for (m, (first, weights)) in p.filters.iter().enumerate() {
            let e: f32 = weights.iter().zip(&power[*first..]).map(|(w, q)| w * q).sum();
            out[m * t_valid + t] = (e + LOG_GUARD).ln();
        }
    }
    // per-bin mean / std (N-1) over the valid frames
    for row in out.chunks_exact_mut(t_valid) {
        let mean = row.iter().sum::<f32>() / t_valid as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (t_valid.max(2) - 1) as f32;
        let std = var.sqrt() + 1e-5;
        for v in row.iter_mut() {
            *v = (*v - mean) / std;
        }
    }
    (out, t_valid)
}

impl Parakeet {
    /// `window_s` picks the encoder build: 15 or 30 seconds. `None` prefers 30 s when present.
    pub fn load(dir: &PathBuf, window_s: Option<u32>) -> Result<Self, String> {
        let file = match window_s {
            Some(w) => find(dir, &format!("encoder_{w}s_fp16.bin"))?,
            None => find(dir, "encoder_30s_fp16.bin").or_else(|_| find(dir, "encoder_15s_fp16.bin"))?,
        };
        let encoder = qnn::Model::load(&file)?;
        let decoder = qnn::Model::load(&find(dir, "decoder_joint_fp16.bin")?)?;
        let vocab_path = find(dir, "vocab.txt").or_else(|_| find(&dir.join("onnx"), "vocab.txt"))?;
        let mut vocab = Vec::new();
        for line in std::fs::read_to_string(&vocab_path).map_err(|e| format!("{vocab_path}: {e}"))?.lines() {
            let (piece, id) = line.rsplit_once(' ').ok_or("vocab.txt: bad line")?;
            let id: usize = id.parse().map_err(|_| "vocab.txt: bad id")?;
            if vocab.len() <= id {
                vocab.resize(id + 1, String::new());
            }
            vocab[id] = piece.to_string();
        }
        let n_mels = 128;
        let frames = encoder.inputs[0].bytes / 2 / n_mels;
        let enc_dim = decoder.inputs[decoder.input("encoder_outputs")?].bytes / 2;
        let enc_frames = encoder.outputs[0].bytes / 2 / enc_dim;
        let joint = decoder.outputs[decoder.output("outputs")?].bytes / 2;
        if joint != vocab.len() + DURATIONS || encoder.inputs[0].dtype != qnn::FLOAT16 {
            return Err(format!("unexpected Parakeet model layout (joint width {joint}, vocab {})", vocab.len()));
        }
        // symmetric Hann of 400 samples centred in the 512-sample frame
        let mut window = vec![0f32; N_FFT];
        let off = (N_FFT - WIN) / 2;
        for i in 0..WIN {
            window[off + i] = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (WIN - 1) as f32).cos();
        }
        let filters = audio::mel_filters(n_mels, N_FFT)
            .into_iter()
            .map(|row| {
                let a = row.iter().position(|&w| w > 0.0).unwrap_or(0);
                let b = row.iter().rposition(|&w| w > 0.0).map_or(a, |b| b + 1);
                (a, row[a..b].to_vec())
            })
            .collect();
        Ok(Parakeet { encoder, decoder, filters, window, fft: FftPlanner::new().plan_fft_forward(N_FFT), vocab, n_mels, frames, enc_frames, enc_dim })
    }

    /// Samples that fit one encoder window (15 s for the 1501-frame build, 30 s for 3001).
    pub fn window_samples(&self) -> usize {
        (self.frames - 1) * HOP
    }

    fn transcribe_window(&self, pcm: &[f32], t: &mut Timing, ids: &mut Vec<usize>) -> Result<(), String> {
        let now = Instant::now();
        let (feats, t_valid) = features(self, pcm);
        let mut input = vec![0u8; self.encoder.inputs[0].bytes]; // zero = padding frames
        for m in 0..self.n_mels {
            for f in 0..t_valid.min(self.frames) {
                let o = (m * self.frames + f) * 2;
                input[o..o + 2].copy_from_slice(&audio::f32_to_f16(feats[m * t_valid + f]).to_le_bytes());
            }
        }
        t.mel_ms += now.elapsed().as_secs_f64() * 1e3;

        let now = Instant::now();
        let mut enc = vec![0u8; self.encoder.outputs[0].bytes];
        self.encoder.execute(&[&input], &mut [&mut enc])?;
        t.encoder_ms += now.elapsed().as_secs_f64() * 1e3;

        let now = Instant::now();
        let dec = &self.decoder;
        let (i_tok, i_enc) = (dec.input("targets")?, dec.input("encoder_outputs")?);
        let (i_s1, i_s2) = (dec.input("input_states_1")?, dec.input("input_states_2")?);
        let (o_out, o_s1, o_s2) = (dec.output("outputs")?, dec.output("output_states_1")?, dec.output("output_states_2")?);
        let mut ins: Vec<Vec<u8>> = dec.inputs.iter().map(|p| vec![0u8; p.bytes]).collect();
        let mut outs: Vec<Vec<u8>> = dec.outputs.iter().map(|p| vec![0u8; p.bytes]).collect();
        let blank = self.vocab.len() - 1;
        let n = subsampled(t_valid).min(self.enc_frames);
        let (mut frame, mut emitted, mut last) = (0usize, 0usize, blank);
        while frame < n {
            for c in 0..self.enc_dim {
                let src = (c * self.enc_frames + frame) * 2;
                ins[i_enc][c * 2..c * 2 + 2].copy_from_slice(&enc[src..src + 2]);
            }
            ins[i_tok].copy_from_slice(&(last as i32).to_le_bytes());
            {
                let in_refs: Vec<&[u8]> = ins.iter().map(|b| b.as_slice()).collect();
                let mut out_refs: Vec<&mut [u8]> = outs.iter_mut().map(|b| b.as_mut_slice()).collect();
                dec.execute(&in_refs, &mut out_refs)?;
            }
            t.steps += 1;
            let logits: Vec<f32> = outs[o_out].chunks_exact(2).map(|c| audio::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
            let argmax = |s: &[f32]| s.iter().enumerate().fold((0usize, f32::MIN), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0;
            let (tok, step) = (argmax(&logits[..self.vocab.len()]), argmax(&logits[self.vocab.len()..]));
            if tok != blank {
                // the prediction network only advances on a real token
                std::mem::swap(&mut ins[i_s1], &mut outs[o_s1]);
                std::mem::swap(&mut ins[i_s2], &mut outs[o_s2]);
                ids.push(tok);
                last = tok;
                emitted += 1;
            }
            if step > 0 {
                frame += step;
                emitted = 0;
            } else if tok == blank || emitted == MAX_TOKENS_PER_FRAME {
                frame += 1;
                emitted = 0;
            }
        }
        t.decoder_ms += now.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    pub fn transcribe(&self, pcm: &[f32], t: &mut Timing) -> Result<String, String> {
        let mut parts = Vec::new();
        for chunk in audio::split_at_pauses(pcm, self.window_samples()) {
            let mut ids = Vec::new();
            self.transcribe_window(chunk, t, &mut ids)?;
            parts.push(ids.iter().map(|&i| self.vocab[i].as_str()).collect::<String>().replace('\u{2581}', " ").trim().to_string());
        }
        Ok(parts.join(" "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subsampling_matches_the_model() {
        assert_eq!(subsampled(1501), 188); // 15 s window
        assert_eq!(subsampled(3001), 376); // 30 s window
        assert_eq!(subsampled(1), 1);
        assert_eq!(subsampled(0), 0);
    }
}
