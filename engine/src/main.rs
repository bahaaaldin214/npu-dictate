//! npu-whisper: transcribe WAV files with Whisper running on the Snapdragon
//! X Elite NPU through Qualcomm's QNN HTP backend.
mod audio;
mod parakeet;
mod qnn;
mod tokens;

use std::{env, os::unix::process::CommandExt, path::PathBuf, process::Command, time::Instant};

const MASK_NEG: f32 = -100.0;

struct Paths {
    lib_dir: PathBuf,
    dsp_dir: PathBuf,
    model_dir: PathBuf,
}

fn paths(model_arg: Option<String>) -> Paths {
    let stage = env::var("NPU_STAGE").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(env::var("HOME").unwrap()).join(".local/share/npu-stage"));
    let sdk = env::var("QAIRT_SDK").map(PathBuf::from).unwrap_or_else(|_| stage.join("sdk/qairt/2.45.0.260326"));
    let model_dir = model_arg.map(PathBuf::from).unwrap_or_else(|| stage.join("models/parakeet-tdt-0.6b-v3-2.45"));
    Paths { lib_dir: sdk.join("lib/aarch64-oe-linux-gcc11.2"), dsp_dir: stage.join("root-unsigned/cdsp"), model_dir }
}

/// Finds `name` in `dir` or one level below it (AI Hub zips unpack into a subfolder).
pub fn find(dir: &PathBuf, name: &str) -> Result<String, String> {
    let direct = dir.join(name);
    if direct.exists() {
        return Ok(direct.to_string_lossy().into_owned());
    }
    for e in std::fs::read_dir(dir).map_err(|e| format!("{dir:?}: {e}"))?.flatten() {
        let p = e.path().join(name);
        if p.exists() {
            return Ok(p.to_string_lossy().into_owned());
        }
    }
    Err(format!("{name} not found under {dir:?}"))
}

struct Whisper {
    encoder: qnn::Model,
    decoder: qnn::Model,
    mel: audio::MelFrontEnd,
    vocab: tokens::Vocab,
    max_steps: usize,
}

#[derive(Default)]
pub struct Timing {
    pub mel_ms: f64,
    pub encoder_ms: f64,
    pub decoder_ms: f64,
    pub steps: usize,
}

impl Whisper {
    fn load(p: &Paths) -> Result<Self, String> {
        let encoder = qnn::Model::load(&find(&p.model_dir, "encoder.bin")?)?;
        let decoder = qnn::Model::load(&find(&p.model_dir, "decoder.bin")?)?;
        let mask = &decoder.inputs[decoder.input("attention_mask")?];
        let vocab = tokens::Vocab::from_json(include_str!("../assets/vocab.json"))?;
        // Quantized AI Hub builds take integer tensors with scale/offset: not handled yet.
        if encoder.inputs[0].dtype != qnn::FLOAT16 || decoder.outputs[decoder.output("logits")?].dtype != qnn::FLOAT16 {
            return Err("this model uses quantized (integer) inputs/outputs; only float16 builds are supported".into());
        }
        let n_mels = encoder.inputs[0].bytes / 2 / audio::N_FRAMES;
        if encoder.inputs[0].bytes != n_mels * audio::N_FRAMES * 2 || !(n_mels == 80 || n_mels == 128) {
            return Err(format!("unexpected encoder input size {} (need float16 80x3000 or 128x3000)", encoder.inputs[0].bytes));
        }
        Ok(Whisper { max_steps: mask.bytes / 2 - 1, encoder, decoder, mel: audio::MelFrontEnd::new(n_mels), vocab })
    }

    /// Transcribes up to 30 s of 16 kHz mono audio.
    fn transcribe_chunk(&self, pcm: &[f32], t: &mut Timing) -> Result<String, String> {
        let now = Instant::now();
        let feats: Vec<u8> = self.mel.log_mel(pcm).iter().flat_map(|&v| audio::f32_to_f16(v).to_le_bytes()).collect();
        t.mel_ms += now.elapsed().as_secs_f64() * 1e3;

        // Encoder: features in, cross-attention caches out.
        let now = Instant::now();
        let mut cross: Vec<Vec<u8>> = self.encoder.outputs.iter().map(|p| vec![0u8; p.bytes]).collect();
        {
            let mut outs: Vec<&mut [u8]> = cross.iter_mut().map(|b| b.as_mut_slice()).collect();
            self.encoder.execute(&[&feats], &mut outs)?;
        }
        t.encoder_ms += now.elapsed().as_secs_f64() * 1e3;

        // Decoder: one token per step. Self-attention caches come back as
        // outputs and are fed in again on the next step.
        let now = Instant::now();
        let dec = &self.decoder;
        let (i_ids, i_pos, i_mask) = (dec.input("input_ids")?, dec.input("position_ids")?, dec.input("attention_mask")?);
        let o_logits = dec.output("logits")?;
        let mut ins: Vec<Vec<u8>> = dec.inputs.iter().map(|p| vec![0u8; p.bytes]).collect();
        let mut outs: Vec<Vec<u8>> = dec.outputs.iter().map(|p| vec![0u8; p.bytes]).collect();
        for (i, p) in dec.inputs.iter().enumerate() {
            if let Ok(e) = self.encoder.output(&p.name) {
                ins[i] = std::mem::take(&mut cross[e]); // k_cache_cross_N / v_cache_cross_N
            }
        }
        // (decoder input index, decoder output index) for each self cache
        let feedback: Vec<(usize, usize)> = dec
            .outputs
            .iter()
            .enumerate()
            .filter_map(|(o, p)| p.name.strip_suffix("_out").and_then(|base| dec.input(&format!("{base}_in")).ok()).map(|i| (i, o)))
            .collect();
        let mask_len = ins[i_mask].len() / 2;
        for c in ins[i_mask].chunks_exact_mut(2) {
            c.copy_from_slice(&audio::f32_to_f16(MASK_NEG).to_le_bytes());
        }

        let mut ids: Vec<u32> = tokens::english_prompt(outs[o_logits].len() / 2);
        let forced = ids.len();
        for n in 0..self.max_steps {
            ins[i_ids].copy_from_slice(&(ids[n] as i32).to_le_bytes());
            ins[i_pos].copy_from_slice(&(n as i32).to_le_bytes());
            let slot = (mask_len - n - 1) * 2;
            ins[i_mask][slot..slot + 2].copy_from_slice(&0u16.to_le_bytes());
            {
                let in_refs: Vec<&[u8]> = ins.iter().map(|b| b.as_slice()).collect();
                let mut out_refs: Vec<&mut [u8]> = outs.iter_mut().map(|b| b.as_mut_slice()).collect();
                dec.execute(&in_refs, &mut out_refs)?;
            }
            t.steps += 1;
            for &(i, o) in &feedback {
                std::mem::swap(&mut ins[i], &mut outs[o]);
            }
            if n + 1 < forced {
                continue; // still feeding the fixed prompt
            }
            let best = outs[o_logits]
                .chunks_exact(2)
                .map(|c| audio::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .enumerate()
                .fold((0usize, f32::MIN), |a, (i, v)| if v > a.1 { (i, v) } else { a })
                .0 as u32;
            if best == tokens::EOT {
                break;
            }
            ids.push(best);
        }
        t.decoder_ms += now.elapsed().as_secs_f64() * 1e3;
        Ok(self.vocab.decode(&ids))
    }

    fn transcribe(&self, pcm: &[f32], t: &mut Timing) -> Result<String, String> {
        let mut parts = Vec::new();
        for chunk in audio::split_at_pauses(pcm, audio::CHUNK_SAMPLES) {
            parts.push(self.transcribe_chunk(chunk, t)?);
        }
        Ok(parts.join(" "))
    }
}

fn run() -> Result<(), String> {
    let mut args: Vec<String> = env::args().skip(1).collect();
    let mut flag = |name: &str| args.iter().position(|a| a == name).map(|i| { args.remove(i); }).is_some();
    let (no_burst, quiet, serve) = (flag("--no-burst"), flag("--quiet"), flag("--serve"));
    let model = args.iter().position(|a| a == "--model").map(|i| { args.remove(i); args.remove(i) });
    let repeat: usize = args.iter().position(|a| a == "--repeat").map(|i| { args.remove(i); args.remove(i).parse().unwrap_or(1) }).unwrap_or(1);
    let window: Option<u32> = args.iter().position(|a| a == "--window").map(|i| { args.remove(i); args.remove(i).parse().unwrap_or(30) });
    if args.is_empty() && !serve {
        return Err("usage: npu-whisper [--serve] [--model DIR] [--window 15|30] [--repeat N] [--no-burst] [--quiet] FILE.wav...".into());
    }
    let p = paths(model);

    // The QNN libraries load their helpers by bare name, and the DSP side
    // looks for its files in the working directory: fix both up front.
    let wavs: Vec<String> = args.iter().map(|a| std::fs::canonicalize(a).map(|p| p.to_string_lossy().into_owned()).map_err(|e| format!("{a}: {e}"))).collect::<Result<_, _>>()?;
    let lib = p.lib_dir.to_string_lossy().into_owned();
    if !env::var("LD_LIBRARY_PATH").unwrap_or_default().split(':').any(|d| d == lib) {
        let cur = env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let err = Command::new(env::current_exe().map_err(|e| e.to_string())?)
            .args(env::args().skip(1))
            .env("LD_LIBRARY_PATH", if cur.is_empty() { lib.clone() } else { format!("{lib}:{cur}") })
            .exec();
        return Err(format!("re-exec failed: {err}"));
    }
    env::set_current_dir(&p.dsp_dir).map_err(|e| format!("{:?}: {e}", p.dsp_dir))?;

    let now = Instant::now();
    let burst = qnn::init(&format!("{lib}/libQnnHtp.so"), &format!("{lib}/libQnnSystem.so"), !no_burst)?;
    // A Parakeet folder is recognised by its decoder file name.
    let parakeet = find(&p.model_dir, "decoder_joint_fp16.bin").is_ok();
    let engine: Box<dyn Fn(&[f32], &mut Timing) -> Result<String, String>> = if parakeet {
        let m = parakeet::Parakeet::load(&p.model_dir, window)?;
        if !quiet {
            eprintln!("Parakeet encoder window: {} s", m.window_samples() / audio::SAMPLE_RATE);
        }
        Box::new(move |pcm, t| m.transcribe(pcm, t))
    } else {
        let m = Whisper::load(&p)?;
        Box::new(move |pcm, t| m.transcribe(pcm, t))
    };
    if !quiet {
        eprintln!("{} loaded on NPU in {:.0} ms (high-performance mode: {})", if parakeet { "Parakeet" } else { "Whisper" }, now.elapsed().as_secs_f64() * 1e3, if burst { "on" } else { "off" });
    }
    if serve {
        // Keep the model loaded and answer one request per line on stdin:
        // "<file.wav>" -> "OK <milliseconds> <text>" or "ERR <message>".
        use std::io::{BufRead, Write};
        let out = std::io::stdout();
        writeln!(out.lock(), "READY").ok();
        for line in std::io::stdin().lock().lines() {
            let Ok(path) = line else { break };
            let path = path.trim();
            if path.is_empty() {
                continue;
            }
            let now = Instant::now();
            let reply = audio::read_wav(path)
                .and_then(|pcm| engine(&pcm, &mut Timing::default()))
                .map(|text| format!("OK {:.0} {}", now.elapsed().as_secs_f64() * 1e3, text.replace('\n', " ")))
                .unwrap_or_else(|e| format!("ERR {}", e.replace('\n', " ")));
            let mut o = out.lock();
            writeln!(o, "{reply}").ok();
            o.flush().ok();
        }
        return Ok(());
    }
    for wav in &wavs {
        let pcm = audio::read_wav(wav)?;
        let secs = pcm.len() as f64 / audio::SAMPLE_RATE as f64;
        for _ in 0..repeat {
            let mut t = Timing::default();
            let now = Instant::now();
            let text = engine(&pcm, &mut t)?;
            let total = now.elapsed().as_secs_f64() * 1e3;
            println!("{text}");
            if !quiet {
                eprintln!(
                    "  {secs:.1} s audio in {total:.0} ms ({:.1}x realtime): spectrogram {:.0} ms, encoder {:.0} ms, decoder {:.0} ms for {} steps ({:.1} ms/step)",
                    secs * 1e3 / total, t.mel_ms, t.encoder_ms, t.decoder_ms, t.steps, t.decoder_ms / t.steps.max(1) as f64
                );
            }
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("npu-whisper: {e}");
        std::process::exit(1);
    }
}
