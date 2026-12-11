# Transcript cleanup

Speech recognition gives a faithful transcript, including every "um", stammer, false start and the
occasional misheard name. This document describes how npu-dictate tidies that before it reaches the
clipboard, what exists today, and what is planned.

## Pipeline

```
microphone -> Parakeet on the NPU -> 1. rules -> 2. word list -> 3. cleanup model (shelved) -> clipboard
                                                      ^                    |
                                                      +--- 4. suggestions -+   (planned)
```

### 1. Rules (done)

`widget/src/cleanup.rs`, no model, runs in microseconds:

- drops spoken fillers (`um`, `uh`, `erm`, …), keeping sentence punctuation and capitals intact;
- collapses one- and two-word stammers (`the the widget`, `I clicked I clicked on`), leaving ordinary
  doubles such as `that that` and anything with digits alone.

### 2. Word list (done)

`~/.config/npu-dictate/words.txt`, one correction per line, applied after the rules:

```
# what the recogniser writes => what you meant
GP paste => GPaste
```

Matching ignores case and only replaces whole words or phrases. `data/words.example.txt` is a starting
point. Try a list without recording anything: `npu-dictate --tidy < some-text.txt`.
Set `NPU_DICTATE_RAW=1` to switch stages 1 and 2 off.

### 3. Cleanup model on the NPU (tried, shelved)

Rules cannot repair a sentence that was abandoned half way, restore missing punctuation, or guess that
"kicks and googles" was "kicks and giggles". A small language model can. Requirements:

- runs on the Hexagon NPU through the same QNN runtime the recogniser uses, not on the CPU;
- open weights under a licence that allows publishing the converted files;
- fast enough to finish a few hundred words in a couple of seconds;
- conservative: it must not rephrase, summarise or answer what was dictated. The rule and word-list
  stages run first so the model sees less noise, and the output is rejected (falling back to the
  stage 2 text) when it differs from the input by more than a set share of words.

#### Candidates (researched 2026-12-11)

| Approach | For | Against |
|---|---|---|
| Qwen3-0.6B or 1.7B, Qualcomm's prebuilt 4-bit builds for Snapdragon X Elite, run with Genie (the SDK's text-generation runtime) | Apache-2.0 weights; can fix misheard words and abandoned sentences; no conversion work | Qualcomm's published speeds are 22 tokens/s (0.6B) and 19 tokens/s (1.7B) at the packaged 4096-token context, so a few hundred words take tens of seconds unless the text is cleaned sentence by sentence; Genie is only documented for Qualcomm's Linux boards, not laptops |
| A punctuation/capitalisation model (`1-800-BAD-CODE/punct_cap_seg_en`, Apache-2.0) plus a small tagger that marks words to delete, converted the same way as the recogniser | Tiny and fast; cannot invent text | Does not fix misheard words; no openly licensed disfluency tagger was found, so one would have to be trained |
| A fine-tuned small T5 | Small | No recipe for the NPU; needs training data |

First attempt: the Qwen3-0.6B package (built with QAIRT 2.51) was run with `genie-t2t-run` from QAIRT
2.45, which this project uses. The 2.45 SDK does include Genie for Linux aarch64 and it starts, but
loading the model fails (`Could not create context from binary … err 5000`), as expected when a model is
newer than the runtime.

Second attempt, with QAIRT 2.53.40 (runtime libraries from `lib/aarch64-oe-linux-gcc11.2`, DSP-side
libraries from `lib/hexagon-v73/unsigned`): **it runs on the NPU under Linux.** Measured on a Dell XPS 13
9345 with `genie-t2t-run --profile`:

| | Qwen3-0.6B, 4-bit, 4096 context |
|---|---|
| start-up (load) | 0.94 s |
| reading the prompt | about 2,900 tokens/s |
| time to first token | 33-39 ms |
| writing | 92-99 tokens/s |

That is several times faster than the published figure and fast enough: a 60-word passage comes back in
about 0.7 s once loaded.

Quality with the 0.6B model, three passages from real dictations:

- With a loose instruction ("clean up") it summarised and dropped half a sentence. Not acceptable.
- With a strict one ("copy word for word, only punctuate, delete mistaken repeats") it mostly copied,
  and repaired a real false start ("to the model I There is a I don't want to say" -> "to the model, I
  don't want to say"). It also changed things it should not have ("it was top left corner" -> "was the
  top-left corner", "let me tell call" -> "let me tell you") and left lower-case "i" in places.

#### Outcome (2026-12-11): model stage shelved

The aim was then widened from tidying to condensing: turn a rambling dictation into a short brief for an
AI assistant, apply spoken self-corrections ("scratch that", "sorry I meant"), write spelled-out
abbreviations once with the full form in parentheses, and start with "Dictation Summary: ".

- On a 117-word test with two worked examples in the prompt, Qwen3-1.7B applied the corrections and the
  abbreviation rule correctly (4.9 s); Qwen3-0.6B kept a withdrawn name.
- On a real 1,598-word dictation, Qwen3-1.7B given the whole text copied it back almost verbatim (83 s,
  23 tokens/s) and echoed a prompt example. Given ten 140-word sections it halved the text in 60 s but
  reversed one instruction, echoed the example again and garbled another point.

Neither model is reliable enough to stand between a speaker and the assistant acting on their words, so
no model stage ships. The rule and word-list stages remain. What carries over for a future attempt
(a larger model, or one trained for this task): Genie works on this hardware under Linux with QAIRT
2.53, prebuilt Qualcomm packages load as-is, worked examples as earlier chat turns help far more than
instructions, and any model stage needs a guard against reversed meaning, not just against length.

### 4. Suggestions for the word list (depends on stage 3)

Whenever the model changes a word or phrase, the pair (heard, corrected) is counted in
`~/.local/share/npu-dictate/suggestions`. Pairs that recur are the "commonly missed words". A small
window lists them with accept / ignore buttons; accepting one adds a line to `words.txt`, so from then
on the fix happens in stage 2 without the model.

## Out of the box

The goal is `git clone`, one install command, and a working dictation key:

- all code lives in this repository under the MIT licence;
- converted model files (recogniser and cleanup model) are to be published on Hugging Face, with the
  conversion scripts here so anyone can rebuild them;
- the install script fetches the models and checks their SHA-256 sums.

The Qualcomm runtime libraries the NPU needs are under Qualcomm's licence (LICENSE.pdf in the AI Runtime
SDK). Its grant allows distributing them "solely in object code format and as incorporated in Your
software application" and not "on a standalone basis". So they may be able to ship inside an application
release, but not as a bare download; until that is settled the install script fetches the SDK from
Qualcomm. (This is a reading of the licence text, not legal advice.)
