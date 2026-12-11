# Transcript cleanup

Speech recognition gives a faithful transcript, including every "um", stammer, false start and the
occasional misheard name. This document describes how npu-dictate tidies that before it reaches the
clipboard, what exists today, and what is planned.

## Pipeline

```
microphone -> Parakeet on the NPU -> 1. rules -> 2. word list -> 3. cleanup model (planned) -> clipboard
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

### 3. Cleanup model on the NPU (planned)

Rules cannot repair a sentence that was abandoned half way, restore missing punctuation, or guess that
"kicks and googles" was "kicks and giggles". A small language model can. Requirements:

- runs on the Hexagon NPU through the same QNN runtime the recogniser uses, not on the CPU;
- open weights under a licence that allows publishing the converted files;
- fast enough to finish a few hundred words in a couple of seconds;
- conservative: it must not rephrase, summarise or answer what was dictated. The rule and word-list
  stages run first so the model sees less noise, and the output is rejected (falling back to the
  stage 2 text) when it differs from the input by more than a set share of words.

Which model, and how it is converted, is not decided yet.

### 4. Suggestions for the word list (planned)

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

Open question: the Qualcomm QNN runtime libraries the NPU needs come from Qualcomm's AI Runtime SDK
under Qualcomm's own licence. Unless that licence allows redistribution, the install script will have to
download the SDK from Qualcomm rather than ship those files.
