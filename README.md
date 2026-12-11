# npu-dictate

Dictation for Linux on Snapdragon X Elite laptops, with the speech model running on the **NPU**.

Press a keyboard shortcut and talk: a small bar at the bottom of the screen shows the transcript while you
speak. Press the shortcut again and the text is copied to the clipboard. Escape cancels.

The model is NVIDIA Parakeet TDT 0.6b v3, converted to run on the Hexagon NPU through Qualcomm's QNN runtime.
On a Dell XPS 13 9345 a live update takes about 0.25 s, and an 85 s recording transcribes in about 1.5 s
at roughly 4 W above idle (the same model on the CPU took about 3.9 s at roughly 32 W above idle; one
measurement with a coarse battery sensor).

Status: a personal project that works on one machine (Dell XPS 13 9345, Fedora 45, GNOME 51). Expect to
adapt it.

## Parts

| Folder | What it is |
|---|---|
| `engine/` | `npu-whisper`: Rust program that runs Parakeet (or Qualcomm's Whisper builds) on the NPU. Transcribes WAV files, or with `--serve` keeps the model loaded and answers one request per line. |
| `widget/` | `npu-dictate`: the GTK 4 bar. Records with `pw-record`, asks the engine for live updates, copies the result with `wl-copy`. |
| `gnome-extension/` | Tiny GNOME Shell extension that keeps the bar at the bottom centre, above other windows. A Wayland application cannot do that itself. |
| `data/` | Desktop entry. |

## Requirements

- A Snapdragon X Elite machine with the NPU working under Linux: `fastrpc`, matching cDSP firmware, and
  the Qualcomm AI Runtime SDK **2.45.0.260326**. The setup, including the firmware mismatch that blocks it at
  first, is written up in
  [xps13-9345-fedora/NPU.md](https://github.com/bahaaaldin214/xps13-9345-fedora/blob/main/NPU.md).
- The Parakeet model converted to QNN context binaries (`encoder_30s_fp16.bin`, `decoder_joint_fp16.bin`,
  `vocab.txt`). They are about 1.2 GB and are not in this repository; the same document has the conversion
  commands and scripts (it needs an x86-64 Linux machine).
- Rust, GTK 4 development files (`gtk4-devel`), a C++ compiler, PipeWire (`pw-record`), `wl-clipboard`.

Default locations, all overridable (`NPU_STAGE`, `QAIRT_SDK`, `--model`):

```
~/.local/share/npu-stage/sdk/qairt/2.45.0.260326        the SDK
~/.local/share/npu-stage/root-unsigned/cdsp             DSP-side libraries (the engine runs from here)
~/.local/share/npu-stage/models/parakeet-tdt-0.6b-v3-2.45   the model
```

## Build and install

```
cargo build --release
install -m 0755 target/release/npu-dictate target/release/npu-whisper ~/.local/bin/

# check the engine alone
npu-whisper some-recording.wav
```

Keyboard shortcut (GNOME): Settings → Keyboard → View and Customise Shortcuts → Custom Shortcuts, command
`npu-dictate`. Each run of the command is one press: the first starts listening, the next finishes.

Placement (GNOME):

```
cp -r gnome-extension/npu-dictate@bahaaaldin214.github.io ~/.local/share/gnome-shell/extensions/
# log out and in, then:
gnome-extensions enable npu-dictate@bahaaaldin214.github.io
```

Without the extension the bar still works; it just opens wherever the compositor puts it.

## How it works

- The widget starts `npu-whisper --serve` once and keeps it running, so the model stays loaded. After ten
  minutes without use the widget exits and frees the NPU.
- While you talk, the widget writes the audio captured so far to a WAV file about twice a second and asks
  the engine to transcribe it. The engine answers `OK <ms> <text>`.
- On finish, the whole recording is transcribed once more and that text is copied.
- The engine computes the log-mel features on the CPU, runs the encoder on the NPU in 30 s windows (long
  audio is cut at pauses) and runs the token-and-duration decoder on the NPU step by step.

## Cleanup

Before the text is copied, spoken fillers ("um", "uh") and stammered repeats are removed, and your own
corrections from `~/.config/npu-dictate/words.txt` are applied (`wrong => right`, one per line; see
`data/words.example.txt`). `npu-dictate --tidy < text` runs just this step. A cleanup model on the NPU was tried and shelved;
[docs/CLEANUP.md](docs/CLEANUP.md) has the measurements.

## GPaste

If the GPaste clipboard manager is running, dictations are filed in a separate GPaste history named
`voice` (change it with `NPU_DICTATE_GPASTE_HISTORY`, or set that to an empty string to turn this off), so
they do not mix with ordinary copies. This needs GPaste's `file` storage backend
(`gsettings set org.gnome.GPaste storage-backend file`); with the `none` backend GPaste forgets a history
as soon as you switch away from it. The widget pauses GPaste's tracking for a moment, sets the clipboard,
and adds the item to `~/.local/share/gpaste/voice.xml` itself.

## Limitations

- Every live update re-transcribes the whole recording, so updates slow down on long dictations (each 30 s
  of audio adds about 0.25 s). Recordings stop at 30 minutes.
- Audio past 30 s is cut into windows without overlap; a word at a cut can come out wrong.
- The bar takes keyboard focus when it appears. It only reacts to Escape, but keys typed while it is focused
  do not reach the application underneath.
- Clipboard only; it does not type into the focused application.
- Tested with one voice on one laptop.

## Licence

MIT. `engine/assets/vocab.json` is the vocabulary from OpenAI Whisper (MIT), used only for the Whisper
models. The Parakeet model is NVIDIA's (CC-BY-4.0); the Qualcomm SDK and firmware have their own licences
and are not included.
