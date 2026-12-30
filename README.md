# LLM Brainscan

Visualise a transformer's weights as it trains, on a 7680×4320 (8K) canvas with
one pixel per parameter. Visitors can talk to the model while it does: their
words and its replies run along a strip at the bottom of the canvas, and what
they say is added to its training data.

## Concept

A character-level GPT with ~28M trainable parameters --- sized so that every
parameter gets exactly one pixel of an 8K canvas (7680×4320 = 33,177,600
pixels), with the remainder left for gutters, labels and the text strip. The
exhibition display currently runs at 4K@60, which shows one canvas pixel in
every 2×2 block. Watch the model learn in real time: see attention heads form,
MLP features sharpen, and embedding clusters emerge.

The byte-level vocabulary (256 tokens) keeps embedding overhead under 1%, so
nearly all pixels show the transformer weights where the interesting learning
happens.

## Setup

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/). If you have
[mise](https://mise.jdx.dev/), everything is configured:

```sh
mise trust
mise exec -- uv sync
mise exec -- uv run pytest
```

Without mise:

```sh
uv sync
uv run pytest
```

### On Jetson Orin

JetPack 6.x ships Python 3.10 and the only CUDA-enabled torch wheels for
aarch64 + CUDA 12.6 are cp310 (via
[jetson-ai-lab](https://pypi.jetson-ai-lab.io)). The wheel source is already
declared in `pyproject.toml` with a `python_version == '3.10'` marker, so
`uv sync` picks the right wheel automatically — just pin Python 3.10 locally and
install the audio backend:

```sh
cat > mise.local.toml <<EOF
[tools]
python = "3.10"
EOF
mise install
mise exec -- uv sync
sudo apt install libportaudio2  # required by sounddevice for the STT thread
```

## Training

```sh
# Save weight visualisation frames as PNGs
mise exec -- uv run python -m brainscan.train --steps 1000 --save-images

# Live fullscreen display (renders directly to the screen, no readback)
mise exec -- uv run python -m brainscan.train --live

# Both at once
mise exec -- uv run python -m brainscan.train --live --save-images
```

`--live` opens a fullscreen window showing weight matrices in real time (one
canvas pixel per parameter). `--save-images` writes frames to `output/frames/`.

The microphone is on unless you give `--no-mic`. Whisper transcribes what it
hears, on the machine itself. These options are for an exhibition:

- `--speak`: say the model's replies aloud (needs `uv sync --extra tts`)
- `--drone`: play a low drone whose pitch follows the training loss
- `--rebirth-at "MON 02:00"`: start again from an untrained model at that time
  each week, with what visitors said in the last two weeks still in the training
  data

`deploy/brainscan.service` is the systemd user unit that runs the exhibition.

### Seed corpus

The exhibition uses **PG-19** (~11 GB of Project Gutenberg books published
before 1919) as its seed corpus. On the Jetson it lives at
`/ssd/brainscan/data/pg19.bin` and is passed via `--data`. Build it once with
the inline-deps download script:

```sh
mise exec -- uv run scripts/download_pg19.py data/pg19.bin
mise exec -- uv run python -m brainscan.train --data data/pg19.bin
```

If `--data` is omitted the train loop falls back to **Tiny Shakespeare** (~1 MB,
auto-downloaded to `data/shakespeare.txt`). That is only useful for quick dev
runs and tests — at 28 M parameters the model memorises it within a few thousand
steps, so weight evolution stops being interesting almost immediately.

## Architecture

Default model: 8 layers, 9 attention heads, 540 embedding dim, 256 context
window (~28M parameters).

```
src/brainscan/
├── model.py         # character-level GPT
├── data.py          # byte-level encode/decode and batching
├── snapshot.py      # weight capture
├── layout.py        # 8K canvas layout engine
├── font.py          # bitmap font atlas for GPU text rendering
├── lanes.py         # character buffers for the text strip
├── renderer.py      # wgpu offscreen + live fullscreen renderer
├── stt.py           # microphone input and transcription
├── conversation.py  # when the model talks to itself, listens and replies
├── tts.py           # spoken replies
├── audio_drone.py   # the drone
├── rebirth.py       # the weekly restart
├── tuning.py        # settings for the conversation
└── train.py         # training loop, display and the pieces above
```

## Display layout

Information flows left to right across the 8K canvas. The top 4096px contains
weight matrices (one pixel per parameter), separated by 40 px section gutters
and labelled by an in-gutter section band (`EMBED`, `BLK 0..7`, `OUT`). Inside
each transformer block, attn and mlp groups are split by a 20 px gutter; the
four substantial matrices carry tiny labels `qkv`, `proj`, `up`, `down`. The
bottom 224 px is a two-lane text strip (audience / model).

```
 7680 px
◄──────────────────────────────────────────────────────────────────────►
┌────┬─────────┬─────────┬   …   ┬─────────┬────┐ ▲
│EMBE│  BLK 0  │  BLK 1  │       │  BLK 7  │OUT │ │ 24 px section-label band
│ wte│  qkv    │  qkv    │       │  qkv    │ln_f│ │
│ wpe│  c_attn │  c_attn │       │  c_attn │... │ │
│    │  proj   │  proj   │       │  proj   │head│ │ 4096 px weight region
│    │  c_proj │  c_proj │       │  c_proj │    │ │ (gutters zero-padded)
│    │  ─ ─ ─  │  ─ ─ ─  │       │  ─ ─ ─  │    │ │ 20 px attn/mlp gutter
│    │  up     │  up     │       │  up     │    │ │
│    │  c_fc   │  c_fc   │       │  c_fc   │    │ │
│    │  down   │  down   │       │  down   │    │ │
│    │  c_proj │  c_proj │       │  c_proj │    │ │
└────┴─────────┴─────────┴   …   ┴─────────┴────┘ ▼
                40 px section gutters
┌────────────────────────────────────────────────┐ ▲
│ Audience lane (112 px, 4× scale, warm cream)   │ │ 224 px text strip
│ Model lane    (112 px, 4× scale, cool ramp)    │ │
└────────────────────────────────────────────────┘ ▼
```

The default model is `n_embd=540`, yielding ~28 M parameters, which leaves room
for the gutters and labels inside the 4096 px weight region.

## Hardware

- **dev**: any machine with a CUDA GPU and a Vulkan-capable display
- **target**: NVIDIA Jetson Orin 64GB connected to an 8K panel, driven at 4K@60
  (an 8K signal needs 1:1 pixel mapping; disable torch.compile for ARM64)

The `--live` mode uses rendercanvas with GLFW for fullscreen presentation. On
the Jetson's shared memory architecture, the fragment shader normalises weights
on the GPU (no CPU-side normalisation pass), minimising memory copies.

## Licence

MIT --- see [LICENCE](LICENCE). Copyright (c) 2026 Ben Swift.
