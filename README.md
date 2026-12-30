# LLM Brainscan

Visualise a transformer's weights as it trains, on a 7680×4320 (8K) canvas with
one pixel per parameter. Visitors can talk to the model while it does: their
words and its replies run along a strip at the bottom of the canvas, and what
they say is added to its training data.

## Concept

A character-level GPT with ~28M trainable parameters, sized so that every
parameter gets exactly one pixel of an 8K canvas (7680×4320 = 33,177,600
pixels), with the remainder left for gutters, labels and the text strip. At
4K@60 the display shows one canvas pixel in every 2×2 block. Watch the model
learn in real time as attention heads form, MLP features sharpen and embedding
clusters emerge.

The byte-level vocabulary (256 tokens) keeps embedding overhead under 1%, so
nearly all pixels show the transformer weights where the interesting learning
happens.

The canvas has
[a fixed place for each weight matrix, plus the text strip](docs/architecture.md).

## Setup

- **dev**: any machine with a CUDA GPU and a Vulkan-capable display
- **target**: NVIDIA Jetson Orin 64GB connected to an 8K panel, driven at 4K@60
  (1:1 pixel mapping needs an 8K signal). Disable torch.compile on ARM64.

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

[Setting up the Jetson Orin and running the exhibition](docs/jetson.md) takes a
few extra steps.

## Usage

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
  each week, with what visitors said in recent weeks still in the training data

### Seed corpus

The exhibition uses PG-19 (~11 GB of Project Gutenberg books published
before 1919) as its seed corpus. On the Jetson it lives at
`/ssd/brainscan/data/pg19.bin` and is passed via `--data`. Build it once with
the download script, which declares its dependencies inline:

```sh
mise exec -- uv run scripts/download_pg19.py data/pg19.bin
mise exec -- uv run python -m brainscan.train --data data/pg19.bin
```

If `--data` is omitted the train loop falls back to Tiny Shakespeare (~1 MB,
auto-downloaded to `data/shakespeare.txt`). That is only useful for quick dev
runs and tests. At 28 M parameters the model memorises it within a few thousand
steps, so weight evolution stops being interesting almost immediately.

## Documentation

- [architecture](docs/architecture.md): the model, source files, display layout
  and rendering
- [Jetson Orin](docs/jetson.md): setup and the exhibition unit

## Licence

MIT --- see [LICENCE](LICENCE). Copyright (c) 2026 Ben Swift.
