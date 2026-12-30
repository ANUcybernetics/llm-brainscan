# Architecture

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
weight matrices (one pixel per parameter), separated by section gutters and
labelled by an in-gutter section band (`EMBED`, `BLK 0..7`, `OUT`). Inside each
transformer block, attn and mlp groups are split by a narrower gutter; the four
substantial matrices carry tiny labels `qkv`, `proj`, `up`, `down`. The bottom
224 px is a two-lane text strip (audience / model).

```
 7680 px
◄──────────────────────────────────────────────────────────────────────►
┌────┬─────────┬─────────┬   …   ┬─────────┬────┐ ▲
│EMBE│  BLK 0  │  BLK 1  │       │  BLK 7  │OUT │ │ section-label band
│ wte│  qkv    │  qkv    │       │  qkv    │ln_f│ │
│ wpe│  c_attn │  c_attn │       │  c_attn │... │ │
│    │  proj   │  proj   │       │  proj   │head│ │ 4096 px weight region
│    │  c_proj │  c_proj │       │  c_proj │    │ │ (gutters zero-padded)
│    │  ─ ─ ─  │  ─ ─ ─  │       │  ─ ─ ─  │    │ │ attn/mlp gutter
│    │  up     │  up     │       │  up     │    │ │
│    │  c_fc   │  c_fc   │       │  c_fc   │    │ │
│    │  down   │  down   │       │  down   │    │ │
│    │  c_proj │  c_proj │       │  c_proj │    │ │
└────┴─────────┴─────────┴   …   ┴─────────┴────┘ ▼
                section gutters
┌────────────────────────────────────────────────┐ ▲
│ Audience lane (112 px, 4× scale, warm cream)   │ │ 224 px text strip
│ Model lane    (112 px, 4× scale, cool ramp)    │ │
└────────────────────────────────────────────────┘ ▼
```

The default `n_embd=540` gives ~28 M parameters, which leaves room for the
gutters and labels inside the 4096 px weight region.

The `--live` mode uses rendercanvas with GLFW for fullscreen presentation. Each
weight matrix is scaled to its own range on the CPU, and the fragment shader
maps the values to colours.
