# Jetson Orin

## Setup

JetPack 6.x ships Python 3.10 and the only CUDA-enabled torch wheels for
aarch64 + CUDA 12.6 are cp310 (via
[jetson-ai-lab](https://pypi.jetson-ai-lab.io)). The wheel source is already
declared in `pyproject.toml` with a `python_version == '3.10'` marker, so
`uv sync` picks the right wheel. Pin Python 3.10 locally and install the audio
backend:

```sh
cat > mise.local.toml <<EOF
[tools]
python = "3.10"
EOF
mise install
mise exec -- uv sync
sudo apt install libportaudio2  # required by sounddevice for the STT thread
```

## Exhibition

`deploy/brainscan.service` is the systemd user unit that runs the exhibition.
