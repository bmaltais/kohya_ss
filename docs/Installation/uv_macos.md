# macOS (Apple Silicon) – Installation (uv method)

`uv` is the only supported install method. Apple Silicon (M-series) Macs are supported, using PyTorch's MPS backend. Intel Macs are not supported.

macOS support is community maintained: some features that need NVIDIA GPUs (`bitsandbytes` 8-bit optimizers, `xformers`) are not available.

## Prerequisites

- **Git** – install with the Xcode command line tools (`xcode-select --install`).
- **[uv](https://astral.sh/uv)** – `gui-uv.sh` offers to install it for you on first run.
- **Python** – not needed. `uv` downloads Python 3.11 by itself.

## Install and start

```bash
git clone --recursive https://github.com/bmaltais/kohya_ss.git
cd kohya_ss
./gui-uv.sh
```

On first run `uv` installs `torch 2.14.1` and `torchvision 0.29.1` from PyPI (they must be a matching pair) and everything else from `uv.lock`. See the [Linux guide](uv_linux.md#available-cli-options) for the command line options. Use `--headless` when you run it over SSH.

## Upgrade

```bash
git pull
git submodule update --init --recursive
./gui-uv.sh
```
