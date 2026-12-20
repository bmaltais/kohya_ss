# Linux – Installation (uv method)

`uv` is the only supported install method. It downloads Python 3.11 and the right PyTorch build for you.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Clone the Repository](#clone-the-repository)
- [Start the GUI](#start-the-gui)
  - [AMD ROCm and Intel Arc](#amd-rocm-and-intel-arc)
  - [Linux ARM64 (NVIDIA DGX Spark / GB10)](#linux-arm64-nvidia-dgx-spark--gb10)
  - [Available CLI Options](#available-cli-options)
- [Upgrade Instructions](#upgrade-instructions)

## Prerequisites

- **Linux x86_64 or aarch64.** x86_64 supports NVIDIA, AMD and Intel Arc. aarch64 (ARM64) supports NVIDIA only; see [Linux ARM64](#linux-arm64-nvidia-dgx-spark--gb10).
- **Git** – required for cloning the repository and its submodule.
- **[uv](https://astral.sh/uv)** – `gui-uv.sh` offers to install it for you on first run.
- **Python** – not needed. `uv` downloads Python 3.11 (the version in `.python-version`) by itself.
- **NVIDIA:** a driver R570 or newer (CUDA 12.8) and a GPU of the Turing generation or newer (RTX 20 series, GTX 16 series and later, Blackwell included). Volta (Tesla V100) and Pascal (GTX 10 series) are not supported. PyTorch ships its own CUDA libraries, so the CUDA Toolkit is optional. **(Optional)** cuDNN improves training speed and batch size.
- **AMD:** ROCm 7.2 installed on the host (see [AMD's guide](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/)). `--use-rocm` installs PyTorch 2.14.1 for it.
- **Intel Arc:** the Intel GPU drivers and oneAPI runtime for your distribution.

## Clone the Repository

Clone **with submodules**:

```bash
git clone --recursive https://github.com/bmaltais/kohya_ss.git
cd kohya_ss
```

The `--recursive` flag also fetches the `sd-scripts` submodule.

## Start the GUI

```bash
./gui-uv.sh
```

On first run `uv` creates `.venv` and installs every dependency from `uv.lock`. Later runs update the environment automatically.

The GUI does not open a browser by itself. When the console says `The GUI is ready`, open the address it shows (normally <http://127.0.0.1:7860>), or start with `--inbrowser` to have the page open for you. The console stays busy while the GUI runs: keep it open, and press Ctrl+C in it to stop the GUI.

Pass the options listed below to configure the GUI:

```bash
./gui-uv.sh --listen 127.0.0.1 --server_port 7860 --inbrowser
```

If you are running on a remote/SSH or headless server, **always pass `--headless`**. Without it, native overwrite confirmation and file dialogs can block the server process with no way to answer them. See also [Remote / SSH: use `--headless`](../../README.md#remote--ssh-use---headless) in the main README.

> [!WARNING]
> `--listen` with a non-local address or `--share` makes the GUI reachable from other machines. Always add `--username` and `--password`, or anyone who can reach it can run training and read or write files as you. The GUI logs a warning when you leave them out. See [Security: set a username and password](../../README.md#security-set-a-username-and-password).

```bash
./gui-uv.sh --headless --listen 0.0.0.0 --server_port 7860 --username <user> --password <password>
```

### AMD ROCm and Intel Arc

NVIDIA is the default. For other GPUs add one flag. It selects a different `uv` dependency group, so it installs the matching PyTorch build instead of the CUDA one:

| GPU | Command | PyTorch build |
|-----|---------|---------------|
| AMD (ROCm 7.2) | `./gui-uv.sh --use-rocm` | `torch 2.14.1+rocm7.2` |
| Intel Arc (native XPU) | `./gui-uv.sh --use-ipex` | `torch 2.14.1+xpu` |

Pass the flag on every launch. Switching between GPU types makes `uv` reinstall PyTorch. These two groups do not include `xformers` or `bitsandbytes` and cannot be mixed with the CUDA one.

Without the script, the equivalent commands are `uv sync --no-default-groups --group rocm` (or `--group xpu`), then `UV_NO_SYNC=1 uv run kohya_gui.py`. `UV_NO_SYNC=1` stops the training launch from syncing back to the default (CUDA) groups.

### Linux ARM64 (NVIDIA DGX Spark / GB10)

`./gui-uv.sh` works unchanged on Linux aarch64 with an NVIDIA GPU, such as the DGX Spark (GB10) or a Grace based server. `uv` picks the aarch64 build of PyTorch (`torch 2.11.0+cu128`) from the PyTorch CUDA 12.8 index, together with `bitsandbytes` and `onnxruntime-gpu` (`1.32.0`, the first release with an aarch64 wheel; it is built for CUDA 13, which the device's driver and CUDA install provide). There is no `xformers` build for aarch64, so training uses PyTorch's built-in attention (SDPA).

- AMD ROCm (`--use-rocm`) and Intel Arc (`--use-ipex`) are x86_64 only.
- Everything else (`gui-uv.sh`, upgrade, CLI options) is the same as on x86_64.

### Available CLI Options

```text
  --help                show this help message and exit
  --config CONFIG       Path to the toml config file for interface defaults
  --debug               Debug on
  --listen LISTEN       IP to listen on for connections to Gradio
  --username USERNAME   Username for authentication
  --password PASSWORD   Password for authentication
  --server_port SERVER_PORT
                        Port to run the server listener on
  --inbrowser           Open in browser
  --share               Share the gradio UI
  --headless            Remote/SSH: hide local file pickers; skip overwrite dialog
  --language LANGUAGE   Set custom language
  --do_not_use_shell    Accepted for compatibility; has no effect (commands never use a shell)
  --do_not_share        Do not share the gradio UI
  --root_path ROOT_PATH
                        `root_path` for Gradio to enable reverse proxy support. e.g. /kohya_ss
```

`--quiet`, `--use-rocm` and `--use-ipex` are options of `gui-uv.sh` itself and are not passed to `kohya_gui.py`.

## Upgrade Instructions

1. Open a terminal in the root directory of the project.
2. Pull the latest changes:

   ```bash
   git pull
   git submodule update --init --recursive
   ```

3. Run `./gui-uv.sh`. The Python environment is updated automatically; there is no separate setup step.
