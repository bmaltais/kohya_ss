# Windows – Installation (uv method)

Recommended for most Windows users.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Installation Steps](#installation-steps)
- [Clone the Repository](#clone-the-repository)
- [Start the GUI](#start-the-gui)
    - [Available CLI Options](#available-cli-options)
- [Upgrade Instructions](#upgrade-instructions)

## Prerequisites

- **Python** – not needed. `uv` downloads Python 3.11 (the version in `.python-version`) by itself.
- [Git for Windows](https://git-scm.com/download/win)
- **NVIDIA GPU** – Required for training; VRAM needs vary. Needs a driver R570 or newer (CUDA 12.8) and a Turing generation GPU or newer (RTX 20 series, GTX 16 series and later, Blackwell included). Volta (Tesla V100) and Pascal (GTX 10 series) are not supported. PyTorch ships its own CUDA libraries.
- (Optional) [CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive?target_os=Windows&target_arch=x86_64)
- (Optional) NVIDIA cuDNN – Improves training speed and batch size
- (Optional) Visual Studio Redistributables: [vc_redist.x64.exe](https://aka.ms/vs/17/release/vc_redist.x64.exe)

## Installation Steps

1. Install [Git](https://git-scm.com/download/win).

2. Install the [Visual Studio Redistributables](https://aka.ms/vs/17/release/vc_redist.x64.exe) if the GUI fails to start with a missing DLL error.

`gui-uv.bat` offers to install `uv` for you the first time you run it.


## Clone the Repository

Clone with submodules:

```powershell
git clone --recursive https://github.com/bmaltais/kohya_ss.git
cd kohya_ss
```
## Start the GUI

To launch the GUI, run:

```cmd
.\gui-uv.bat
```

If `uv` is not installed, the script will prompt you:
- Press `Y` to install `uv` automatically
- Or press `N` to cancel and install `uv` manually from [https://astral.sh/uv](https://astral.sh/uv)

The GUI does not open a browser by itself. When the console says `The GUI is ready`, open the address it shows (normally <http://127.0.0.1:7860>), or start with `--inbrowser` to have the page open for you. The console stays busy while the GUI runs: keep it open, and press Ctrl+C in it to stop the GUI.

You can also start the GUI with additional flags:

```cmd
.\gui-uv.bat --listen 127.0.0.1 --server_port 7860 --inbrowser
```

> [!WARNING]
> `--listen` with a non-local address or `--share` makes the GUI reachable from other machines. Always add `--username` and `--password`, or anyone who can reach it can run training and read or write files as you. The GUI logs a warning when you leave them out. See [Security: set a username and password](../../README.md#security-set-a-username-and-password).

`gui-uv.bat` sets `PYTHONUTF8=1` for you. It handles dependencies and updates automatically.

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

## Upgrade Instructions

1. Pull the latest changes:

```powershell
git pull
git submodule update --init --recursive
```

2. Run `gui-uv.bat` again. It will update the environment automatically.
