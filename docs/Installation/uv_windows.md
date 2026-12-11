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
- [CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive?target_os=Windows&target_arch=x86_64)
- **NVIDIA GPU** – Required for training; VRAM needs vary. Needs a driver R570 or newer and a Turing generation GPU or newer (RTX 20 series and later, Blackwell included)
- **(Optional) NVIDIA cuDNN** – Improves training speed and batch size
- (Optional) Visual Studio Redistributables: [vc_redist.x64.exe](https://aka.ms/vs/17/release/vc_redist.x64.exe)

## Installation Steps

1. Install [CUDA 12.8 Toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive?target_os=Windows&target_arch=x86_64)

2. Install [Git](https://git-scm.com/download/win)

3. Install [Visual Studio Redistributables](https://aka.ms/vs/17/release/vc_redist.x64.exe)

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

Once installed, you can also start the GUI with additional flags:

```cmd
.\gui-uv.bat --listen 127.0.0.1 --server_port 7860 --inbrowser --share
```

This script utilizes the `uv` managed environment and handles dependencies and updates automatically.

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
  --do_not_use_shell    Enforce not to use shell=True when running external commands
  --do_not_share        Do not share the gradio UI
  --root_path ROOT_PATH
                        `root_path` for Gradio to enable reverse proxy support. e.g. /kohya_ss
```

This script utilizes the `uv` managed environment and automatically handles dependencies and updates.

## Upgrade Instructions

1. Pull the latest changes:

```powershell
git pull
```

2. Run `gui-uv.bat` again. It will update the environment automatically.
