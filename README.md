# Kohya's GUI

[![GitHub stars](https://img.shields.io/github/stars/bmaltais/kohya_ss?style=social)](https://github.com/bmaltais/kohya_ss/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/bmaltais/kohya_ss?style=social)](https://github.com/bmaltais/kohya_ss/network/members)
[![License](https://img.shields.io/github/license/bmaltais/kohya_ss)](LICENSE.md)
[![GitHub issues](https://img.shields.io/github/issues/bmaltais/kohya_ss)](https://github.com/bmaltais/kohya_ss/issues)
[![Greptile: The War on Bugs](https://www.greptile.com/badge.svg)](https://www.greptile.com/?utm_source=oss_badge&utm_medium=readme&utm_campaign=greptile_for_open_source)

This is a GUI and CLI for training diffusion models.

This project provides a user-friendly Gradio-based Graphical User Interface (GUI) for [Kohya's Stable Diffusion training scripts](https://github.com/kohya-ss/sd-scripts). 
Stable Diffusion training empowers users to customize image generation models by fine-tuning existing models, creating unique artistic styles, 
and training specialized models like LoRA (Low-Rank Adaptation).

Key features of this GUI include:
*   Easy-to-use interface for setting a wide range of training parameters.
*   Automatic generation of the command-line interface (CLI) commands required to run the training scripts.
*   Support for LoRA, LoHa, LoKr, Dreambooth, fine-tuning, and Textual Inversion training.
*   Support for a wide range of base models: Stable Diffusion 1.5/2.x, SDXL, SD3, Flux.1, Lumina Image 2.0, Anima, HunyuanImage-2.1, and MOSS-Image (LoRA).
*   LECO (concept erasure/editing) training.

Windows and Linux (NVIDIA CUDA, AMD ROCm, Intel Arc) are supported, as is Linux ARM64 with an NVIDIA GPU (DGX Spark). macOS on Apple Silicon is available too, but compatibility may vary. Everything installs and runs through [`uv`](https://astral.sh/uv).

## Table of Contents

- [Installation Options](#installation-options)
  - [Local Installation Overview](#local-installation-overview)
  - [GPU requirements](#gpu-requirements)
  - [Cloud Installation Overview](#cloud-installation-overview)
    - [Colab](#-colab)
    - [Runpod, Novita, Docker](#runpod-novita-docker)
  - [Offline / air-gapped GUI shell](#offline--air-gapped-gui-shell)
- [Custom Path Defaults](#custom-path-defaults-with-configtoml)
- [Server Options](#server-options)
  - [`allowed_paths`](#allowed_paths)
  - [Remote / SSH: use `--headless`](#remote--ssh-use---headless)
  - [Security: set a username and password](#security-set-a-username-and-password)
- [LoRA](#lora)
  - [Sample image generation during training](#sample-image-generation-during-training)
  - [Troubleshooting](#troubleshooting)
  - [Page File Limit](#page-file-limit)
  - [No module called tkinter](#no-module-called-tkinter)
- [SDXL training](#sdxl-training)
- [Masked loss](#masked-loss)
- [Guides](#guides)
  - [Using Accelerate Lora Tab to Select GPU ID](#using-accelerate-lora-tab-to-select-gpu-id)
    - [Starting Accelerate in GUI](#starting-accelerate-in-gui)
    - [Running Multiple Instances (linux)](#running-multiple-instances-linux)
    - [Monitoring Processes](#monitoring-processes)
- [Interesting Forks](#interesting-forks)
- [Contributing](#contributing)
- [License](#license)
- [Change History](#change-history)
  - [Upcoming release (dev)](#upcoming-release-dev)
  - [v28.2.2](#v2822)
  - [v28.2.1](#v2821)
  - [v28.2.0](#v2820)
  - [v28.1.0](#v2810)
  - [v28.0.0](#v2800)
  - [v27.1.0](#v2710)
  - [v27.0.0](#v2700)
  - [v26.0.0](#v2600)


## Installation Options

You can run `kohya_ss` either **locally on your machine** or via **cloud-based solutions** like Colab or Runpod.

- If you have a GPU-equipped PC and want full control: install it locally with `uv`.
- If your system doesn’t meet requirements or you prefer a browser-based setup: use Colab or a paid GPU provider like Runpod or Novita.
- If you are a developer or DevOps user, Docker is also supported.

---

### Local Installation Overview

`kohya_ss` installs and runs with [`uv`](https://astral.sh/uv). You need [Git](https://git-scm.com/downloads) and a supported GPU. You do not need to install Python or PyTorch: `uv` downloads Python 3.11 and the right PyTorch build. The launch script offers to install `uv` on the first run.

Clone the repository with its submodule, then start the GUI.

Windows:

```cmd
git clone --recursive https://github.com/bmaltais/kohya_ss.git
cd kohya_ss
gui-uv.bat
```

Linux and macOS:

```bash
git clone --recursive https://github.com/bmaltais/kohya_ss.git
cd kohya_ss
./gui-uv.sh
```

The first run creates `.venv` and installs everything from `uv.lock`. Later runs update it automatically. To upgrade, run `git pull`, then `git submodule update --init --recursive`, then the launch script again.

Pick the launch command for your hardware:

| Platform                          | Launch command           | Instructions                                                                         |
|-----------------------------------|--------------------------|--------------------------------------------------------------------------------------|
| Windows (NVIDIA)                  | `gui-uv.bat`             | [uv_windows.md](./docs/Installation/uv_windows.md)                                   |
| Linux x86_64 (NVIDIA)             | `./gui-uv.sh`            | [uv_linux.md](./docs/Installation/uv_linux.md)                                       |
| Linux x86_64 (AMD ROCm)           | `./gui-uv.sh --use-rocm` | [uv_linux.md](./docs/Installation/uv_linux.md#amd-rocm-and-intel-arc)                |
| Linux x86_64 (Intel Arc)          | `./gui-uv.sh --use-ipex` | [uv_linux.md](./docs/Installation/uv_linux.md#amd-rocm-and-intel-arc)                |
| Linux aarch64 (NVIDIA, DGX Spark) | `./gui-uv.sh`            | [uv_linux.md](./docs/Installation/uv_linux.md#linux-arm64-nvidia-dgx-spark--gb10)    |
| macOS (Apple Silicon)             | `./gui-uv.sh`            | [uv_macos.md](./docs/Installation/uv_macos.md)                                       |

Pass `--use-rocm` or `--use-ipex` on every launch. Intel Macs and Linux ARM64 without an NVIDIA GPU are not supported.

### GPU requirements

| GPU                                   | Requirement                                                                                                            | PyTorch          |
|---------------------------------------|------------------------------------------------------------------------------------------------------------------------|------------------|
| NVIDIA (Windows, Linux x86_64, ARM64) | Driver R570 or newer (CUDA 12.8) and a Turing generation GPU or newer: RTX 20xx, GTX 16xx and later, Blackwell included | 2.11.0, cu128    |
| AMD (Linux x86_64)                    | ROCm 7.2 installed on the host                                                                                         | 2.14.1, ROCm 7.2 |
| Intel Arc (Linux x86_64)              | Intel GPU drivers and the oneAPI runtime                                                                               | 2.14.1, XPU      |
| Apple Silicon                         | An M-series Mac (MPS backend). NVIDIA-only features, such as 8-bit optimizers and `xformers`, are not available         | 2.14.1           |

Volta (Tesla V100, Titan V) and Pascal (GTX 10xx) GPUs are not supported. On Linux ARM64 there is no `xformers`, so training uses PyTorch's built-in attention.

### Cloud Installation Overview

#### 🦒 Colab

For browser-based training without local setup, use this Colab notebook:  
<https://github.com/camenduru/kohya_ss-colab>

- No installation required
- Free to use (GPU availability may vary)
- Maintained by **camenduru**, not the original author, so it may lag behind this release
- The free T4 GPU is a Turing card, which meets the [GPU requirements](#gpu-requirements)

| Colab                                                                                                                                                                          | Info               |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------ |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/camenduru/kohya_ss-colab/blob/main/kohya_ss_colab.ipynb) | kohya_ss_gui_colab |

> 💡 If you encounter issues, please report them on camenduru’s repo.

**Special thanks**  
I would like to express my gratitude to camenduru for their valuable contribution.

#### Runpod, Novita, Docker

These options are for users running training on hosted GPU infrastructure or containers.

- **[Runpod setup](docs/installation_runpod.md)** – Ready-made GPU background training via templates. Pick a pod with an NVIDIA driver R570 or newer.
- **[Novita setup](docs/installation_novita.md)** – Similar to Runpod, but integrated into the Novita UI.
- **[Docker setup](docs/installation_docker.md)** – For developers/sysadmins using containerized environments. NVIDIA GPUs only, with a driver R570 or newer.

### Offline / air-gapped GUI shell

After a normal install, the **local Gradio UI shell** is intended to run without the browser (or server process) fetching third-party CDN hosts for core assets:

| Layer | Offline after install? | Notes |
|-------|------------------------|--------|
| GUI shell (HTML/JS/CSS, theme fonts, About tab) | Yes | No Google Fonts, cdnjs iframe-resizer, About remote badges, or Gradio analytics by default |
| Install (PyPI / torch wheels / `uv` sync) | No | One-time network (or a pre-populated cache / mirror) is still required |
| Captioning / HF models / W&B / HF upload | Feature-dependent | Needs local model caches or intentional network; for hard offline training set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` |

The public GitHub `README.md` may still use marketing badges; the **in-app About → README** view strips remote images so the browser does not load them.


## Custom Path Defaults with `config.toml`

`config.toml` holds your own default values. The GUI reads it at start and fills in the fields, so you do not have to pick the same folders each time.

1. Copy `config example.toml` in the `kohya_ss` folder and name the copy `config.toml`.
2. Open it in a text editor and change the values you want. Delete the lines you do not need: those fields keep the GUI's own default.
3. Restart the GUI.

Values belong to a section, such as `[folders]`. `config example.toml` lists the sections and keys. For example:

```toml
[model]
models_dir = "C:/ai/models"
train_data_dir = "C:/ai/datasets/my_lora/img"

[folders]
output_dir = "C:/ai/outputs"
reg_data_dir = "C:/ai/datasets/regularization"
logging_dir = "C:/ai/outputs/logs"

[basic]
learning_rate = 0.0001
```

Use forward slashes (`/`) in paths, on Windows too. A path is either absolute or relative to the `kohya_ss` folder.

**Using a Custom Config File Path:**

If you prefer to name your configuration file differently or store it in another location, you can specify its path using the `--config` command-line argument when launching the GUI:

*   On Windows: `gui-uv.bat --config D:/my_configs/kohya_settings.toml`
*   On Linux/macOS: `./gui-uv.sh --config /home/user/my_configs/kohya_settings.toml`

## Server Options

The `config.toml` file can also be used to configure the Gradio server.

### `allowed_paths`

The `allowed_paths` option allows you to specify a list of directories that the application can access. This is useful if you want to store your models, datasets, or other files on an external drive or in a location outside of the application's root directory.

**Example:**

```toml
[server]
allowed_paths = ["/mnt/external_drive/models", "/home/user/datasets"]
```

### Remote / SSH: use `--headless`

When you run the GUI on a remote machine (SSH, Runpod, Docker, cloud GPU) and open it in a browser, **start with `--headless`**.

Without it, native OS dialogs (easygui overwrite confirmation, local file pickers) run on the **server** process. Over SSH there is usually no interactive display, so those prompts can **block training indefinitely**.

`--headless` does two things that matter for remote use:

* Hides local file/folder picker buttons in the Gradio UI (type paths instead).
* Skips the easygui “overwrite existing model?” prompt and overwrites if the output name already exists.

Examples:

```bash
# Linux / macOS
./gui-uv.sh --listen 0.0.0.0 --server_port 7860 --headless

# Windows
gui-uv.bat --listen 0.0.0.0 --server_port 7860 --headless
```

If you start without `--headless` over SSH or without a display, the process logs a warning recommending `--headless`. There is no separate `--skip_overwrite` flag; use `--headless` for that behavior on train start.

### Security: set a username and password

> [!WARNING]
> `--listen` with a non-local address (such as `0.0.0.0`) or `--share` makes the GUI reachable from other machines. Without `--username` and `--password`, anyone who can reach it can run training and read or write files as the user that runs the GUI. The GUI logs a warning at startup when you do this.

Always set both options when you expose the GUI:

```bash
# Linux / macOS
./gui-uv.sh --listen 0.0.0.0 --headless --username <user> --password <password>

# Windows
gui-uv.bat --listen 0.0.0.0 --headless --username <user> --password <password>
```

The Hugging Face token and the Weights & Biases key are redacted from the logs, the printed training TOML, and saved GUI configs.

## LoRA

To train a LoRA, you can currently use the `train_network.py` code. You can create a LoRA network by using the all-in-one GUI.

Once you have created the LoRA network, you can generate images using auto1111 by installing [this extension](https://github.com/kohya-ss/sd-webui-additional-networks).

For more detailed information on LoRA training options and advanced configurations, please refer to our LoRA documentation:
- [LoRA Training Guide](docs/LoRA/top_level.md)
- [LoRA Training Options](docs/LoRA/options.md)

## Sample image generation during training

A prompt file might look like this, for example:

```txt
# prompt 1
masterpiece, best quality, (1girl), in white shirts, upper body, looking at viewer, simple background --n low quality, worst quality, bad anatomy, bad composition, poor, low effort --w 768 --h 768 --d 1 --l 7.5 --s 28

# prompt 2
masterpiece, best quality, 1boy, in business suit, standing at street, looking back --n (low quality, worst quality), bad anatomy, bad composition, poor, low effort --w 576 --h 832 --d 2 --l 5.5 --s 40
```

Lines beginning with `#` are comments. You can specify options for the generated image with options like `--n` after the prompt. The following options can be used:

- `--n`: Negative prompt up to the next option.
- `--w`: Specifies the width of the generated image.
- `--h`: Specifies the height of the generated image.
- `--d`: Specifies the seed of the generated image.
- `--l`: Specifies the CFG scale of the generated image.
- `--s`: Specifies the number of steps in the generation.

The prompt weighting such as `( )` and `[ ]` is working.

## Troubleshooting

If you encounter any issues, refer to the troubleshooting steps below.

### Page File Limit

If you encounter an X error related to the page file, you may need to increase the page file size limit in Windows.

### No module called tkinter

If you encounter an error indicating that the module `tkinter` is not found, delete the `.venv` folder and run `gui-uv.sh` / `gui-uv.bat` again.

## SDXL training

For detailed guidance on SDXL training, please refer to the [official sd-scripts documentation](https://github.com/kohya-ss/sd-scripts/blob/main/docs/train_SDXL-en.md) and relevant sections in our [LoRA Training Guide](docs/LoRA/top_level.md).

## Masked loss

The masked loss is supported in each training script. To enable the masked loss, specify the `--masked_loss` option.

> [!WARNING]
> The feature is not fully tested, so there may be bugs. If you find any issues, please open an Issue.

ControlNet dataset is used to specify the mask. The mask images should be the RGB images. The pixel value 255 in R channel is treated as the mask (the loss is calculated only for the pixels with the mask), and 0 is treated as the non-mask. The pixel values 0-255 are converted to 0-1 (i.e., the pixel value 128 is treated as the half weight of the loss). See details for the dataset specification in the [LLLite documentation](./docs/train_lllite_README.md#preparing-the-dataset).

## Guides

The following are guides extracted from issues discussions

### Using Accelerate Lora Tab to Select GPU ID

#### Starting Accelerate in GUI

- Open the kohya GUI on your desired port.
- Open the `Accelerate launch` tab
- Ensure the Multi-GPU checkbox is unchecked.
- Set GPU IDs to the desired GPU (like 1).

#### Running Multiple Instances (linux)

- For tracking multiple processes, use separate kohya GUI instances on different ports (e.g., 7860, 7861).
- Start instances using `nohup ./gui-uv.sh --listen 0.0.0.0 --server_port <port> --headless > log.log 2>&1 &`.

#### Monitoring Processes

- Open each GUI in a separate browser tab.
- For terminal access, use SSH and tools like `tmux` or `screen`.

For more details, visit the [GitHub issue](https://github.com/bmaltais/kohya_ss/issues/2577).

## Interesting Forks

To finetune HunyuanDiT models or create LoRAs, visit this [fork](https://github.com/Tencent/HunyuanDiT/tree/main/kohya_ss-hydit)

## Contributing

Contributions are welcome! If you'd like to contribute to this project, please consider the following:
- For bug reports or feature requests, please open an issue on the [GitHub Issues page](https://github.com/bmaltais/kohya_ss/issues).
- If you'd like to submit code changes, open a pull request against the `dev` branch, not `master`. `master` only moves at a release. See [CONTRIBUTING.md](CONTRIBUTING.md) for the checks to run.
- For security-related concerns, please refer to our [SECURITY.md](SECURITY.md) file.

## License

This project is licensed under the Apache License 2.0. See the [LICENSE.md](LICENSE.md) file for details.

## Change History

The upcoming release and the last published release are detailed here. For the full history of published releases, see [GitHub Releases](https://github.com/bmaltais/kohya_ss/releases).

### Upcoming release (dev)

This entry collects what is on the `dev` branch. The version number is set when the release is tagged. For the full list, see the pull requests merged into [`dev`](https://github.com/bmaltais/kohya_ss/pulls?q=is%3Apr+is%3Amerged+base%3Adev).

Nothing yet.

### v28.2.2

**Fixed**
- **The GUI starts when Windows Smart App Control blocks the JPEG XL library.** It then ignores `.jxl` images and says so in the console; the image tools start without it too. We could not test on a machine with Smart App Control enabled, so please report anything else it blocks (#3723).

### v28.2.1

See the [v28.2.1 release notes](https://github.com/bmaltais/kohya_ss/releases/tag/v28.2.1).

### v28.2.0

**New**
- **MOSS-Image LoRA training.** A new LoRA architecture in the new GUI, with the guide's settings applied when you pick it (1024 px, bf16, truncated logit-normal timesteps, cached text encoder outputs, gradient checkpointing, torch attention). Its own options have controls: text encoder, ConvRot INT8 (DiT and text encoder), text encoder block swap, max token length, skipped blocks in sample negatives (#3711).
- **Native OFTv2 and BOFT LoRA types** for SD1.5, SD2 and SDXL (sd-scripts' own `networks.oft_v2` and `networks.boft`, apart from the LyCORIS ones), with block size, block count, butterfly factor, COFT, shared block, conv and include/exclude patterns (#3710).
- **Convert LoRA format** (LoRA tools): Anima and HunyuanImage LoRAs to the layout ComfyUI loads and back, and FLUX LoRAs between the ai-toolkit and sd-scripts layouts. A file the converter would damage or only partly convert is refused (#3708).
- **LoRA post-hoc EMA** (LoRA tools): merge a series of saved checkpoints into one EMA-smoothed LoRA (beta, beta2 or sigma_rel) (#3709).
- **Resize LoRA**: SVD method `qr` (exact, much faster on large LoRAs). **Merge LoRA**: Concat and Shuffle. **Merge FLUX LoRA**: merge the text encoder LoRA into the clip_l and t5xxl files (#3706).
- **Additional parameters** on the LeCo and Anima LLLite tabs, like the other training tabs (#3707).
- **Inpainting training on Textual Inversion** (SD1/2, SDXL) (#3705).

**Fixed**
- **SageAttention is refused for training.** sd-scripts supports `sageattn` for inference only; training with it raised the loss without any warning. Both GUIs now refuse a training run that selects it, also when it is typed into Additional parameters. Presets that name it still open (#3720).
- **ROCm and Intel GPUs on Linux:** `gui-uv.sh --use-rocm` and `--use-ipex` no longer swap PyTorch back to the NVIDIA build when a training starts (#3719).
- The LoRA tab's **Network args** box was ignored: what you typed never reached the training. It now adds your key=value pairs after the ones the form builds, and yours win on a repeated key. A pair without `=` is refused before launch instead of crashing the trainer after the models load (#3713).
- **HunyuanImage LoRA** defaulted to xformers attention, which crashes at batch size above 1 when captions differ in length. It now defaults to torch attention (#3712).
- The `train_inpainting` checkbox showed on DreamBooth and Finetune for SD3, FLUX.1, Anima and Lumina, where sd-scripts ignores it. It is gone there (#3705).
- Ten newer Advanced options (block swap host-to-device, ring size, pinned memory, checkpointing skip blocks, replica devices and warmup, run control, timestep cutoff and uniform ratio, show timesteps offset) have proper labels and help (#3705).

**Behind the scenes**
- CI starts the real `gui-uv.bat` on Windows for both GUIs on every pull request (#3704).

### v28.1.0

See the [v28.1.0 release notes](https://github.com/bmaltais/kohya_ss/releases/tag/v28.1.0).

### v28.0.0

See the [v28.0.0 release notes](https://github.com/bmaltais/kohya_ss/releases/tag/v28.0.0).

### v27.1.0

See the [v27.1.0 release notes](https://github.com/bmaltais/kohya_ss/releases/tag/v27.1.0).

### v27.0.0

See the [v27.0.0 release notes](https://github.com/bmaltais/kohya_ss/releases/tag/v27.0.0).

### v26.0.0

See the [v26.0.0 release notes](https://github.com/bmaltais/kohya_ss/releases/tag/v26.0.0).
