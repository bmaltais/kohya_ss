### Fluence

[Fluence](https://console.fluence.ai/?utm_source=kohya_ss&utm_medium=docs&utm_campaign=kohya_ss_guide) rents on-demand GPU VMs billed per minute. This guide runs kohya_ss on a Fluence VM and opens the GUI in your local browser through an SSH tunnel.

#### Start an instance

1. Sign in to the [Fluence console](https://console.fluence.ai/?utm_source=kohya_ss&utm_medium=docs&utm_campaign=kohya_ss_guide) and add your public key under **Settings → SSH keys**.
2. Go to **GPU cloud → Marketplace**, pick a GPU and choose the **VM** workload. A 24 GB card such as the RTX 4090 is enough for SD 1.5 and SDXL LoRA training.
3. Keep the default OS image (Ubuntu 24.04 with the NVIDIA driver preinstalled), select your SSH key and click **Launch**.
4. When the instance shows **Running**, copy the SSH command from the **Connection** section. It looks like `ssh -p <port> <user>@<host>`.

#### Install and start the GUI

Connect with a tunnel for port 7860, so the GUI stays private to your machine:

```shell
ssh -L 7860:localhost:7860 -p <port> <user>@<host>
```

On the instance, install `uv`, clone the repository and start the GUI:

```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

git clone --recursive https://github.com/bmaltais/kohya_ss.git
cd kohya_ss
./gui-uv.sh --listen 127.0.0.1 --server_port 7860 --headless
```

These are the steps from the [Linux uv guide](Installation/uv_linux.md); the uv route skips the large Docker image download. The first start installs PyTorch and the training dependencies, which took about 9 minutes in our test. Then open <http://localhost:7860> in your local browser.

`--headless` is required over SSH: it hides the local file pickers, so you type paths into the fields instead.

#### A first LoRA

In a second SSH session, download a base model and add your images:

```shell
cd ~/kohya_ss
curl -L -o models/v1-5-pruned-emaonly.safetensors \
  https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors
mkdir -p "dataset/images/20_sks dog"
# copy your images (and optional .txt captions) into dataset/images/20_sks dog/
```

The folder name sets the repeats and the instance prompt, as described in [image_folder_structure.md](image_folder_structure.md).

In the **LoRA** tab, type these paths and click **Start training**:

- **Pretrained model name or path**: `/home/<user>/kohya_ss/models/v1-5-pruned-emaonly.safetensors`
- **Image folder**: `/home/<user>/kohya_ss/dataset/images`
- **Output folder** (under **Folders**): `/home/<user>/kohya_ss/dataset/outputs`

On an RTX 4090, a 400-step SD 1.5 LoRA (5 images, 512px, rank 16) trained in about 2 minutes at 3.4 it/s and used under 4 GB of VRAM.

#### Copy the result and clean up

From your local machine:

```shell
scp -P <port> <user>@<host>:kohya_ss/dataset/outputs/*.safetensors .
```

The instance disk is erased when the instance ends, so copy everything you want to keep first. Then terminate it in the console under **Manage instance → Terminate**. Billing stops at termination.
