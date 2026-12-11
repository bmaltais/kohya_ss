### Runpod

#### Manual installation

To install `kohya_ss` on a Runpod pod yourself, follow these steps:

1. Pick a pod with a recent NVIDIA driver (R570 or newer, CUDA 12.8). Any PyTorch or Ubuntu template works: `uv` installs its own Python and PyTorch.

2. SSH into the Runpod.

3. Clone the repository by running the following command:

   ```shell
   cd /workspace
   git clone --recursive https://github.com/bmaltais/kohya_ss.git
   ```

4. Run the GUI with **`--headless`** (required on Runpod/SSH so native overwrite dialogs do not block training). `gui-uv.sh` offers to install `uv` on first run:

   ```shell
   cd kohya_ss
   ./gui-uv.sh --share --headless --username <user> --password <password>
   ```

   or with this if you expose 7860 directly via the runpod configuration:

   ```shell
   ./gui-uv.sh --listen=0.0.0.0 --headless --username <user> --password <password>
   ```

   Always set `--username` and `--password` when you use `--share` or `--listen`. Without them, anyone who finds the URL can run training and read or write files on the pod.

5. Connect to the public URL displayed after the installation process is completed.

#### Pre-built Runpod template

To run from a pre-built Runpod template, you can:

1. Open the Runpod template by clicking on <https://runpod.io/gsc?template=ya6013lj5a&ref=w18gds2n>.

2. Deploy the template on the desired host.

3. Once deployed, connect to the Runpod on HTTP 3010 to access the kohya_ss GUI. You can also connect to auto1111 on HTTP 3000.
