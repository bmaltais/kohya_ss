# The GUI (`kohya_gui_v2`)

`kohya_gui.py` opens this GUI. Its six training tabs (LoRA, DreamBooth,
Finetune, Textual Inversion, LeCo, Anima LLLite) live in `kohya_gui_v2/` and
are built from a registry of fields instead of six hand-written modules.

The classic GUI (v1, the tabs in `kohya_gui/`) opens with `--classic`, for
example `gui-uv.bat --classic` or `./gui-uv.sh --classic`. It stays for at least
one release after the switch. Both read `config.toml`, and this GUI opens the
`.json` files the classic one saved. The classic GUI cannot open the `.toml`
files this one saves.

## Using it

1. Pick the tab for what you train, then the **Architecture** (SD 1.5, SDXL, Flux and so on). Only the settings that architecture uses are shown.
2. Fill in **Essentials**, the open section: model, images, output folder and the few settings you usually change. The other sections are closed and hold working defaults.
3. Looking for a setting? Type part of its name in **Filter parameters**. Esc brings the page back.
4. **Open** in the Configuration File section loads a saved `.toml`, or a `.json` from the classic GUI. After opening a `.json`, **Save** writes a `.toml` next to it.
5. **Print training command** shows what would run. **Start training** runs it.

## Train several configurations one after another

To leave several trainings to run overnight, queue them from the tabs and start the queue once:

1. Fill in a training tab and press **Add to queue** (next to Start training). The run is frozen as it is now: editing the form afterwards does not change it. The dataset files are read when the run starts, not when it is added.
2. Repeat on this or any other tab. A run is refused when a waiting or running one already saves the same **Output name** in the same folder, because the second would overwrite the first's models: change the output name.
3. Open the **Queue** tab and press **Start queue**. The runs go in the order they were added, including runs added while it works, and no browser has to stay open. When nothing is left the queue turns itself off: a run added the next day waits for **Start queue**.
4. **Pause after this run** lets the current run finish and holds the next. **Stop current run** kills it (marked Stopped) and pauses the queue. **Remove** drops a waiting run, **Clear finished** empties the finished ones from the list.

A run that fails (a non-zero exit code, or a command that cannot start) is marked Failed with its exit code, the last lines of its log go to the console and `setup.log`, and the queue goes on with the next run. While a queued run is running, **Start training** on a tab warns and starts nothing; the queue waits for a training started with Start training to end.

Each run writes its own settings file (`config_<type>_v2-<time>.toml`) in the output folder when it starts, and its sample prompts in a file of the same name ending in `.txt` in the `sample` folder: edit that one to change the prompts while it trains. As with **Start training**, the settings file holds the Hugging Face and Weights & Biases keys typed in the form, so keep it private.

The queue itself is never saved: closing the GUI loses the runs that are waiting. Use **Save config** for settings you want to keep.

## Train the same images at several sizes

To train the same images at 1024, 768 and 512, set **Resolution** to the biggest and type the others in **Extra resolutions** (Basic section, next to the bucket settings): `768, 512`. Separate sizes with commas; write `768x1024` (width x height) for a size that is not square. Leave it empty to train at one size, as before. LoRA, DreamBooth, Finetune, Textual Inversion and Anima LLLite have it.

- When the run starts, the GUI writes a dataset config next to the run's settings file (`config_<type>_v2-<time>_dataset.toml`, one block per size, over the same image folders) and the run reads it. The folders are read when the run starts, so a queued run sees the images as they are then. Batch size, buckets, captions, flip and the other settings are the form's, the same for every size.
- One epoch goes through the images once per size, so it has that many times more steps (three sizes, three times the steps). With a fixed number of steps, the steps are shared between the sizes.
- A small image is not blown up for a big size: each size skips the images that are no bigger than the next smaller size (an image of 768x768 or less only trains at 768 and below). The same goes for regularisation images. If **Skip image resolution** (Advanced) is bigger than that, it applies instead.
- The biggest size decides the VRAM the run needs. **Max bucket resolution** must be at least the biggest size.
- **Extra resolutions** and **Dataset config file** (or Dataset class) exclude each other: the run is refused until you clear one. So is a dataset argument such as `--train_data_dir` or `--resolution` in Additional parameters: set it in the form. A hand-written dataset config is still the way for anything else, for example a different batch size for each resolution.

## Make sample images from a trained LoRA

To see what a LoRA draws after the training, without training again, open **Make sample images** on the LoRA tab (right after Samples). It makes the same images "Sample image generation during training" makes, for every architecture, with the model, precision, block swap and the other settings of the form.

1. Fill in the form as you did for the training: at least the model and the **Output directory**. The image folder and the resolution are not needed.
2. Write the **Sample prompts** and pick the **Sample sampler** in the Samples section. They are the ones this uses.
3. Leave **LoRA file** blank to use the LoRA this form saves (**Output directory**, **Output name**, **Save model as**), or pick another file. The file's own network type is used, so a LoRA trained with other network settings than the form's still loads.
4. Press **Make sample images**. The new images appear in the gallery and are saved in the `sample` folder of the Output directory. **Stop** ends the run and keeps the images made so far.

It runs on the GPU, so it is refused while a training or a queued run is going. While it runs, Start training is refused and the queue waits. A LoRA trained for another architecture is refused with a message in the console: it would only draw what the model draws without it. If the LoRA has text encoder weights and the form caches text encoder outputs, that cache is turned off for the run, which needs more memory. Nothing in this section is saved in the config.

The rest of this page is for people who work on the code.

## Aids and tools from v1

v2 calls v1's own widgets for these, so they behave as in v1 (`kohya_gui_v2/aids.py` holds the table of which tab has which):

- **Utilities, LoRA tools and Guides** are top-level tabs (v1 nests the LoRA tools inside Utilities). `utilities_tab` takes the folder fields of the DreamBooth tab, as in v1.
- **Dataset Preparation** (the folder builder and dataset balancing) is a closed accordion right after Essentials on LoRA, DreamBooth and Textual Inversion. "Copy info to respective fields" fills the tab's train data, regularisation, output and logging directory fields.
- **Finetune Dataset Preparation** is a closed accordion after Essentials with its own content (`kohya_gui_v2/finetune_prep.py`). v1 builds the metadata JSON hidden inside Start; v2 has a **Prepare metadata** button (and Stop). It reads the tab's Train data dir, Caption file extension and Output directory, runs `finetune/merge_captions_to_metadata.py` (one `{"caption": ...}` entry per image, keyed by absolute path, which is all the Finetune dataset needs for every architecture) and puts the file in **Metadata JSON file**. The one control of its own is an optional file path (default `meta_cap.json` in the Output directory). Missing image folder, no images, images without a caption file, or an unwritable folder are named before anything runs. The script merges into an existing file, so it writes a `.part` file that replaces the real one only on success: stale entries do not survive, a failed or stopped run leaves the old file, and hand-added keys such as `tags` are not kept. Nothing here is saved in the config, like the other aids. v1's second step (`prepare_buckets_latents.py`) is not run, see the table below.
- **Presets** (LoRA and Finetune, as in v1) lists `presets/<tab>/*.json` and `user_presets/`. Picking one loads it through the same legacy import as Open on a `.json` file, so unknown keys warn the same way, and the Architecture follows the preset.
- **Tensorboard** Start/Stop (LoRA, DreamBooth, Finetune, Textual Inversion) reads the Logging directory field.
- **Architecture suggestion**: a line under the toolbar when the pretrained model's file or repo name names another architecture (`kohya_gui_v2/arch_suggestion.py`, one rule table). It never changes the dropdown.
- **LR warmup**: `lr_warmup_steps` takes a whole number of steps or a fraction of the training steps (sd-scripts reads a float as a ratio), so v1's separate warmup percent has no field in v2. A v1 `.json` that sets it still imports as before.

## config.toml

v2 reads the same `config.toml` as v1 (copy `config example.toml`, see the
README), with the same `[section]` keys: `[folders] output_dir`, `[basic]
learning_rate`, `[model] train_data_dir`, `[accelerate_launch]`, `[samples]`,
`[huggingface]`, `[metadata]`, `[advanced]` and the per-architecture sections
(`[sdxl]`, `[sd3]`, `[flux1]`, `[anima]`, `[lumina]`, `[hunyuan_image]`; Anima
LLLite and LeCo have their own). A key the file leaves out keeps the form's
ready-to-train value. The code is `kohya_gui_v2/config_defaults.py`, which
reuses the importer of v1's JSON presets (`legacy_import.py`).

- Values are v2's: `lr_warmup` (a percent) becomes `lr_warmup_steps` (a fraction
  of the steps), `epoch` becomes `max_train_epochs`, `xformers = "sdpa"` ticks
  SDPA and unticks xformers.
- A per-architecture section fills the form when that architecture is picked
  (the default one at start). A value you changed is kept on a switch.
- A key that does not fit its field (a wrong type, a choice the dropdown lacks)
  is logged once by name, and the field keeps its default.
- Each tab reads only the keys its v1 tab reads: `[basic] max_train_steps` does
  not change LeCo, whose steps are in `[training]`.
- Save and Open compare with the field's own default, never with config.toml,
  so a saved file reopens the same whatever config.toml says.
- Not carried over: keys v1 only uses to list folders (`output_dir`,
  `logging_dir`, `reg_data_dir`, `train_data_dir`, `config_dir`,
  `advanced.log_tracker_config_dir`), `advanced.noise_offset_type`,
  `huggingface.resume_from_huggingface`, `model.sdxl`, Finetune's
  `folders.reg_data_dir`, and the keys of a v1 setting v2's tab has no field for.
  The full table, with each reason, is `NOT_CARRIED` in `config_defaults.py`; a test
  fails when v1 reads a key that is neither carried nor in it.

## Additional parameters

Every tab has an **Additional parameters** box (Advanced section), for
sd-scripts options the form has no field for: rare flags stay there instead of
getting a field. v1 has it on LoRA, DreamBooth, Finetune and Textual Inversion;
v2 adds it to LeCo and Anima LLLite.

- The arguments go at the end of the trainer command, after `--config_file`, so
  they win over the TOML as in v1. They are never in the run TOML.
- Save and Open keep the text; so do v1 `.json` files, presets and
  `advanced.additional_parameters` in config.toml.
- Text is split on spaces; a quote (`"` or `'`) keeps what it holds as one
  argument (`--x "a b"`), and a backslash stays as typed (`C:\my dir`). The same
  parser (`kohya_gui/extra_args.py`) splits Extra accelerate launch arguments, in
  v1 and v2. An unclosed quote shows a message and starts no run.
- A secret flag typed there (`--wandb_api_key`, `--huggingface_token`, ...) is
  hidden in the printed command, the logs and `logs/print_command.txt`, and Save
  leaves it out (v1's Save too).

## Regenerating the field specs

`kohya_gui_v2/tabs/*_fields_generated.py` is generated, not hand-edited. The
generators (`scripts/gen_<tab>_fields.py`, run from the repo root with
`uv run python scripts/gen_lora_fields.py`, then `uv run black` on the output)
read the sd-scripts parsers plus `kohya_gui_v2/reference/gap-analysis-<tab>.md`
(which fields each architecture takes, and why some are left out).
`arch-matrix-<tab>.md` in the same folder documents how each v1 field maps to
a TOML key. Both follow the pinned sd-scripts (v0.13.1); after a submodule bump run
`scripts/sync_gap_reference.py` first. `tests/test_v2_*_fields.py` check the generated specs against
the live parsers and the gap analysis.

## Launching

```
uv run python kohya_gui.py --headless
```

The classic GUI (`kohya_gui/classic_ui.py`) starts through the same code
(`kohya_gui/launcher_common.py`): the same flags with the same meaning, the same
startup (offline asset patches, headless recommendation, proxy bypass for the
local startup check) and the same warning when `--listen` binds a non-local
address or `--share` is used without `--username` and `--password`.
All six training tabs render, plus v1's own
Settings and About tabs.

Secrets (Hugging Face token, W&B key) go through `kohya_gui/redaction.py`
here too: Save never writes them, and the printed command, the printed TOML
and `logs/print_command.txt` show `<redacted>`. The run TOML the trainer reads
keeps the real values. Before a run, the output directory must be writable
(`require_writable_directory`) and the logging directory is created if needed.

## Architecture visibility and the filter

Each tab opens with the fields of its default architecture only; switching the
Architecture dropdown (or Open) shows and hides fields, sections and rows, and
the LoRA type dropdown offers only the types that architecture can train.
`kohya_gui_v2/visibility.py` holds the rules. `v2` and `v_parameterization` are
scoped to the architectures sd-scripts reads them for in each tab's
`*_fields.py` (`arch_scope.py`), so regenerating `*_fields_generated.py` does
not undo it.

## What a tab shows first

Each tab opens on a one-line description and an open **Essentials** section: the
fields a person must set or usually sets, model first (the table is
`ESSENTIALS` in `kohya_gui_v2/essentials.py`, one list per tab; a field there
leaves its old section). Required task fields sit in it with a line of help
shown under the label: LeCo's prompts file, Anima LLLite's conditioning data
dir. Every other section starts closed. Scheduler knobs (cycles, power, min LR
ratio, timescale, decay steps) show only for the schedulers that read them
(`scheduler_scope.py`). Flux and Lumina show one "AE path" field and the other
architectures one "VAE path" (both keys still round-trip). An architecture
dropdown with one choice (Anima LLLite) is hidden, and the Start, Stop, Print
and Save config buttons stay at the bottom of the window on a long page.

"Filter parameters" matches a setting's name, label and help as you type, shows
only those, and opens their sections. The clear button, Esc, or deleting the
text restores the page exactly as it was, open sections included. The filter
runs in the browser (`assets/js/v2_filter.js`).

Browser tests: `uv run pytest -m browser tests/browser` (see `tests/AGENTS.md`).

## OFTv2 and BOFT LoRA types

On the LoRA tab, Stable Diffusion 1, 2 and SDXL offer **OFTv2 (native)** and
**BOFT (native)**: sd-scripts' own orthogonal adapters (`networks/oft_v2.py`,
`networks/boft.py`, see `sd-scripts/docs/train_network_oft_boft.md`). They
rotate each layer's input with a learned orthogonal matrix instead of adding a
low-rank update, and they save PEFT-format weights.

- They are not the other OFT types: **LyCORIS/BOFT** and **LyCORIS/Diag-OFT**
  come from the LyCORIS package (a different weight format), and **Flux1 OFT**
  is `networks.oft_flux` for Flux only. Pick a native type for PEFT-format files
  or when you want sd-scripts' own code with no LyCORIS; pick LyCORIS for its
  presets and Train norm.
- OFTv2 is the plain block-diagonal rotation (optional COFT, one shared block).
  BOFT adds a per-output scale and, with more than one butterfly factor,
  butterfly permutations (more expressive, slower).
- **Block size** replaces Network rank (sd-scripts reads the rank as the block
  size). Network rank and alpha hide for these types and are not sent: alpha
  is ignored by both modules, and BOFT refuses a block size and a block count
  together (the block count field replaces the size). 0 keeps sd-scripts'
  default, 32 for OFTv2 and 4 for BOFT. Network dropout is the block dropout.
- Include and exclude patterns are one regex or a Python list; spaces are
  removed and double quotes become single ones (the arguments split on them).
- Make sample images rebuilds both types from the saved file.
- The classic GUI does not offer them (it is being retired); there, set
  `--network_module networks.oft_v2` (or `networks.boft`) in Additional parameters.

## MOSS-Image

On the LoRA tab, **MOSS-Image** (OpenMOSS's 5B DiT with a Qwen3.5-9B text
encoder and the FLUX.2 VAE) trains with `moss_image_train_network.py`, guide
`sd-scripts/docs/moss_image_train_network.md`. It is the only tab that has it:
sd-scripts ships no MOSS-Image trainer for full fine-tuning, DreamBooth or
Textual Inversion. The classic GUI has no such architecture and no
`config.toml` section for it.

- Essentials ask for the three files: the DiT (**Model**: the first shard of
  the official folder, or the ComfyUI file, bf16 or ConvRot INT8), the
  **Text encoder path** (the first shard of `text_encoder/`, or the ComfyUI INT8
  file) and the **VAE path** (`flux2-vae.safetensors`). The tokenizer is
  fetched from Hugging Face the first time; for an offline run, set
  **Tokenizer cache dir** (Advanced). Bucket sizes must be multiples of 16.
- Picking the architecture sets what the guide's example command sets: 1024 px,
  bf16, `truncated_logit_normal` timesteps (mean -1.09, std 0.95, shift 1.0, the
  pre-training distribution), gradient checkpointing, cached text encoder
  outputs and unet-only training. Train a text encoder LoRA only by clearing
  both of the last two: sd-scripts refuses cached outputs with it, and the
  guide recommends keeping the text encoder frozen.
- The LoRA types are **MOSS-Image** (`networks.lora_generic`, the model's
  layers are found automatically) and the native **Kohya LoHa / LoKr**. Module
  selection by pattern (`exclude_patterns`, `network_reg_dims`, the text
  embedder LoRA `train_text_embedder=True`) has no control: type the pairs
  (`exclude_patterns=... train_text_embedder=True`) in the **Network args** box
  in Network. They are added after the arguments the form builds (rank and
  module dropout, LoRA+), and a repeated key takes the last value, so yours win.
  Write `key=value` pairs separated by spaces, with no spaces inside a pair or a
  value and single quotes only (double quotes are removed); a token without `=`
  stops the run before it starts.
- Its own arguments have controls in Advanced: **ConvRot INT8** for the DiT and
  for the text encoder (the replacement for FP8; a pre-quantized file needs no
  tick), **Text encoder blocks to swap** (caching the text encoder's outputs on a
  small GPU), **MOSS-Image max token length** and **Skipped blocks in sample
  negatives**. `--convrot_int8_bwd` is rare (no measurable gain with gradient
  checkpointing) and stays in Additional parameters. FP8 base is not supported by
  the trainer, and fp16 is not recommended.
- Make sample images works for it: the saved LoRA is rebuilt with
  `networks.lora_generic`. The form's text encoder output cache turns off only
  for a LoRA that has text encoder weights.

## The TOML round-trip contract

Every v2 tab's Save button writes a **flat TOML file** whose keys equal the
sd-scripts trainer's own `--config_file` argument names. That is: **the
file the GUI saves is the exact file the trainer consumes.** There is no
separate "run config" translation step at save time the way the legacy
JSON presets require -- Open, edit, Save, and Train all operate on the same
file format sd-scripts itself reads.

- **Save** writes every non-default field value, sorted by key, to a
  `.toml` file.
- **Open** accepts either a flat or sectioned TOML (or a legacy `.json`
  preset -- see below), filling every field from the file with a fallback
  to that field's default for anything absent.
- **Train** builds a filtered "run config" from the current widget values
  (drops falsy/default values, applies the field's own derivation logic --
  e.g. resolving `max_train_steps` from the dataset folder when left at
  `0`) and writes it to `<output_dir>/config_<type>_v2-<timestamp>.toml`,
  which is what's actually passed to `accelerate launch ... --config_file`.

## Legacy JSON import

The six existing `kohya_gui/*_gui.py` tabs persist presets as JSON in
their own GUI-parameter space (not the trainer's TOML key space -- e.g. the
widget is named `optimizer`, but the trainer's TOML key is
`optimizer_type`). Every v2 tab's Open dialog accepts these legacy `.json`
files directly, alongside `.toml`:

- Opening a `.json` preset from a v2 tab imports it through
  `kohya_gui_v2/legacy_import.py`, which maps GUI-parameter names onto the
  correct TOML-key FieldSpec names for that tab's training type and
  resolves the correct architecture (SDXL/SD3/FLUX.1/etc.) from the
  preset's own checkbox values -- the same detection logic validated by the
  Move 7 equivalence harnesses (`tests/test_v2_equivalence_*.py`).
- Any key in the JSON that the importer doesn't recognize (an older GUI
  version's field, a hand-edited file, or a genuine gap in the field
  registry) is **not** silently dropped -- it's surfaced as a GUI warning
  ("Ignored legacy keys not recognized by v2: ...") so the user knows their
  preset wasn't imported byte-perfect.
- Saving after opening a `.json` always writes the `.toml` next to it -- v2 never writes
  JSON. The original `.json` preset is untouched, and an existing `.toml` of that
  name is not replaced unless its path is typed.

`tools/convert_presets_to_toml.py` batch-converts every file under
`presets/**/*.json` to a sibling `.toml`, using the exact same
`legacy_import.import_json()` + `config_io.save_config()` code path the
Open dialog uses (there is deliberately no separate mapping table in the
converter). Run `uv run python tools/convert_presets_to_toml.py --dry-run`
to preview what would be converted, or without `--dry-run` to write the
`.toml` files. The original `.json` presets are never deleted.

## Where v2 differs from v1 on purpose

The classic GUI (v1, `kohya_gui/`) has since fixed most of the defects the first equivalence
runs found (LeCo `prompts_file` on the command line, the LoRA `lr_warmup_steps`
formula, dead keys such as DreamBooth `split_mode` and Textual Inversion
`epoch`), and v2 carries v1's later trainer fixes (`max_token_length` 75 and
`dynamo_backend` "no" left out of the TOML, Anima Finetune `attn_mode`, no
LyCORIS/iA3, Chroma, `rank_dropout`/`module_dropout` for the native modern
LoRA types, the image-folder check). `tests/test_v2_v1_parity.py` pins them and
`tests/test_v2_equivalence_*.py` diffs v1 and v2 over the presets. What is left
is where v1 is wrong, or where v2 is stricter, and each row is allowed in the
harness only for that reason:

| Training type | Key(s) | v1 behavior | v2 behavior | Evidence |
|---|---|---|---|---|
| Anima LLLite | `attn_mode` | Drops the default `"torch"`. `anima_train_control_net_lllite.py` passes `args.attn_mode` (default `None`) straight to the model loader, so a default run fails with "Unsupported attention mode: None" (the Finetune bug GH #3590, fixed in v1 for Finetune only). | Always emits `attn_mode`; a blank widget means `"torch"`. | `sd-scripts/anima_train_control_net_lllite.py` (`load_anima_model`), `sd-scripts/library/attention.py`; `V2_FIXES_OLD_GUI_BUG` in `tests/test_v2_equivalence_anima_lllite.py`. |
| LoRA (Flux) | `guidance_scale` | The run-config filter drops a `0.0` (`0.0 in [False]`), except for Chroma, so a Flux run asking for 0 trains at sd-scripts' 3.5. | `keep_if_falsy`: a `0.0` reaches the trainer for every Flux run. | `kohya_gui/lora_gui.py` Chroma comment; `KEEP_IF_FALSY` in `scripts/gen_fields_common.py`. |
| Finetune | Metadata preparation (`prepare_buckets_latents.py`, v1 "Generate image buckets metadata" and "Use latent files") | Runs it at Start after the caption step, ignoring both exit codes, and trains from `meta_lat.json`. | Not run: the Dataset Preparation button builds the caption JSON only. In the pinned sd-scripts the script loads the VAE and encodes every image, but the call that would write the latents (`save_latents_to_disk` in `library/caching.py`) is commented out, so no `.npz` appears and its only change to the JSON is a `train_resolution` key nothing reads. The trainers cache latents themselves (`cache_latents`, `cache_latents_to_disk`). | `sd-scripts/finetune/prepare_buckets_latents.py`, `sd-scripts/library/caching.py` (`cache_batch_latents`), `sd-scripts/library/finetuning_dataset.py`; `tests/test_v2_finetune_prep.py`. |
| All | `max_data_loader_n_workers` | Writes `int(...)` always (a blank widget counts as `0` in DreamBooth, Finetune and Textual Inversion). | `keep_if_falsy`: a `0` is written, as in v1; a cleared widget (`""` or `None`) is left out, so sd-scripts' default applies. | `tests/test_v2_v1_parity.py`. |
| DreamBooth | `prior_loss_weight`, `stop_text_encoder_training`, `no_token_padding`, `learning_rate_te` (SDXL/SD3/FLUX.1 only) | Writes these for every family, but SDXL/SD3/FLUX.1 reuse Finetune's entry scripts (`sdxl_train.py`/`sd3_train.py`/`flux_train.py`), which declare none of them. | The specs are scoped to `sd15`/`sd2` (checked against each `setup_parser()`). | `kohya_gui_v2/reference/gap-analysis-dreambooth.md`; `KNOWN_DEFECT_OLD_GUI_ONLY` in `tests/test_v2_equivalence_dreambooth.py`. |

The Textual Inversion `stop_text_encoder_training_pct` widget is `gui_only` in
v2: kept when you save and open a config, never written to the run TOML (v1
does not forward it either, and neither trainer accepts it).

## `train_inpainting`

sd-scripts reads `train_inpainting` only in `train_network.py` (its default
loss step), `train_db.py`, `sdxl_train.py`, `fine_tune.py` and
`train_textual_inversion.py` (the SDXL trainer inherits it). The Flux, SD3,
HunyuanImage, Anima, Lumina and MOSS-Image trainers and `anima_train_control_net_lllite.py`
accept the flag but never use the masks, so it would only slow training. The GUI
offers the checkbox (Advanced) where it does something:

| Training type | Offered on | Not offered on (gap-analysis `exclude`) |
|---|---|---|
| LoRA | sd15, sd2, sdxl | flux1, sd3, hunyuan_image, anima, lumina, moss_image |
| DreamBooth | sd15, sd2, sdxl | sd3, flux1 |
| Finetune | base (SD1/2), sdxl | sd3, flux1, anima, lumina |
| Textual Inversion | sd_v1v2, sdxl (new in v2; v1 never offered it) | |
| Anima LLLite | none: its own inpainting is `lllite_cond_in_channels` 4 with `lllite_inpaint_masked_input` | anima_lllite |

When it is on, v2 turns `cache_latents` and `cache_latents_to_disk` off, as
sd-scripts refuses the combination. A v1 config that sets it on an architecture
that no longer shows it still opens; the setting is ignored and never reaches
the trainer.

No other gap-candidate arg, across any of the six training types, needed a
`defer` disposition -- everything else was mechanically classified
`expose`, `expose-advanced`, or `exclude`.

## Scope and status

This is a preview. Not yet built: the switchover from the existing GUI (a
maintainer decision) and a musubi-tuner backend (the `BackendSpec` seam supports
this as a future phase without touching `fields.py`/`builder.py`/`config_io.py`).
Real training through v2's printed command is checked by the opt-in GPU smoke
(`tests/smoke/`) for SD1.5, SDXL and Flux LoRA; the other tabs and architectures
are checked by the command and equivalence tests only.
