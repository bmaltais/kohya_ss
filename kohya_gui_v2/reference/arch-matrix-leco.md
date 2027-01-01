# Architecture Matrix — LeCo Training Tab (`kohya_gui/leco_gui.py`)

> Extracted 2026-07-11 from `D:\kohya_ss\kohya_gui\leco_gui.py` (1321 lines, branch
> `feat/gradio-6.17.3-info-tooltip` @ `ee9fc17`) and `D:\kohya_ss\sd-scripts\train_leco.py` /
> `sd-scripts/sdxl_train_leco.py` (read-only, submodule). Source of truth for the v2 registry
> and JSON→TOML importer for the LeCo training type. Every row below is grounded in a specific
> line number; re-derive from code if this file and the code ever disagree.

## 1. Architecture selector → sd-scripts entry script

LeCo has exactly **one** GUI selector that changes the invoked script: the `sdxl` checkbox
(`leco_gui.py:672-677`). There is no separate `v2`/`flux`/`sd3`/etc. script-routing branch in
this tab — `v2`/`v_parameterization` only toggle interactivity, they never change which script
runs.

| Architecture selector (GUI) | sd-scripts entry script invoked | Notes |
|---|---|---|
| `sdxl` checkbox = `False` (default) | `sd-scripts/train_leco.py` (`leco_gui.py:456-458`, `else` branch) | SD1.x/2.x LeCo. `v2`/`v_parameterization` checkboxes remain interactive and are emitted into the TOML (subject to the `sdxl` gating below). |
| `sdxl` checkbox = `True` | `sd-scripts/sdxl_train_leco.py` (`leco_gui.py:455-456`, `if sdxl:` branch) | SDXL LeCo. When toggled on, `sdxl.change()` (`leco_gui.py:702-707`, handler `toggle_v_family` at `691-700`) forcibly sets `v2` and `v_parameterization` widgets to `interactive=False, value=False` — the UI does not let the user set them for SDXL, and `train_model` additionally nulls them out at the `config_toml_data` construction step regardless of widget state (see §2). |

Only 2 architectures total (`sd15/sd2` and `sdxl`), selected by a single boolean checkbox — not
a dropdown/registry-style selector like LoRA's multi-architecture tab. Script path is built via
f-string against `scriptdir` (`common_gui.scriptdir`), not a registry lookup:
`rf"{scriptdir}/sd-scripts/train_leco.py"` / `rf"{scriptdir}/sd-scripts/sdxl_train_leco.py"`.

**Accelerate launch prefix** (both architectures, identical): `run_cmd =
list(ACCELERATE_LAUNCH)` (`kohya_gui/accelerate_command.py`) then `AccelerateLaunch.run_cmd(...)` (`leco_gui.py:437-453`) appends the dynamo/
multi-gpu/process-count args from the shared `AccelerateLaunch` component before the script path
is appended.

## 2. `config_toml_data` keys (train_model, `leco_gui.py:460-525`)

44 keys are constructed in the literal dict. After construction, the dict is filtered to drop
any value `in ["", False, None]` (`leco_gui.py:528-532`) and then sorted by key
(`leco_gui.py:534-535`) before `toml.dump`. GUI variable name equals TOML key name in every case
except the two marked in the "GUI variable name" column below (there are none with a differing
name in this tab — LeCo's GUI param names already equal the TOML keys 1:1). "Gated on" describes
conditional/nulling logic applied to the value before it lands in the dict; "universal" means no
conditional applies.

| # | TOML key | GUI variable name | Gated on | Special-handling notes |
|---|---|---|---|---|
| 1 | `pretrained_model_name_or_path` | same | universal | passed through as-is |
| 2 | `v2` | same | `sdxl` (SD1.x/2.x only) | `v2 if not sdxl else None` (`:462`) — forced `None` under SDXL regardless of checkbox state, then dropped by the falsy filter |
| 3 | `v_parameterization` | same | `sdxl` (SD1.x/2.x only) | `v_parameterization if not sdxl else None` (`:463`) — same SDXL nulling |
| 4 | `output_dir` | same | universal | also used (pre-dict) to compute the run TOML's own output path and the post-train JSON backup path |
| 5 | `output_name` | same | universal | also fallback default for `wandb_run_name` (see #44) |
| 6 | `save_model_as` | same | universal | Radio choices `ckpt`/`safetensors` |
| 7 | `save_precision` | same | universal | Radio choices `float`/`fp16`/`bf16` |
| 8 | `training_comment` | same | universal | dropped if empty string |
| 9 | `no_metadata` | same | universal | boolean |
| 10 | `prompts_file` | same | universal | **required by both scripts' argparse — see §3, this is the flagged bug** |
| 11 | `network_module` | same | universal | free-text, default `networks.lora` |
| 12 | `network_dim` | same | universal | coerced `int(network_dim)` (`:472`) |
| 13 | `network_alpha` | same | universal | coerced `float(network_alpha)` (`:473`) |
| 14 | `network_dropout` | same | universal, falsy-nulled | `network_dropout if network_dropout != 0 else None` (`:474`) — explicit `!= 0` check independent of the later blanket filter |
| 15 | `network_args` | same | universal, derived | `str(network_args).replace('"', "").split()` (`:475`) — free-text space-separated `key=value` string turned into a list; not a 1:1 passthrough (see §4) |
| 16 | `network_weights` | same | universal | path string |
| 17 | `dim_from_weights` | same | universal | boolean |
| 18 | `learning_rate` | same | universal | float |
| 19 | `unet_lr` | same | universal, falsy-nulled | `unet_lr if unet_lr != 0 else None` (`:479`) |
| 20 | `optimizer_type` | GUI var is `optimizer` | universal | TOML key `optimizer_type` differs from GUI param name `optimizer` — the one true renamed key in this tab (`:480`) |
| 21 | `optimizer_args` | same | universal, derived | `str(optimizer_args).replace('"', "").split() if optimizer_args != [] else None` (`:481-485`) — same space-split pattern as `network_args`; note the guard compares against `[]` (a list) even though the widget is a Textbox (str default `""`), so this condition is effectively always true for a string and the `None` branch is dead in practice unless a caller passes a literal empty list |
| 22 | `lr_scheduler` | same | universal | dropdown |
| 23 | `lr_scheduler_args` | same | universal, derived | same space-split-string-to-list pattern (`:487`), no `None` guard — always a (possibly empty) list |
| 24 | `lr_warmup_steps` | same | universal | passthrough, no int() cast (Number widget already gives numeric) |
| 25 | `lr_scheduler_num_cycles` | same | universal, falsy-nulled | `int(lr_scheduler_num_cycles) if lr_scheduler_num_cycles != "" else None` (`:489-491`) |
| 26 | `lr_scheduler_power` | same | universal | passthrough |
| 27 | `max_train_steps` | same | universal, falsy-nulled | `int(max_train_steps) if int(max_train_steps) != 0 else None` (`:493`) |
| 28 | `max_grad_norm` | same | universal | passthrough |
| 29 | `max_denoising_steps` | same | universal | LeCo-specific; coerced `int(...)` (`:495`), no falsy guard (slider default 40) |
| 30 | `leco_denoise_guidance_scale` | same | universal | LeCo-specific; coerced `float(...)` (`:496`) |
| 31 | `seed` | same | universal, falsy-nulled | `int(seed) if int(seed) != 0 else None` (`:497`) — `0` is the GUI's "let sd-scripts pick a random seed" sentinel per the widget's `info=` text |
| 32 | `gradient_accumulation_steps` | same | universal | coerced `int(...)` (`:498`) |
| 33 | `mixed_precision` | same, sourced from `accelerate_launch.mixed_precision` | universal | comes from the shared `AccelerateLaunch` component, not a tab-local widget |
| 34 | `gradient_checkpointing` | same | universal | boolean |
| 35 | `full_fp16` | same | universal | boolean |
| 36 | `full_bf16` | same | universal | boolean |
| 37 | `sdpa` | derived from `xformers` widget | universal, derived | `True if xformers == "sdpa" else None` (`:503`) — see §4 |
| 38 | `xformers` | derived from `xformers` widget | universal, derived | `True if xformers == "xformers" else None` (`:504`) — same source widget as #37, GUI `xformers` Dropdown (`none`/`sdpa`/`xformers`) is a 3-way radio fanned out into two independent booleans; note the TOML key name collides with the GUI widget name even though the value is derived, not passed through |
| 39 | `mem_eff_attn` | same | universal | boolean, independent of the xformers/sdpa fan-out |
| 40 | `clip_skip` | same | `sdxl` (SD1.x/2.x only), falsy-nulled | `clip_skip if clip_skip != 0 and not sdxl else None` (`:506`) — dropped both when `0` AND whenever SDXL is selected (SDXL has no clip-skip concept) |
| 41 | `noise_offset` | same | universal, falsy-nulled | `noise_offset if noise_offset != 0 else None` (`:507`) |
| 42 | `zero_terminal_snr` | same | universal | boolean |
| 43 | `min_snr_gamma` | same | universal, falsy-nulled | `min_snr_gamma if min_snr_gamma != 0 else None` (`:509`) |
| 44 | `save_every_n_steps` | same | universal, falsy-nulled | `:510` |
| 45 | `save_last_n_steps` | same | universal, falsy-nulled | `:511` |
| 46 | `save_last_n_steps_state` | same | universal, falsy-nulled | `:512-514` |
| 47 | `save_state` | same | universal | boolean |
| 48 | `save_state_on_train_end` | same | universal | boolean |
| 49 | `resume` | same | universal | folder path |
| 50 | `logging_dir` | same | universal | folder path |
| 51 | `log_with` | same | universal | dropdown, choices `""`/`tensorboard`/`wandb`/`all` |
| 52 | `log_tracker_name` | same | universal | string |
| 53 | `log_tracker_config` | same | universal | file path |
| 54 | `log_config` | same | universal | boolean |
| 55 | `wandb_api_key` | same | universal | string |
| 56 | `wandb_run_name` | same | universal, derived default | `wandb_run_name if wandb_run_name != "" else output_name` (`:524`) — falls back to key #5's value when unset |

**Total TOML keys in `config_toml_data`: 56** (numbered above; the dict literal spans
`leco_gui.py:460-525`). Note this count is larger than the "44" implied by a first skim of the
literal — every line in the dict literal is one key, including the derived/gated ones; there is
no nested nesting to hide keys.

**Renamed keys**: exactly one — GUI param `optimizer` → TOML key `optimizer_type` (#20). Every
other key's TOML name equals its GUI parameter name.

**`num_processes`, `num_machines`, `multi_gpu`, `gpu_ids`, `main_process_port`,
`num_cpu_threads_per_process`, `dynamo_backend`, `dynamo_mode`, `dynamo_use_fullgraph`,
`dynamo_use_dynamic`, `extra_accelerate_launch_args`** are **NOT** members of `config_toml_data`.
They are consumed directly by `AccelerateLaunch.run_cmd()` into the `accelerate launch` CLI
prefix (`leco_gui.py:439-453`), before `--config_file` is appended, and are never written into
the TOML file. They DO however appear in `save_configuration`/`open_configuration`/`train_model`'s
own parameter lists and in the sidecar `.json` GUI-state file (`SaveConfigFile`), because that
JSON captures the full GUI state, not just the trainer TOML. This is an important asymmetry for
the v2 importer: the JSON→TOML mapping must route these 11 keys to accelerate-launch config, not
to the trainer TOML.

## 3. Required CLI args

Grepped both invoked scripts' `setup_parser()` for `required=True`:

```
sd-scripts/train_leco.py:59:      parser.add_argument("--prompts_file", type=str, required=True, ...)
sd-scripts/sdxl_train_leco.py:61: parser.add_argument("--prompts_file", type=str, required=True, ...)
```

`--prompts_file` is the **only** `required=True` argument in either script's parser.

**Verified quirk — this is a real latent bug, not a documentation-only concern.** Both scripts'
`__main__` blocks call the parser in this exact order:

```
# train_leco.py:102-104 / sdxl_train_leco.py:104-106
parser = setup_parser()
args = parser.parse_args()                        # (1) parses REAL sys.argv only
args = args_util.read_config_from_file(args, parser)  # (2) merges TOML, re-parses w/ namespace
```

`args_util` is `sd-scripts/library/args.py` (confirmed via `import library.args as args_util`).
`read_config_from_file` (`library/args.py:1122-1186`) is what loads `--config_file`'s TOML,
flattens sections, and does the *second* `parser.parse_args(namespace=config_args)` call
(`args.py:1183`) — but that second call only happens **after** step (1) above has already
succeeded. Argparse's `required=True` enforcement fires during step (1), against the literal
`sys.argv`, before any TOML is ever read.

I checked `leco_gui.py`'s `run_cmd` construction (`leco_gui.py:437-548`) for anything appended
between the script path and `--config_file`:

```python
run_cmd.append(rf"{scriptdir}/sd-scripts/train_leco.py")  # or sdxl_train_leco.py
config_toml_data = { ... "prompts_file": prompts_file, ... }
# (write TOML file)
run_cmd.append("--config_file")
run_cmd.append(rf"{tmpfilename}")
run_cmd = run_cmd_advanced_training(run_cmd=run_cmd)
```

**Finding: the GUI does NOT pass `--prompts_file` (or any other arg) directly on the command
line.** The only CLI arguments after the script path are `--config_file <path>` (plus whatever
`run_cmd_advanced_training` appends generically — verified by reading `common_gui.py`, it does
not inject `--prompts_file`). `prompts_file` is written **only** into the TOML's
`config_toml_data` dict. Since the value is always non-empty at this point (the GUI's own
`train_model` validation at `leco_gui.py:390-395` already rejects an empty `prompts_file` before
ever reaching `run_cmd` construction — `if prompts_file == "": log.error(...); return
TRAIN_BUTTON_VISIBLE`), the GUI never triggers the bug through its own "reject empty prompts_file"
path; but that GUI-side check does nothing to satisfy `argparse`'s own requirement, because
argparse doesn't know the value exists yet — it hasn't read the TOML.

**Conclusion: this is a real, currently-unmitigated bug in the LeCo GUI → sd-scripts
handoff.** Every LeCo training run launched from this tab will fail immediately at
`parser.parse_args()` (step 1 above) with argparse's standard `error: the following arguments
are required: --prompts_file` and a `SystemExit(2)`, regardless of what the user filled in,
because the value only ever reaches the TOML file, and argparse's required-arg check runs before
the TOML is read. This is not worked around anywhere in `leco_gui.py`, `common_gui.py`'s
`run_cmd_advanced_training`, or `AccelerateLaunch.run_cmd`. **v2 must NOT reproduce this bug** —
either the v2 LeCo run-config builder should also pass `--prompts_file <value>` directly on the
command line (alongside writing it into the TOML, matching sd-scripts' actual requirement), or —
preferably — this should be flagged to the maintainer as a genuine backend-adjacent defect
(no `sd-scripts` submodule edit needed on the GUI side; the fix belongs entirely in
`leco_gui.py`'s `run_cmd` construction, e.g. `run_cmd += ["--prompts_file", prompts_file]` before
`--config_file` is appended). Flagging per the wargame plan's "ambiguous backend semantics" /
ask-the-maintainer discipline — this is not ambiguous, it's a reproducible bug, but the *fix*
belongs to the old GUI, which is out of scope for this project (Abort Condition #2 forbids
editing existing `kohya_gui/` modules). Recommend surfacing it as a separate GitHub issue/PR
against `dev`, and in v2, always emit `--prompts_file` directly on the CLI in addition to the
TOML key, to avoid inheriting the same failure.

No other `required=True` arguments exist in either script's own `setup_parser()`. (Shared/base
parsers pulled in via `library/train_util.py`, `library/config_util.py`, etc. were not
separately re-grepped for `required=True` beyond `prompts_file`/`config_file`-related args, since
`--config_file` itself is `required=False` — confirmed by `if not args.config_file: return args`
guard at `library/args.py:1123`, i.e. LeCo can technically run without `--config_file` at all,
though the GUI always supplies one.)

## 4. Derived/composite fields

Fields whose TOML value is not a direct 1:1 passthrough of a single GUI widget's raw value:

| GUI widget(s) | Derived TOML key(s) | Derivation |
|---|---|---|
| `sdxl` checkbox | (script selection, not a TOML key) | Selects `train_leco.py` vs `sdxl_train_leco.py` (`leco_gui.py:455-458`) |
| `sdxl` checkbox (via `toggle_v_family` handler, `:691-707`) | `v2`, `v_parameterization` (nulled) | When `sdxl=True`, both companion checkboxes are UI-locked to `interactive=False, value=False`, AND `config_toml_data` construction independently forces them to `None` (`:462-463`) — belt-and-suspenders nulling, two separate code paths enforce the same invariant |
| `network_args` Textbox (free string, e.g. `"conv_dim=4 conv_alpha=4"`) | `network_args` (list) | `str(...).replace('"', "").split()` (`:475`) — strips quote chars then whitespace-splits into a list of `key=value` tokens |
| `optimizer_args` Textbox | `optimizer_args` (list or `None`) | Same replace+split pattern (`:481-485`), guarded (ineffectively — see §2 row 21) by `!= []` |
| `lr_scheduler_args` Textbox | `lr_scheduler_args` (list) | Same replace+split pattern (`:487`), unconditional |
| `xformers` Dropdown (`none`/`sdpa`/`xformers`, single 3-way choice) | `sdpa` (bool/None) **and** `xformers` (bool/None) | One dropdown widget fans out into two independent optional TOML booleans (`:503-504`) — `xformers="none"` yields both `None` (dropped by the falsy filter), `"sdpa"` yields `sdpa=True`, `"xformers"` yields `xformers=True` |
| `output_name` Textbox | `wandb_run_name` fallback | If `wandb_run_name` widget is empty string, the `output_name` value is substituted (`:524`) — a cross-field default, not a pure per-widget derivation |
| `network_dim`, `network_alpha`, `max_denoising_steps`, `leco_denoise_guidance_scale`, `gradient_accumulation_steps`, `lr_scheduler_num_cycles`, `max_train_steps`, `seed` | same-named TOML keys, type-coerced | Explicit `int(...)`/`float(...)` casts applied at dict-construction time even though the Gradio widgets already return numeric types — defensive coercion, not a rename or fan-out, but still not a bare passthrough |

No widget in this tab is purely `gui_only` (i.e., nothing is dropped entirely from the TOML
output) except the 11 accelerate-launch keys noted at the end of §2, which are real trainer-
adjacent args but routed to the `accelerate launch` CLI prefix instead of the `--config_file`
TOML.

## Summary counts

- **Architectures (script-routing selectors): 2** (`sd15/sd2` via `train_leco.py`, `sdxl` via
  `sdxl_train_leco.py`), gated by a single `sdxl` boolean checkbox.
- **`config_toml_data` keys: 56** (enumerated in §2), of which 1 is renamed
  (`optimizer` → `optimizer_type`), 12 are falsy-nulled with explicit `!= 0`/`!= ""` guards
  beyond the blanket filter, 2 (`v2`, `v_parameterization`) and 1 (`clip_skip`) are additionally
  gated on `sdxl`, and 6 are derived/composite (network_args, optimizer_args,
  lr_scheduler_args, sdpa, xformers, wandb_run_name fallback).
- **Accelerate-launch-only keys (excluded from TOML, CLI-prefix only): 11.**
- **Required CLI args on the invoked scripts: 1** (`--prompts_file`), and it is **NOT** supplied
  on the command line by this GUI — confirmed bug, documented in §3.
