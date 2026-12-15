"""Legacy JSON preset importer (Move 8).

The six `kohya_gui/*_gui.py` tabs persist presets as JSON in GUI-parameter
space (`save_configuration`'s positional signature), not the flat TOML the
v2 registries save/load. `import_json` bridges a legacy JSON preset into a
v2 FieldRegistry's TOML-key-space values dict, using the same rename
tables and architecture-detection heuristics validated by the Move 7
equivalence harnesses (tests/test_v2_equivalence_*.py) -- this module is
the single source of truth for that mapping; the batch converter
(tools/convert_presets_to_toml.py) and every tab's Open-dialog JSON path
both route through it rather than keeping their own copies.

`detect_training_type` lets a generic caller (the batch converter) figure
out which of the six registries a JSON file belongs to from its keys alone,
using markers confirmed by direct `inspect.signature` introspection against
each `train_model()` (not guessed -- see the docstring on the function).
A per-tab Open button already knows its own training type from context, so
it should pass `training_type=` explicitly rather than relying on
detection (a mismatch there is a user error worth flagging, not silently
overriding the tab the user is in).
"""

import inspect
import json
import re
from dataclasses import dataclass, field

from .fields import FieldRegistry
from .tabs import (
    anima_lllite_derivations,
    dreambooth_derivations,
    finetune_derivations,
    leco_derivations,
    lora_derivations,
    textual_inversion_derivations,
)
from .tabs.anima_lllite_fields import ANIMA_LLLITE_REGISTRY
from .tabs.anima_lllite_fields import derive as _derive_anima_lllite
from .tabs.dreambooth_fields import DREAMBOOTH_REGISTRY
from .tabs.dreambooth_fields import derive as _derive_dreambooth
from .tabs.finetune_fields import FINETUNE_REGISTRY
from .tabs.finetune_fields import derive as _derive_finetune
from .tabs.leco_fields import LECO_REGISTRY
from .tabs.leco_fields import derive as _derive_leco
from .tabs.lora_fields import LORA_REGISTRY
from .tabs.lora_fields import derive as _derive_lora
from .tabs.textual_inversion_fields import TEXTUAL_INVERSION_REGISTRY
from .tabs.textual_inversion_fields import derive as _derive_textual_inversion

REGISTRIES = {
    "lora": LORA_REGISTRY,
    "dreambooth": DREAMBOOTH_REGISTRY,
    "finetune": FINETUNE_REGISTRY,
    "textual_inversion": TEXTUAL_INVERSION_REGISTRY,
    "leco": LECO_REGISTRY,
    "anima_lllite": ANIMA_LLLITE_REGISTRY,
}

DERIVE_FUNCS = {
    "lora": _derive_lora,
    "dreambooth": _derive_dreambooth,
    "finetune": _derive_finetune,
    "textual_inversion": _derive_textual_inversion,
    "leco": _derive_leco,
    "anima_lllite": _derive_anima_lllite,
}

# GUI param name -> v2 FieldSpec (TOML key) name, per training type. Mirrors
# the RENAME_MAP tables validated by each tests/test_v2_equivalence_*.py
# harness (Move 7) -- this module is the canonical copy going forward.
RENAME_MAPS = {
    "lora": {
        "optimizer": "optimizer_type",
        "max_resolution": "resolution",
    },
    "dreambooth": {
        "optimizer": "optimizer_type",
        "max_resolution": "resolution",
        "sd3_text_encoder_batch_size": "text_encoder_batch_size",
    },
    "finetune": {
        "optimizer": "optimizer_type",
        "max_resolution": "resolution",
        "image_folder": "train_data_dir",
        "sd3_text_encoder_batch_size": "text_encoder_batch_size",
    },
    "textual_inversion": {
        "optimizer": "optimizer_type",
        "max_resolution": "resolution",
    },
    "leco": {
        "optimizer": "optimizer_type",
    },
    "anima_lllite": {
        "optimizer": "optimizer_type",
        "anima_qwen3": "qwen3",
        "anima_vae": "vae",
        "anima_llm_adapter_path": "llm_adapter_path",
        "anima_t5_tokenizer_path": "t5_tokenizer_path",
        "anima_discrete_flow_shift": "discrete_flow_shift",
        "anima_timestep_sampling": "timestep_sampling",
        "anima_sigmoid_scale": "sigmoid_scale",
        "anima_qwen3_max_token_length": "qwen3_max_token_length",
        "anima_t5_max_token_length": "t5_max_token_length",
        "anima_attn_mode": "attn_mode",
        "anima_split_attn": "split_attn",
        "anima_vae_chunk_size": "vae_chunk_size",
        "anima_vae_disable_cache": "vae_disable_cache",
        "anima_qwen_image_vae_2d": "qwen_image_vae_2d",
        "anima_compile": "compile",
        "anima_torch_compile": "torch_compile",
        "anima_compile_backend": "compile_backend",
        "anima_compile_mode": "compile_mode",
        "anima_compile_dynamic": "compile_dynamic",
        "anima_compile_fullgraph": "compile_fullgraph",
        "anima_compile_cache_size_limit": "compile_cache_size_limit",
    },
}


# v1 names a widget that only one architecture uses `<prefix>_<name>`
# (anima_attn_mode, flux_fused_backward_pass); v2 has one `<name>` field for all.
ARCH_PARAM_PREFIXES = {
    "sdxl": ("sdxl_",),
    "sd3": ("sd3_",),
    "flux1": ("flux1_", "flux_"),
    "anima": ("anima_",),
    "lumina": ("lumina_",),
    "hunyuan_image": ("hunyuan_image_", "hunyuan_"),
}


def _arch_prefixed(cfg: dict, arch_key: str, registry: FieldRegistry) -> dict:
    """{key: field} for the architecture's own `<prefix>_<field>` parameters in
    `cfg` whose field is in `registry`."""
    names = set(registry.names())
    found = {}
    for key in cfg:
        for prefix in ARCH_PARAM_PREFIXES.get(arch_key, ()):
            if key.startswith(prefix) and key[len(prefix) :] in names:
                found[key] = key[len(prefix) :]
                break
    return found


# v1 parameters v2 holds in other fields, whatever a field of the same name is.
CONVERTED_PARAMS = frozenset({"xformers"})


def direct_field(training_type: str, arch_key: str, param: str) -> str | None:
    """The v2 field v1's `param` fills as it is (renamed, or stripped of the
    architecture's prefix); None when v2 converts it or has no field for it."""
    if param in CONVERTED_PARAMS:
        return None
    registry = REGISTRIES[training_type]
    name = RENAME_MAPS[training_type].get(param, param)
    if name in registry.names():
        return name
    return _arch_prefixed({param: None}, arch_key, registry).get(param)


def _architecture_for_lora(values: dict) -> str:
    if values.get("sdxl"):
        return "sdxl"
    if values.get("flux1_checkbox"):
        return "flux1"
    if values.get("sd3_checkbox"):
        return "sd3"
    if values.get("hunyuan_image_checkbox"):
        return "hunyuan_image"
    if values.get("anima_checkbox"):
        return "anima"
    if values.get("lumina_checkbox"):
        return "lumina"
    return "sd15"


def _architecture_for_dreambooth(values: dict) -> str:
    if values.get("sdxl"):
        return "sdxl"
    if values.get("sd3_checkbox"):
        return "sd3"
    if values.get("flux1_checkbox"):
        return "flux1"
    return "sd15"


def _architecture_for_finetune(values: dict) -> str:
    if values.get("sdxl_checkbox"):
        return "sdxl"
    if values.get("sd3_checkbox"):
        return "sd3"
    if values.get("flux1_checkbox"):
        return "flux1"
    if values.get("anima_checkbox"):
        return "anima"
    if values.get("lumina_checkbox"):
        return "lumina"
    return "base"


def _architecture_for_textual_inversion(values: dict) -> str:
    return "sdxl" if values.get("sdxl") else "sd_v1v2"


def _architecture_for_leco(values: dict) -> str:
    return "sdxl" if values.get("sdxl") else "sd15"


def _architecture_for_anima_lllite(values: dict) -> str:
    return "anima_lllite"


ARCH_DETECTORS = {
    "lora": _architecture_for_lora,
    "dreambooth": _architecture_for_dreambooth,
    "finetune": _architecture_for_finetune,
    "textual_inversion": _architecture_for_textual_inversion,
    "leco": _architecture_for_leco,
    "anima_lllite": _architecture_for_anima_lllite,
}

DERIVATION_MODULES = {
    "lora": lora_derivations,
    "dreambooth": dreambooth_derivations,
    "finetune": finetune_derivations,
    "textual_inversion": textual_inversion_derivations,
    "leco": leco_derivations,
    "anima_lllite": anima_lllite_derivations,
}

# Finetune's v1 JSON keeps the metadata folder and file names apart;
# `_compose_finetune_in_json` joins them into v2's one "Metadata JSON file".
_FINETUNE_METADATA_KEYS = frozenset(
    {
        "train_dir",
        "use_latent_files",
        "caption_metadata_filename",
        "latent_metadata_filename",
    }
)


def _compose_finetune_in_json(cfg: dict) -> dict:
    """`cfg` with `in_json` set the way v1 composes it when it trains: the
    metadata folder and the latent (use_latent_files "Yes") or the caption file
    name. Left alone when the file has its own `in_json` or no metadata folder."""
    train_dir = cfg.get("train_dir")
    if cfg.get("in_json") or not train_dir:
        return cfg
    latent = cfg.get("use_latent_files", "Yes") == "Yes"
    name = cfg.get(
        "latent_metadata_filename" if latent else "caption_metadata_filename"
    ) or ("meta_lat.json" if latent else "meta_cap.json")
    return {**cfg, "in_json": f"{train_dir}/{name}"}


_SOURCE_KEY_PATTERN = re.compile(r'values(?:\.get)?\(?\[?"([a-zA-Z0-9_]+)"')

# A handful of derivations build the source key dynamically
# (f"{arch_key}_cache_text_encoder_outputs") rather than as a string
# literal, so the regex above can't see them. Enumerated here per the
# per-arch prefixes those two derivations actually use (dreambooth_
# derivations.py / finetune_derivations.py).
_DYNAMIC_SOURCE_KEY_SUFFIXES = (
    "_cache_text_encoder_outputs",
    "_cache_text_encoder_outputs_to_disk",
)
_DYNAMIC_SOURCE_KEY_PREFIXES = ("sdxl", "sd3", "flux1", "anima", "lumina")
EXTRA_SOURCE_KEYS = {
    "dreambooth": {
        f"{prefix}{suffix}"
        for prefix in _DYNAMIC_SOURCE_KEY_PREFIXES
        for suffix in _DYNAMIC_SOURCE_KEY_SUFFIXES
    },
    "finetune": {
        f"{prefix}{suffix}"
        for prefix in _DYNAMIC_SOURCE_KEY_PREFIXES
        for suffix in _DYNAMIC_SOURCE_KEY_SUFFIXES
    }
    | _FINETUNE_METADATA_KEYS,
}


def _composite_source_keys_for(training_type: str) -> set:
    """Every raw widget name a training type's derive()/architecture
    detector reads from the `values` dict, extracted directly from source
    (via regex over `values.get("name")` / `values["name"]` call sites)
    rather than hand-maintained -- so this list can't silently drift out of
    sync with the derivation code the way a manually-copied one would.
    """
    keys = set()
    for fn in (DERIVATION_MODULES[training_type].derive, ARCH_DETECTORS[training_type]):
        keys.update(_SOURCE_KEY_PATTERN.findall(inspect.getsource(fn)))
    keys |= EXTRA_SOURCE_KEYS.get(training_type, set())
    return keys


_ARCH_KEY_PREFIXES = ("sdxl", "sd3", "flux", "flux1", "anima", "lumina")

# Derived fields computed from a differently named key.
_OTHER_SOURCES = {
    "apply_t5_attn_mask": {"model_type"},
    "cache_latents": {"train_inpainting"},
    "cache_latents_to_disk": {"train_inpainting"},
    "in_json": {"train_dir"},
    "lr_scheduler_num_cycles": {"epoch"},
    "lr_warmup_steps": {"lr_warmup"},
    "max_train_epochs": {"epoch", "max_train_steps"},
    "network_args": {
        "LoRA_type",
        "extra_network_args",
        "loraplus_lr_ratio",
        "loraplus_text_encoder_lr_ratio",
        "loraplus_unet_lr_ratio",
        "module_dropout",
        "rank_dropout",
    },
    "network_module": {"LoRA_type"},
    "network_train_text_encoder_only": {"text_encoder_lr", "unet_lr"},
    "network_train_unet_only": {"text_encoder_lr", "unet_lr"},
    "sdpa": {"xformers"},
    "train_text_encoder": {"learning_rate_te1", "learning_rate_te2"},
    "use_object_template": {"template"},
    "use_style_template": {"template"},
    "wandb_run_name": {"output_name"},
}


def derived_sources(name: str) -> set:
    """The JSON keys that give the derived field `name` its value: its own name,
    the per-architecture copies of it, and the few named differently."""
    return (
        {name}
        | {f"{prefix}_{name}" for prefix in _ARCH_KEY_PREFIXES}
        | _OTHER_SOURCES.get(name, set())
    )


def detect_training_type(cfg: dict) -> str:
    """Detect which of the six training types a legacy JSON preset belongs
    to, using keys unique to that type's `train_model()` signature
    (confirmed via direct `inspect.signature` introspection of each
    tab's `train_model`).

    Checks run most-distinctive-first: `token_string`/`init_word` only
    exist on Textual Inversion; `prompts_file` + `network_module` only
    co-occur on LeCo (LoRA never has a literal `network_module` param --
    its network module is derived from a LoRA_type dropdown); `lllite_mlp_dim`
    only exists on Anima LLLite; `use_latent_files`/`generate_caption_database`/
    `dataset_repeats` only exist on Finetune; `network_dim` narrows the
    remainder to LoRA; anything left over is DreamBooth (no single
    DreamBooth-unique key exists, so it is the fallback by elimination).
    """
    keys = set(cfg.keys())
    if "token_string" in keys and "init_word" in keys:
        return "textual_inversion"
    if "prompts_file" in keys and "network_module" in keys:
        return "leco"
    if "lllite_mlp_dim" in keys:
        return "anima_lllite"
    if keys & {"use_latent_files", "generate_caption_database", "dataset_repeats"}:
        return "finetune"
    if "network_dim" in keys:
        return "lora"
    return "dreambooth"


@dataclass
class ImportResult:
    training_type: str
    architecture: str
    values: dict
    unrecognized_keys: list = field(default_factory=list)
    # The field names the file itself gives a value (directly, renamed or
    # derived); `values` holds the field's default for every other one.
    supplied_keys: frozenset = frozenset()


def import_json(path: str, training_type: str | None = None) -> ImportResult:
    """Import a legacy JSON preset into a v2 values dict.

    `training_type`, if given, is trusted (the calling tab already knows
    which registry it owns); otherwise it is detected from the file's keys.
    Keys present in the JSON that neither the rename map nor the target
    registry recognizes are collected into `unrecognized_keys` instead of
    being silently dropped, so callers (the Open-dialog wiring) can warn
    the user.
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return import_legacy(cfg, training_type)


def import_legacy(
    cfg: dict, training_type: str | None = None, arch_key: str | None = None
) -> ImportResult:
    """`import_json` for a dict of v1 GUI parameters (what a legacy preset
    holds, or what `config_defaults` reads from config.toml). `arch_key`
    forces the architecture; by default it is detected from `cfg`."""
    if training_type is None:
        training_type = detect_training_type(cfg)

    registry: FieldRegistry = REGISTRIES[training_type]
    rename_map = RENAME_MAPS[training_type]

    arch_key = arch_key or ARCH_DETECTORS[training_type](cfg)
    prefixed = _arch_prefixed(cfg, arch_key, registry)
    # The architecture's own value wins over a plain one (another architecture's).
    renamed = {**cfg, **{field: cfg[key] for key, field in prefixed.items()}}
    for gui_name, v2_name in rename_map.items():
        if gui_name in cfg:
            renamed[v2_name] = cfg[gui_name]

    if training_type == "finetune":
        renamed = _compose_finetune_in_json(renamed)

    # xformers dropdown ("none"/"sdpa"/"xformers", or a stale plain boolean
    # from an older GUI schema) -> xformers/sdpa mutually exclusive
    # booleans. This must happen once here, against the raw JSON value,
    # not inside each training type's derive() -- derive() also runs on
    # every do_train/do_save via tab_builder.py's _build_values, using the
    # live Gradio checkbox's already-split boolean as input; re-applying
    # the string-match test to that boolean would always fail and null
    # xformers back out (2026-07-12 regression).
    if "xformers" in renamed:
        xformers_choice = renamed["xformers"]
        renamed["xformers"] = True if xformers_choice == "xformers" else None
        renamed["sdpa"] = True if xformers_choice == "sdpa" else None

    values = {}
    for spec in registry:
        raw = renamed.get(spec.name, spec.default)
        # normalize_widget_value coerces stringified numbers and clamps
        # dropdown values to choices so Gradio open→save never rejects
        # legacy presets (e.g. dynamo_backend=\"no\", max_token_length=\"75\").
        values[spec.name] = spec.normalize_widget_value(raw)

    # A saved TOML reopens on this architecture (convert_presets_to_toml).
    values["architecture"] = arch_key
    derived = DERIVE_FUNCS[training_type](renamed, arch_key)
    for key, raw in derived.items():
        try:
            values[key] = registry[key].normalize_widget_value(raw)
        except KeyError:
            values[key] = raw

    # A raw JSON key is "recognized" if it's a rename-map source name, a
    # FieldSpec's own name (both consumed directly above), or a composite
    # source widget the derive()/architecture-detector functions read (e.g.
    # `sdxl_checkbox`, `sdxl_no_half_vae`) -- anything else genuinely wasn't
    # consulted anywhere in this import (older GUI version, user-edited
    # file, or a real gap-analysis miss).
    recognized = (
        set(rename_map.keys())
        | set(prefixed)
        | {spec.name for spec in registry}
        | _composite_source_keys_for(training_type)
    )
    unrecognized = sorted(k for k in cfg if k not in recognized)

    # derive() returns every field it owns, whatever the file holds, so its
    # values cannot tell what the file gives: the keys in the file do.
    supplied = {spec.name for spec in registry if spec.name in renamed} | {
        name for name in derived if not derived_sources(name).isdisjoint(renamed)
    }

    return ImportResult(
        training_type=training_type,
        architecture=arch_key,
        values=values,
        unrecognized_keys=unrecognized,
        supplied_keys=frozenset(supplied),
    )
