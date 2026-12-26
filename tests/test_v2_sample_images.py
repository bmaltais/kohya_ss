"""The LoRA tab's Make sample images section (kohya_gui_v2/sample_images.py).

The tab is built against a queue of its own and a fake sampling runner, so no
process starts: the checks, the command, the queue rules, the gallery and Stop.
"""

import threading
import time
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import gradio as gr
import pytest
import toml
from PIL import Image

from kohya_gui.accelerate_command import ACCELERATE_LAUNCH
from kohya_gui.command_runner import RunEnd
from kohya_gui_v2 import sample_images
from kohya_gui_v2.tab_builder import build_training_tab
from kohya_gui_v2.tabs.dreambooth_derivations import derive as dreambooth_derive
from kohya_gui_v2.tabs.dreambooth_fields import (
    ARCHITECTURE_CHOICES as DREAMBOOTH_ARCHITECTURES,
)
from kohya_gui_v2.tabs.dreambooth_fields import DREAMBOOTH_REGISTRY
from kohya_gui_v2.tabs.dreambooth_tab import ARCHITECTURE_SCRIPTS as DREAMBOOTH_SCRIPTS
from kohya_gui_v2.tabs.lora_derivations import derive
from kohya_gui_v2.tabs.lora_fields import ARCHITECTURE_CHOICES, LORA_REGISTRY
from kohya_gui_v2.tabs.lora_tab import ARCHITECTURE_SCRIPTS
from kohya_gui_v2.training_queue import QueueState, TrainingQueue

TOKEN = "hf_FAKE_TOKEN_for_the_sample_test"
WAIT_SECONDS = 30


class FakeSampler:
    """Stands in for the sampling process: records its command and the TOML it
    was given, writes images like the tool, ends when `release` is set."""

    def __init__(self):
        self.argv = None
        self.toml = {}
        self.toml_text = ""
        self.prompts_text = ""
        self.env = None
        self.starts = 0
        self.killed = False
        self.running = False
        self.release = threading.Event()
        self.returncode = 0
        self.write_images = ["made_000000_00.png"]
        self.sample_dir = None

    def is_running(self):
        return self.running

    def start(self, argv, **kwargs):
        self.starts += 1
        self.argv, self.env = list(argv), kwargs.get("env")
        path = argv[argv.index("--config_file") + 1]
        self.toml_text = Path(path).read_text(encoding="utf-8")
        self.toml = toml.loads(self.toml_text)
        self.prompts_text = Path(self.toml["sample_prompts"]).read_text(
            encoding="utf-8"
        )
        self.running = True
        return True

    def kill(self):
        if not self.running:
            return False
        self.killed = True
        self.release.set()
        return True

    def wait_for_end(self):
        assert self.release.wait(WAIT_SECONDS), "the test never released the sampling"
        self.running = False
        for name in self.write_images:
            Image.new("RGB", (8, 8), (10, 20, 30)).save(Path(self.sample_dir) / name)
        message = "ok" if self.returncode == 0 else "failed"
        return RunEnd(self.returncode, self.killed, "info", message)


class FakeQueueRunner:
    """A queued training: ends when `release` is set."""

    started: ClassVar[list] = []
    release = threading.Event()

    def start(self, run_cmd, **kwargs):
        FakeQueueRunner.started.append(list(run_cmd))
        return True

    def kill(self):
        return False

    def wait_for_end(self):
        assert FakeQueueRunner.release.wait(WAIT_SECONDS)
        return RunEnd(0, False, "info", "ok")


class Busy:
    """A watched executor (a tab's Start training) that is training."""

    def is_running(self):
        return True


@pytest.fixture
def tab(tmp_path, monkeypatch):
    """Everything the section needs: the form's `do_make` and `do_stop`, its
    values, the fake sampler, the queue and the output folder."""
    monkeypatch.chdir(tmp_path)
    FakeQueueRunner.started = []
    FakeQueueRunner.release = threading.Event()
    sampler = FakeSampler()
    monkeypatch.setattr(sample_images, "runner", sampler)
    queue = TrainingQueue(runner_factory=FakeQueueRunner)
    with gr.Blocks() as demo:
        arch, names, components = build_training_tab(
            registry=LORA_REGISTRY,
            derive=derive,
            training_type="lora",
            arch_choices=ARCHITECTURE_CHOICES,
            arch_scripts=ARCHITECTURE_SCRIPTS,
            headless=True,
            queue=queue,
        )

    def entry(name):
        return next(
            f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == name
        )

    out = tmp_path / "out"
    (out / "sample").mkdir(parents=True)
    (out / "one.safetensors").write_bytes(b"lora")
    sampler.sample_dir = out / "sample"
    values = dict(zip(names, (c.value for c in components)))
    values.update(
        pretrained_model_name_or_path="model.safetensors",
        output_dir=str(out),
        output_name="one",
        sample_prompts="a cat --w 64 --h 64",
        huggingface_token=TOKEN,
        wandb_api_key=TOKEN,
    )

    def make(lora="", **overrides):
        merged = {**values, **overrides}
        return entry("do_make")(lora, arch.value, *[merged[n] for n in names])

    class Tab:
        pass

    t = Tab()
    t.make, t.stop, t.sampler, t.queue, t.out, t.demo = (
        make,
        entry("do_stop"),
        sampler,
        queue,
        out,
        demo,
    )
    yield t
    sampler.release.set()
    FakeQueueRunner.release.set()
    queue.stop_current()


def toasts():
    """Patch the toasts; a context manager giving (warning, info) mocks."""
    return (patch.object(gr, "Warning"), patch.object(gr, "Info"))


def run_in_thread(function, *args, **kwargs):
    """Start `function` in a thread; (thread, result list)."""
    result = []
    thread = threading.Thread(
        target=lambda: result.append(function(*args, **kwargs)), daemon=True
    )
    thread.start()
    return thread, result


def eventually(predicate, what):
    deadline = time.monotonic() + WAIT_SECONDS
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def make_and_wait(tab, *args, **kwargs):
    """Click Make, let the sampling end, return (result, warning, info)."""
    warning_patch, info_patch = toasts()
    with warning_patch as warning, info_patch as info:
        thread, result = run_in_thread(tab.make, *args, **kwargs)
        eventually(lambda: tab.sampler.starts or not thread.is_alive(), "the start")
        tab.sampler.release.set()
        thread.join(WAIT_SECONDS)
    return (result[0] if result else None), warning, info


# --- the section ------------------------------------------------------------


def accordions(demo):
    return [b.label for b in demo.blocks.values() if isinstance(b, gr.Accordion)]


def test_the_section_follows_samples_on_the_lora_tab_only(tab):
    labels = accordions(tab.demo)
    assert labels[labels.index("Samples") + 1] == "Make sample images"
    with gr.Blocks() as other:
        build_training_tab(
            registry=DREAMBOOTH_REGISTRY,
            derive=dreambooth_derive,
            training_type="dreambooth",
            arch_choices=DREAMBOOTH_ARCHITECTURES,
            arch_scripts=DREAMBOOTH_SCRIPTS,
            headless=True,
            queue=tab.queue,
        )
    assert "Make sample images" not in accordions(other)


def test_the_section_is_closed_and_has_what_the_brief_lists(tab):
    section = next(
        b
        for b in tab.demo.blocks.values()
        if isinstance(b, gr.Accordion) and b.label == "Make sample images"
    )
    assert section.open is False
    labels = {
        getattr(b, "label", None) or getattr(b, "value", None)
        for b in tab.demo.blocks.values()
    }
    assert {"LoRA file", "Make sample images", "Stop", "Sample images"} <= labels


def test_a_second_click_is_not_queued_by_gradio(tab):
    clicks = [
        f for f in tab.demo.fns.values() if getattr(f.fn, "__name__", "") == "do_make"
    ]
    assert len(clicks) == 1 and clicks[0].concurrency_limit is None


# --- the checks -------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides, said",
    [
        ({"pretrained_model_name_or_path": " "}, "Pretrained model name or path"),
        ({"output_dir": ""}, "Output directory"),
        ({"sample_prompts": "  \n"}, "Sample prompts"),
        ({"additional_parameters": "--x 'open"}, "Additional parameters"),
        ({"output_name": "nothing"}, "Train it first, or pick a file"),
    ],
)
def test_a_form_that_cannot_sample_says_why(tab, overrides, said):
    warning_patch, _ = toasts()
    with warning_patch as warning:
        assert tab.make(**overrides) == gr.skip()  # no images
    assert said in warning.call_args.args[0]
    assert tab.sampler.starts == 0


def test_a_typed_file_that_does_not_exist_is_named(tab):
    warning_patch, _ = toasts()
    with warning_patch as warning:
        tab.make(str(tab.out / "<b>.safetensors"))
    assert "&lt;b&gt;.safetensors" in warning.call_args.args[0]  # escaped for the toast
    assert tab.sampler.starts == 0


def test_the_image_folder_and_resolution_are_not_required(tab):
    result, warning, _ = make_and_wait(tab, train_data_dir="", resolution="")
    assert not warning.called and [name for _, name in result] == ["made_000000_00.png"]


def test_the_lora_this_form_saves_follows_additional_parameters(tab, tmp_path):
    other = tmp_path / "elsewhere"
    (other / "sample").mkdir(parents=True)
    (other / "named.safetensors").write_bytes(b"lora")
    tab.sampler.sample_dir = other / "sample"
    result, warning, _ = make_and_wait(
        tab, additional_parameters=f"--output_name named --output_dir {other}"
    )
    assert not warning.called
    assert tab.sampler.argv[tab.sampler.argv.index("--lora") + 1] == str(
        other / "named.safetensors"
    )
    assert [name for _, name in result] == ["made_000000_00.png"]


# --- the command ------------------------------------------------------------


def test_the_command_runs_the_tool_on_one_process(tab):
    make_and_wait(
        tab,
        multi_gpu=True,
        num_processes=4,
        num_machines=2,
        dynamo_backend="inductor",
        dynamo_use_dynamic=True,
        extra_accelerate_launch_args="--rdzv_backend c10d",
        gpu_ids="1",
        mixed_precision="bf16",
        additional_parameters="--seed 5",
    )
    argv = tab.sampler.argv
    flags = argv[: argv.index(sample_images.TOOL)]
    assert tuple(flags[:3]) == ACCELERATE_LAUNCH
    for gone in (
        "--multi_gpu",
        "--dynamo_backend",
        "--dynamo_use_dynamic",
        "--rdzv_backend",
    ):
        assert gone not in flags
    assert flags[flags.index("--num_processes") + 1] == "1"
    assert flags[flags.index("--num_machines") + 1] == "1"
    assert flags[flags.index("--mixed_precision") + 1] == "bf16"  # the form's own
    after = argv[argv.index(sample_images.TOOL) + 1 :]
    assert after[0] == "train_network.py"
    assert after[1:3] == ["--lora", str(tab.out / "one.safetensors")]
    assert after[3] == "--work_dir" and after[5] == "--config_file"
    assert after[7:] == ["--seed", "5"]  # last, so they win over the TOML
    assert tab.sampler.toml["pretrained_model_name_or_path"] == "model.safetensors"
    assert tab.sampler.env is not None


def test_a_typed_lora_file_is_used(tab, tmp_path):
    mine = tmp_path / "mine.safetensors"
    mine.write_bytes(b"lora")
    make_and_wait(tab, str(mine))
    assert tab.sampler.argv[tab.sampler.argv.index("--lora") + 1] == str(mine)


def test_the_toml_has_no_secret_and_stays_out_of_the_output_folder(tab):
    make_and_wait(tab)
    sampler = tab.sampler
    assert TOKEN not in sampler.toml_text
    assert (
        "huggingface_token" not in sampler.toml and "wandb_api_key" not in sampler.toml
    )
    assert sampler.prompts_text == "a cat --w 64 --h 64"
    private = Path(sampler.argv[sampler.argv.index("--config_file") + 1]).parent
    assert not private.exists()  # removed at the end
    assert not list(tab.out.glob("*.toml")) and not list(tab.out.glob("*.txt"))
    assert TOKEN not in " ".join(sampler.argv)


def test_a_prompt_file_is_used_as_it_is(tab, tmp_path):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("a dog", encoding="utf-8")
    make_and_wait(tab, sample_prompts=str(prompts))
    assert tab.sampler.toml["sample_prompts"] == str(prompts)
    assert tab.sampler.prompts_text == "a dog"


# --- the result ---------------------------------------------------------------


def test_the_gallery_shows_only_the_new_images_as_opened_pictures(tab):
    Image.new("RGB", (8, 8)).save(tab.out / "sample" / "old_000100_00.png")
    tab.sampler.write_images = ["b_000000_01.png", "a_000000_00.png"]
    result, warning, info = make_and_wait(tab)
    assert [name for _, name in result] == ["a_000000_00.png", "b_000000_01.png"]
    assert all(isinstance(image, Image.Image) for image, _ in result)
    assert not warning.called
    assert str(tab.out / "sample") in info.call_args.args[0]


def test_the_folder_is_escaped_in_the_toast(tab, tmp_path):
    odd = tmp_path / "a&b"
    odd.mkdir()
    (odd / "one.safetensors").write_bytes(b"lora")
    (odd / "sample").mkdir()
    tab.sampler.sample_dir = odd / "sample"
    _, _, info = make_and_wait(tab, output_dir=str(odd))
    assert "a&amp;b" in info.call_args.args[0]


def test_a_failed_run_says_the_exit_code_and_points_to_the_console(tab):
    tab.sampler.returncode = 3
    tab.sampler.write_images = []
    result, warning, info = make_and_wait(tab)
    message = warning.call_args.args[0]
    assert "exit code 3" in message and "console" in message
    assert result == [] and not info.called
    assert tab.sampler.starts == 1


def test_stop_ends_the_run_keeps_the_images_made_and_removes_the_files(tab):
    warning_patch, info_patch = toasts()
    with warning_patch as warning, info_patch:
        thread, result = run_in_thread(tab.make)
        eventually(lambda: tab.sampler.running, "the sampling to start")
        private = Path(
            tab.sampler.argv[tab.sampler.argv.index("--config_file") + 1]
        ).parent
        assert private.exists()
        tab.stop()  # a page reload keeps the module's runner: this is its handler
        thread.join(WAIT_SECONDS)
    assert tab.sampler.killed
    assert "Stopped" in warning.call_args.args[0]
    assert [name for _, name in result[0]] == ["made_000000_00.png"]
    assert not private.exists()


def test_stop_with_nothing_running_says_so(tab):
    _, info_patch = toasts()
    with info_patch as info:
        tab.stop()
    assert "No sample images" in info.call_args.args[0]
    assert not tab.sampler.killed


# --- the queue and the GPU ----------------------------------------------------


def test_a_second_click_is_refused_at_once(tab):
    warning_patch, info_patch = toasts()
    with warning_patch as warning, info_patch:
        thread, _ = run_in_thread(tab.make)
        eventually(lambda: tab.sampler.running, "the sampling to start")
        assert tab.make() == gr.skip()  # returns now, not a second run
        assert "already being made" in warning.call_args.args[0]
        assert tab.sampler.starts == 1
        tab.sampler.release.set()
        thread.join(WAIT_SECONDS)


def test_it_is_refused_beside_a_queued_run(tab):
    tab.queue.add(_queued_run(tab))
    tab.queue.start()
    eventually(lambda: FakeQueueRunner.started, "the queued run to start")
    warning_patch, _ = toasts()
    with warning_patch as warning:
        tab.make()
    assert "training is running" in warning.call_args.args[0]
    assert tab.sampler.starts == 0
    FakeQueueRunner.release.set()


def test_it_is_refused_beside_any_tabs_training(tab):
    busy = Busy()
    tab.queue.watch(busy)
    warning_patch, _ = toasts()
    with warning_patch as warning:
        tab.make()
    assert "training is running" in warning.call_args.args[0]
    assert tab.sampler.starts == 0


def test_the_queue_and_start_training_wait_for_the_sampling(tab):
    warning_patch, info_patch = toasts()
    with warning_patch, info_patch:
        thread, _ = run_in_thread(tab.make)
        eventually(lambda: tab.sampler.running, "the sampling to start")
        tab.queue.add(_queued_run(tab))
        tab.queue.start()
        eventually(
            lambda: tab.queue.snapshot().state is QueueState.WAITING_FOR_OTHER,
            "the queue to wait",
        )
        assert FakeQueueRunner.started == []
        # Start training of any tab goes through launch_direct: refused too.
        assert tab.queue.launch_direct(lambda: None) is False
        tab.sampler.release.set()
        thread.join(WAIT_SECONDS)
    eventually(lambda: FakeQueueRunner.started, "the queued run to start")
    FakeQueueRunner.release.set()


def _queued_run(tab):
    """A prepared training for the queue, from the same form."""
    from kohya_gui_v2.run_preparation import prepare_run

    subject = Path(tab.out).parent / "images" / "10_subject"
    subject.mkdir(parents=True, exist_ok=True)
    (subject / "a.png").write_bytes(b"")
    values = {s.name: s.default for s in LORA_REGISTRY}
    values.update(
        pretrained_model_name_or_path="model.safetensors",
        train_data_dir=str(subject.parent),
        resolution="512,512",
        output_dir=str(tab.out),
        output_name="queued",
    )
    return prepare_run(
        LORA_REGISTRY,
        {**values, **derive(values, "sd15")},
        arch_key="sd15",
        training_type="lora",
        arch_scripts=ARCHITECTURE_SCRIPTS,
        required_cli_fields=None,
        headless=True,
    )


def test_the_private_folder_is_removed_when_the_start_fails(tab, monkeypatch):
    made = []
    real_mkdtemp = sample_images.tempfile.mkdtemp
    monkeypatch.setattr(
        sample_images.tempfile,
        "mkdtemp",
        lambda **kw: made.append(real_mkdtemp(**kw)) or made[-1],
    )

    def refuse(*args, **kwargs):
        raise OSError("cannot start")

    monkeypatch.setattr(tab.sampler, "start", refuse)
    with pytest.raises(OSError):
        tab.make()
    assert len(made) == 1 and not Path(made[0]).exists()
