"""Add to queue on a v2 training tab and the Start training rule beside a queued
run. The tab is built against a queue of its own whose runner is a fake, so no
training starts."""

import threading
import time
from pathlib import Path
from unittest.mock import patch

import gradio as gr
import pytest
import toml

from kohya_gui.command_runner import RunEnd
from kohya_gui_v2.queue_tab import build_queue_tab, table_rows
from kohya_gui_v2.tab_builder import build_training_tab
from kohya_gui_v2.tabs.lora_derivations import derive
from kohya_gui_v2.tabs.lora_fields import ARCHITECTURE_CHOICES, LORA_REGISTRY
from kohya_gui_v2.tabs.lora_tab import ARCHITECTURE_SCRIPTS
from kohya_gui_v2.training_queue import QueueState, RunStatus, TrainingQueue

TOKEN = "hf_FAKE_TOKEN_for_the_queue_test"
WAIT_SECONDS = 30


class FakeRunner:
    """Records the command it is given and ends when `release` is set."""

    started: list = []
    release = threading.Event()

    def start(self, run_cmd, **kwargs):
        FakeRunner.started.append(list(run_cmd))
        return True

    def kill(self):
        return False

    def wait_for_end(self):
        assert FakeRunner.release.wait(WAIT_SECONDS), "the test never released a run"
        return RunEnd(0, False, "info", "ok")


@pytest.fixture
def tab(tmp_path, monkeypatch):
    """(queue, add, train, values, out): the tab's Add to queue and `do_train`
    entries, the form's values, and the output folder."""
    monkeypatch.chdir(tmp_path)
    subject = tmp_path / "images" / "10_subject"
    subject.mkdir(parents=True)
    (subject / "a.png").write_bytes(b"")
    FakeRunner.started = []
    FakeRunner.release = threading.Event()
    queue = TrainingQueue(runner_factory=FakeRunner)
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

    values = dict(zip(names, (c.value for c in components)))
    out = tmp_path / "out"
    values.update(
        pretrained_model_name_or_path="model.safetensors",
        train_data_dir=str(tmp_path / "images"),
        resolution="512,512",
        output_dir=str(out),
        logging_dir=str(tmp_path / "logs"),
        output_name="one",
    )

    def call(function, *lead, **overrides):
        merged = {**values, **overrides}
        return function(arch.value, *lead, *[merged[n] for n in names])

    yield (
        queue,
        lambda **kw: call(entry("do_add_to_queue"), **kw),
        lambda print_only, **kw: call(entry("do_train"), print_only, **kw),
        out,
    )
    FakeRunner.release.set()
    queue.stop_current()


def eventually(predicate, what):
    deadline = time.monotonic() + WAIT_SECONDS
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def run_toml(argv):
    return toml.load(argv[argv.index("--config_file") + 1])


def test_a_queued_run_is_frozen_when_added(tab):
    queue, add, _train, _out = tab
    add(output_name="one", learning_rate=0.0001)
    add(output_name="two", learning_rate=0.5)  # later edits to the form
    queue.start()
    eventually(lambda: len(FakeRunner.started) == 1, "the first run to start")
    FakeRunner.release.set()
    eventually(lambda: queue.snapshot().state is QueueState.OFF, "the queue to drain")
    first, second = (run_toml(argv) for argv in FakeRunner.started)
    assert (first["output_name"], first["learning_rate"]) == ("one", 0.0001)
    assert (second["output_name"], second["learning_rate"]) == ("two", 0.5)


def test_runs_with_one_folder_have_their_own_toml_and_prompt_file(tab):
    queue, add, _train, out = tab
    add(output_name="one", sample_prompts="first prompts --w 512")
    add(output_name="two", sample_prompts="second prompts --w 512")  # same second
    queue.start()
    FakeRunner.release.set()
    eventually(lambda: queue.snapshot().state is QueueState.OFF, "the queue to drain")
    tomls = [run_toml(argv) for argv in FakeRunner.started]
    paths = [argv[argv.index("--config_file") + 1] for argv in FakeRunner.started]
    assert len(set(paths)) == 2
    prompt_files = [Path(t["sample_prompts"]) for t in tomls]
    assert prompt_files[0] != prompt_files[1]
    assert [p.read_text(encoding="utf-8") for p in prompt_files] == [
        "first prompts --w 512",
        "second prompts --w 512",
    ]


def test_a_waiting_run_writes_no_file_until_it_starts(tab):
    """The run TOML holds the keys typed in the form: a run that is removed, or
    refused, must not leave one behind."""
    queue, add, train, out = tab
    add(output_name="one", huggingface_token=TOKEN, sample_prompts="a cat")
    add(output_name="one", huggingface_token=TOKEN)  # refused: the same output
    assert [e.toml_path for e in queue.snapshot().entries] == [""]
    queue.remove(1)
    assert [p for p in out.rglob("*") if p.is_file()] == []

    add(output_name="two", huggingface_token=TOKEN)
    queue.start()
    eventually(lambda: FakeRunner.started, "the run to start")
    train(False, output_name="direct")  # refused: a queued run is running
    (written,) = [p for p in out.rglob("*") if p.is_file()]
    assert queue.snapshot().entries[0].toml_path == str(written)
    assert toml.load(written)["huggingface_token"] == TOKEN  # the trainer reads it


def test_an_output_name_in_additional_parameters_counts(tab):
    """They win over the form, so they say where the model is saved."""
    queue, add, _train, out = tab
    add(output_name="one", additional_parameters="--output_name shared")
    add(output_name="two", additional_parameters="--output_name=shared")  # refused
    add(output_name="shared")  # refused
    add(output_name="shared", additional_parameters=f'--output_dir "{out}-2"')
    assert [(e.name, e.output_dir) for e in queue.snapshot().entries] == [
        ("shared", str(out)),
        ("shared", f"{out}-2"),
    ]
    with patch.object(gr, "Warning") as warning:
        add(additional_parameters="--output_name")
    assert "Additional parameters" in warning.call_args.args[0]
    assert len(queue.snapshot().entries) == 2


def test_a_form_missing_a_required_field_adds_nothing(tab):
    queue, add, _train, _out = tab
    with patch.object(gr, "Warning") as warning:
        add(pretrained_model_name_or_path="")
    assert "missing required field(s)" in warning.call_args.args[0]
    assert queue.snapshot().entries == ()


def test_adding_the_same_output_twice_names_the_first_run(tab):
    queue, add, _train, _out = tab
    with patch.object(gr, "Info") as info:
        add(output_name="<b>x</b>")
    assert "&lt;b&gt;x&lt;/b&gt;" in info.call_args.args[0]  # escaped for the toast
    assert "Queue tab" in info.call_args.args[0]
    with patch.object(gr, "Warning") as warning:
        add(output_name="<b>x</b>")
    message = warning.call_args.args[0]
    assert "run 1" in message and "&lt;b&gt;x&lt;/b&gt;" in message
    assert "output name" in message
    assert len(queue.snapshot().entries) == 1


def test_print_still_works_and_queues_nothing(tab):
    queue, _add, train, out = tab
    with patch("kohya_gui_v2.tab_builder.print_command_and_toml") as printed:
        train(True)
    assert printed.call_args.args[0][-2] == "--config_file"
    assert queue.snapshot().entries == ()
    assert list(out.glob("config_lora_v2-*.toml"))


def test_start_training_is_refused_while_a_queued_run_runs(tab):
    queue, add, train, _out = tab
    add()
    queue.start()
    eventually(
        lambda: queue.snapshot().entries[0].status is RunStatus.RUNNING, "the run"
    )
    with (
        patch.object(gr, "Warning") as warning,
        patch("kohya_gui.class_command_executor.CommandRunner.start") as start,
    ):
        train(False, output_name="direct")
    assert "queued run is running" in warning.call_args.args[0]
    start.assert_not_called()


def test_no_token_reaches_the_snapshot_or_the_table(tab, caplog):
    queue, add, _train, _out = tab
    add(additional_parameters=f"--huggingface_token {TOKEN}")
    snapshot = queue.snapshot()
    assert len(snapshot.entries) == 1
    assert TOKEN not in repr(snapshot) + repr(table_rows(snapshot)) + caplog.text


def queue_page(queue):
    """The Queue tab's event functions by name, built against `queue`."""
    with gr.Blocks() as demo:
        build_queue_tab(queue, demo)
    return {f.fn.__name__: f.fn for f in demo.fns.values()}


def test_the_queue_page_redraws_only_when_the_version_changed(tab):
    queue, add, _train, _out = tab
    page = queue_page(queue)
    add(output_name="<b>x</b>")
    state, rows, waiting, version = page["refresh"](-1, None)
    assert state == "The queue is off."
    assert rows[0][1] == "<b>x</b>"  # data for a plain-text table, not escaped
    assert waiting["choices"] == [("1: <b>x</b>", 1)]
    # Nothing new: every output is left as it is, an open dropdown included.
    assert page["refresh"](version, 1) == (gr.skip(),) * 4
    # A picked run that is gone is let go of.
    queue.remove(1)
    assert page["refresh"](version, 1)[2]["value"] is None


def test_the_queue_page_removes_a_waiting_run(tab):
    queue, add, _train, _out = tab
    page = queue_page(queue)
    add()
    assert page["do_remove"](1)[1] == []
    assert queue.snapshot().entries == ()
    with patch.object(gr, "Warning") as warning:
        page["do_remove"](None)
    assert "Pick a waiting run" in warning.call_args.args[0]
