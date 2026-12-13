"""The Queue tab: the page of the training queue, and the Add to queue message.

Add to queue is on every training tab (`tab_builder.py`); the queue itself is
`training_queue.py`. Both take the queue as an argument, so a test can pass its
own. `training_queue` here is the one the launcher and the tabs share.
"""

from __future__ import annotations

import html

import gradio as gr

from kohya_gui.common_gui import setup_environment

from .run_preparation import PreparedRun
from .training_queue import (
    DuplicateRun,
    QueueSnapshot,
    QueueState,
    RunStatus,
    TrainingQueue,
)

# Runs are in memory only: nothing about them is written to disk.
training_queue = TrainingQueue(environment=setup_environment)

REFRESH_SECONDS = 2
TABLE_HEADERS = ["Number", "Name", "Training type", "Status", "Settings file"]
DESCRIPTION = (
    "Train several configurations one after another. Add runs from a training "
    "tab with Add to queue, then start the queue here."
)
STATE_TEXT = {
    QueueState.OFF: "The queue is off.",
    QueueState.RUNNING: "The queue is running.",
    QueueState.PAUSING: "Pausing after this run.",
    QueueState.WAITING_FOR_OTHER: (
        "Waiting for a training started with Start training to end."
    ),
}


def add_to_queue(queue: TrainingQueue, prepared: PreparedRun) -> None:
    """Queue `prepared` and tell the person. User text is escaped: Gradio
    renders these messages as HTML."""
    try:
        entry = queue.add(prepared)
    except DuplicateRun as refused:
        existing = refused.existing
        gr.Warning(
            f"Not added: queued run {existing.number} already saves "
            f"{html.escape(existing.name)} to {html.escape(existing.output_dir)}. "
            "Change the output name."
        )
        return
    gr.Info(
        f"Added {html.escape(entry.name)} as run {entry.number}. "
        "Start it from the Queue tab."
    )


def _status_text(entry) -> str:
    if entry.status is RunStatus.FAILED and entry.exit_code is not None:
        return f"{entry.status.value} (exit code {entry.exit_code})"
    return entry.status.value


def table_rows(snapshot: QueueSnapshot) -> list[list[str]]:
    return [
        [
            str(e.number),
            e.name,
            e.training_type,
            _status_text(e),
            e.toml_path,
        ]
        for e in snapshot.entries
    ]


def _waiting_choices(snapshot: QueueSnapshot) -> list[tuple[str, int]]:
    return [
        (f"{e.number}: {e.name}", e.number)
        for e in snapshot.entries
        if e.status is RunStatus.WAITING
    ]


def build_queue_tab(queue: TrainingQueue, page: gr.Blocks) -> None:
    """Build the Queue tab's content. `page` is the Blocks it sits in: it
    refreshes on every load of the page."""
    gr.Markdown(DESCRIPTION)
    state_line = gr.Markdown(STATE_TEXT[QueueState.OFF], elem_id="v2_queue_state")
    with gr.Row():
        button_start = gr.Button("Start queue", variant="primary")
        button_pause = gr.Button("Pause after this run")
        button_stop = gr.Button("Stop current run", variant="stop")
        button_clear = gr.Button("Clear finished")
    # datatype "str": cell text is shown as it is, never as HTML or Markdown.
    table = gr.Dataframe(
        headers=TABLE_HEADERS,
        datatype=["str"] * len(TABLE_HEADERS),
        value=[],
        interactive=False,
        wrap=True,
        elem_id="v2_queue_table",
    )
    with gr.Row():
        waiting = gr.Dropdown(
            label="Waiting runs",
            choices=[],
            value=None,
            scale=3,
            elem_id="v2_queue_waiting",
        )
        button_remove = gr.Button("Remove", scale=1)
    # The version the page last drew: a tick with nothing new changes nothing,
    # so an open dropdown is not disturbed.
    seen = gr.State(-1)
    timer = gr.Timer(REFRESH_SECONDS)

    def refresh(seen_version, selected):
        snapshot = queue.snapshot()
        if snapshot.version == seen_version:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip()
        choices = _waiting_choices(snapshot)
        still_waiting = selected in [number for _, number in choices]
        return (
            STATE_TEXT[snapshot.state],
            table_rows(snapshot),
            gr.update(choices=choices, value=selected if still_waiting else None),
            snapshot.version,
        )

    def show(selected):
        """Draw the queue now, whatever the page last drew."""
        return refresh(-1, selected)

    def do_start(selected):
        entries = queue.snapshot().entries
        if any(e.status in (RunStatus.WAITING, RunStatus.RUNNING) for e in entries):
            queue.start()
        else:
            gr.Info("There are no waiting runs to start.")
        return show(selected)

    def do_pause(selected):
        queue.pause()
        return show(selected)

    def do_stop(selected):
        if not queue.stop_current():
            gr.Info("No run is running.")
        return show(selected)

    def do_remove(selected):
        if selected is None:
            gr.Warning("Pick a waiting run to remove.")
        elif not queue.remove(int(selected)):
            gr.Info("That run has already started.")
        return show(selected)

    def do_clear(selected):
        queue.clear_finished()
        return show(selected)

    outputs = [state_line, table, waiting, seen]
    timer.tick(refresh, inputs=[seen, waiting], outputs=outputs, show_progress="hidden")
    page.load(refresh, inputs=[seen, waiting], outputs=outputs, show_progress="hidden")
    for button, action in (
        (button_start, do_start),
        (button_pause, do_pause),
        (button_stop, do_stop),
        (button_remove, do_remove),
        (button_clear, do_clear),
    ):
        button.click(action, inputs=[waiting], outputs=outputs, show_progress="hidden")
