import gradio as gr

from .command_runner import CommandRunner, RunEnd
from .common_gui import output_message
from .custom_logging import setup_logging

# Set up logging
log = setup_logging()


class CommandExecutor(CommandRunner):
    """
    A class to execute and manage commands, with the buttons of a tab.
    """

    def __init__(self, headless: bool = False):
        """
        Initialize the CommandExecutor.
        """
        super().__init__()
        self.headless = headless

        with gr.Row():
            self.button_run = gr.Button("Start training", variant="primary")

            self.button_stop_training = gr.Button(
                "Stop training",
                visible=self.process is not None or headless,
                variant="stop",
            )

    def execute_command(self, run_cmd: str, **kwargs):
        """
        Execute a command if no other command is currently running.

        Parameters:
        - run_cmd (str): The command to execute.
        - **kwargs: Additional keyword arguments to pass to subprocess.Popen.
        """
        self.start(run_cmd, **kwargs)

    def kill_command(self):
        """
        Kill the currently running command and its child processes.
        """
        self.kill()
        return gr.Button(visible=True), gr.Button(visible=False or self.headless)

    def wait_for_training_to_end(self):
        end: RunEnd = self.wait_for_end()
        if end.level == "error":
            log.error(end.message)
            output_message(
                msg=end.message, title="Training failed", headless=self.headless
            )
        else:
            log.info(end.message)

        return gr.Button(visible=True), gr.Button(visible=False or self.headless)
