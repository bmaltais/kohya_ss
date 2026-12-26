"""The command prefix that starts a training run, for both GUIs.

It runs ``accelerate launch`` as a module of the GUI's own interpreter. The
``accelerate`` console script is an unsigned ``.exe`` that pip and uv generate,
and Windows 11 Smart App Control blocks it, so no training could start (#3723).
"""

import sys

ACCELERATE_LAUNCH = (sys.executable, "-m", "accelerate.commands.launch")
