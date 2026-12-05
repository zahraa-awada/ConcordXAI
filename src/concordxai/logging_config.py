"""Application log: what ConcordXAI did and any errors, for troubleshooting.

Messages go to ~/.concordxai/logs/concordxai.log/ The folder can be changed with the CONCORDXAI_LOG_DIR environment variable;
the tests point it to a temporary folder. Only unexpected errors are also printed on the console:
problems the user can fix (a missing file, a wrong label) are shown by the GUI or the CLI in plain words.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

LOG_NAME = "concordxai.log"


def log_dir() -> Path:
    return Path(os.environ.get("CONCORDXAI_LOG_DIR", Path.home() / ".concordxai" / "logs"))


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Sets up the "concordxai" logger once (later calls return it unchanged)."""
    logger = logging.getLogger("concordxai")
    if logger.handlers:
        return logger
    logger.setLevel(level)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")

    try:  # a read-only home folder must not stop the application
        folder = log_dir()
        folder.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(folder / LOG_NAME, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        pass

    console = logging.StreamHandler()
    console.setLevel(logging.ERROR)  # the CLI and the GUI already tell the user about fixable problems
    console.setFormatter(formatter)
    logger.addHandler(console)
    return logger