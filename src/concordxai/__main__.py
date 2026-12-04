"""`python -m concordxai` starts the graphical interface."""

from concordxai.logging_config import setup_logging
from concordxai.gui.app import run

if __name__ == "__main__":
    setup_logging()
    run()




