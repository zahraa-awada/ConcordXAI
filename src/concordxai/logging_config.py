
import logging
from pathlib import Path


# Get the main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Create the logs directory
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Define the log file
LOG_FILE = LOG_DIR / "concordxai.log"


def setup_logging(level=logging.INFO):
    # Create the main ConcordXAI logger
    logger = logging.getLogger("concordxai")
    logger.setLevel(level)

    # Prevent duplicate log messages
    if logger.handlers:
        return logger

    # Define the format of each log message
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    )

    # Create a file handler
    file_handler = logging.FileHandler(
        LOG_FILE,
        encoding="utf-8"
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    # Create a console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    # Add both handlers to the logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
