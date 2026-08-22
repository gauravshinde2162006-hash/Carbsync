import logging
import sys


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structured logging for the application.

    Background tasks swallow tracebacks unless we set up a root handler here.
    All FastAPI BackgroundTask exceptions will be visible in stderr.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.setLevel(level)
    if not root.handlers:
        root.addHandler(handler)


logger = logging.getLogger("carbsync")
