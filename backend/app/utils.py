import json
import logging
import os
import tempfile
from typing import Any

logger = logging.getLogger("raglab")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(os.getenv("RAGLAB_LOG_LEVEL", "INFO").upper())


def atomic_write_json(path: str, payload: Any) -> None:
    """Atomically writes JSON to disk via temp file + os.replace to prevent corruption under concurrency."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        logger.exception("Atomic JSON write failed for %s", path)
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                logger.warning("Could not clean up temporary file %s", tmp_path)
        raise
