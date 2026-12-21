"""Qwen stays on the existing Homebrew Splash runtime."""

import os
import shlex

MODEL_ID = "mlx-community/Qwen4-35B-A3B-oQ6e-mtp"


def command(root, port, dashboard_port):
    return [
        "splash",
        "serve",
        "--model",
        MODEL_ID,
        "--model-dir",
        str(root / "models" / MODEL_ID.split("/")[-1]),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--allowed-origin",
        f"http://127.0.0.1:{dashboard_port}",
        "--thinking-token-budget",
        os.environ.get("THINKING_BUDGET", "4096"),
        "--max-cache-disk",
        os.environ.get("MAX_CACHE_DISK", "20G"),
        "--max-cache-disk-writes",
        os.environ.get("MAX_CACHE_DISK_WRITES", "200G"),
    ] + shlex.split(os.environ.get("EXTRA_ARGS", ""))
