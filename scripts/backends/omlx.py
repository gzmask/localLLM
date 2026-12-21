"""Glimmer uses only the pinned local runtime and dedicated checkpoint tree."""

import json
import os

MODEL_ID = "Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit"
DRAFT_ID = "Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit"


def command(root, port):
    python = root / ".venv-omlx/bin/python"
    models = root / "models/omlx"
    if not python.is_file() or not (models / MODEL_ID / "config.json").is_file():
        raise RuntimeError("Glimmer is not installed; run bb scripts/install.bb")

    # oMLX persists its UI defaults. Re-stage our source of truth on each start.
    state = root / ".runtime/omlx"
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    settings = root / "config/omlx"
    (state / "settings.json").write_bytes((settings / "settings.json").read_bytes())
    config = json.loads((settings / "model_settings.json").read_text())
    model = config["models"][MODEL_ID]
    if os.environ.get("GLIMMER_DFLASH", "1") == "0":
        model["dflash_enabled"] = False
        model.pop("dflash_draft_model", None)
    elif not (models / DRAFT_ID / "model.safetensors").is_file():
        raise RuntimeError("Matched Glimmer draft not installed")
    if config["version"] != 4 or model["dflash_draft_quant_enabled"] is not False:
        raise RuntimeError("Unsafe draft quantization settings")
    (state / "model_settings.json").write_text(json.dumps(config))
    return [
        str(python),
        str(python.with_name("omlx")),
        "serve",
        "--headless",
        "--base-path",
        str(state),
        "--model-dir",
        str(models),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-concurrent-requests",
        "1",
        "--memory-guard",
        "balanced",
        "--paged-ssd-cache-dir",
        str(state / "cache"),
        "--paged-ssd-cache-max-size",
        "20GB",
        "--hot-cache-max-size",
        "512MB",
    ]
