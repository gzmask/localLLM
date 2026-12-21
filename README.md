# local-llm

Run Qwen4 (Splash) and Muse Glimmer 1.5 (oMLX) on one Apple Silicon Mac.
Only the loopback supervisor is permanent. The first inference starts a backend.
Switching models waits for the previous process to exit; a conflicting request
during an active stream gets HTTP 503, never a forced unload. Idle engines exit
after 10 minutes. Health checks, page loads and discovery do not wake them.

## Everyday use

```sh
cd ~/personal/local-llm
scripts/model.sh start            # idempotent; also works with the LaunchAgent
scripts/model.sh status
scripts/model.sh switch glimmer   # optional one-token warm-up
scripts/model.sh switch qwen
scripts/model.sh unload           # request idle unload, listeners stay up
scripts/model.sh logs 100
scripts/model.sh restart
scripts/model.sh stop             # stop listeners too
```

Normally just select a model with Pi's `/model`. The existing default is unchanged.
The supervisor handles switching for Pi and browser chat, including concurrent
sessions. Allow time for the first token on a cold start. Changing the browser
model resets that page's conversation.

| Surface | Address |
| --- | --- |
| Pi Qwen (`splash`) | http://127.0.0.1:8766/v1 |
| Pi Glimmer (`omlx`) | http://127.0.0.1:8000/v1 |
| Chat | http://127.0.0.1:8765/ |
| Both backend states and detailed **Splash** metrics | http://127.0.0.1:9137/dashboard.html |
| Supervisor status | http://127.0.0.1:8766/health |

The public APIs are for trusted local clients, not network exposure.
Do not run separate Splash or oMLX services. Internal ports 8767 and 8001
belong to the supervisor. It does not adopt or kill unrelated listeners.
The internal oMLX service uses a per-process key and cannot discover unrelated
Hugging Face caches. The dashboard does not expose oMLX admin routes.

## Installation

Prerequisites: macOS on Apple Silicon, Python 3.9+ for the supervisor,
Homebrew Splash on PATH, uv, Babashka, and the existing Qwen weights in
`models/Qwen4-35B-A3B-oQ6e-mtp/`. This project does not redistribute weights.
Review the checkpoint licenses and usage policy before use.

Run the steps you need from this directory:

```sh
bb scripts/install.bb runtime   # Python 3.12 .venv-omlx, pinned native Metal wheel
bb scripts/install.bb weights   # exact two HF revisions (~19 GB), verify SHA256
bb scripts/install.bb verify    # optional offline recheck
bb scripts/install.bb pi        # add only omlx to ~/.pi/agent/models.json
bb scripts/install.bb service   # optional: install and start a login LaunchAgent
```

The Pi step requires an existing models.json. It backs up the file before
adding the provider and refuses to replace a different provider. If a config
generator removes the entry, rerun the Pi step. The provider fragment lives
in `config/pi-omlx.json`. For an existing registration, update just the
Glimmer model's `contextWindow` to 524288 in `~/.pi/agent/models.json`
and reselect the model in Pi. Reload the oMLX backend when idle with
`scripts/model.sh unload`; the next request starts it with the new window.

Glimmer's 512K (524,288-token) window is a limit, not a guarantee that a
full prompt fits in memory. The output limit remains 16,384 tokens. With
Pi auto-compaction enabled and 16,384 tokens reserved, compaction starts
above 507,904 context tokens. Use `/compact` earlier if prefill gets slow.

With Glimmer selected, use Pi's `/thinking` or Shift+Tab to choose `low`,
`medium`, `high` or `xhigh`. For faster replies, save `low` for this model
with Ctrl+S in `/thinking`; otherwise Pi may send its global default. For a
single run use `--thinking low`. Glimmer has no native `off` mode.

The LaunchAgent runs the supervisor in the foreground, starts on login,
and restarts on abnormal exit. A normal stop stays stopped until the next
start or login. To remove login startup before moving the checkout, stop the
service when idle, then run:

```sh
launchctl bootout gui/$(id -u)/com.personal.local-llm
rm ~/Library/LaunchAgents/com.personal.local-llm.plist
```

If migrating from the old optional Qwen-only LaunchAgent, boot out
`com.personal.qwen-splash-supervisor` and remove its plist first. The old
`splash.sh`, `supervisor.sh` and `dashboard.sh` remain aliases for `model.sh`.

## Glimmer settings and diagnostics

- [QAD INT4 target](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit)
  and [matched QAT INT4 DFlash-2 assistant](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit)
  live under `models/omlx/`. No conversion or requantization.
- oMLX 0.8.7 / MLX 0.32.5 / mlx-vlm 0.8.1. Keep the wheel and MLX ABI
  together. `config/omlx/` is staged into the ignored `.runtime/omlx/`
  directory at each cold start. Do not omit model settings version 4:
  older versions discard explicit draft options on load.
- Sampling 1.0 / 0.95 / 64, default `reasoning_effort: low` (overridable
  per request), 16,384 output limit, one request,
  BF16 KV, balanced memory guard, 512 MB hot cache and 20 GB SSD prefix cache.
  oMLX subtracts the hot cache reservation from the dynamic prefill budget.
  Matching prompt prefixes reuse KV blocks from RAM and SSD. Only blocks saved
  to `.runtime/omlx/cache/` survive a backend restart. Keep this directory
  private. Prefix caching does not offload active inference memory or increase
  the window. Check `Prefix cache restore`
  in `logs/omlx.log`: `cached` counts reused tokens, `suffix` the new prefill.
  `SSD prefetch` shows disk reads. The dashboard cache counters are for Splash.
- Check `logs/omlx.log` after a nontrivial request: look for the exact draft
  path, `kind=dflash2 block=8 adaptive=True`, and nonzero `cycles` and
  `accept` in the MTP completion log. A successful HTTP response alone
  does not establish speculation. A one-token warm-up has zero cycles.
- For explicit target-only fallback set `GLIMMER_DFLASH=0` before a manual
  start. Under launchd set it in the agent's EnvironmentVariables and reload
  the job. This uses the same target and never fetches an alternative.
- `logs/supervisor.log` records lifecycle events; `logs/splash.log` is
  the Qwen engine log. `/status` or `/metrics` returning 503 while Qwen
  sleeps is expected. Check `/health` for both engines.

## Configuration

Manual starts inherit the environment. For a managed start set variables
on the LaunchAgent, not in the calling shell. If changing a public Pi port,
change the matching provider URL too.

| Variable | Default | Purpose |
| --- | --- | --- |
| SUPERVISOR_PORT / GLIMMER_PORT | 8766 / 8000 | Pi listeners |
| CHAT_PORT / DASHBOARD_PORT | 8765 / 9137 | Browser listeners |
| SPLASH_PORT / OMLX_PORT | 8767 / 8001 | Private engine ports |
| SPLASH_IDLE_MINUTES / OMLX_IDLE_MINUTES | 10 | Idle exit after last completed request |
| SPLASH_START_TIMEOUT_S / OMLX_START_TIMEOUT_S | 900 | Cold-start timeout |
| SPLASH_RESPONSE_TIMEOUT_S | 900 | Inference socket timeout |
| THINKING_BUDGET | 4096 | Splash reasoning token budget |
| MAX_CACHE_DISK / MAX_CACHE_DISK_WRITES | 20G / 200G | Splash disk quota / daily writes |
| EXTRA_ARGS | empty | Additional Splash flags, shell-style quoting |

## Tests

```sh
python3 -B -m unittest discover -s tests -v
node --test tests/*.test.cjs
uvx ruff check scripts tests
uvx ruff format --check scripts tests
clj-kondo --lint scripts/install.bb
cljfmt check scripts/install.bb
```

The tests use ephemeral ports, fake backends and temporary directories.
They neither load weights nor stop a live service.
