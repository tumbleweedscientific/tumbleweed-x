# ADR-005: Headless `colab` CLI Execution, Checkpoint Survival & SwanLab Hygiene

- **Status**: Accepted & Verified against local `google-colab-cli v0.8.0` & `swanlab==0.10.7`
- **Date**: 2026-12-16
- **Related Code**: [notebooks/phase0_colab_ablation.ipynb](../../notebooks/phase0_colab_ablation.ipynb), [scripts/train_phase0_ablation.py](../../scripts/train_phase0_ablation.py), [src/tumbleweed/tracking.py](../../src/tumbleweed/tracking.py)

---

## Context

The user has Google Colab Compute Credits and the official Google Colab CLI (`google-colab-cli`, binary `colab`) installed locally, and wants the ability to launch Phase 0 H100 High-RAM jobs directly from the terminal without babysitting browser tabs, while logging all training runs to **SwanLab** (`project="tumbleweed-x"`).

## Verified `colab` CLI Capabilities & Pitfalls

Inspected directly from installed `/home/guchen/.local/bin/colab` (`v0.8.0`, `colab --help` & `colab skill`):

1. **Direct H100 High-RAM provisioning is supported**:
   ```bash
   colab new -s phase0-h100 --gpu H100 --high-mem
   ```
   Supported `--gpu` values: `T4`, `L4`, `G4`, `H100`, `A100` (unrecognized values silently fall back to `A100` — always spell `H100` verbatim!).
2. **Direct `.ipynb` execution IS supported** (`colab exec -s <name> --timeout 0 -f nb.ipynb`), writing cell outputs to `<basename>_output.ipynb` — **BUT four headless traps must be avoided**:
   - **Trap 1 — Default 30-second output timeout**: `colab exec` and `colab run` default to `--timeout 30.0` (seconds of silence before failing!). Model loading (`Qwen4-35B-A3B-FP8`) and evaluation routinely produce >30s gaps → **always pass `--timeout 0`**.
   - **Trap 2 — `drive.mount` & `getpass` hang headlessly**: `google.colab.drive.mount` and `colab drivemount` require interactive TTY/browser OAuth, and `google.colab.userdata` (Web UI Secrets) is unavailable in headless CLI sessions.
     - **Fix in Notebook Cell 3**: Auto-detect headless execution (`COLAB_USE_DRIVE=0` default when `SWANLAB_API_KEY` is already provided via environment / non-interactive kernel), skip `drive.mount` unless explicitly enabled or `/content/drive/MyDrive` is already mounted, read `SWANLAB_API_KEY` & `HF_TOKEN` from `os.environ` first, and raise a clear error instead of hanging on `getpass` if missing in non-interactive mode.
   - **Trap 3 — Never combine `--env` with `%%bash` cells in the same `colab exec` call**: `colab exec --env KEY=VAL` prepends Python `os.environ[...] = ...` lines to the executed cell, which breaks IPython `%%bash` cell magics (which must appear on line 1).
     - **Fix**: Inject env vars once in a lightweight Python pre-call (`colab exec -s phase0-h100 --env SWANLAB_API_KEY=... --env HF_TOKEN=... "print('env ready')"` — kernel state persists across `colab exec` calls!) *before* running `colab exec -s phase0-h100 --timeout 0 -f notebooks/phase0_colab_ablation.ipynb`.
   - **Trap 4 — Idle H100 billing**: Always run `colab stop -s <name>` when done (or use `colab run --gpu ... --timeout 0 ...` which auto-tears down the VM even if the script errors).
   - **Trap 5 — `colab-cli v0.8.1` `--high-mem` & Paid-GPU `/tun/m/assign` 503**: Passing `--high-mem` with `--gpu H100` fails with HTTP 400 (H100 only has one High-RAM shape, omitted from `HIGH_MEM_ONLY_ACCELERATORS` in `colab_cli/client.py`). Additionally, in Asia-routed pools (`ase1`/`ass1`), `/tun/m/assign` from `colab-cli` can time out at 30s with HTTP 503 on high-tier GPUs (`A100`/`H100`/`G4`) even when Colab Web UI allocates `A100-SXM4-80GB High-RAM` immediately — in that case launch the notebook directly in Colab Web UI.
   - **Trap 6 — Silent 25-minute `causal-conv1d` source build on Colab `cu130`**: `pip install -q --no-build-isolation causal-conv1d` finds no prebuilt wheel for `torch 2.14+cu130` and silently runs `nvcc` for 20–30 minutes with zero output. Always install `causal-conv1d` with `--only-binary=:all:` (so it skips in 1 second if no wheel matches); keep pure-Triton `flash-linear-attention` (`fla`) which installs in seconds and accelerates all 30 Qwen4 Gated DeltaNet layers.
   - **Trap 7 — Headless Linux OAuth Keyring**: Without a desktop keyring daemon, `colab-cli` warns and cannot persist OAuth tokens across invocations. Fix via `uv tool install --upgrade --with keyrings.alt google-colab-cli`.
3. **Script-First Recommendation for Multi-Hour Runs**:
   - Running `scripts/train_phase0_ablation.py` via `colab exec --timeout 0` (or `colab ssh -s phase0-h100 -- ...` inside `tmux` on the VM) is cleaner than running all 3 ablation groups in a single monolithic `.ipynb` invocation because you can inspect logs, toggle `MAX_TOKENS`, pass `--hf-push-repo` for automatic 20-minute private HF Hub backup (replacing Drive mount in headless mode), and pull checkpoints back via `colab download`.

## SwanLab (`swanlab==0.10.7`) Modes & Credential Hygiene

- **Verified modes**:
  - `"cloud"` (default for Colab/Modal): live dashboard at SwanLab cloud (`project="tumbleweed-x"`).
  - `"offline"`: writes local run logs under `swanlog/` without requiring `swanboard`.
  - `"local"`: requires optional `pip install 'swanlab[dashboard]'` (`swanboard`); without it, `SwanLabLocalCallbacker` logs an ImportError (non-fatal, run still completes, but prefer `"offline"` for headless offline tests).
  - `"disabled"`: no-op for unit tests & CI.
- **Zero-Secret Policy**: Never hardcode `SWANLAB_API_KEY` or `HF_TOKEN` in any tracked file, notebook, or git commit. Use Colab Secrets (Web UI), `colab exec --env` (CLI), `~/.swanlab/` (local), or Modal Secrets.
