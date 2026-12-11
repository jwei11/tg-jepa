#!/usr/bin/env bash
# Set up a Colab runtime for the follow-up runs, driven from a laptop with the `colab` CLI (no notebook, no Drive).
# Expects the git bundle at /content/tg-jepa-followups.bundle (colab upload). Idempotent: safe to rerun.
# Output: /content/setup.log. Ends with SETUP_OK or SETUP_FAILED.
set -uo pipefail
REPO=/content/tg-jepa
LOG=/content/setup.log
exec > >(tee -a "$LOG") 2>&1
fail() { echo "SETUP_FAILED: $*"; exit 1; }
echo "== setup $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || fail "no GPU"
nproc; free -g | head -2; python3 --version

if [ ! -d "$REPO" ]; then
  git clone -q -b followups /content/tg-jepa-followups.bundle "$REPO" || fail "clone"
else
  git -C "$REPO" fetch -q /content/tg-jepa-followups.bundle followups && git -C "$REPO" reset -q --hard FETCH_HEAD || fail "update"
fi
cd "$REPO"
git log --oneline -3
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "dirty tree"

# Pinned as in round 2: torch 2.6.0 with CUDA 12.4 wheels.
python3 -c "import torch; assert torch.__version__.startswith('2.6.0')" 2>/dev/null || \
  pip -q install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 || fail "torch"
pip -q install -e ".[dev]" || fail "package"
python3 -c "import torch, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))" || fail "torch import"
pip freeze > /content/pip_freeze.txt

# Locks from an earlier runner on this VM are stale only if no runner is alive.
if ! pgrep -f "scripts/run_plan.py run" >/dev/null; then
  find logs -name '.lock' -delete 2>/dev/null; rm -rf logs/gpus
fi

echo "== tests"
python3 -m pytest -q -p no:anyio 2>&1 | tail -5
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "tests"

echo "== data"
python3 scripts/run_plan.py prepare --plan sweeps/followups_budget.json || fail "prepare"

echo "== EdgeBank gate (wiki test must be 0.5250 unlimited / 0.6440 time window, as in round 2)"
python3 scripts/run_edgebank.py --config configs/wiki.yaml --set runs_root=runs_colab 2>&1 | tail -4

echo "== dry run"
python3 scripts/run_plan.py run --plan sweeps/followups_budget.json --slots-per-gpu 3 --dry-run | tail -8
echo SETUP_OK
