#!/bin/bash
# Sherlock SLURM script for scripts/run_plan.py: one runner with one GPU (an L40S on the preemptible owners partition).
#
# Submit from the repo root; every argument goes to `run_plan.py run`. logs/slurm/ must exist before sbatch (SLURM
# opens the output file before the script starts; without the directory the job fails and leaves no log):
#   mkdir -p logs/slurm
#   sbatch scripts/slurm/run_plan.sbatch --plan sweeps/lean_gates.json
#   sbatch --array=0-7 scripts/slurm/run_plan.sbatch --plan sweeps/lean_gates.json --plan sweeps/lean_tgbl-wiki-v2.json
#   sbatch scripts/slurm/run_plan.sbatch --plan sweeps/lean_tgbl-wiki-v2.json --only 'runs/tgbl-wiki-v2/*/seed0'
# Output: logs/slurm/<job name>-<job id>_<array index>.out (index 4294967294 when the job is not an array).
# Only L40S nodes (-C): the env key of a run includes the GPU model, so the whole sweep must run on one model.
#
# Several runners: every job / array task is one runner with one GPU. Give them all the same plans (and --only):
# logs/<run_dir>/.lock keeps them off each other's run dirs and each skips what the others finished. With
# --exit-when-idle (passed below; add --no-exit-when-idle to turn it off) a runner that can start nothing, because
# everything left is held by other runners or waits for such a job, exits and frees its GPU; the runners holding those
# jobs run the rest. Check progress with
#   python scripts/run_plan.py status --plan sweeps/lean_gates.json --plan sweeps/lean_tgbl-wiki-v2.json
#
# Preemption (owners): SLURM sends SIGTERM to the runner and its run (SIGKILL 30 s later) and, with --requeue, puts the
# job back in the queue; it starts again later under the same job id (SLURM_RESTART_COUNT + 1, a new launch id below)
# and appends to the same output file (--open-mode=append). On SIGTERM the runner SIGTERMs its run, SIGKILLs what is
# left after --kill-grace 20 s (below the 30 s), marks the attempt killed and exits. The requeued job, or any other
# runner, then continues the plan: finished runs are skipped; a killed run of a job the plan marks "resumable"
# continues from its last finished epoch (TGJEPA_RESUME=1 and <run_dir>/train_state.pt; see run_plan.py, "Fresh start
# or resume"); other runs restart from scratch. Locks left behind are broken: by the requeued job at once (same job,
# other restart count), by other runners once squeue shows that job pending again or ended.
#
# Time limit: --signal=B:TERM@180 sends SIGTERM to this batch shell 3 minutes before the limit; the script `exec`s the
# runner, so the runner stops its run the same way. A job that reaches its time limit is not requeued: submit the
# same command again (resumable runs continue).
#
# Datasets: before its first run the runner downloads / preprocesses each dataset once into data/ (under a lock).
# If compute nodes have no internet, run this on a login node first (same environment, SSL_CERT_FILE as below):
#   python scripts/run_plan.py prepare --plan sweeps/lean_gates.json
#
# Code: runs execute this checkout as it is when they start. Do not edit, commit, pull or check out code here while
# jobs run (develop in another clone): the runner then starts nothing new and exits 3 once running runs finish.
#
#SBATCH --job-name=tgjepa-plan
#SBATCH -p owners
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -G 1
#SBATCH -C GPU_SKU:L40S
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 1-00:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x-%A_%a.out

cd "${SLURM_SUBMIT_DIR:-.}"
[ -f scripts/run_plan.py ] || { echo "submit from the repo root" >&2; exit 2; }
[ $# -gt 0 ] || { echo "usage: sbatch scripts/slurm/run_plan.sbatch --plan sweeps/X.json [run_plan.py run options]" >&2; exit 2; }

# The project's Python environment: <repo>/.venv (`pip install -e .` in THIS checkout; the runner refuses to start if
# the runs would import tgjepa from elsewhere). A venv built on a Sherlock module python (pyvenv.cfg `home` under
# /share/software) needs that module loaded first; a uv-managed python inside the repo needs none. These lines come
# before `set -u`: Lmod and activate are not nounset-safe.
if grep -qE '^home *= */share/software/' .venv/pyvenv.cfg 2>/dev/null; then
    ml purge
    ml python/3.12.1
fi
source .venv/bin/activate || { echo "cannot activate .venv" >&2; exit 2; }
set -euo pipefail

# Temporary files stay inside the repo folder.
export TMPDIR="$PWD/.cache/tmp"
mkdir -p "$TMPDIR"
export PYTHONUNBUFFERED=1
# The uv-managed Python does not find CentOS 7's CA bundle: without this, HTTPS downloads (dataset preparation, e.g.
# GoogleLocal) fail with CERTIFICATE_VERIFY_FAILED.
if [ -z "${SSL_CERT_FILE:-}" ] && [ -f /etc/pki/tls/certs/ca-bundle.crt ]; then
    export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
fi

# Launch id: unique per job, array task and requeue (logs/launches/<launch id>/).
LAUNCH_ID="slurm-${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local$$}}-${SLURM_ARRAY_TASK_ID:-0}-r${SLURM_RESTART_COUNT:-0}"
echo "job ${SLURM_JOB_ID:-?} (launch $LAUNCH_ID, restart ${SLURM_RESTART_COUNT:-0}) on $(uname -n)," \
    "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, $(date)"
nvidia-smi -L || true
python -c "import sys, torch; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda',
    torch.version.cuda, 'available', torch.cuda.is_available())"

# The runner takes its GPU from the CUDA_VISIBLE_DEVICES SLURM sets (do not pass --gpus). One GPU per job: each run
# gets every allocated core as OpenMP threads. --cpu-slots: cpu-only jobs (TGB EdgeBank reference) besides the GPU run.
# A --launch-id among the arguments overrides the one above.
OMP="${SLURM_CPUS_PER_TASK:-8}"
exec python scripts/run_plan.py run --launch-id "$LAUNCH_ID" --cpu-slots 2 --omp-threads "$OMP" --kill-grace 20 \
    --exit-when-idle "$@"
