#!/bin/bash
# Single-node SLURM template for scripts/run_plan.py: one allocation, one runner, one run per allocated GPU.
#
# Submit from the repo root; every argument goes to `run_plan.py run`:
#   sbatch scripts/slurm/run_plan.sbatch --plan sweeps/main_wiki.json
#   sbatch scripts/slurm/run_plan.sbatch --plan sweeps/main_wiki.json --plan sweeps/main_uci.json --retries 1
#   sbatch scripts/slurm/run_plan.sbatch --plan sweeps/main_wiki.json --only 'runs/tgbl-wiki-v2/*/seed0'
#
# Adapt the #SBATCH lines below to the cluster (partition, account, GPU type and count, memory, time limit).
# The runner takes its GPUs from the CUDA_VISIBLE_DEVICES SLURM sets for the allocation (do not pass --gpus) and gives
# each run exactly one of those entries.
#
# Time limit / scancel: --signal=B:TERM@180 sends SIGTERM to this batch shell 3 minutes before the limit. The script
# `exec`s the runner, so the runner receives it: it SIGTERMs every run, SIGKILLs what is left after --kill-grace
# (default 20 s, kept below SLURM's KillWait, default 30 s, so the runner finishes before SLURM SIGKILLs it), marks
# those attempts killed and exits. Submitting the same command again continues the plan: finished runs are skipped,
# killed and failed ones are rerun from scratch (there is no resume). Locks left by a job that died hard (node
# failure, preemption) are broken by later runners once squeue reports that job ended.
#
# Datasets: before its first run the runner downloads / preprocesses each dataset once into data/ (under a lock).
# If compute nodes have no internet, run this on a login node first (same environment):
#   python scripts/run_plan.py prepare --plan sweeps/main_all.json
#
# Code: runs execute this checkout as it is when they start. Do not edit, commit, pull or check out code here while
# the job runs (develop in another clone): the runner then starts nothing new and exits 3 once running runs finish.
#
# Several nodes: submit this script once per node (or as an array, e.g. --array=0-3) with the same plans and a shared
# filesystem; logs/<run_dir>/.lock keeps the runners off each other's run dirs. Check progress with
#   python scripts/run_plan.py status --plan sweeps/main_wiki.json
#
#SBATCH --job-name=tgjepa-plan
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --output=slurm-%x-%j.out
##SBATCH --partition=CHANGE_ME
##SBATCH --account=CHANGE_ME
##SBATCH --constraint=CHANGE_ME          # e.g. one GPU model for the whole sweep (the env key includes the GPU model)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f scripts/run_plan.py ] || { echo "submit from the repo root" >&2; exit 2; }
[ $# -gt 0 ] || { echo "usage: sbatch scripts/slurm/run_plan.sbatch --plan sweeps/X.json [run_plan.py run options]" >&2; exit 2; }

# The project's Python environment (Python 3.10, torch 2.6.0 cu124, `pip install -e .` run in THIS checkout; the
# runner refuses to start if the runs would import tgjepa from elsewhere). Pick one:
source .venv/bin/activate
# module load cuda/12.4 ; conda activate tgjepa

export PYTHONUNBUFFERED=1
echo "job ${SLURM_JOB_ID:-?} on $(uname -n), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, $(date -u)"
nvidia-smi -L || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"

# OMP_NUM_THREADS per run = allocated cores / GPUs, so the runs do not oversubscribe the CPUs. --cpu-slots: cpu-only
# jobs (TGB EdgeBank reference) besides the GPU runs. A --launch-id among the arguments overrides the default one.
NGPU=$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c . || true)
OMP=$(( ${SLURM_CPUS_PER_TASK:-8} / (NGPU > 0 ? NGPU : 1) ))
[ "$OMP" -ge 1 ] || OMP=1
exec python scripts/run_plan.py run --launch-id "slurm-${SLURM_JOB_ID:-local}-$(uname -n | cut -d. -f1)" --cpu-slots 2 \
    --omp-threads "$OMP" --kill-grace 20 "$@"
