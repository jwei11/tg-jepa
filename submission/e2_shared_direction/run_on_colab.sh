#!/usr/bin/env bash
# E2 (shared-direction removal) on a Colab GPU machine.
# Assumes: repo at /content/tg-jepa (branch `followups`, with submission/e2_shared_direction/ copied in),
# py-tgb installed and tgbl-wiki-v2 / tgbl-uci (incl. val negatives) already downloaded by tgjepa under data/,
# and JEPA checkpoints at runs_colab/<dataset>/pretrain_jepa/seed{5..9}/ckpt.pt.
# Expected cost: 2 datasets x 5 seeds x 2 models (random init + JEPA), each ~5,000 val queries x
# (up to ~1,000 candidates); a few minutes per dataset on an L4/A100.
set -euo pipefail
cd /content/tg-jepa
export PYTHONPATH=/content/tg-jepa

# 0. Unit tests (CPU, ~seconds)
python -m pytest -q submission/e2_shared_direction/test_e2.py

# 1. Report the checkpoints (informational; e2.py itself excludes missing/incomplete ones and records why)
for ds in tgbl-wiki-v2 tgbl-uci; do for s in 5 6 7 8 9; do
  f=runs_colab/$ds/pretrain_jepa/seed$s/ckpt.pt
  if [ -f "$f" ]; then
    python -c "import torch; c=torch.load('$f',map_location='cpu',weights_only=False); print('$f', 'epoch', c.get('epoch'), 'completed', c.get('completed'))" || true
  else echo "MISSING $f"; fi
done; done
# The loader also loads TGB *test* negatives (tgjepa/data/datasets.py); they are present wherever tgjepa evaluated.
# On a small GPU, add --chunk 4096 (the encoder FFN activation at chunk 16384 is ~1.4 GiB).

# 2. The pre-registered run (validation only, n_val=5000, n_fit=20000)
python submission/e2_shared_direction/e2.py \
  --runs-root runs_colab \
  --datasets tgbl-wiki-v2 tgbl-uci \
  --seeds 5 6 7 8 9 \
  --n-val 5000 --n-fit 20000 \
  --device cuda \
  --out submission/e2_shared_direction/results.json \
  2>&1 | tee submission/e2_shared_direction/run_log.txt

# 3. Bring back: submission/e2_shared_direction/{results.json,results.npz,run_log.txt}
