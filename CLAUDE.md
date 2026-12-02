# Instructions for the agent working in this repo

Start by reading `HANDOFF.md`: it is the task (code fixes, lean experiment plan, pre-registered analysis, final
report). It overrides `docs/paper_experiments_prompt.md` and `docs/experiment_handoff_prompt.md`.

- Never push, open pull requests, or add a git remote unless the user says so in the current session. Commit locally.
- Never commit `runs/`, `data/`, `logs/` or checkpoints.
- Do not use Modal (`scripts/modal_sweep.py`); experiments run on the user's own GPU cluster via `scripts/run_plan.py`.
- Run nothing outside the scope in `HANDOFF.md` section 5 without asking.
- The user prefers short, simple answers, durations in minutes/hours (not UTC), and full absolute paths of files to look at.
- Tests: `python -m pytest -q` (fast, synthetic data, no downloads).
