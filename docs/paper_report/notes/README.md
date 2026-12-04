# Working notes behind `../report.md`

These are the notes written while preparing the class-paper report (2026-12-03). They were first kept in a
temporary workspace and are copied here so that every "notes" source in `report.md` points to a file in the repo.
They are working notes: `report.md` is the reviewed, corrected version. Where the two disagree, `report.md` wins
(its Appendix H lists the known wording corrections).

| file | what it covers |
|---|---|
| `method.md` | data (id ranges, split boundaries, negatives, group recount), model, pretraining, fine-tuning, evaluation, hyperparameters, parameter counts from the checkpoints, the milestone figure |
| `round1.md` | every round-1 (Modal) GPU run: launches, inventory, GPU-hour accounting, results, problems and fixes, what the milestone claimed |
| `refs.md` | reference checks (arXiv, proceedings, leaderboards) and the published numbers compared with in `report.md` Section 6.10, read 2026-12-03 |
| `scripts/method/` | read-only check scripts used for `method.md` (group recount from the raw CSVs, checkpoint tensor sizes, negatives) |
| `scripts/round1/` | read-only scripts used for `round1.md` (attempt records, GPU-hours, tables, the invalid uci sweep) |
| `scope_datasets.md` | dataset facts behind `report.md` Section 2.5: TGB and TGB-Seq statistics, negatives, leaderboards and quotes, with status labels ([DS]) |
| `scope_cost.md` | compute projection behind Section 2.5: measured rates on GoogleLocal and the projection for the unrun datasets ([PROJ]) |
| `scripts/scope/` | `project.py` (read-only on the repo; parses the attempt logs and writes `results.json` next to itself), its printed output `report_out.md`, and `results.json` |

The scripts read the repo with absolute paths under `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean`
and need only numpy (no torch). `scripts/round1/attempts.py` writes a JSON dump to the path given as its argument.
