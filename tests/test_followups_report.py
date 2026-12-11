"""scripts/followups_report.py: comparison list and the FOLLOWUPS.md section 4 labels."""
import importlib.util
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("followups_report", ROOT / "scripts" / "followups_report.py")
fr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fr)


def g(t_lo, t_hi, b_lo, b_hi):
    return {"t_lo": t_lo, "t_hi": t_hi, "boot_lo": b_lo, "boot_hi": b_hi}


def test_labels():
    assert fr.label(g(0.01, 0.05, 0.02, 0.04), 5) == "better"
    assert fr.label(g(-0.05, -0.01, -0.04, -0.02), 5) == "worse"
    assert fr.label(g(-0.009, 0.008, -0.002, 0.003), 5) == "no effect"
    assert fr.label(g(-0.02, 0.05, 0.01, 0.03), 5) == "inconclusive"  # bootstrap alone is not enough
    assert fr.label(g(math.nan, math.nan, 0.01, 0.03), 1) == "pilot"
    assert fr.label(g(math.nan, math.nan, 0.01, 0.03), 3) == "inconclusive"


def test_comparisons_match_followups_md_and_plan():
    assert len(fr.COMPARISONS) == 20
    spec = importlib.util.spec_from_file_location("sp", ROOT / "scripts" / "sweep_plan.py")
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    import os
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        setups = {(j["dataset"], j["run_dir"].split("/")[2]) for j in sp.followup_jobs()}
    finally:
        os.chdir(cwd)
    for _, ds, x, y in fr.COMPARISONS:  # every compared setup is run by the plan
        assert (ds, x) in setups and (ds, y) in setups
