"""Runs without an API key: checks the deterministic tools recover every injected fault."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "agent"))
import tools

TRUTH = json.loads((pathlib.Path(__file__).resolve().parent.parent / "data" / "ground_truth.json").read_text())


def test_all_injected_faults_detected_no_false_positives():
    found = {p["site_id"] for p in tools.find_underperformers(threshold=0.95, days=14)}
    assert found == set(TRUTH), f"found {sorted(found)} vs truth {sorted(TRUTH)}"


def test_loss_start_within_3_days():
    from datetime import date
    for site, t in TRUTH.items():
        est = tools.estimate_loss_start(site)["loss_start_date"]
        assert est is not None, site
        gap = abs((date.fromisoformat(est) - date.fromisoformat(t["start_date"])).days)
        assert gap <= 3, (site, est, t["start_date"])


def test_work_order_is_always_a_draft():
    wo = tools.draft_work_order("TX-02", "inverter", "P1", ["inspect"])
    assert "requires human approval" in wo["work_order"]["status"]
