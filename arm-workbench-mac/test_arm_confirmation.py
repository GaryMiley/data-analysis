import numpy as np

from arm_daily.analysis import rate_record
from arm_daily.audit import audit_catalog
from arm_daily.confirmation import CONFIRMATION_REVISION, confirm_catalog, evidence_for
from arm_daily.store import Catalog


def test_confirmation_uses_distinct_results_and_does_not_mark_missing_answers(tmp_path):
    catalog = Catalog(tmp_path / "archive.sqlite")
    for ident, value in [("a", .25), ("b", .75)]:
        record = {"id": ident, "name": "same experiment", "date": "2026-12-05", "started": "2026-12-05"}
        catalog.save(record, ident, {"status": "imported", "plan": {"axes": []}, "batches": [
            {"id": "b0", "axes": [], "points": [[]], "trial_counts": [4], "collective": [
                {"metric": "survival", "shots": [4], "value": [value]}], "channels": [], "groups": []}]}, {})

    class IncompleteCodex:
        def confirm(self, rows):
            by_key = {row["key"]: row for row in rows}
            assert by_key["a:1"]["batches"][0]["series"][0]["range"] == [.25, .25]
            assert by_key["b:1"]["batches"][0]["series"][0]["range"] == [.75, .75]
            return {"a:1": {"verdict": "supported", "summary": "实测存活率为 0.25。", "limits": ["使用存活计数。"]}}

    outcome = confirm_catalog(catalog, IncompleteCodex(), workers=1)
    assert outcome["pending"] == outcome["confirmed"] == 1
    confirmation = catalog.detail("a")["report"]["confirmation"]
    assert confirmation["revision"] == CONFIRMATION_REVISION
    assert confirmation["summary"] == "实测存活率为 0.25。"
    assert "confirmation" not in catalog.detail("b")["report"]
    audit = audit_catalog(catalog, only_day="2026-12-05")["codex"]
    assert audit["confirmed"] == 1
    assert [item["id"] for item in audit["pending"]] == ["b"]


def test_confirmation_evidence_has_joint_populations_and_fit_units():
    report = {"batches": [{"id": "b0", "points": [[0], [15]], "trial_counts": [20, 20],
                          "collective": [{"metric": "states", "readout": 2, "shots": [20, 20],
                                          "states": ["00", "01", "10", "11"], "parity": [.5, -.2],
                                          "probability": [[.5, .1, .15, .25], [.1, .2, .4, .3]]}]}],
              "adaptive": [{"protocol": "parity", "batch": "b0", "readout": 2, "observable": "parity",
                            "fit": {"model": "cosine", "parameters": {"period": 100}, "units": {"period": "ns"},
                                    "points": 15, "aicc_gain": 10, "residuals": [.04, -.02]}}]}
    evidence = evidence_for("r:1", "actual", report)
    assert evidence["batches"][0]["series"][0]["populations"]["01"] == [.1, .2]
    assert evidence["fits"][0]["parameters"]["period"] == 100
    assert evidence["fits"][0]["units"]["period"] == "ns"
    assert evidence["fit_totals"]["parity"]["models"] == {"cosine": 1}
def test_codex_selects_missing_fit_and_finalizes_computed_result(tmp_path):
    catalog = Catalog(tmp_path / "archive.sqlite")
    x = np.arange(21) * 100
    counts = np.rint(300 * (.52 + .34 * np.cos(2*np.pi*x/620))).astype(int)
    row = {"label": "survival", "metric": "survival", **rate_record(counts, np.full(len(x), 300))}
    batch = {"id": "b0", "axes": [{"name": "manual", "unit": "ns"}], "points": [[int(t)] for t in x],
             "trial_counts": [300]*len(x), "collective": [row], "groups": [], "channels": []}
    catalog.save({"id": "r", "name": "missed", "date": "2026-12-05", "started": "2026-12-05"},
                 "r", {"status": "imported", "batches": [batch]}, {})

    class Codex:
        def confirm(self, rows):
            [case] = rows
            [curve] = case["batches"][0]["curves"]
            assert not curve["has_local_fit"]
            assert len(curve["samples_x_y_n"]) == 21
            return {case["key"]: {"verdict": "limited", "summary": "疑似漏拟合", "limits": [],
                                   "actions": [{"ref": curve["ref"], "observable": "survival",
                                                "protocol": "empirical_period", "reason": "有多个周期"}]}}

        def confirm_corrections(self, rows):
            [case] = rows
            [result] = case["corrections"]
            assert result["status"] == "computed"
            assert abs(result["fit"]["parameters"]["period"]-620) < 3
            return {case["key"]: {"verdict": "limited", "summary": "实测响应周期约 620 ns", "limits": []}}

    assert confirm_catalog(catalog, Codex())["corrections"] == {"computed": 1}
    saved = catalog.detail("r")["report"]["confirmation"]
    assert saved["summary"] == "实测响应周期约 620 ns"
    assert saved["corrections"][0]["fit"]["points"] == 21
