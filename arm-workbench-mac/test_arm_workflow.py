from hashlib import sha256
from io import BytesIO
import json
import time
from zipfile import ZipFile

import numpy as np
import pytest

from arm_daily.adaptive import analyze_scans
from arm_daily.analysis import states_record
from arm_daily.audit import audit_catalog
from arm_daily.pipeline import input_sources
from arm_daily.questions import ask_question
from arm_daily.store import Catalog
from arm_daily.web import make_app
from arm_daily.workflow import describe, local_request, revise, wilson


def test_audit_exposes_unrecognized_periodic_data_and_unprocessed_versions(tmp_path):
    catalog = Catalog(tmp_path / "archive.sqlite3")
    x = list(range(0, 2100, 100))
    counts = np.rint(300 * (.52 + .3 * np.cos(2 * np.pi * np.asarray(x) / 620))).astype(int)
    axis = {"name": "manual_duration", "unit": "ns"}
    report = {"status": "imported", "plan": {}, "batches": [{
        "id": "scan", "points": [[value] for value in x], "axes": [axis], "trial_counts": [300]*len(x),
        "collective": [{"metric": "survival", "label": "survival", "counts": counts.tolist(),
                        "value": (counts/300).tolist(), "shots": [300]*len(x)}],
    }]}
    run = {"id": "run", "name": "test_scan", "date": "2026-11-19", "started": "2026-11-19T15:00:00"}
    catalog.save(run, "legacy", report, {})
    assert audit_catalog(catalog)["batches"] == {"pending": 1}
    analyze_scans(report)
    catalog.save(run, "new", report, {})
    result = audit_catalog(catalog, only_day="2026-11-19")
    assert result["batches"] == {"review_shape": 1}
    [entry] = result["issues"][0]["batches"]
    assert entry["candidate"]["period"] == pytest.approx(620, rel=.02)
    assert not report["adaptive"]


def test_folder_import_skips_macos_resource_forks(tmp_path):
    real = tmp_path / "20261119.rar"
    real.touch()
    (tmp_path / "._20261119.rar").touch()
    assert list(input_sources(tmp_path)) == [real]


def fixture(catalog):
    def outcome(readout, counts):
        return {"label": "pair", "members": [2, 3], "readout": readout, "metric": "states",
                **states_record([counts], 2)}
    batches = [{
        "id": f"group-{i}", "source": "fixture", "axes": [], "points": [[]], "trial_counts": [20],
        "collective": [],
        "groups": [outcome(1, [10, 0, 0, 10]), outcome(2, [0, 5, 5, 0])], "channels": [], "warnings": [],
    } for i in range(7)]
    record = {"id": "fixture", "name": "Bell fixture", "date": "2026-12-10", "started": "2026-12-10T01:00:00",
              "source": "fixture.zip"}
    catalog.save(record, sha256(b"fixture").hexdigest(), {"status": "imported", "kind": "statistics", "plan": {},
                 "channels": [2, 3], "groups": {"pair": [2, 3]}, "batches": batches, "warnings": []}, {})
    return catalog.detail("fixture", include_snapshot=True)


def test_local_request_does_not_use_codex_for_explicit_filter():
    assert local_request("只看第 2 次读出") == {"readouts": [2]}
    assert local_request("请排除通道 02、03") == {"exclude_channels": [2, 3]}
    assert local_request("你觉得应不应该排除通道 02") is None


def test_circuit_profile_uses_joint_denominator_and_preserves_original(tmp_path):
    catalog = Catalog(tmp_path / "data.db")
    base = fixture(catalog)
    assert revise(catalog, base, {"readouts": [2], "circuit": {"initial": "11", "basis": "Z",
                  "targets": ["00", "11"]}}, "configure") == 2
    updated = catalog.detail("fixture", 2)
    stats = describe(updated["report"])
    assert stats["primary"]["target"]["value"] == 0
    assert stats["primary"]["target"]["effective"] == 10
    assert stats["primary"]["target"]["interval"][1] > 0
    assert catalog.detail("fixture", 1)["report"] == base["report"]
    assert updated["report"]["reanalysis"]["base_version"] == 1
    assert not updated["report"]["reanalysis"]["before_after"]["same_observable"]
    assert wilson(10, 10)[0] < 1


def test_codex_can_request_later_batch_data_and_only_cite_valid_windows(tmp_path):
    base = fixture(Catalog(tmp_path / "data.db"))
    ref = "group-6/groups/1"
    class Stub:
        def _run(self, payload, prompt, schema):
            context = payload[0]
            if "index" in context:
                assert context["index"][-1]["batch"] == "group-6"
                return [{"key": context["key"], "requests": [{"ref": ref, "start": 0, "limit": 100}]}]
            assert context["windows"][ref+"@0"]["denominator"] == [10]
            return [{"key": context["key"], "answer": "第七批有效分母为 10。",
                     "limits": [], "evidence": [ref+"@0", "invalid"]}]
    result = ask_question(Stub(), base, "第七批第二次读出")
    assert result["evidence"] == [ref+"@0"]


def test_api_reanalysis_evidence_and_export_without_codex(tmp_path):
    catalog = Catalog(tmp_path / "data.db")
    fixture(catalog)
    client = make_app(catalog, tmp_path, False).test_client()
    data = client.get("/api/catalog").json
    assert not data["codex"]
    headers = {"X-ARM-Session": data["token"]}
    response = client.post("/api/run/fixture/review", json={"version": 1, "note": "只看第 2 次读出"}, headers=headers)
    assert response.status_code == 202
    for _ in range(100):
        job = client.get("/api/job").json
        if not job["active"]:
            break
        time.sleep(.01)
    assert not job["error"]
    assert job["outcome"]["version"] == 2
    result = client.get("/api/run/fixture/evidence?version=2&ref=group-6/groups/0").json
    assert result["counts"] == [[0, 5, 5, 0]]
    exported = client.get("/api/run/fixture/export?version=2")
    assert exported.status_code == 200
    with ZipFile(BytesIO(exported.data)) as z:
        assert set(z.namelist()) == {"summary.pdf", "counts.csv", "result.json", "result.png"}
        assert z.read("summary.pdf").startswith(b"%PDF")
        assert b"group-6/groups/0" in z.read("counts.csv")


def test_start_processing_reviews_only_the_chosen_archive_and_resumes_without_duplicates(tmp_path):
    catalog = Catalog(tmp_path / "data.db")
    fixture(catalog)
    archive = tmp_path / "run.zip"
    with ZipFile(archive, "w") as file:
        file.writestr("20261209_105020 run/session.json", json.dumps({
            "session_id": "chosen-run", "filename_timestamp_local": "2026-12-09T10:50:20+08:00"}))
    seen = []

    class Codex:
        def confirm(self, rows):
            seen.extend(row["name"] for row in rows)
            return {row["key"]: {"verdict": "needs_review", "summary": "缺少保存的读出", "limits": [], "actions": []}
                    for row in rows}

    client = make_app(catalog, tmp_path, codex_factory=Codex).test_client()
    headers = {"X-ARM-Session": client.get("/api/catalog").json["token"]}
    for expected in (1, 0):
        assert client.post("/api/process", json={"root": str(archive)}, headers=headers).status_code == 202
        for _ in range(100):
            job = client.get("/api/job").json
            if not job["active"]:
                break
            time.sleep(.02)
        assert not job["error"]
        assert job["outcome"]["confirmation"]["confirmed"] == expected
    assert seen == ["20261209_105020 run"]
    assert client.get("/api/audit?day=2026-12-09").json["codex"]["confirmed"] == 1
    assert "confirmation" not in catalog.detail("fixture")["report"]


def test_execution_mapping_restarts_scan_after_partial_execution():
    from fpga_workbench import Batch

    meta = {"statistics_storage": {"indexing": "selected-cells-v1", "cells": 5},
            "layout": {"mapping_format": "scan-executions-v1", "segments": [
                {"axes": [{"target": "tau", "unit": "ns"}],
                 "points": [{"values": {"tau": value}} for value in (10, 20, 30)],
                 "per_point": 1, "trials": 5, "execution_trials": [2, 3]}]}}
    entry = {"id": "b", "segment": 0, "result_cell_start": 0, "result_cell_stop": 5,
             "trial_start": 0, "trial_stop": 5}
    assert Batch(meta, entry).point_index.tolist() == [0, 1, 0, 1, 2]


def test_circuit_exports_user_specified_ideal_in_bit_order(tmp_path):
    catalog = Catalog(tmp_path / "data.db")
    data = fixture(catalog)
    version = revise(catalog, data, {"readouts": [1], "circuit": {"initial": "11", "basis": "Z",
                    "targets": ["11", "00"], "weights": [0.7, 0.3]}}, "set ideal")
    stats = describe(catalog.detail("fixture", version)["report"])
    assert [row["ideal"] for row in stats["primary"]["population"]] == [0.3, 0, 0, 0.7]
