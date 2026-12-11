import json
from urllib.request import urlopen

import numpy as np

from arm_daily.analysis import pooled, programmed_timing, snapshot_plan
from arm_daily.controller import attach
from arm_daily.desktop import local_service, is_workbench_url
from arm_daily.pipeline import input_sources
from fpga_workbench import Archive
from arm_daily.store import Catalog


def test_desktop_service_uses_a_private_port_and_the_existing_catalog(tmp_path):
    catalog = Catalog(tmp_path / "archive.sqlite3")
    record = {"id": "r", "name": "existing record", "date": "2026-12-07", "started": "2026-12-07T09:00:00"}
    catalog.save(record, "hash", {}, {})
    with local_service(catalog, tmp_path, False) as origin, local_service(catalog, tmp_path, False) as other:
        assert origin != other
        assert is_workbench_url(origin, origin + "/")
        assert not is_workbench_url(origin, other + "/")
        with urlopen(origin + "/api/catalog", timeout=5) as response:
            assert json.load(response)["records"][0]["name"] == "existing record"


def test_pooled_weights_each_point_by_eligible_shots():
    counts = np.array([[[1, 0], [0, 9]], [[0, 0], [0, 0]]])
    result = pooled(counts)
    assert result["shots"] == [10, 0]
    assert result["probability"] == [[0.1, 0.9], [None, None]]


def test_snapshot_plan_keeps_actual_sparse_two_axis_point_order():
    source = {
        "project": {"shared_variables": {"t": {"value_type": "time"}, "f": {"unit": "MHz"}}},
        "scan": {"enabled": True, "points": [
            {"index": 1, "values": {"shared_variables.t.value": 10, "shared_variables.f.value": 15}},
            {"index": 2, "values": {"shared_variables.t.value": 20, "shared_variables.f.value": 16}},
        ]},
    }
    plan = snapshot_plan(source)
    assert plan["axes"][0]["unit"] == "ns"
    assert plan["axes"][1]["unit"] == "MHz"
    assert [point["index"] for point in plan["points"]] == [1, 2]
    assert len(plan["points"]) == 2


def test_review_preserves_previous_archive_and_deduplication(tmp_path):
    db = Catalog(tmp_path / "archive.sqlite")
    record = {"id": "r1", "name": "experiment", "date": "2026-12-05", "started": "2026-12-05T17:00:51"}
    assert not db.has("r1", "sha-1")
    assert db.save(record, "sha-1", {"results": [12]}, {}) == 1
    assert db.has("r1", "sha-1")
    assert not db.has("r1", "sha-2")
    assert db.save(record, "sha-1", {"results": [14]}, {}, note="review") == 2
    assert db.detail("r1", 1)["report"]["results"] == [12]
    assert db.detail("r1")["report"]["results"] == [14]
    assert json.loads(json.dumps(db.list()))[0]["date"] == record["date"]


def test_directory_at_experiment_root_is_discovered(tmp_path):
    folder = tmp_path / "20261205_170051 GHZ Whole"
    folder.mkdir()
    (folder / "session.json").write_text(
        json.dumps({"filename_timestamp_local": "2026-12-05T17:00:51+08:00"}), encoding="utf-8")
    assert list(input_sources(folder)) == [folder]
    archive = Archive(folder)
    try:
        run = archive.find("20261205_170051")
        assert run.name == folder.name
        assert run.started.date().isoformat() == "2026-12-05"
    finally:
        archive.close()


def test_resolved_project_archive_uses_original_timing():
    project = {"stages": [{"name": "Readout", "duration_ns": 50}]}
    snapshot = {"resolved_project": project, "scan": {"enabled": False, "duration_ns": 50}}
    assert snapshot_plan(snapshot)["stages"] == ["Readout"]
    assert programmed_timing(snapshot)["duration"] == 50


def test_older_revision_keeps_its_original_source(tmp_path):
    db = Catalog(tmp_path / "archive.sqlite")
    record = {"id": "r", "name": "run", "date": "2026-12-05", "started": "2026-12-05T17:00:51"}
    db.save(record | {"source": "a.rar"}, "a", {"status": "historical"}, {})
    db.save(record | {"source": "b.rar"}, "b", {"status": "imported"}, {})
    assert db.detail("r", 1)["source"] == "a.rar"
    assert db.detail("r", 1)["status"] == "historical"


def test_controller_count_link_rejects_a_different_capture():
    report = {"warnings": []}
    row = {"raw_sha256": "source", "shots": 10, "single_channels": [2],
           "counts": [{"single": [8, 9], "sites": [[8, 9]]}]}
    assert not attach(report, row, "different")
    assert attach(report, row, "source")
    assert report["batches"][0]["collective"][0]["shots"] == [9]
    assert report["batches"][0]["channels"][0]["members"] == [2]
