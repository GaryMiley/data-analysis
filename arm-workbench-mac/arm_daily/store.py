"""Atomic, versioned experiment catalog."""

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sqlite3


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class Catalog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, day TEXT NOT NULL,
                    started TEXT NOT NULL, source TEXT NOT NULL, status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS revisions (
                    id TEXT NOT NULL REFERENCES runs(id), version INTEGER NOT NULL,
                    fingerprint TEXT NOT NULL, report TEXT NOT NULL, snapshot TEXT NOT NULL,
                    note TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (id, version)
                );
                CREATE INDEX IF NOT EXISTS by_fingerprint ON revisions(id, fingerprint);
                CREATE INDEX IF NOT EXISTS by_day ON runs(day, started);
                CREATE TABLE IF NOT EXISTS sources (
                    path TEXT PRIMARY KEY, size INTEGER, mtime INTEGER, outcome TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS questions (
                    question_id INTEGER PRIMARY KEY, id TEXT NOT NULL, version INTEGER NOT NULL,
                    result TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(id, version) REFERENCES revisions(id, version)
                );
                CREATE INDEX IF NOT EXISTS questions_by_version ON questions(id, version, question_id);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def has(self, ident, fingerprint):
        with self.connect() as db:
            return db.execute(
                "SELECT 1 FROM revisions WHERE id=? AND fingerprint=?", (ident, fingerprint)
            ).fetchone() is not None

    def save(self, record, fingerprint, report, snapshot, note="", *, expected_version=None):
        ident = record["id"]
        provenance = {key: record[key] for key in ("name", "date", "started", "source") if key in record}
        report = report | {"provenance": provenance}
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not note:
                old = db.execute(
                    "SELECT MAX(version) FROM revisions WHERE id=? AND fingerprint=?", (ident, fingerprint)
                ).fetchone()[0]
                if old:
                    return old
            current = db.execute("SELECT COALESCE(MAX(version),0) FROM revisions WHERE id=?", (ident,)).fetchone()[0]
            if expected_version is not None and current != expected_version:
                return None
            db.execute("""
                INSERT INTO runs VALUES(?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET name=excluded.name, day=excluded.day,
                    started=excluded.started, source=excluded.source, status=excluded.status
            """, (ident, record["name"], record["date"], record["started"], record.get("source", ""),
                  report.get("status", "complete")))
            db.execute("INSERT INTO revisions(id,version,fingerprint,report,snapshot,note) VALUES(?,?,?,?,?,?)",
                       (ident, current + 1, fingerprint, encode(report), encode(snapshot), note))
            return current + 1

    def list(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute("""
                SELECT id,name,day AS date,started,source,status FROM runs ORDER BY day DESC,started DESC,name
            """)]

    def detail(self, ident, version=None, include_snapshot=False):
        with self.connect() as db:
            run = db.execute("SELECT id,name,day AS date,started,source,status FROM runs WHERE id=?", (ident,)).fetchone()
            if run is None:
                return None
            versions = list(db.execute("SELECT version,note,created FROM revisions WHERE id=? ORDER BY version", (ident,)))
            active = versions[-1]["version"] if version is None else version
            row = db.execute("SELECT * FROM revisions WHERE id=? AND version=?", (ident, active)).fetchone()
            if row is None:
                return None
            report = json.loads(row["report"])
            result = dict(run) | report.get("provenance", {}) | {
                "status": report.get("status", run["status"]), "version": active,
                "versions": [dict(item) for item in versions], "report": report, "fingerprint": row["fingerprint"]}
            if include_snapshot:
                result["snapshot"] = json.loads(row["snapshot"])
            return result

    def add_question(self, ident, version, answer):
        with self.connect() as db:
            db.execute("INSERT INTO questions(id,version,result) VALUES(?,?,?)", (ident, version, encode(answer)))

    def latest_question(self, ident, version):
        with self.connect() as db:
            row = db.execute("""
                SELECT result FROM questions WHERE id=? AND version=? ORDER BY question_id DESC LIMIT 1
            """, (ident, version)).fetchone()
            return json.loads(row["result"]) if row else None

    def record_source(self, path, stat, outcome):
        with self.connect() as db:
            db.execute("REPLACE INTO sources VALUES(?,?,?,?)",
                       (str(path), stat.st_size, stat.st_mtime_ns, encode(outcome)))

    def source(self, path, stat):
        with self.connect() as db:
            row = db.execute("SELECT outcome FROM sources WHERE path=? AND size=? AND mtime=?",
                             (str(path), stat.st_size, stat.st_mtime_ns)).fetchone()
            return json.loads(row["outcome"]) if row else None

    def unresolved(self, earliest=""):
        with self.connect() as db:
            rows = db.execute("""
                SELECT r.id, r.name, v.version, v.report FROM runs r JOIN revisions v
                ON r.id=v.id AND v.version=(SELECT MAX(version) FROM revisions WHERE id=r.id)
                WHERE r.day>=? AND json_extract(v.report,'$.interpretation') IS NULL
                ORDER BY r.day DESC
            """, (earliest,))
            for row in rows:
                yield row["id"], row["name"], row["version"], json.loads(row["report"])

    def annotate(self, ident, version, report):
        with self.connect() as db:
            db.execute("UPDATE revisions SET report=? WHERE id=? AND version=?", (encode(report), ident, version))

    def pending_confirmation(self, earliest, marker, *, only_day="", run_prefix="", run_ids=None):
        selected = encode(sorted(run_ids)) if run_ids is not None else None
        with self.connect() as db:
            rows = db.execute("""
                SELECT r.id,r.name,v.version,v.report FROM runs r JOIN revisions v
                ON r.id=v.id AND v.version=(SELECT MAX(version) FROM revisions WHERE id=r.id)
                WHERE r.day>=? AND COALESCE(json_extract(v.report,'$.confirmation.revision'),0)<>?
                  AND (?='' OR r.day=?)
                  AND (?='' OR substr(r.name,1,length(?))=?)
                  AND (? IS NULL OR r.id IN (SELECT value FROM json_each(?)))
                ORDER BY r.day DESC,r.started DESC
            """, (earliest, marker, only_day, only_day, run_prefix, run_prefix, run_prefix, selected, selected))
            for row in rows:
                yield row["id"], row["name"], row["version"], row["report"], json.loads(row["report"])

    def add_confirmation(self, ident, version, fingerprint, confirmation):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT report FROM revisions WHERE id=? AND version=?", (ident, version)).fetchone()
            if current is None or sha256(current[0].encode()).digest() != fingerprint:
                return False
            row = db.execute("""
                UPDATE revisions SET report=json_set(report,'$.confirmation',json(?))
                WHERE id=? AND version=?
                  AND version=(SELECT MAX(version) FROM revisions WHERE id=?)
            """, (encode(confirmation), ident, version, ident))
            return row.rowcount == 1

    def legacy_ids(self):
        with self.connect() as db:
            return [row[0] for row in db.execute("""
                SELECT r.id FROM runs r JOIN revisions v
                ON r.id=v.id AND v.version=(SELECT MAX(version) FROM revisions WHERE id=r.id)
                WHERE json_type(v.snapshot,'$.resolved_project')='object'
                  AND json_array_length(v.report,'$.plan.stages')=0
            """)]
