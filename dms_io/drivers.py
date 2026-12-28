"""Local driver profiles, immutable run archives, and complete-trip records."""
import csv
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def _parse_iso(value):
    try:
        return datetime.fromisoformat(value).timestamp()
    except (TypeError, ValueError):
        return 0.0


class DriverStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "profiles.sqlite3"
        with closing(self.connect()) as db, db:
            legacy = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trip_drivers'").fetchone() is None
            db.executescript("""
                CREATE TABLE IF NOT EXISTS drivers (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, normalized TEXT UNIQUE NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, driver_id TEXT NOT NULL REFERENCES drivers(id),
                    filename TEXT NOT NULL, started TEXT NOT NULL, replay INTEGER NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS by_driver ON runs(driver_id, started);
                CREATE TABLE IF NOT EXISTS trips (
                    id TEXT PRIMARY KEY, started TEXT NOT NULL, duration REAL NOT NULL,
                    segments INTEGER NOT NULL, filename TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trip_drivers (
                    trip_id TEXT NOT NULL REFERENCES trips(id) ON DELETE CASCADE,
                    driver_id TEXT NOT NULL REFERENCES drivers(id) ON DELETE CASCADE,
                    PRIMARY KEY (trip_id, driver_id)
                );
                CREATE TABLE IF NOT EXISTS face_templates (
                    driver_id TEXT PRIMARY KEY REFERENCES drivers(id),
                    sface_v1 BLOB NOT NULL
                );
            """)
            cols = [r[1] for r in db.execute("PRAGMA table_info(trips)")]
            if "completed" not in cols:
                db.execute("ALTER TABLE trips ADD COLUMN completed INTEGER NOT NULL DEFAULT 1")
            run_cols = {r[1] for r in db.execute("PRAGMA table_info(runs)")}
            if "trip_id" not in run_cols:
                db.execute("ALTER TABLE runs ADD COLUMN trip_id TEXT")
            if "trip_started" not in run_cols:
                db.execute("ALTER TABLE runs ADD COLUMN trip_started TEXT")
        # Only migrate pre-association databases. A guest trip with no links
        # must not acquire the next driver's identity on every restart.
        if legacy:
            self._backfill_trip_drivers()
        self.recover_unfinished()

    def connect(self):
        db = sqlite3.connect(self.db)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA secure_delete = ON")
        return db

    def templates(self):
        with closing(self.connect()) as db:
            return dict(db.execute("SELECT driver_id,sface_v1 FROM face_templates"))

    def add_face(self, driver_id, template):
        """First capture must never overwrite a concurrent enrollment."""
        with closing(self.connect()) as db, db:
            return db.execute("INSERT OR IGNORE INTO face_templates VALUES (?,?)",
                              (driver_id, template)).rowcount == 1

    def set_face(self, driver_id, template):
        with closing(self.connect()) as db, db:
            if template is None:
                db.execute("DELETE FROM face_templates WHERE driver_id=?", (driver_id,))
            else:
                db.execute("INSERT OR REPLACE INTO face_templates VALUES (?,?)",
                           (driver_id, template))

    def delete_profile(self, driver_id):
        """Remove identity and run associations, preserving local output files."""
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM face_templates WHERE driver_id=?", (driver_id,))
            db.execute("DELETE FROM trip_drivers WHERE driver_id=?", (driver_id,))
            db.execute("DELETE FROM runs WHERE driver_id=?", (driver_id,))
            return db.execute("DELETE FROM drivers WHERE id=?", (driver_id,)).rowcount == 1

    @staticmethod
    def _clean_name(name):
        if not isinstance(name, str):
            raise ValueError("请输入姓名或昵称")
        name = " ".join(name.split())
        if not 1 <= len(name) <= 32 or not name.isprintable():
            raise ValueError("请输入 1 到 32 个字符的姓名或昵称")
        return name

    def rename(self, driver_id, name):
        name = self._clean_name(name)
        with closing(self.connect()) as db, db:
            updated = db.execute("UPDATE drivers SET name=?, normalized=? WHERE id=?",
                                 (name, name.casefold(), driver_id))
            return {"id": driver_id, "name": name} if updated.rowcount else None

    def register(self, name, template=None):
        name = self._clean_name(name)
        driver = {"id": uuid.uuid4().hex, "name": name}
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO drivers VALUES (?,?,?)",
                       (driver["id"], name, name.casefold()))
            if template is not None:
                db.execute("INSERT INTO face_templates VALUES (?,?)", (driver["id"], template))
        return driver

    def profiles(self):
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute("SELECT id,name FROM drivers ORDER BY rowid")]

    def find(self, driver_id):
        with closing(self.connect()) as db:
            row = db.execute("SELECT id,name FROM drivers WHERE id=?", (driver_id,)).fetchone()
            return dict(row) if row else None

    def begin(self, driver_id, run_id, filename, replay, *, trip_id=None, trip_started=None):
        with closing(self.connect()) as db, db:
            db.execute("""INSERT OR IGNORE INTO runs
                          (id,driver_id,filename,started,replay,trip_id,trip_started)
                          VALUES (?,?,?,?,?,?,?)""",
                       (run_id, driver_id, filename, datetime.now(timezone.utc).isoformat(),
                        int(replay), trip_id, trip_started))

    def finish(self, run_id):
        with closing(self.connect()) as db, db:
            db.execute("UPDATE runs SET completed=1 WHERE id=?", (run_id,))

    def read_segment_events(self, segments):
        """Merge and time-sort all readable segment CSVs of one driving trip."""
        merged = []
        for _, path in segments or []:
            path = Path(path)
            if not path.is_file():
                continue
            try:
                with path.open(encoding="utf8", newline="") as src:
                    for row in csv.DictReader(src):
                        try:
                            t = float(row["time_sec"])
                        except (KeyError, TypeError, ValueError):
                            continue
                        merged.append((
                            t, row["time_sec"], row.get("event", ""), row.get("level", ""),
                            row.get("message", ""), row.get("evidence") or "",
                        ))
            except (OSError, csv.Error):
                continue
        merged.sort(key=lambda item: item[0])
        return merged

    def _write_trip_csv(self, trip_id, merged):
        folder = self.root / "trips" / trip_id
        folder.mkdir(parents=True, exist_ok=True)
        log = folder / "events.csv"
        with log.open("w", encoding="utf8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["time_sec", "event", "level", "message", "evidence"])
            for _, raw_t, ev, lv, msg, evid in merged:
                writer.writerow([raw_t, ev, lv, msg, evid])
        return log

    def _save_trip_row(self, trip_id, started, duration, seg_count, filename, completed, driver_ids, run_ids):
        with closing(self.connect()) as db, db:
            # Commit the archive and its segment completion flags together.
            db.executemany("UPDATE runs SET completed=1, trip_id=? WHERE id=?",
                           [(trip_id, rid) for rid in run_ids])
            db.execute("""
                INSERT INTO trips(id,started,duration,segments,filename,completed)
                VALUES (?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                    started=excluded.started, duration=excluded.duration,
                    segments=excluded.segments, filename=excluded.filename,
                    completed=excluded.completed
            """, (trip_id, started, round(float(duration or 0.0), 2), int(seg_count), filename, int(bool(completed))))
            db.execute("DELETE FROM trip_drivers WHERE trip_id=?", (trip_id,))
            if driver_ids:
                # Only link profiles that exist so foreign keys never fail.
                valid = db.execute(
                    f"SELECT id FROM drivers WHERE id IN ({','.join('?' * len(driver_ids))})",
                    list(driver_ids)).fetchall()
                db.executemany("INSERT OR IGNORE INTO trip_drivers VALUES (?,?)",
                               [(trip_id, row["id"]) for row in valid])

    def finish_trip(self, trip_id, started, duration, segments, filename, completed=True, driver_ids=None):
        """Persist one complete driving trip (idempotent on trip_id)."""
        # Repeated callbacks for the same segment must not duplicate events.
        segments = list(dict.fromkeys((rid, Path(path)) for rid, path in (segments or [])))
        rids = [rid for rid, _ in segments if rid]
        if len(rids) != len(set(rids)):
            raise ValueError("同一检测分段对应了不同日志")
        linked = set(driver_ids or ())
        with closing(self.connect()) as db, db:
            if rids:
                rows = db.execute(
                    f"SELECT id, driver_id, trip_id FROM runs WHERE id IN ({','.join('?' * len(rids))})",
                    rids).fetchall()
                if any(r["trip_id"] not in (None, trip_id) for r in rows):
                    raise ValueError("检测分段已属于其他行程，已阻止跨行程合并")
                linked.update(r["driver_id"] for r in rows)
        merged = self.read_segment_events(segments)
        log = self._write_trip_csv(trip_id, merged)
        self._save_trip_row(trip_id, started, duration, len(segments), filename, completed, linked, rids)
        return log

    def _backfill_trip_drivers(self):
        """Link historical trips (created before trip_drivers) to their participating drivers."""
        with closing(self.connect()) as db, db:
            linked_trips = {r[0] for r in db.execute("SELECT DISTINCT trip_id FROM trip_drivers")}
            trips = [dict(r) for r in db.execute("SELECT * FROM trips") if r[0] not in linked_trips]
            if not trips:
                return
            runs = [dict(r) for r in db.execute("SELECT id,driver_id,started FROM runs WHERE completed=1")]
        for trip in trips:
            t0 = _parse_iso(trip["started"])
            ids = {r["driver_id"] for r in runs
                   if t0 <= _parse_iso(r["started"]) <= t0 + float(trip["duration"] or 0)}
            with closing(self.connect()) as db, db:
                db.executemany("INSERT OR IGNORE INTO trip_drivers VALUES (?,?)",
                               [(trip["id"], did) for did in ids])

    def recover_unfinished(self):
        """Recover only segments with the same session ID together.

        Older runs lack this ID. Give each a stable archive ID instead of
        attributing another person's trip by proximity in time.
        """
        with closing(self.connect()) as db:
            orphans = db.execute("SELECT * FROM runs WHERE completed=0 ORDER BY started").fetchall()
        groups = {}
        for run in orphans:
            tid = run["trip_id"] or uuid.uuid5(uuid.NAMESPACE_URL, "dms-recover-trip:" + run["id"]).hex
            groups.setdefault(tid, []).append(run)
        for tid, runs in groups.items():
            started = runs[0]["trip_started"] or runs[0]["started"]
            start_ts = _parse_iso(started)
            segments = [(r["id"], self.root / r["driver_id"] / r["id"] / "events.csv")
                        for r in runs]
            merged = self.read_segment_events(segments)
            duration = merged[-1][0] if merged else 0.0
            if start_ts:
                for _, path in segments:
                    if path.is_file():
                        duration = max(duration, path.stat().st_mtime - start_ts)
            self._write_trip_csv(tid, merged)
            self._save_trip_row(tid, started, duration, len(runs), runs[0]["filename"],
                                False, {r["driver_id"] for r in runs}, [r["id"] for r in runs])
        if groups:
            print(f"[drivers] recovered {len(groups)} interrupted trip(s) into history", flush=True)

    def trip_duration(self, trip_id):
        with closing(self.connect()) as db:
            row = db.execute("SELECT duration FROM trips WHERE id=?", (trip_id,)).fetchone()
            return float(row["duration"]) if row else None

    def _decorate_trip(self, row):
        item = dict(row)
        item["trip_id"] = item["id"]
        item["ongoing"] = False
        item["replay"] = int(item["filename"] != "浏览器摄像头")
        log = self.root / "trips" / item["id"] / "events.csv"
        events = []
        if log.is_file():
            try:
                with log.open(encoding="utf8", newline="") as f:
                    events = list(csv.DictReader(f))
            except (OSError, csv.Error):
                events = []
        item["events"] = events
        return item

    def history(self, driver_id):
        """One record per complete driving trip in which this driver participated."""
        with closing(self.connect()) as db:
            rows = [r for r in db.execute(
                """SELECT t.* FROM trips t JOIN trip_drivers td ON td.trip_id = t.id
                   WHERE td.driver_id=? AND (t.filename!='浏览器摄像头' OR t.duration>0)
                   ORDER BY t.started DESC LIMIT 50""",
                (driver_id,))]
        return [self._decorate_trip(r) for r in rows]

    def delete_records(self, driver_id, trip_ids):
        """Unlink the exact selection atomically, preserving shared trips and raw files."""
        with closing(self.connect()) as db, db:
            removed = db.executemany("DELETE FROM trip_drivers WHERE driver_id=? AND trip_id=?",
                                     [(driver_id, tid) for tid in trip_ids])
            if removed.rowcount != len(trip_ids):
                db.rollback()
                return False
            # Leaving an unlinked row would let startup backfill restore it.
            db.executemany("""DELETE FROM trips WHERE id=? AND NOT EXISTS
                           (SELECT 1 FROM trip_drivers WHERE trip_id=trips.id)""",
                           [(tid,) for tid in trip_ids])
            return True

    def segment_history(self, driver_id):
        """Legacy per-driver segment list (kept for diagnostics)."""
        with closing(self.connect()) as db:
            runs = [dict(r) for r in db.execute(
                "SELECT * FROM runs WHERE driver_id=? ORDER BY started DESC LIMIT 50", (driver_id,))]
        for run in runs:
            log = self.root / run["driver_id"] / run["id"] / "events.csv"
            run["events"] = []
            if log.is_file():
                with log.open(encoding="utf8", newline="") as f:
                    run["events"] = list(csv.DictReader(f))
        return runs

    def trips(self):
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute(
                """SELECT * FROM trips WHERE filename!='浏览器摄像头' OR duration>0
                   ORDER BY started DESC LIMIT 50""")]

    def trip_log(self, trip_id):
        with closing(self.connect()) as db:
            row = db.execute("SELECT id FROM trips WHERE id=?", (trip_id,)).fetchone()
        return self.root / "trips" / row["id"] / "events.csv" if row else None

    def completed_log(self, driver_id, run_id):
        # Accept either a trip id or a legacy segment run id owned by this driver.
        with closing(self.connect()) as db:
            trip = db.execute(
                """SELECT t.id FROM trips t JOIN trip_drivers td ON td.trip_id = t.id
                   WHERE t.id=? AND td.driver_id=?""",
                (run_id, driver_id)).fetchone()
            if trip:
                return self.root / "trips" / trip["id"] / "events.csv"
            row = db.execute("SELECT id FROM runs WHERE driver_id=? AND id=? AND completed=1",
                             (driver_id, run_id)).fetchone()
        return self.root / driver_id / row["id"] / "events.csv" if row else None
