"""Engine 120: SQLite persistence store with PK/FK, atomic calibration, and idempotency."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from physioadapt.models import (
    BaselineState,
    CalibrationUpdate,
    DailyInput,
    ModelState,
    QualifiedMetric,
    SessionRecord,
    utc_now_iso,
)


class PhysioAdaptStore:
    """Local SQLite store for users, daily inputs, qualified metrics, sessions, and models."""

    def __init__(self, db_path: str | Path = "data/generated/physioadapt.db") -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> PhysioAdaptStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                profile_type TEXT NOT NULL DEFAULT 'synthetic',
                timezone TEXT NOT NULL DEFAULT 'UTC',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS daily_inputs (
                user_id TEXT NOT NULL,
                date TEXT NOT NULL,
                resting_hr_bpm REAL,
                hrv_ms REAL,
                sleep_hours REAL,
                sleep_quality REAL,
                acute_load REAL,
                chronic_load REAL,
                context TEXT NOT NULL DEFAULT 'morning',
                quality_flags_json TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (user_id, date),
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS raw_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                session_id TEXT,
                red REAL,
                infrared REAL,
                ax REAL,
                ay REAL,
                az REAL,
                thermistor_adc REAL,
                fault_label TEXT,
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS qualified_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                session_id TEXT,
                timestamp TEXT NOT NULL,
                metric TEXT NOT NULL,
                value REAL,
                unit TEXT NOT NULL,
                confidence REAL NOT NULL,
                valid INTEGER NOT NULL,
                rejection_reason TEXT NOT NULL,
                simulated INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS baseline_state (
                user_id TEXT NOT NULL,
                date TEXT NOT NULL,
                rolling_means_json TEXT NOT NULL,
                variability_json TEXT NOT NULL,
                percentiles_json TEXT NOT NULL,
                strain_index REAL NOT NULL,
                load_excess REAL NOT NULL,
                model_version TEXT NOT NULL,
                PRIMARY KEY (user_id, date),
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS model_state (
                user_id TEXT PRIMARY KEY,
                version INTEGER NOT NULL,
                w0 REAL NOT NULL,
                w1 REAL NOT NULL,
                w2 REAL NOT NULL,
                capacity_params_json TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL,
                last_session_id TEXT,
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS model_history (
                user_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                w0 REAL NOT NULL,
                w1 REAL NOT NULL,
                w2 REAL NOT NULL,
                session_id TEXT,
                error REAL,
                reason TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, version),
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                date TEXT NOT NULL,
                activity TEXT NOT NULL,
                duration_min INTEGER NOT NULL,
                intensity TEXT NOT NULL,
                pre_capacity REAL NOT NULL,
                predicted_cost REAL NOT NULL,
                strain_index REAL NOT NULL,
                load_excess REAL NOT NULL,
                feature_vector_json TEXT NOT NULL,
                model_version INTEGER NOT NULL,
                avg_hr REAL,
                hr_end REAL,
                hr_60s REAL,
                observed_cost REAL,
                error REAL,
                quality_status TEXT NOT NULL,
                calibrated INTEGER NOT NULL DEFAULT 0,
                event_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS processed_events (
                event_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                processed_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );
            """
        )
        self._conn.commit()

    def ensure_user(
        self,
        user_id: str,
        initial_weights: tuple[float, float, float] = (1.00, 0.30, 0.20),
        profile_type: str = "synthetic",
        timezone: str = "UTC",
    ) -> ModelState:
        now = utc_now_iso()
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO users (user_id, profile_type, timezone, created_at) VALUES (?, ?, ?, ?)",
                (user_id, profile_type, timezone, now),
            )
            cur = self._conn.execute("SELECT * FROM model_state WHERE user_id = ?", (user_id,))
            row = cur.fetchone()
            if row is None:
                w0, w1, w2 = initial_weights
                self._conn.execute(
                    """
                    INSERT INTO model_state (user_id, version, w0, w1, w2, capacity_params_json, updated_at, last_session_id)
                    VALUES (?, 1, ?, ?, ?, '{}', ?, NULL)
                    """,
                    (user_id, w0, w1, w2, now),
                )
                self._conn.execute(
                    """
                    INSERT INTO model_history (user_id, version, w0, w1, w2, session_id, error, reason, updated_at)
                    VALUES (?, 1, ?, ?, ?, NULL, NULL, 'initial', ?)
                    """,
                    (user_id, w0, w1, w2, now),
                )
                return ModelState(user_id=user_id, version=1, w0=w0, w1=w1, w2=w2, updated_at=now)
        return self._row_to_model(row)

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> ModelState:
        return ModelState(
            user_id=str(row["user_id"]),
            version=int(row["version"]),
            w0=float(row["w0"]),
            w1=float(row["w1"]),
            w2=float(row["w2"]),
            updated_at=str(row["updated_at"]),
            last_session_id=row["last_session_id"],
        )

    def get_model_state(self, user_id: str) -> ModelState | None:
        row = self._conn.execute("SELECT * FROM model_state WHERE user_id = ?", (user_id,)).fetchone()
        return self._row_to_model(row) if row else None

    def upsert_daily_input(self, daily: DailyInput) -> None:
        self.ensure_user(daily.user_id)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO daily_inputs (
                    user_id, date, resting_hr_bpm, hrv_ms, sleep_hours, sleep_quality,
                    acute_load, chronic_load, context, quality_flags_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, date) DO UPDATE SET
                    resting_hr_bpm=excluded.resting_hr_bpm,
                    hrv_ms=excluded.hrv_ms,
                    sleep_hours=excluded.sleep_hours,
                    sleep_quality=excluded.sleep_quality,
                    acute_load=excluded.acute_load,
                    chronic_load=excluded.chronic_load,
                    context=excluded.context,
                    quality_flags_json=excluded.quality_flags_json
                """,
                (
                    daily.user_id,
                    daily.date,
                    daily.resting_hr_bpm,
                    daily.hrv_ms,
                    daily.sleep_hours,
                    daily.sleep_quality,
                    daily.acute_load,
                    daily.chronic_load,
                    daily.context,
                    json.dumps(daily.quality_flags),
                ),
            )

    def get_daily_history(self, user_id: str, before_date: str | None = None) -> list[DailyInput]:
        if before_date is not None:
            rows = self._conn.execute(
                "SELECT * FROM daily_inputs WHERE user_id = ? AND date < ? ORDER BY date ASC",
                (user_id, before_date),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM daily_inputs WHERE user_id = ? ORDER BY date ASC",
                (user_id,),
            ).fetchall()
        return [
            DailyInput(
                user_id=str(r["user_id"]),
                date=str(r["date"]),
                resting_hr_bpm=r["resting_hr_bpm"],
                hrv_ms=r["hrv_ms"],
                sleep_hours=r["sleep_hours"],
                sleep_quality=r["sleep_quality"],
                acute_load=r["acute_load"],
                chronic_load=r["chronic_load"],
                context=str(r["context"]),
                quality_flags=json.loads(r["quality_flags_json"] or "{}"),
            )
            for r in rows
        ]

    def save_qualified_metrics(
        self,
        user_id: str,
        metrics: dict[str, QualifiedMetric],
        session_id: str | None = None,
    ) -> None:
        self.ensure_user(user_id)
        with self._conn:
            for name, m in metrics.items():
                self._conn.execute(
                    """
                    INSERT INTO qualified_metrics (
                        user_id, session_id, timestamp, metric, value, unit,
                        confidence, valid, rejection_reason, simulated
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        session_id,
                        m.timestamp,
                        m.metric or name,
                        m.value,
                        m.unit,
                        m.confidence,
                        1 if m.valid else 0,
                        m.reason,
                        1 if m.simulated else 0,
                    ),
                )

    def save_baseline_state(
        self,
        baseline: BaselineState,
        strain_index: float,
        load_excess: float,
    ) -> None:
        self.ensure_user(baseline.user_id)
        means = {k: v.mean for k, v in baseline.metrics.items()}
        vars_ = {k: v.std for k, v in baseline.metrics.items()}
        pcts = {k: {"p25": v.p25, "p75": v.p75, "iqr": v.iqr} for k, v in baseline.metrics.items()}
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO baseline_state (
                    user_id, date, rolling_means_json, variability_json, percentiles_json,
                    strain_index, load_excess, model_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, date) DO UPDATE SET
                    rolling_means_json=excluded.rolling_means_json,
                    variability_json=excluded.variability_json,
                    percentiles_json=excluded.percentiles_json,
                    strain_index=excluded.strain_index,
                    load_excess=excluded.load_excess,
                    model_version=excluded.model_version
                """,
                (
                    baseline.user_id,
                    baseline.date,
                    json.dumps(means),
                    json.dumps(vars_),
                    json.dumps(pcts),
                    float(strain_index),
                    float(load_excess),
                    baseline.model_version,
                ),
            )

    def persist_pre_session(self, record: SessionRecord) -> None:
        """Persist pre-session prediction before observing session outcome (idempotent)."""
        self.ensure_user(record.user_id)
        with self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO sessions (
                    session_id, user_id, date, activity, duration_min, intensity,
                    pre_capacity, predicted_cost, strain_index, load_excess,
                    feature_vector_json, model_version, quality_status, calibrated,
                    event_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    record.session_id,
                    record.user_id,
                    record.date,
                    record.activity,
                    int(record.duration_min),
                    record.intensity,
                    float(record.pre_capacity),
                    float(record.predicted_cost),
                    float(record.strain_index),
                    float(record.load_excess),
                    json.dumps(list(record.feature_vector)),
                    int(record.model_version),
                    record.quality_status,
                    record.event_id,
                    record.created_at,
                ),
            )

    def get_session(self, session_id: str) -> SessionRecord | None:
        r = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return self._row_to_session(r) if r else None

    def get_sessions(self, user_id: str) -> list[SessionRecord]:
        rows = self._conn.execute(
            "SELECT * FROM sessions WHERE user_id = ? ORDER BY date ASC, created_at ASC",
            (user_id,),
        ).fetchall()
        return [self._row_to_session(r) for r in rows]

    def get_consumed_load(self, user_id: str, date: str) -> float:
        """Sum observed (or predicted if pending) session load once per session to avoid double counting."""
        row = self._conn.execute(
            """
            SELECT COALESCE(SUM(
                CASE WHEN observed_cost IS NOT NULL THEN observed_cost ELSE predicted_cost END
            ), 0.0) AS total
            FROM sessions
            WHERE user_id = ? AND date = ? AND quality_status != 'rejected'
            """,
            (user_id, date),
        ).fetchone()
        return float(row["total"]) if row else 0.0

    def is_event_processed(self, event_id: str) -> bool:
        if not event_id:
            return False
        row = self._conn.execute("SELECT 1 FROM processed_events WHERE event_id = ?", (event_id,)).fetchone()
        return row is not None

    def commit_session_and_calibration(
        self,
        *,
        session_id: str,
        user_id: str,
        event_id: str,
        avg_hr: float | None,
        hr_end: float | None,
        hr_60s: float | None,
        observed_cost: float | None,
        error: float | None,
        quality_status: str,
        new_model_state: ModelState,
        calibration: CalibrationUpdate,
    ) -> None:
        """Atomically persist session observation and calibration update in one SQLite transaction."""
        now = utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                UPDATE sessions SET
                    avg_hr = ?,
                    hr_end = ?,
                    hr_60s = ?,
                    observed_cost = ?,
                    error = ?,
                    quality_status = ?,
                    calibrated = CASE WHEN ? = 1 THEN 1 ELSE calibrated END,
                    event_id = ?
                WHERE session_id = ? AND user_id = ?
                """,
                (
                    avg_hr,
                    hr_end,
                    hr_60s,
                    observed_cost,
                    error,
                    quality_status,
                    1 if calibration.applied else 0,
                    event_id,
                    session_id,
                    user_id,
                ),
            )
            if event_id:
                self._conn.execute(
                    "INSERT OR IGNORE INTO processed_events (event_id, session_id, processed_at) VALUES (?, ?, ?)",
                    (event_id, session_id, now),
                )
            if calibration.applied:
                self._conn.execute(
                    """
                    UPDATE model_state
                    SET version = ?, w0 = ?, w1 = ?, w2 = ?, updated_at = ?, last_session_id = ?
                    WHERE user_id = ?
                    """,
                    (
                        new_model_state.version,
                        new_model_state.w0,
                        new_model_state.w1,
                        new_model_state.w2,
                        now,
                        session_id,
                        user_id,
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO model_history (user_id, version, w0, w1, w2, session_id, error, reason, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        new_model_state.version,
                        new_model_state.w0,
                        new_model_state.w1,
                        new_model_state.w2,
                        session_id,
                        error,
                        calibration.reason,
                        now,
                    ),
                )

    def reset_user(self, user_id: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM users WHERE user_id = ?", (user_id,))

    def get_model_history(self, user_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM model_history WHERE user_id = ? ORDER BY version ASC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def export_user_snapshot(self, user_id: str) -> dict[str, Any]:
        """Export a compact JSON-serializable state snapshot for cross-language parity/reporting."""
        model = self.get_model_state(user_id)
        sessions = self.get_sessions(user_id)
        daily = self.get_daily_history(user_id)
        return {
            "exported_at": utc_now_iso(),
            "user_id": user_id,
            "model_state": model.to_dict() if model else None,
            "model_history": self.get_model_history(user_id),
            "daily_inputs": [d.to_dict() for d in daily],
            "sessions": [s.to_dict() for s in sessions],
        }

    @staticmethod
    def _row_to_session(r: sqlite3.Row) -> SessionRecord:
        fv = json.loads(r["feature_vector_json"])
        return SessionRecord(
            session_id=str(r["session_id"]),
            user_id=str(r["user_id"]),
            date=str(r["date"]),
            activity=str(r["activity"]),
            duration_min=int(r["duration_min"]),
            intensity=str(r["intensity"]),
            pre_capacity=float(r["pre_capacity"]),
            predicted_cost=float(r["predicted_cost"]),
            strain_index=float(r["strain_index"]),
            load_excess=float(r["load_excess"]),
            feature_vector=(float(fv[0]), float(fv[1]), float(fv[2])),
            model_version=int(r["model_version"]),
            avg_hr=r["avg_hr"],
            hr_end=r["hr_end"],
            hr_60s=r["hr_60s"],
            observed_cost=r["observed_cost"],
            error=r["error"],
            quality_status=str(r["quality_status"]),
            calibrated=bool(r["calibrated"]),
            event_id=str(r["event_id"] or ""),
            created_at=str(r["created_at"]),
        )
