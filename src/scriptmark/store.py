"""SQLite session store: assessments, graded scripts, teacher overrides and the audit trail."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from scriptmark.models import (
    AnswerKey,
    AuditAction,
    AuditEvent,
    Override,
    ScriptResult,
    new_id,
    utcnow,
)

MIGRATIONS: list[str] = [
    """
    CREATE TABLE assessments (
        assessment_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        key_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE scripts (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        script_id TEXT NOT NULL UNIQUE,
        assessment_id TEXT NOT NULL REFERENCES assessments(assessment_id) ON DELETE CASCADE,
        student_ref TEXT NOT NULL DEFAULT '',
        result_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX idx_scripts_assessment ON scripts(assessment_id, created_at, seq);
    CREATE TABLE audit (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id TEXT NOT NULL UNIQUE,
        script_id TEXT NOT NULL,
        question_id TEXT,
        action TEXT NOT NULL,
        before_json TEXT NOT NULL,
        after_json TEXT NOT NULL,
        actor TEXT NOT NULL,
        at TEXT NOT NULL
    );
    CREATE INDEX idx_audit_script ON audit(script_id, seq);
    """,
]


class Assessment(BaseModel):
    assessment_id: str = Field(default_factory=new_id)
    title: str
    key: AnswerKey
    created_at: datetime = Field(default_factory=utcnow)


def _ext_for(src: str | Path | bytes) -> str:
    if isinstance(src, bytes):
        return ".jpg"
    suffix = Path(src).suffix.lower()
    return suffix if suffix else ".jpg"


def _mark_state(result: ScriptResult, question_id: str) -> dict[str, Any]:
    ov = result.overrides.get(question_id)
    return {
        "final": result.final_mark(question_id),
        "suggested": result.grade(question_id).awarded,
        "approved": result.is_approved(question_id),
        "comment": ov.comment if ov else "",
    }


class SessionStore:
    """Thread-safe store; each call opens its own connection under a process-wide lock."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=30)
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
                row = conn.execute("SELECT version FROM schema_version").fetchone()
                current = int(row[0]) if row else 0
                for i in range(current, len(MIGRATIONS)):
                    conn.executescript(MIGRATIONS[i])
                    conn.execute("DELETE FROM schema_version")
                    conn.execute("INSERT INTO schema_version(version) VALUES (?)", (i + 1,))
                conn.commit()
            finally:
                conn.close()

    @property
    def scans_dir(self) -> Path:
        return self.path.parent / "scans"

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=30)
            try:
                conn.execute("PRAGMA foreign_keys=ON")
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            finally:
                conn.close()

    # -- assessments ---------------------------------------------------------

    def create_assessment(self, key: AnswerKey) -> Assessment:
        a = Assessment(title=key.title, key=key)
        with self._tx() as c:
            c.execute(
                "INSERT INTO assessments VALUES (?,?,?,?)",
                (a.assessment_id, a.title, key.model_dump_json(), a.created_at.isoformat()),
            )
        return a

    @staticmethod
    def _assessment(row: sqlite3.Row | tuple[Any, ...]) -> Assessment:
        return Assessment(
            assessment_id=row[0],
            title=row[1],
            key=AnswerKey.model_validate_json(row[2]),
            created_at=datetime.fromisoformat(row[3]),
        )

    def list_assessments(self) -> list[Assessment]:
        with self._tx() as c:
            rows = c.execute("SELECT * FROM assessments ORDER BY created_at, rowid").fetchall()
        return [self._assessment(r) for r in rows]

    def get_assessment(self, assessment_id: str) -> Assessment:
        with self._tx() as c:
            row = c.execute("SELECT * FROM assessments WHERE assessment_id=?", (assessment_id,)).fetchone()
        if row is None:
            raise KeyError(assessment_id)
        return self._assessment(row)

    def delete_assessment(self, assessment_id: str) -> None:
        with self._tx() as c:
            ids = [r[0] for r in c.execute("SELECT script_id FROM scripts WHERE assessment_id=?", (assessment_id,))]
            c.execute("DELETE FROM assessments WHERE assessment_id=?", (assessment_id,))
            for sid in ids:
                self._log(c, AuditEvent(script_id=sid, action="delete"))
        for sid in ids:
            shutil.rmtree(self.scans_dir / sid, ignore_errors=True)

    # -- scripts -------------------------------------------------------------

    @staticmethod
    def _log(c: sqlite3.Connection, ev: AuditEvent) -> None:
        c.execute(
            "INSERT INTO audit(event_id, script_id, question_id, action, before_json, after_json, actor, at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (
                ev.event_id,
                ev.script_id,
                ev.question_id,
                ev.action,
                json.dumps(ev.before),
                json.dumps(ev.after),
                ev.actor,
                ev.at.isoformat(),
            ),
        )

    def add_script(
        self, assessment_id: str, result: ScriptResult, page_images: Sequence[str | Path | bytes] = ()
    ) -> ScriptResult:
        if page_images:
            dest = self.scans_dir / result.script_id
            dest.mkdir(parents=True, exist_ok=True)
            pages: list[str] = []
            for n, src in enumerate(page_images):
                target = dest / f"page_{n}{_ext_for(src)}"
                if isinstance(src, bytes):
                    target.write_bytes(src)
                else:
                    shutil.copyfile(src, target)
                pages.append(str(target))
            result = result.model_copy(update={"pages": pages})
        try:
            with self._tx() as c:
                c.execute(
                    "INSERT INTO scripts(script_id, assessment_id, student_ref, result_json, created_at)"
                    " VALUES (?,?,?,?,?)",
                    (
                        result.script_id,
                        assessment_id,
                        result.student_ref,
                        result.model_dump_json(),
                        result.created_at.isoformat(),
                    ),
                )
                self._log(
                    c,
                    AuditEvent(
                        script_id=result.script_id,
                        action="graded",
                        after={"suggested_total": result.suggested_total, "model": result.model},
                        actor="engine",
                    ),
                )
        except BaseException:
            if page_images:
                shutil.rmtree(self.scans_dir / result.script_id, ignore_errors=True)
            raise
        return result

    def update_script(
        self,
        result: ScriptResult,
        *,
        action: AuditAction,
        question_id: str | None = None,
        before: dict[str, Any] | None = None,
        after: dict[str, Any] | None = None,
    ) -> None:
        with self._tx() as c:
            self._save(c, result)
            self._log(
                c,
                AuditEvent(
                    script_id=result.script_id,
                    question_id=question_id,
                    action=action,
                    before=before or {},
                    after=after or {},
                ),
            )

    @staticmethod
    def _save(c: sqlite3.Connection, result: ScriptResult) -> None:
        cur = c.execute(
            "UPDATE scripts SET result_json=?, student_ref=? WHERE script_id=?",
            (result.model_dump_json(), result.student_ref, result.script_id),
        )
        if cur.rowcount == 0:
            raise KeyError(result.script_id)

    def get_script(self, script_id: str) -> ScriptResult:
        with self._tx() as c:
            row = c.execute("SELECT result_json FROM scripts WHERE script_id=?", (script_id,)).fetchone()
        if row is None:
            raise KeyError(script_id)
        return ScriptResult.model_validate_json(row[0])

    def list_scripts(self, assessment_id: str) -> list[ScriptResult]:
        with self._tx() as c:
            rows = c.execute(
                "SELECT result_json FROM scripts WHERE assessment_id=? ORDER BY created_at, seq", (assessment_id,)
            ).fetchall()
        return [ScriptResult.model_validate_json(r[0]) for r in rows]

    def delete_script(self, script_id: str) -> None:
        with self._tx() as c:
            cur = c.execute("DELETE FROM scripts WHERE script_id=?", (script_id,))
            if cur.rowcount:
                self._log(c, AuditEvent(script_id=script_id, action="delete"))
        shutil.rmtree(self.scans_dir / script_id, ignore_errors=True)

    def set_override(self, script_id: str, question_id: str, override: Override) -> ScriptResult:
        with self._tx() as c:
            row = c.execute("SELECT result_json FROM scripts WHERE script_id=?", (script_id,)).fetchone()
            if row is None:
                raise KeyError(script_id)
            result = ScriptResult.model_validate_json(row[0])
            grade = result.grade(question_id)
            if override.awarded is not None and override.awarded > grade.max_marks + 1e-9:
                raise ValueError(f"{question_id}: override {override.awarded} exceeds max {grade.max_marks}")
            before = _mark_state(result, question_id)
            result = result.model_copy(update={"overrides": {**result.overrides, question_id: override}})
            after = _mark_state(result, question_id)
            self._save(c, result)
            actions: list[AuditAction] = []
            if before["final"] != after["final"]:
                actions.append("override")
            if before["approved"] != after["approved"]:
                actions.append("approve" if after["approved"] else "unapprove")
            if not actions and before["comment"] != after["comment"]:
                actions.append("comment")
            for act in actions:
                self._log(
                    c,
                    AuditEvent(
                        script_id=script_id,
                        question_id=question_id,
                        action=act,
                        before=before,
                        after=after,
                        actor=override.actor,
                    ),
                )
        return result

    def audit_log(self, script_id: str | None = None) -> list[AuditEvent]:
        sql = "SELECT event_id, script_id, question_id, action, before_json, after_json, actor, at FROM audit"
        args: tuple[str, ...] = ()
        if script_id is not None:
            sql += " WHERE script_id=?"
            args = (script_id,)
        with self._tx() as c:
            rows = c.execute(sql + " ORDER BY seq", args).fetchall()
        return [
            AuditEvent(
                event_id=r[0],
                script_id=r[1],
                question_id=r[2],
                action=r[3],
                before=json.loads(r[4]),
                after=json.loads(r[5]),
                actor=r[6],
                at=datetime.fromisoformat(r[7]),
            )
            for r in rows
        ]
