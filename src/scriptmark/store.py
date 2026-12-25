"""SQLite session store: assessments, graded scripts, teacher overrides and the audit trail."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Final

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
    """
    CREATE TRIGGER audit_no_update BEFORE UPDATE ON audit
    BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
    CREATE TRIGGER audit_no_delete BEFORE DELETE ON audit
    BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
    """,
]

SCRIPT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class Unset:
    """Type of the :data:`UNSET` sentinel: 'leave this field as it is'."""

    _instance: Unset | None = None

    def __new__(cls) -> Unset:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNSET"

    def __bool__(self) -> bool:
        return False


UNSET: Final = Unset()


def _statements(script: str) -> Iterator[str]:
    """Split a SQL script into complete statements (trigger bodies stay intact)."""
    buf = ""
    for line in script.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            yield buf.strip()
            buf = ""
    if buf.strip():
        yield buf.strip()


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


def _check_script_id(script_id: str) -> str:
    if not SCRIPT_ID_RE.match(script_id):
        raise ValueError(f"Invalid script id {script_id!r}: use 1-64 letters, digits, '_' or '-'.")
    return script_id


def _suggested_marks(result: ScriptResult) -> dict[str, float]:
    return {g.question_id: g.awarded for g in result.grades}


def _has_grade(result: ScriptResult, question_id: str) -> bool:
    return any(g.question_id == question_id for g in result.grades)


class SessionStore:
    """Thread-safe store. Each call opens its own connection; writes run in ``BEGIN IMMEDIATE``
    transactions, so several stores (UI and CLI) on one database file cannot overwrite each other."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
                for i in range(len(MIGRATIONS)):
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        row = conn.execute("SELECT version FROM schema_version").fetchone()
                        if (int(row[0]) if row else 0) <= i:
                            for stmt in _statements(MIGRATIONS[i]):
                                conn.execute(stmt)
                            conn.execute("DELETE FROM schema_version")
                            conn.execute("INSERT INTO schema_version(version) VALUES (?)", (i + 1,))
                        conn.execute("COMMIT")
                    except BaseException:
                        conn.execute("ROLLBACK")
                        raise
            finally:
                conn.close()

    @property
    def scans_dir(self) -> Path:
        return self.path.parent / "scans"

    @contextmanager
    def _tx(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            try:
                conn.execute("PRAGMA foreign_keys=ON")
                if write:
                    conn.execute("BEGIN IMMEDIATE")
                try:
                    yield conn
                except BaseException:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
                if conn.in_transaction:
                    conn.execute("COMMIT")
            finally:
                conn.close()

    # -- paths ---------------------------------------------------------------

    @property
    def _base(self) -> Path:
        return self.path.parent

    def _to_stored(self, page: str) -> str:
        try:
            return Path(page).relative_to(self._base).as_posix()
        except ValueError:
            return page

    def _from_stored(self, page: str) -> str:
        return page if Path(page).is_absolute() else str(self._base / page)

    def _load(self, raw: str) -> ScriptResult:
        r = ScriptResult.model_validate_json(raw)
        return r.model_copy(update={"pages": [self._from_stored(p) for p in r.pages]}) if r.pages else r

    def _dump(self, result: ScriptResult) -> str:
        return result.model_copy(update={"pages": [self._to_stored(p) for p in result.pages]}).model_dump_json()

    def _scan_dir(self, script_id: str) -> Path | None:
        """The scans directory for ``script_id``, or None if the id is not safe to map to a path."""
        return self.scans_dir / script_id if SCRIPT_ID_RE.match(script_id) else None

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
        with self._tx(write=False) as c:
            rows = c.execute("SELECT * FROM assessments ORDER BY created_at, rowid").fetchall()
        return [self._assessment(r) for r in rows]

    def get_assessment(self, assessment_id: str) -> Assessment:
        with self._tx(write=False) as c:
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
            d = self._scan_dir(sid)
            if d is not None:
                shutil.rmtree(d, ignore_errors=True)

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
        """Insert a graded script. Existing scripts (and their scans) are never touched."""
        sid = _check_script_id(result.script_id)
        dest = self.scans_dir / sid
        staging: Path | None = None
        installed = False
        try:
            with self._tx() as c:
                if c.execute("SELECT 1 FROM scripts WHERE script_id=?", (sid,)).fetchone():
                    raise sqlite3.IntegrityError(f"Script {sid} is already stored; refusing to overwrite it.")
                if page_images:
                    self.scans_dir.mkdir(parents=True, exist_ok=True)
                    staging = self.scans_dir / f".incoming-{new_id()}"
                    staging.mkdir()
                    pages: list[str] = []
                    for n, src in enumerate(page_images):
                        name = f"page_{n}{_ext_for(src)}"
                        if isinstance(src, bytes):
                            (staging / name).write_bytes(src)
                        else:
                            shutil.copyfile(src, staging / name)
                        pages.append(str(dest / name))
                    result = result.model_copy(update={"pages": pages})
                c.execute(
                    "INSERT INTO scripts(script_id, assessment_id, student_ref, result_json, created_at)"
                    " VALUES (?,?,?,?,?)",
                    (sid, assessment_id, result.student_ref, self._dump(result), result.created_at.isoformat()),
                )
                self._log(
                    c,
                    AuditEvent(
                        script_id=sid,
                        action="graded",
                        after={
                            "suggested_total": result.suggested_total,
                            "suggested_marks": _suggested_marks(result),
                            "model": result.model,
                        },
                        actor="engine",
                    ),
                )
                if staging is not None:
                    if dest.exists():  # orphan from a crashed earlier run: keep it, but out of the way
                        os.replace(dest, self.scans_dir / f".orphan-{sid}-{new_id()}")
                    os.replace(staging, dest)
                    staging = None
                    installed = True
        except BaseException:
            if installed:  # we created dest in this call and the commit failed
                shutil.rmtree(dest, ignore_errors=True)
            raise
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
        return result

    def update_script(
        self,
        result: ScriptResult,
        *,
        action: AuditAction,
        question_id: str | None = None,
    ) -> ScriptResult:
        """Save a regraded/edited result without losing concurrent teacher decisions.

        The stored row is re-read inside the write transaction; stored overrides are kept for every
        question except ``question_id``, where the caller's override (or its absence) wins.
        Returns the merged result.
        """
        with self._tx() as c:
            row = c.execute("SELECT result_json FROM scripts WHERE script_id=?", (result.script_id,)).fetchone()
            if row is None:
                raise KeyError(result.script_id)
            stored = ScriptResult.model_validate_json(row[0])
            overrides = {k: v for k, v in stored.overrides.items() if k != question_id}
            if question_id is not None and question_id in result.overrides:
                overrides[question_id] = result.overrides[question_id]
            merged = result.model_copy(update={"overrides": overrides, "pages": stored.pages})
            c.execute(
                "UPDATE scripts SET result_json=?, student_ref=? WHERE script_id=?",
                (merged.model_dump_json(), merged.student_ref, merged.script_id),
            )
            before: dict[str, Any] = {}
            after: dict[str, Any] = {}
            if question_id is not None:
                if _has_grade(stored, question_id):
                    before = _mark_state(stored, question_id)
                if _has_grade(merged, question_id):
                    after = _mark_state(merged, question_id)
                if action == "regraded":
                    if before:
                        before["transcription"] = stored.grade(question_id).transcription.text
                    if after:
                        after["transcription"] = merged.grade(question_id).transcription.text
            if action == "regraded":
                before.update(suggested_marks=_suggested_marks(stored), model=stored.model)
                after.update(suggested_marks=_suggested_marks(merged), model=merged.model)
            self._log(
                c,
                AuditEvent(
                    script_id=merged.script_id,
                    question_id=question_id,
                    action=action,
                    before=before,
                    after=after,
                    actor="engine" if action in ("graded", "regraded") else "teacher",
                ),
            )
        return self._load(merged.model_dump_json())

    def get_script(self, script_id: str) -> ScriptResult:
        with self._tx(write=False) as c:
            row = c.execute("SELECT result_json FROM scripts WHERE script_id=?", (script_id,)).fetchone()
        if row is None:
            raise KeyError(script_id)
        return self._load(row[0])

    def list_scripts(self, assessment_id: str) -> list[ScriptResult]:
        with self._tx(write=False) as c:
            rows = c.execute(
                "SELECT result_json FROM scripts WHERE assessment_id=? ORDER BY created_at, seq", (assessment_id,)
            ).fetchall()
        return [self._load(r[0]) for r in rows]

    def delete_script(self, script_id: str) -> None:
        with self._tx() as c:
            cur = c.execute("DELETE FROM scripts WHERE script_id=?", (script_id,))
            if cur.rowcount:
                self._log(c, AuditEvent(script_id=script_id, action="delete"))
        d = self._scan_dir(script_id)
        if d is not None:
            shutil.rmtree(d, ignore_errors=True)

    def set_override(
        self,
        script_id: str,
        question_id: str,
        *,
        awarded: float | Unset | None = UNSET,
        approved: bool | Unset = UNSET,
        comment: str | Unset = UNSET,
        actor: str = "teacher",
    ) -> ScriptResult:
        """Merge teacher changes into the stored override.

        Unspecified fields keep their stored value; ``awarded=None`` clears the teacher mark so the
        model's suggestion applies again.
        """
        with self._tx() as c:
            row = c.execute("SELECT result_json FROM scripts WHERE script_id=?", (script_id,)).fetchone()
            if row is None:
                raise KeyError(script_id)
            result = ScriptResult.model_validate_json(row[0])
            grade = result.grade(question_id)
            if isinstance(awarded, (int, float)) and not 0 <= awarded <= grade.max_marks + 1e-9:
                raise ValueError(
                    f"Question {question_id}: a mark of {awarded:g} is not allowed; "
                    f"enter a value from 0 to {grade.max_marks:g}."
                )
            old = result.overrides.get(question_id) or Override()
            new = old.model_copy(
                update={
                    "awarded": old.awarded if isinstance(awarded, Unset) else awarded,
                    "approved": old.approved if isinstance(approved, Unset) else approved,
                    "comment": old.comment if isinstance(comment, Unset) else comment,
                    "actor": actor,
                    "at": utcnow(),
                }
            )
            changed = {
                "awarded": new.awarded != old.awarded,
                "approved": new.approved != old.approved,
                "comment": new.comment != old.comment,
            }
            before = _mark_state(result, question_id)
            overrides = dict(result.overrides)
            if new.awarded is None and not new.approved and not new.comment:
                overrides.pop(question_id, None)
            else:
                overrides[question_id] = new
            result = result.model_copy(update={"overrides": overrides})
            after = _mark_state(result, question_id)
            c.execute(
                "UPDATE scripts SET result_json=? WHERE script_id=?",
                (result.model_dump_json(), script_id),
            )
            act: AuditAction | None = None
            if changed["awarded"] or (changed["approved"] and changed["comment"]):
                act = "override"
            elif changed["approved"]:
                act = "approve" if new.approved else "unapprove"
            elif changed["comment"]:
                act = "comment"
            if act is not None:
                self._log(
                    c,
                    AuditEvent(
                        script_id=script_id,
                        question_id=question_id,
                        action=act,
                        before=before,
                        after=after,
                        actor=actor,
                    ),
                )
        return self._load(result.model_dump_json())

    def audit_log(self, script_id: str | None = None) -> list[AuditEvent]:
        sql = "SELECT event_id, script_id, question_id, action, before_json, after_json, actor, at FROM audit"
        args: tuple[str, ...] = ()
        if script_id is not None:
            sql += " WHERE script_id=?"
            args = (script_id,)
        with self._tx(write=False) as c:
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
