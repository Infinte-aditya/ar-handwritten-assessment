from __future__ import annotations

import contextlib
import sqlite3
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from builders import make_key, make_result
from scriptmark.models import Override
from scriptmark.store import UNSET, SessionStore, Unset


@pytest.fixture
def store(tmp_path: Path) -> SessionStore:
    return SessionStore(tmp_path / "db" / "session.sqlite")


def _png(path: Path) -> Path:
    cv2.imwrite(str(path), np.full((20, 30, 3), 200, np.uint8))
    return path


def test_assessment_crud(store: SessionStore) -> None:
    key = make_key()
    a = store.create_assessment(key)
    assert a.title == key.title and a.key == key
    assert [x.assessment_id for x in store.list_assessments()] == [a.assessment_id]
    assert store.get_assessment(a.assessment_id).key == key
    store.delete_assessment(a.assessment_id)
    assert store.list_assessments() == []


def test_script_round_trip_with_overrides(store: SessionStore) -> None:
    key = make_key()
    a = store.create_assessment(key)
    res = make_result(key, [2, 1], student="Ann", overrides={"2": Override(awarded=2.5, approved=True, comment="ok")})
    store.add_script(a.assessment_id, res)
    got = store.get_script(res.script_id)
    assert got == res
    assert got.final_mark("2") == 2.5


def test_scans_copied_and_paths_rewritten(store: SessionStore, tmp_path: Path) -> None:
    key = make_key()
    a = store.create_assessment(key)
    src = _png(tmp_path / "orig.png")
    res = store.add_script(a.assessment_id, make_result(key, [1, 1]), page_images=[src, b"rawbytes"])
    assert len(res.pages) == 2
    scans = store.path.parent / "scans" / res.script_id
    assert Path(res.pages[0]) == scans / "page_0.png"
    assert Path(res.pages[1]) == scans / "page_1.jpg"
    assert Path(res.pages[1]).read_bytes() == b"rawbytes"
    assert store.get_script(res.script_id).pages == res.pages


def test_audit_trail(store: SessionStore) -> None:
    key = make_key()
    a = store.create_assessment(key)
    res = store.add_script(a.assessment_id, make_result(key, [1, 1]))
    assert [e.action for e in store.audit_log(res.script_id)] == ["graded"]
    graded = store.audit_log(res.script_id)[0]
    assert graded.after["suggested_marks"] == {"1": 1.0, "2": 1.0} and graded.after["model"] == "test-model"
    updated = store.set_override(res.script_id, "1", awarded=2.0)
    assert updated.final_mark("1") == 2.0
    store.set_override(res.script_id, "1", approved=True)
    store.set_override(res.script_id, "1", comment="nice")
    log = store.audit_log(res.script_id)
    assert [e.action for e in log] == ["graded", "override", "approve", "comment"]
    assert log[1].question_id == "1"
    assert log[1].before == {"final": 1.0, "suggested": 1.0, "approved": False, "comment": ""}
    assert log[1].after["final"] == 2.0 and log[1].after["suggested"] == 1.0
    assert log[2].after["approved"] is True and log[2].after["final"] == 2.0
    assert log[3].after["comment"] == "nice"
    assert len(store.audit_log()) == 4


def test_unapprove_action(store: SessionStore) -> None:
    key = make_key()
    a = store.create_assessment(key)
    res = store.add_script(a.assessment_id, make_result(key, [1, 1]))
    store.set_override(res.script_id, "1", approved=True)
    store.set_override(res.script_id, "1", approved=False)
    assert [e.action for e in store.audit_log(res.script_id)][-1] == "unapprove"


def test_approve_keeps_teacher_mark_and_comment(store: SessionStore) -> None:
    """T5-I2: approving must never revert an earlier teacher mark."""
    key = make_key()
    a = store.create_assessment(key)
    res = store.add_script(a.assessment_id, make_result(key, [1, 1]))
    store.set_override(res.script_id, "1", awarded=0.5, comment="half")
    got = store.set_override(res.script_id, "1", approved=True)
    assert got.final_mark("1") == 0.5 and got.overrides["1"].comment == "half"
    assert store.get_script(res.script_id).final_mark("1") == 0.5


def test_clear_awarded_and_validation(store: SessionStore) -> None:
    key = make_key()
    a = store.create_assessment(key)
    res = store.add_script(a.assessment_id, make_result(key, [1, 1]))
    store.set_override(res.script_id, "1", awarded=2.0)
    cleared = store.set_override(res.script_id, "1", awarded=None)
    assert cleared.final_mark("1") == 1.0
    for bad in (-0.5, 2.5):
        with pytest.raises(ValueError, match="0 to 2"):
            store.set_override(res.script_id, "1", awarded=bad)
    assert store.get_script(res.script_id).final_mark("1") == 1.0
    assert UNSET is Unset() and not UNSET


def test_update_script_preserves_concurrent_overrides(store: SessionStore) -> None:
    """T5-I3: a stale regrade must not wipe overrides made meanwhile on other questions."""
    key = make_key()
    a = store.create_assessment(key)
    res = store.add_script(a.assessment_id, make_result(key, [1, 1], texts=["old1", "old2"]))
    stale = store.get_script(res.script_id)
    store.set_override(res.script_id, "1", awarded=2.0, approved=True)  # teacher acts meanwhile
    regraded = make_result(key, [2, 0], script_id=res.script_id, texts=["old1", "new2"], pages=stale.pages)
    merged = store.update_script(regraded, action="regraded", question_id="2")
    assert merged.final_mark("1") == 2.0 and merged.is_approved("1")
    assert merged.grade("2").awarded == 0
    assert store.get_script(res.script_id).final_mark("1") == 2.0
    ev = store.audit_log(res.script_id)[-1]
    assert ev.action == "regraded" and ev.question_id == "2"
    assert ev.before["transcription"] == "old2" and ev.after["transcription"] == "new2"
    assert ev.after["suggested_marks"] == {"1": 2.0, "2": 0.0} and ev.after["model"] == "test-model"
    assert ev.before["suggested_marks"] == {"1": 1.0, "2": 1.0}


def test_update_script_caller_override_wins_for_its_question(store: SessionStore) -> None:
    key = make_key()
    a = store.create_assessment(key)
    res = store.add_script(a.assessment_id, make_result(key, [1, 1]))
    store.set_override(res.script_id, "2", awarded=3.0)
    merged = store.update_script(make_result(key, [1, 1], script_id=res.script_id), action="regraded", question_id="2")
    assert "2" not in merged.overrides  # absence in the caller's copy wins for the regraded question


def test_two_store_instances_do_not_lose_updates(store: SessionStore) -> None:
    key = make_key()
    a = store.create_assessment(key)
    res = store.add_script(a.assessment_id, make_result(key, [1, 1]))
    other = SessionStore(store.path)
    errors: list[BaseException] = []

    def work(s: SessionStore, qid: str, mark: float) -> None:
        try:
            for _ in range(10):
                s.set_override(res.script_id, qid, awarded=mark)
        except BaseException as e:
            errors.append(e)

    ts = [threading.Thread(target=work, args=(store, "1", 2.0)), threading.Thread(target=work, args=(other, "2", 3.0))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors
    got = store.get_script(res.script_id)
    assert got.final_mark("1") == 2.0 and got.final_mark("2") == 3.0


def test_readd_does_not_destroy_scans(store: SessionStore) -> None:
    """T5-I1"""
    key = make_key()
    a = store.create_assessment(key)
    res = store.add_script(a.assessment_id, make_result(key, [1, 1]), page_images=[b"original"])
    with pytest.raises(sqlite3.IntegrityError):
        store.add_script(a.assessment_id, make_result(key, [1, 1], script_id=res.script_id), page_images=[b"other"])
    assert Path(res.pages[0]).read_bytes() == b"original"
    assert not [p for p in store.scans_dir.iterdir() if p.name.startswith(".")]


def test_failed_insert_cleans_only_own_staging(store: SessionStore) -> None:
    key = make_key()
    r = make_result(key, [1, 1])
    with pytest.raises(sqlite3.IntegrityError):  # unknown assessment -> FK failure
        store.add_script("nope", r, page_images=[b"x"])
    assert not (store.scans_dir / r.script_id).exists()
    assert not list(store.scans_dir.iterdir())


@pytest.mark.parametrize("bad", ["..", "a/b", "x" * 65, "a b"])
def test_script_id_validated(store: SessionStore, bad: str) -> None:
    key = make_key()
    a = store.create_assessment(key)
    with pytest.raises(ValueError, match="script id"):
        store.add_script(a.assessment_id, make_result(key, [1, 1], script_id=bad))
    assert store.path.exists()


def test_scan_paths_stored_relative_and_survive_move(tmp_path: Path) -> None:
    s = SessionStore(tmp_path / "one" / "s.sqlite")
    key = make_key()
    a = s.create_assessment(key)
    res = s.add_script(a.assessment_id, make_result(key, [1, 1]), page_images=[b"img"])
    with contextlib.closing(sqlite3.connect(s.path)) as c:
        raw = c.execute("SELECT result_json FROM scripts").fetchone()[0]
    assert str(tmp_path) not in raw and "scans/" in raw
    (tmp_path / "one").rename(tmp_path / "two")
    moved = SessionStore(tmp_path / "two" / "s.sqlite").get_script(res.script_id)
    assert Path(moved.pages[0]).read_bytes() == b"img"


def test_legacy_absolute_paths_still_resolve(store: SessionStore, tmp_path: Path) -> None:
    key = make_key()
    a = store.create_assessment(key)
    img = tmp_path / "ext.jpg"
    img.write_bytes(b"z")
    res = make_result(key, [1, 1], pages=[str(img)])
    store.add_script(a.assessment_id, res)
    assert store.get_script(res.script_id).pages == [str(img)]


def test_audit_is_append_only(store: SessionStore) -> None:
    key = make_key()
    a = store.create_assessment(key)
    store.add_script(a.assessment_id, make_result(key, [1, 1]))
    with contextlib.closing(sqlite3.connect(store.path)) as c:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            c.execute("UPDATE audit SET actor='x'")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            c.execute("DELETE FROM audit")


def test_migration_is_atomic_and_idempotent(tmp_path: Path) -> None:
    p = tmp_path / "m.sqlite"
    SessionStore(p)
    SessionStore(p)  # re-open runs nothing, does not fail
    with contextlib.closing(sqlite3.connect(p)) as c, c:
        assert c.execute("SELECT version FROM schema_version").fetchall() == [(2,)]
        # simulate a v1 database that crashed before the bump: tables present, version 1
        c.execute("UPDATE schema_version SET version=1")
        c.execute("DROP TRIGGER audit_no_update")
        c.execute("DROP TRIGGER audit_no_delete")
    SessionStore(p)
    with contextlib.closing(sqlite3.connect(p)) as c:
        assert c.execute("SELECT version FROM schema_version").fetchall() == [(2,)]
        assert c.execute("SELECT count(*) FROM sqlite_master WHERE type='trigger'").fetchone()[0] == 2


def test_delete_script_removes_files_and_logs(store: SessionStore) -> None:
    key = make_key()
    a = store.create_assessment(key)
    res = store.add_script(a.assessment_id, make_result(key, [1, 1]), page_images=[b"x"])
    scans = store.path.parent / "scans" / res.script_id
    assert scans.exists()
    store.delete_script(res.script_id)
    assert not scans.exists()
    assert store.list_scripts(a.assessment_id) == []
    with pytest.raises(KeyError):
        store.get_script(res.script_id)
    assert [e.action for e in store.audit_log(res.script_id)] == ["graded", "delete"]


def test_reopen_keeps_data(tmp_path: Path) -> None:
    p = tmp_path / "s.sqlite"
    s1 = SessionStore(p)
    key = make_key()
    a = s1.create_assessment(key)
    res = s1.add_script(a.assessment_id, make_result(key, [1, 1]))
    s2 = SessionStore(p)
    assert s2.get_script(res.script_id) == res
    assert len(s2.list_assessments()) == 1


def test_list_scripts_ordered(store: SessionStore) -> None:
    key = make_key()
    a = store.create_assessment(key)
    ids = [store.add_script(a.assessment_id, make_result(key, [1, 1], student=f"S{i}")).script_id for i in range(3)]
    assert [r.script_id for r in store.list_scripts(a.assessment_id)] == ids


def test_concurrent_writes(store: SessionStore) -> None:
    key = make_key()
    a = store.create_assessment(key)
    errors: list[BaseException] = []

    def work(n: int) -> None:
        try:
            for i in range(10):
                store.add_script(a.assessment_id, make_result(key, [1, 1], student=f"t{n}-{i}"))
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert len(store.list_scripts(a.assessment_id)) == 40
