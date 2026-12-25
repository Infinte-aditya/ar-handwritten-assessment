from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from builders import make_key, make_result
from scriptmark.models import Override
from scriptmark.store import SessionStore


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
    updated = store.set_override(res.script_id, "1", Override(awarded=2.0))
    assert updated.final_mark("1") == 2.0
    store.set_override(res.script_id, "1", Override(awarded=2.0, approved=True))
    log = store.audit_log(res.script_id)
    assert [e.action for e in log] == ["graded", "override", "approve"]
    assert log[1].question_id == "1"
    assert log[1].before["final"] == 1.0 and log[1].after["final"] == 2.0
    assert log[2].after["approved"] is True
    store.update_script(updated, action="regraded", question_id="2", before={"a": 1}, after={"a": 2})
    assert store.audit_log(res.script_id)[-1].after == {"a": 2}
    assert len(store.audit_log()) == 4


def test_unapprove_action(store: SessionStore) -> None:
    key = make_key()
    a = store.create_assessment(key)
    res = store.add_script(a.assessment_id, make_result(key, [1, 1]))
    store.set_override(res.script_id, "1", Override(approved=True))
    store.set_override(res.script_id, "1", Override(approved=False))
    assert [e.action for e in store.audit_log(res.script_id)][-1] == "unapprove"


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
