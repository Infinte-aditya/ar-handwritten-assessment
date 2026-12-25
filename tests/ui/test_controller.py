"""AppController: the UI-free brain of the review app (FakeProvider + temp store + rendered answer sheets)."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from fakes import FakeProvider
from scriptmark.config import Settings
from scriptmark.imaging.sheets import generate_layouts, render_sheet
from scriptmark.key import AnswerKeyError, load_key
from scriptmark.llm.base import LLMRequest, Provider, ProviderError, TextPart
from scriptmark.models import AnswerKey, ExactQuestion, QuestionGrade, ScriptResult, Transcription
from scriptmark.pipeline import GradingEngine
from scriptmark.store import SessionStore
from scriptmark.ui.controller import (
    AppController,
    NoAssessmentError,
    confidence_level,
    default_settings,
    friendly_error,
    question_status,
)

DEMO_KEY = Path(__file__).resolve().parents[2] / "demo" / "keys" / "science_quiz.json"

TEXTS = {
    "Q1": "N",
    "Q2": "B",
    "Q3": "x = 3",
    "Q4": "Plants use sunlight, carbon dioxide and water to make glucose and release oxygen.",
    "Q5": "2",
    "Q6": "50 km/h",
    "Q7": "H2O",
    "Q8": "The moon reflects light from the sun. Half is always lit and we see more of it as it orbits.",
}


def requested_ids(req: LLMRequest, key: AnswerKey) -> list[str]:
    labels = [p.text for p in req.parts if isinstance(p, TextPart)]
    crop_ids = [m.group(1) for t in labels if (m := re.fullmatch(r"Answer region for (.+):", t))]
    return crop_ids or key.question_ids


def responder(key: AnswerKey, *, low: frozenset[str] = frozenset()) -> Callable[[LLMRequest], dict[str, Any]]:
    """Reads every answer correctly; questions in ``low`` are read with low confidence (so they get flagged)."""

    def reply(req: LLMRequest) -> dict[str, Any]:
        if req.schema_name == "rubric_grade":
            return {
                "criteria": [{"criterion_id": c, "awarded": m, "evidence": "..."} for c, m in (("c1", 1), ("c2", 1))]
                + [{"criterion_id": "c3", "awarded": 2, "evidence": "..."}],
                "confidence": 0.95,
                "feedback": "Well explained.",
            }
        return {
            "answers": [
                {
                    "question_id": q,
                    "text": TEXTS.get(q, ""),
                    "legible": True,
                    "confidence": 0.4 if q in low else 0.97,
                    "page": 1,
                    "bbox": [0.1, 0.2, 0.6, 0.1],
                }
                for q in requested_ids(req, key)
            ]
        }

    return reply


@pytest.fixture(scope="module")
def key() -> AnswerKey:
    return load_key(DEMO_KEY)


@pytest.fixture(scope="module")
def sheet_pngs(key: AnswerKey, tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    out = tmp_path_factory.mktemp("sheets")
    paths = []
    for layout in generate_layouts(key):
        p = out / f"page_{layout.page_index + 1}.png"
        render_sheet(key, layout).convert("RGB").save(p)
        paths.append(p)
    return paths


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(provider="nvidia", api_key="secret", cache_dir=tmp_path / "cache", data_dir=tmp_path / "data")


@pytest.fixture
def store(tmp_path: Path) -> SessionStore:
    return SessionStore(tmp_path / "data" / "scriptmark.db")


class Factory:
    """Provider factory that counts builds and records the settings it was given."""

    def __init__(self, provider: Provider) -> None:
        self.provider = provider
        self.calls: list[Settings] = []

    def __call__(self, settings: Settings) -> Provider:
        self.calls.append(settings)
        return self.provider


def make_controller(
    store: SessionStore, settings: Settings, key: AnswerKey, *, low: frozenset[str] = frozenset()
) -> tuple[AppController, Factory]:
    factory = Factory(FakeProvider(responder(key, low=low)))
    return AppController(store, settings, provider_factory=factory), factory


@pytest.fixture
def ctl(store: SessionStore, settings: Settings, key: AnswerKey) -> AppController:
    c, _ = make_controller(store, settings, key)
    c.load_key(DEMO_KEY)
    return c


def flagged_result(key: AnswerKey, flagged: set[str], student: str = "") -> ScriptResult:
    grades = [
        QuestionGrade(
            question_id=q.id,
            scheme="exact",
            transcription=Transcription(question_id=q.id, text="ans", confidence=0.9),
            awarded=0.0,
            max_marks=q.marks,
            confidence=0.5 if q.id in flagged else 0.95,
            source="rules",
            needs_review=q.id in flagged,
            review_reasons=["check"] if q.id in flagged else [],
        )
        for q in key.questions
    ]
    return ScriptResult(
        student_ref=student, key_title=key.title, key_fingerprint=key.fingerprint(), mode="whole_page", grades=grades
    )


def small_key() -> AnswerKey:
    return AnswerKey(
        title="Small quiz",
        questions=[
            ExactQuestion(id="A", prompt="a", marks=2, answer="x"),
            ExactQuestion(id="B", prompt="b", marks=3, answer="y"),
            ExactQuestion(id="C", prompt="c", marks=1, answer="z"),
        ],
    )


def seeded(store: SessionStore, settings: Settings, flags: list[set[str]]) -> tuple[AppController, list[str]]:
    """Controller on a 3-question assessment with one stored script per entry in ``flags``."""
    key = small_key()
    a = store.create_assessment(key)
    ids = [store.add_script(a.assessment_id, flagged_result(key, f, f"S{i}")).script_id for i, f in enumerate(flags)]
    c = AppController(store, settings, provider_factory=Factory(FakeProvider([])))
    c.open_assessment(a.assessment_id)
    return c, ids


# --------------------------------------------------------------------------
# Assessments
# --------------------------------------------------------------------------


def test_starts_empty(store: SessionStore, settings: Settings, key: AnswerKey) -> None:
    c, factory = make_controller(store, settings, key)
    assert c.assessment is None
    assert c.key is None
    assert c.scripts == []
    assert c.selected_script_id is None
    assert factory.calls == []  # provider is built lazily


def test_load_key_creates_assessment(ctl: AppController, store: SessionStore, key: AnswerKey) -> None:
    assert ctl.assessment is not None
    assert ctl.key == key
    assert [a.assessment_id for a in store.list_assessments()] == [ctl.assessment.assessment_id]
    assert ctl.scripts == []


def test_load_bad_key_raises_and_keeps_state(ctl: AppController, tmp_path: Path) -> None:
    before = ctl.assessment
    bad = tmp_path / "bad.json"
    bad.write_text('{"title": "x", "questions": []}')
    with pytest.raises(AnswerKeyError):
        ctl.load_key(bad)
    assert ctl.assessment == before


def test_open_assessment_loads_scripts(store: SessionStore, settings: Settings) -> None:
    c, ids = seeded(store, settings, [set(), {"B"}])
    assert [s.script_id for s in c.scripts] == ids
    assert c.selected_script_id == ids[0]
    assert c.key is not None and c.key.title == "Small quiz"


def test_open_latest_assessment(store: SessionStore, settings: Settings, key: AnswerKey) -> None:
    c, _ = make_controller(store, settings, key)
    assert c.open_latest() is None
    store.create_assessment(small_key())
    newest = store.create_assessment(key)
    assert c.open_latest() is not None
    assert c.assessment is not None and c.assessment.assessment_id == newest.assessment_id


def test_actions_without_assessment_raise_friendly(store: SessionStore, settings: Settings, key: AnswerKey) -> None:
    c, _ = make_controller(store, settings, key)
    with pytest.raises(NoAssessmentError, match="answer key"):
        c.grade_pages([Path("x.png")])
    with pytest.raises(NoAssessmentError):
        c.write_sheets(Path("x.pdf"))


# --------------------------------------------------------------------------
# Grading
# --------------------------------------------------------------------------


def test_grade_pages_persists_and_selects(
    store: SessionStore, settings: Settings, key: AnswerKey, sheet_pngs: list[Path]
) -> None:
    c, factory = make_controller(store, settings, key)
    c.load_key(DEMO_KEY)
    seen: list[tuple[str, float]] = []
    result = c.grade_pages(sheet_pngs, "Asha", progress=lambda stage, f: seen.append((stage, f)))
    assert result.student_ref == "Asha"
    assert result.mode == "template"
    assert result.final_total == key.total_marks
    assert c.selected_script_id == result.script_id
    assert [s.script_id for s in c.scripts] == [result.script_id]
    assert c.assessment is not None
    stored = store.list_scripts(c.assessment.assessment_id)
    assert [s.script_id for s in stored] == [result.script_id]
    # page images are copied into the store, not referenced from where the teacher picked them
    assert all(Path(p).is_file() and Path(p).parent != sheet_pngs[0].parent for p in stored[0].pages)
    assert seen and seen[-1][1] == 1.0
    assert len(factory.calls) == 1


def test_grade_reuses_provider(store: SessionStore, settings: Settings, key: AnswerKey, sheet_pngs: list[Path]) -> None:
    c, factory = make_controller(store, settings, key)
    c.load_key(DEMO_KEY)
    c.grade_pages(sheet_pngs, "A")
    c.grade_pages(sheet_pngs, "B")
    assert len(factory.calls) == 1
    assert [s.student_ref for s in c.scripts] == ["A", "B"]


def test_engine_factory_receives_provider_and_concurrency(store: SessionStore, settings: Settings) -> None:
    got: dict[str, Any] = {}

    def engine_factory(provider: Provider, engine_settings: Any) -> GradingEngine:
        got["provider"] = provider
        got["concurrency"] = engine_settings.max_concurrency
        return GradingEngine(provider, engine_settings)

    fake = FakeProvider([])
    c = AppController(
        store,
        settings.model_copy(update={"max_concurrency": 2}),
        provider_factory=lambda s: fake,
        engine_factory=engine_factory,
    )
    c.engine()
    assert got == {"provider": fake, "concurrency": 2}


def test_missing_api_key_is_a_friendly_provider_error(store: SessionStore, tmp_path: Path) -> None:
    s = Settings(provider="nvidia", cache_dir=tmp_path / "c", data_dir=tmp_path / "d")
    c = AppController(store, s)  # the real factory
    with pytest.raises(ProviderError) as exc:
        c.engine()
    msg = friendly_error(exc.value)
    assert "Settings" in msg and "Demo mode" in msg
    assert "Traceback" not in msg


def test_regrade_updates_store(store: SessionStore, settings: Settings, key: AnswerKey, sheet_pngs: list[Path]) -> None:
    c, _ = make_controller(store, settings, key, low=frozenset({"Q1"}))
    c.load_key(DEMO_KEY)
    result = c.grade_pages(sheet_pngs, "Asha")
    assert result.grade("Q1").needs_review
    c.set_mark(result.script_id, "Q7", 0.0, comment="Formula wrong")  # survives regrading another question
    new = c.regrade(result.script_id, "Q1", "Newton")
    g = new.grade("Q1")
    assert g.transcription.text == "Newton"
    assert g.transcription.corrected_by_teacher
    assert g.awarded == g.max_marks
    assert not g.needs_review
    assert new.final_mark("Q7") == 0.0
    assert new.overrides["Q7"].comment == "Formula wrong"
    stored = store.get_script(result.script_id)
    assert stored.grade("Q1").transcription.text == "Newton"
    assert stored.final_mark("Q7") == 0.0
    assert c.script(result.script_id).grade("Q1").transcription.text == "Newton"
    assert any(e.action == "regraded" and e.question_id == "Q1" for e in store.audit_log(result.script_id))


def test_grading_runs_off_the_calling_thread_safely(
    store: SessionStore, settings: Settings, key: AnswerKey, sheet_pngs: list[Path]
) -> None:
    c, _ = make_controller(store, settings, key)
    c.load_key(DEMO_KEY)
    errors: list[BaseException] = []

    def work(name: str) -> None:
        try:
            c.grade_pages(sheet_pngs, name)
        except BaseException as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=work, args=(f"S{i}",)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert sorted(s.student_ref for s in c.scripts) == ["S0", "S1", "S2"]


# --------------------------------------------------------------------------
# Teacher decisions
# --------------------------------------------------------------------------


def test_set_mark_bounds(store: SessionStore, settings: Settings) -> None:
    c, (sid,) = seeded(store, settings, [set()])
    c.set_mark(sid, "B", 3)
    assert c.script(sid).final_mark("B") == 3
    c.set_mark(sid, "B", 0)
    assert c.script(sid).final_mark("B") == 0
    for bad in (-0.5, 3.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="between 0 and 3"):
            c.set_mark(sid, "B", bad)
    assert store.get_script(sid).final_mark("B") == 0


def test_set_mark_none_clears_and_comment_merges(store: SessionStore, settings: Settings) -> None:
    c, (sid,) = seeded(store, settings, [set()])
    c.approve(sid, "A")
    c.set_mark(sid, "A", 1.5, comment="Half the method")
    r = c.script(sid)
    assert r.final_mark("A") == 1.5
    assert r.is_approved("A")  # approval kept (merge semantics)
    c.set_mark(sid, "A", None)
    r = c.script(sid)
    assert r.final_mark("A") == r.grade("A").awarded
    assert r.overrides["A"].comment == "Half the method"  # comment untouched when not given
    assert store.get_script(sid).overrides["A"].comment == "Half the method"


def test_set_comment_only(store: SessionStore, settings: Settings) -> None:
    c, (sid,) = seeded(store, settings, [set()])
    c.set_mark(sid, "A", 2)
    c.set_comment(sid, "A", "Nice")
    r = c.script(sid)
    assert r.final_mark("A") == 2
    assert r.overrides["A"].comment == "Nice"


def test_unknown_question_is_value_error(store: SessionStore, settings: Settings) -> None:
    c, (sid,) = seeded(store, settings, [set()])
    with pytest.raises(ValueError, match="Z"):
        c.set_mark(sid, "Z", 1)


def test_approve_and_unapprove(store: SessionStore, settings: Settings) -> None:
    c, (sid,) = seeded(store, settings, [{"A"}])
    assert c.script(sid).needs_review_count == 1
    c.approve(sid, "A")
    assert c.script(sid).is_approved("A")
    assert c.script(sid).needs_review_count == 0
    c.approve(sid, "A", approved=False)
    assert not store.get_script(sid).is_approved("A")


def test_approve_all_confident_skips_flagged(store: SessionStore, settings: Settings) -> None:
    c, (sid,) = seeded(store, settings, [{"B"}])
    assert c.approve_all_confident(sid) == 2
    r = store.get_script(sid)
    assert r.is_approved("A") and r.is_approved("C")
    assert not r.is_approved("B")
    assert c.approve_all_confident(sid) == 0  # nothing new to approve


def test_next_needing_review_order(store: SessionStore, settings: Settings) -> None:
    c, (s0, s1, s2) = seeded(store, settings, [{"C"}, set(), {"A", "B"}])
    assert c.next_needing_review() == (s0, "C")
    c.approve(s0, "C")
    assert c.next_needing_review() == (s2, "A")
    c.approve(s2, "A")
    assert c.next_needing_review() == (s2, "B")
    c.approve(s2, "B")
    assert c.next_needing_review() is None
    del s1


def test_next_needing_review_after_current_wraps(store: SessionStore, settings: Settings) -> None:
    c, (s0, _s1, s2) = seeded(store, settings, [{"C"}, set(), {"A", "B"}])
    assert c.next_needing_review(after=(s0, "C")) == (s2, "A")
    assert c.next_needing_review(after=(s2, "A")) == (s2, "B")
    assert c.next_needing_review(after=(s2, "B")) == (s0, "C")  # wraps round
    assert c.next_needing_review(after=(s0, "A")) == (s0, "C")


def test_select(store: SessionStore, settings: Settings) -> None:
    c, (_s0, s1) = seeded(store, settings, [set(), set()])
    c.select(s1)
    assert c.selected_script is not None and c.selected_script.script_id == s1
    with pytest.raises(KeyError):
        c.select("nope")


def test_delete_script(store: SessionStore, settings: Settings) -> None:
    c, (s0, s1) = seeded(store, settings, [set(), set()])
    c.select(s0)
    c.delete_script(s0)
    assert [s.script_id for s in c.scripts] == [s1]
    assert c.selected_script_id == s1
    with pytest.raises(KeyError):
        store.get_script(s0)


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------


def test_export_and_sheets(
    store: SessionStore, settings: Settings, key: AnswerKey, sheet_pngs: list[Path], tmp_path: Path
) -> None:
    c, _ = make_controller(store, settings, key)
    c.load_key(DEMO_KEY)
    c.grade_pages(sheet_pngs, "Asha")
    out = c.export(tmp_path / "out")
    assert any(out.glob("*_results.csv"))
    assert (out / "feedback" / "Asha.html").is_file()
    pdf = c.write_sheets(tmp_path / "sheets.pdf")
    assert pdf.read_bytes().startswith(b"%PDF")


def test_annotated_pages_and_class_views(
    store: SessionStore, settings: Settings, key: AnswerKey, sheet_pngs: list[Path]
) -> None:
    c, _ = make_controller(store, settings, key)
    c.load_key(DEMO_KEY)
    r = c.grade_pages(sheet_pngs, "Asha")
    pngs = c.annotated_pages(r.script_id)
    assert len(pngs) == 2 and all(p.startswith(b"\x89PNG") for p in pngs)
    rows = c.class_rows()
    assert rows[0]["student"] == "Asha"
    assert c.class_summary()["count"] == 1


def test_default_export_dir(ctl: AppController, settings: Settings) -> None:
    d = ctl.default_export_dir()
    assert d.is_relative_to(settings.data_dir)


# --------------------------------------------------------------------------
# Settings and demo mode
# --------------------------------------------------------------------------


def test_update_settings_rebuilds_provider_lazily(store: SessionStore, settings: Settings, key: AnswerKey) -> None:
    c, factory = make_controller(store, settings, key)
    c.engine()
    c.engine()
    assert len(factory.calls) == 1
    c.update_settings(model="other-model", max_concurrency=2)
    assert len(factory.calls) == 1  # not rebuilt until needed
    c.engine()
    assert len(factory.calls) == 2
    assert factory.calls[-1].model == "other-model"
    c.update_settings(model="other-model")  # no change -> no rebuild
    c.engine()
    assert len(factory.calls) == 2


def test_update_settings_validates(ctl: AppController) -> None:
    with pytest.raises(ValueError):
        ctl.update_settings(max_concurrency="lots")
    with pytest.raises(ValueError, match="nonsense"):
        ctl.update_settings(nonsense=1)


def test_api_key_kept_in_memory_only(ctl: AppController, settings: Settings, tmp_path: Path) -> None:
    ctl.update_settings(api_key="sk-very-secret")
    assert ctl.settings.api_key is not None
    assert ctl.settings.api_key.get_secret_value() == "sk-very-secret"
    for p in tmp_path.rglob("*"):
        if p.is_file():
            assert b"sk-very-secret" not in p.read_bytes()
    ctl.update_settings(api_key="  ")
    assert ctl.settings.api_key is None


def test_demo_mode_toggle(store: SessionStore, settings: Settings, key: AnswerKey, tmp_path: Path) -> None:
    rec = tmp_path / "recordings"
    rec.mkdir()
    c, factory = make_controller(store, settings, key)
    c.demo_recordings = rec
    assert not c.demo_mode
    c.set_demo_mode(True)
    assert c.demo_mode
    assert c.settings.provider == "replay"
    assert c.settings.replay_dir == rec
    c.engine()
    assert factory.calls[-1].provider == "replay"
    c.set_demo_mode(False)
    assert not c.demo_mode
    assert c.settings.provider == "nvidia"


def test_demo_mode_needs_recordings(store: SessionStore, settings: Settings, key: AnswerKey, tmp_path: Path) -> None:
    c, _ = make_controller(store, settings, key)
    c.demo_recordings = tmp_path / "missing"
    with pytest.raises(ValueError, match="recordings"):
        c.set_demo_mode(True)
    assert not c.demo_mode


def test_default_settings_demo_when_no_key(tmp_path: Path) -> None:
    (tmp_path / "demo" / "recordings").mkdir(parents=True)
    env = {"SCRIPTMARK_DATA_DIR": str(tmp_path / "data")}
    s = default_settings(env, cwd=tmp_path)
    assert s.provider == "replay"
    assert s.replay_dir == tmp_path / "demo" / "recordings"


def test_default_settings_real_when_key_or_no_recordings(tmp_path: Path) -> None:
    env = {"SCRIPTMARK_DATA_DIR": str(tmp_path / "data")}
    assert default_settings(env, cwd=tmp_path).provider == "nvidia"  # no recordings
    (tmp_path / "demo" / "recordings").mkdir(parents=True)
    s = default_settings({**env, "NVIDIA_API_KEY": "k"}, cwd=tmp_path)
    assert s.provider == "nvidia"


# --------------------------------------------------------------------------
# Presentation helpers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("conf", "level"), [(0.95, "high"), (0.85, "high"), (0.8, "medium"), (0.7, "medium"), (0.69, "low")]
)
def test_confidence_level(conf: float, level: str) -> None:
    assert confidence_level(conf) == level


def test_question_status(store: SessionStore, settings: Settings) -> None:
    c, (sid,) = seeded(store, settings, [{"A"}])
    r = c.script(sid)
    assert question_status(r, "A") == "review"
    assert question_status(r, "B") == "zero"
    c.set_mark(sid, "B", 1)
    assert question_status(c.script(sid), "B") == "partial"
    c.set_mark(sid, "B", 3)
    assert question_status(c.script(sid), "B") == "full"
    c.approve(sid, "A")
    assert question_status(c.script(sid), "A") == "zero"


def test_friendly_error_hides_internals() -> None:
    assert friendly_error(ValueError("Question 2 is worth 3 marks")) == "Question 2 is worth 3 marks"
    msg = friendly_error(RuntimeError("boom\nTraceback (most recent call last)"))
    assert "Traceback" not in msg
    assert "boom" not in msg
    assert friendly_error(FileNotFoundError(2, "No such file", "x.json")).startswith("Could not find")
