"""UI-free application state and actions for the review app.

Every method is synchronous and may block (model calls, disk); the Flet views call the slow ones from a worker
thread. State changes are guarded by a lock, so a grading run in the background never corrupts the script list the
UI is reading.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import SecretStr, ValidationError

from scriptmark.config import Settings
from scriptmark.export import annotated_pages, class_rows, class_summary, export_bundle
from scriptmark.imaging.sheets import render_sheets_pdf
from scriptmark.key import AnswerKeyError, load_key
from scriptmark.llm.base import Provider, ProviderError
from scriptmark.llm.factory import build_provider
from scriptmark.models import AnswerKey, ScriptResult, status_for
from scriptmark.pipeline import EngineError, EngineSettings, GradingEngine
from scriptmark.pipeline.engine import Mode, ProgressFn
from scriptmark.rules import supports_rules
from scriptmark.store import UNSET, Assessment, SessionStore

log = logging.getLogger(__name__)

DEMO_RECORDINGS = Path("demo") / "recordings"
HIGH_CONFIDENCE = 0.85
LOW_CONFIDENCE = 0.70

ConfidenceLevel = Literal["high", "medium", "low"]
QuestionStatus = Literal["full", "partial", "zero", "review"]

ProviderFactory = Callable[[Settings], Provider]
EngineFactory = Callable[[Provider, EngineSettings], GradingEngine]


class NoAssessmentError(ValueError):
    """An action needs an answer key, and none is loaded."""

    def __init__(self) -> None:
        super().__init__("Load an answer key first (Assessment tab).")


# --------------------------------------------------------------------------
# Helpers shared with the views
# --------------------------------------------------------------------------


def confidence_level(confidence: float) -> ConfidenceLevel:
    if confidence >= HIGH_CONFIDENCE:
        return "high"
    if confidence < LOW_CONFIDENCE:
        return "low"
    return "medium"


def question_status(result: ScriptResult, question_id: str) -> QuestionStatus:
    """Same colour logic as the page overlay: unapproved flagged questions are 'review'."""
    g = result.grade(question_id)
    if g.needs_review and not result.is_approved(question_id):
        return "review"
    return status_for(result.final_mark(question_id), g.max_marks)


def fmt_mark(value: float) -> str:
    return f"{value:g}"


def friendly_error(exc: BaseException) -> str:
    """One calm sentence for a teacher; never a stack trace."""
    if isinstance(exc, ProviderError):
        text = str(exc)
        if "No API key" in text:
            return "No AI model is set up yet. Add an API key in Settings, or switch on Demo mode."
        if "recordings" in text or "replay" in text.lower():
            return (
                "Demo mode has no recorded answer for this script. Try one of the demo scripts, or turn Demo mode off."
            )
        return f"The AI model could not be reached: {text}"
    if isinstance(exc, FileNotFoundError):
        name = Path(exc.filename).name if exc.filename else "the file"
        return f"Could not find {name}."
    if isinstance(exc, PermissionError):
        return "That location cannot be written to. Choose another folder."
    if isinstance(exc, (EngineError, AnswerKeyError, ValueError)):
        return str(exc).strip() or "That did not work."
    if isinstance(exc, KeyError):
        return "That item no longer exists. It may have been deleted."
    if isinstance(exc, OSError):
        return f"A file problem stopped this: {exc.strerror or 'unknown error'}."
    return "Something went wrong. Your saved work is safe — please try again."


def default_settings(env: Mapping[str, str] | None = None, *, cwd: Path | None = None) -> Settings:
    """Settings from the environment; with no API key but bundled recordings, start in demo (replay) mode."""
    e: Mapping[str, str] = os.environ if env is None else env
    settings = Settings.from_env(e)
    recordings = (cwd or Path.cwd()) / DEMO_RECORDINGS
    if settings.provider == "replay":
        if settings.replay_dir is None and recordings.is_dir():
            settings = settings.model_copy(update={"replay_dir": recordings})
        return settings
    if settings.api_key is None and recordings.is_dir():
        return settings.model_copy(update={"provider": "replay", "replay_dir": recordings})
    return settings


# --------------------------------------------------------------------------
# Controller
# --------------------------------------------------------------------------


class AppController:
    """State: ``assessment``, ``scripts`` (creation order), ``selected_script_id``."""

    def __init__(
        self,
        store: SessionStore,
        settings: Settings,
        provider_factory: ProviderFactory = build_provider,
        engine_factory: EngineFactory = GradingEngine,
    ) -> None:
        self.store = store
        self.settings = settings
        self.assessment: Assessment | None = None
        self.scripts: list[ScriptResult] = []
        self.selected_script_id: str | None = None
        self.demo_recordings: Path = settings.replay_dir or Path.cwd() / DEMO_RECORDINGS
        self._provider_factory = provider_factory
        self._engine_factory = engine_factory
        self._engine: GradingEngine | None = None
        self._real_provider = settings.provider if settings.provider != "replay" else "nvidia"
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ state

    @property
    def key(self) -> AnswerKey | None:
        return self.assessment.key if self.assessment else None

    def _require_key(self) -> tuple[Assessment, AnswerKey]:
        if self.assessment is None:
            raise NoAssessmentError()
        return self.assessment, self.assessment.key

    @property
    def demo_mode(self) -> bool:
        return self.settings.provider == "replay"

    @property
    def real_provider(self) -> str:
        """The provider used when demo mode is off."""
        return self._real_provider

    @property
    def model_label(self) -> str:
        if self.demo_mode:
            return "Demo mode (recorded AI responses)"
        try:
            model = self.settings.resolved_model()
        except ProviderError:
            model = "no model chosen"
        return f"{self.settings.provider} · {model}"

    def script(self, script_id: str) -> ScriptResult:
        with self._lock:
            for s in self.scripts:
                if s.script_id == script_id:
                    return s
        raise KeyError(script_id)

    @property
    def selected_script(self) -> ScriptResult | None:
        if self.selected_script_id is None:
            return None
        try:
            return self.script(self.selected_script_id)
        except KeyError:
            return None

    def select(self, script_id: str) -> ScriptResult:
        result = self.script(script_id)
        self.selected_script_id = script_id
        return result

    def _replace(self, result: ScriptResult) -> ScriptResult:
        with self._lock:
            self.scripts = [result if s.script_id == result.script_id else s for s in self.scripts]
        return result

    def _refresh(self, script_id: str) -> ScriptResult:
        """Re-read one script from the store (the store is the source of truth)."""
        return self._replace(self.store.get_script(script_id))

    # ------------------------------------------------------------------ assessments

    def list_assessments(self) -> list[Assessment]:
        return self.store.list_assessments()

    def load_key(self, path: str | Path) -> Assessment:
        key = load_key(path)
        assessment = self.store.create_assessment(key)
        with self._lock:
            self.assessment = assessment
            self.scripts = []
            self.selected_script_id = None
        return assessment

    def open_assessment(self, assessment_id: str) -> Assessment:
        assessment = self.store.get_assessment(assessment_id)
        scripts = self.store.list_scripts(assessment_id)
        with self._lock:
            self.assessment = assessment
            self.scripts = scripts
            self.selected_script_id = scripts[0].script_id if scripts else None
        return assessment

    def open_latest(self) -> Assessment | None:
        assessments = self.store.list_assessments()
        return self.open_assessment(assessments[-1].assessment_id) if assessments else None

    # ------------------------------------------------------------------ engine

    def engine(self) -> GradingEngine:
        """The grading engine, built on first use (and again after settings change)."""
        with self._lock:
            if self._engine is None:
                provider = self._provider_factory(self.settings)
                self._engine = self._engine_factory(
                    provider, EngineSettings(max_concurrency=max(1, self.settings.max_concurrency))
                )
            return self._engine

    def grade_pages(
        self,
        pages: Sequence[str | Path | bytes],
        student_ref: str = "",
        mode: Mode = "auto",
        progress: ProgressFn | None = None,
    ) -> ScriptResult:
        """Grade one student's pages and save the result (page images are copied into the store)."""
        assessment, key = self._require_key()
        result = self.engine().grade_script(key, pages, mode=mode, student_ref=student_ref.strip(), progress=progress)
        stored = self.store.add_script(assessment.assessment_id, result, pages)
        with self._lock:
            if self.assessment is not None and self.assessment.assessment_id == assessment.assessment_id:
                self.scripts.append(stored)
                self.selected_script_id = stored.script_id
        return stored

    def regrade(self, script_id: str, question_id: str, text: str) -> ScriptResult:
        """Re-mark one question from the teacher's corrected reading of the handwriting."""
        _, key = self._require_key()
        try:
            q = key.question(question_id)
        except KeyError:
            raise EngineError(f"Question {question_id} is not in this answer key or result.") from None
        needs_model = not supports_rules(q) and bool(text.strip())
        engine = self.engine() if needs_model else (self._engine or GradingEngine(None))
        new = engine.regrade_question(key, self.script(script_id), question_id, text)
        self.store.update_script(new, action="regraded", question_id=question_id)
        return self._refresh(script_id)

    # ------------------------------------------------------------------ teacher decisions

    def _max_marks(self, script_id: str, question_id: str) -> float:
        try:
            return self.script(script_id).grade(question_id).max_marks
        except KeyError:
            raise ValueError(f"Question {question_id} is not part of this script.") from None

    def set_mark(
        self, script_id: str, question_id: str, awarded: float | None, comment: str | None = None
    ) -> ScriptResult:
        """Set (or with ``None`` clear) the teacher's mark; ``comment=None`` leaves the comment as it is."""
        max_marks = self._max_marks(script_id, question_id)
        if awarded is not None:
            value = float(awarded)
            if not math.isfinite(value) or value < 0 or value > max_marks + 1e-9:
                raise ValueError(
                    f"Question {question_id} is worth {fmt_mark(max_marks)} marks — "
                    f"enter a mark between 0 and {fmt_mark(max_marks)}."
                )
            awarded = value
        self.store.set_override(
            script_id, question_id, awarded=awarded, comment=UNSET if comment is None else comment.strip()
        )
        return self._refresh(script_id)

    def set_comment(self, script_id: str, question_id: str, comment: str) -> ScriptResult:
        self._max_marks(script_id, question_id)
        self.store.set_override(script_id, question_id, comment=comment.strip())
        return self._refresh(script_id)

    def approve(self, script_id: str, question_id: str, approved: bool = True) -> ScriptResult:
        self._max_marks(script_id, question_id)
        self.store.set_override(script_id, question_id, approved=approved)
        return self._refresh(script_id)

    def approve_all_confident(self, script_id: str) -> int:
        """Approve every question the engine did not flag; returns how many were newly approved."""
        result = self.script(script_id)
        todo = [g.question_id for g in result.grades if not g.needs_review and not result.is_approved(g.question_id)]
        for qid in todo:
            self.store.set_override(script_id, qid, approved=True)
        if todo:
            self._refresh(script_id)
        return len(todo)

    def needing_review(self) -> list[tuple[str, str]]:
        """Every (script_id, question_id) still waiting for the teacher, in script then key order."""
        key = self.key
        order = {qid: n for n, qid in enumerate(key.question_ids)} if key else {}
        with self._lock:
            scripts = list(self.scripts)
        out: list[tuple[str, str]] = []
        for s in scripts:
            for g in sorted(s.grades, key=lambda g: order.get(g.question_id, len(order))):
                if g.needs_review and not s.is_approved(g.question_id):
                    out.append((s.script_id, g.question_id))
        return out

    def next_needing_review(self, after: tuple[str, str] | None = None) -> tuple[str, str] | None:
        """The first flagged, unapproved question; with ``after``, the next one after that position (wrapping)."""
        pending = self.needing_review()
        if not pending:
            return None
        if after is None:
            return pending[0]
        position = self._position(after)
        for item in pending:
            if self._position(item) > position:
                return item
        return pending[0]

    def _position(self, item: tuple[str, str]) -> tuple[int, int]:
        script_id, question_id = item
        with self._lock:
            ids = [s.script_id for s in self.scripts]
        key = self.key
        qids = key.question_ids if key else []
        s_pos = ids.index(script_id) if script_id in ids else -1
        q_pos = qids.index(question_id) if question_id in qids else -1
        return s_pos, q_pos

    def delete_script(self, script_id: str) -> None:
        self.store.delete_script(script_id)
        with self._lock:
            ids = [s.script_id for s in self.scripts]
            index = ids.index(script_id) if script_id in ids else 0
            self.scripts = [s for s in self.scripts if s.script_id != script_id]
            if self.selected_script_id == script_id:
                remaining = self.scripts
                self.selected_script_id = remaining[min(index, len(remaining) - 1)].script_id if remaining else None

    # ------------------------------------------------------------------ outputs

    def annotated_pages(self, script_id: str) -> list[bytes]:
        _, key = self._require_key()
        return annotated_pages(self.script(script_id), key)

    def class_rows(self) -> list[dict[str, Any]]:
        key = self.key
        return class_rows(list(self.scripts), key) if key else []

    def class_summary(self) -> dict[str, Any]:
        key = self.key
        return class_summary(list(self.scripts), key) if key else class_summary([], _EMPTY_KEY)

    def default_export_dir(self) -> Path:
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        return self.settings.data_dir / "exports" / stamp

    def export(self, out_dir: str | Path) -> Path:
        _, key = self._require_key()
        return export_bundle(list(self.scripts), key, out_dir)

    def write_sheets(self, path: str | Path) -> Path:
        _, key = self._require_key()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        render_sheets_pdf(key, target)
        return target

    # ------------------------------------------------------------------ settings

    def update_settings(self, **changes: Any) -> Settings:
        """Validate and apply setting changes; the provider is rebuilt the next time it is needed.

        The API key lives only in this object (never written to disk).
        """
        unknown = sorted(set(changes) - set(Settings.model_fields))
        if unknown:
            raise ValueError(f"Unknown setting: {', '.join(unknown)}")
        if "api_key" in changes:
            raw = changes["api_key"]
            if isinstance(raw, SecretStr):
                raw = raw.get_secret_value()
            changes["api_key"] = raw.strip() if isinstance(raw, str) and raw.strip() else None
        for name in ("model", "base_url"):
            if name in changes and isinstance(changes[name], str):
                changes[name] = changes[name].strip() or None
        data = {name: getattr(self.settings, name) for name in Settings.model_fields}
        data.update(changes)
        try:
            new = Settings.model_validate(data)
        except ValidationError as e:
            problems = "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors())
            raise ValueError(f"Invalid setting — {problems}") from None
        if new.max_concurrency < 1:
            raise ValueError("Concurrency must be at least 1.")
        with self._lock:
            if new != self.settings:
                self.settings = new
                self._engine = None
            if new.provider != "replay":
                self._real_provider = new.provider
        return self.settings

    def set_demo_mode(self, on: bool) -> Settings:
        if on == self.demo_mode:
            return self.settings
        if on:
            recordings = self.demo_recordings
            if not recordings.is_dir():
                raise ValueError(f"Demo recordings were not found at {recordings}.")
            return self.update_settings(provider="replay", replay_dir=recordings)
        return self.update_settings(provider=self._real_provider)


_EMPTY_KEY = AnswerKey.model_validate({"title": "-", "questions": [{"id": "x", "marks": 1, "answer": "x"}]})
