"""GradingEngine: page photos (or typed answers) in, a reviewed-ready ``ScriptResult`` out.

The engine holds no mutable state besides the provider, so one instance can grade several scripts at once from
background threads.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import cv2
import numpy as np

import scriptmark
from scriptmark.imaging.preprocess import ImageError, enhance, load_image
from scriptmark.imaging.sheets import DetectedPage, crop_questions, detect_sheet
from scriptmark.llm.base import Provider, ProviderError
from scriptmark.models import (
    EPS,
    AnswerKey,
    BBox,
    PageMode,
    Question,
    QuestionGrade,
    ScriptResult,
    Transcription,
    Usage,
)
from scriptmark.pipeline.grade import MODEL_ERROR_PREFIX, grade_question, model_error_grade
from scriptmark.pipeline.normalize import coerce_bbox, match_question_id
from scriptmark.pipeline.review import apply_review_flags
from scriptmark.pipeline.transcribe import Transcriber, TranscriptionResult, join_ids

log = logging.getLogger(__name__)

Mode = Literal["auto", "whole_page", "template"]
ProgressFn = Callable[[str, float], None]

READING = "Reading handwriting"
MARKING = "Marking"
DONE = "Done"


class EngineError(RuntimeError):
    """The script cannot be graded as asked (no pages, unreadable image, sheet not recognised...)."""


@dataclass(frozen=True)
class EngineSettings:
    transcription_threshold: float = 0.75
    grade_threshold: float = 0.70
    max_concurrency: int = 4
    enhance: bool = True

    def __post_init__(self) -> None:
        for name in ("transcription_threshold", "grade_threshold"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")


class _Progress:
    """Forwards monotonic progress to the caller's callback; a failing callback never stops grading."""

    def __init__(self, callback: ProgressFn | None) -> None:
        self._callback = callback
        self._last = 0.0

    def __call__(self, stage: str, fraction: float) -> None:
        self._last = max(self._last, min(1.0, fraction))
        if self._callback is None:
            return
        try:
            self._callback(stage, self._last)
        except Exception:
            log.warning("progress callback failed", exc_info=True)


def _pages_phrase(numbers: list[int]) -> str:
    words = join_ids([str(n) for n in numbers])
    return f"Page {words} was" if len(numbers) == 1 else f"Pages {words} were"


def _photo_bbox(page: DetectedPage, question_id: str, shape: tuple[int, ...], page_index: int) -> BBox | None:
    """The question's box on the original photo (normalised), so overlays line up with the stored scan."""
    r = page.layout.question_boxes[question_id]
    corners = np.array([[r.x, r.y], [r.x + r.w, r.y], [r.x + r.w, r.y + r.h], [r.x, r.y + r.h]], np.float64)
    try:
        inverse = np.linalg.inv(page.homography)
    except np.linalg.LinAlgError:
        return None
    pts = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), inverse).reshape(-1, 2)
    h, w = shape[:2]
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return coerce_bbox([x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h], page_index)


def _unread_transcription(question_id: str) -> Transcription:
    return Transcription(question_id=question_id, text="", confidence=0.0, notes="Not read: the model call failed.")


class GradingEngine:
    """Transcribe → grade → flag. Thread-safe for concurrent scripts."""

    def __init__(self, provider: Provider, settings: EngineSettings | None = None) -> None:
        self.provider = provider
        self.settings = settings or EngineSettings()
        self._transcriber = Transcriber(provider)

    # ------------------------------------------------------------------ public API

    def grade_script(
        self,
        key: AnswerKey,
        pages: Sequence[str | Path | bytes],
        *,
        mode: Mode = "auto",
        student_ref: str = "",
        progress: ProgressFn | None = None,
    ) -> ScriptResult:
        """Grade one student's script from page images.

        Raises ``EngineError`` for unusable input. Model failures never raise: the result comes back with every
        affected question flagged and a warning explaining what happened.
        """
        if mode not in get_args(Mode):
            raise EngineError(f"Unknown mode {mode!r}; use one of {', '.join(get_args(Mode))}.")
        if not pages:
            raise EngineError("No pages were given for this script.")
        report = _Progress(progress)
        report(READING, 0.1)
        images = self._load(pages)
        warnings: list[str] = []
        page_mode, detected = self._choose_mode(key, images, mode, warnings)
        report(READING, 0.2)
        stored = [str(p) for p in pages if not isinstance(p, bytes | bytearray)]
        try:
            if page_mode == "template":
                transcriptions, usage, notes = self._transcribe_template(key, images, detected)
            else:
                prepared = [enhance(img) if self.settings.enhance else img for img in images]
                transcriptions, usage, notes = self._transcriber.whole_page(key, prepared)
        except ProviderError as e:
            log.warning("transcription failed: %s", e)
            warnings.append(
                f"The handwriting could not be read because the AI model could not be reached or answered badly "
                f"({e}). Every question has been flagged for you to mark by hand, or you can grade this script again "
                "later."
            )
            grades = [model_error_grade(q, _unread_transcription(q.id), str(e)) for q in key.questions]
            report(DONE, 1.0)
            return self._result(key, page_mode, stored, grades, Usage(), warnings, student_ref)
        warnings += notes
        report(MARKING, 0.5)
        grades, grade_usage, grade_warnings = self._grade_all(key, transcriptions, report, start=0.5, end=0.95)
        warnings += grade_warnings
        result = self._result(key, page_mode, stored, grades, usage + grade_usage, warnings, student_ref)
        report(DONE, 1.0)
        return result

    def regrade_question(
        self, key: AnswerKey, result: ScriptResult, question_id: str, corrected_text: str
    ) -> ScriptResult:
        """Regrade one question from the teacher's corrected transcription; returns an updated copy.

        The teacher's override survives only if it changed the mark (and its approval is reset either way).
        """
        try:
            question = key.question(question_id)
            old = result.grade(question_id)
        except KeyError as e:
            raise EngineError(f"Question {question_id} is not in this answer key or result.") from e
        transcription = Transcription(
            question_id=question_id,
            text=corrected_text.strip(),
            confidence=1.0,
            legible=True,
            bbox=old.transcription.bbox,
            notes=old.transcription.notes,
            corrected_by_teacher=True,
        )
        grade, usage = self._grade_one(question, transcription)
        flagged = self._flag(grade)
        new = result.model_copy(deep=True)
        new.grades = [flagged if g.question_id == question_id else g for g in new.grades]
        ov = new.overrides.pop(question_id, None)
        if ov is not None:
            mark_changed = ov.awarded is not None and abs(ov.awarded - old.awarded) > EPS
            if mark_changed or ov.comment:
                new.overrides[question_id] = ov.model_copy(
                    update={"approved": False, "awarded": ov.awarded if mark_changed else None}
                )
        new.usage = result.usage + usage
        return new

    def grade_text(self, key: AnswerKey, answers: Mapping[str, str], *, student_ref: str = "") -> ScriptResult:
        """Grade typed answers (ids matched case-insensitively); for the CLI and tests."""
        texts: dict[str, str] = {}
        unknown: list[str] = []
        for raw_id, value in answers.items():
            qid = match_question_id(raw_id, key.question_ids)
            if qid is None:
                unknown.append(repr(str(raw_id)))
            else:
                texts[qid] = "" if value is None else str(value).strip()
        warnings = []
        if unknown:
            warnings.append(f"Answers were given for questions not in the answer key ({join_ids(unknown)}); ignored.")
        transcriptions = {
            q.id: Transcription(question_id=q.id, text=texts.get(q.id, ""), confidence=1.0) for q in key.questions
        }
        grades, usage, grade_warnings = self._grade_all(key, transcriptions, _Progress(None), start=0.0, end=1.0)
        return self._result(key, "whole_page", [], grades, usage, warnings + grade_warnings, student_ref)

    # ------------------------------------------------------------------ steps

    @staticmethod
    def _load(pages: Sequence[str | Path | bytes]) -> list[np.ndarray]:
        images = []
        for n, src in enumerate(pages, start=1):
            try:
                images.append(load_image(src))
            except ImageError as e:
                raise EngineError(f"Page {n} could not be opened as an image: {e}") from e
        return images

    @staticmethod
    def _detect(img: np.ndarray, key: AnswerKey) -> DetectedPage | None:
        try:
            return detect_sheet(img, key)
        except Exception:  # detection is a heuristic on arbitrary photos; never let it kill grading
            log.warning("answer-sheet detection failed", exc_info=True)
            return None

    def _choose_mode(
        self, key: AnswerKey, images: list[np.ndarray], mode: Mode, warnings: list[str]
    ) -> tuple[PageMode, list[DetectedPage]]:
        if mode == "whole_page":
            return "whole_page", []
        detected = [self._detect(img, key) for img in images]
        missing = [n for n, d in enumerate(detected, start=1) if d is None]
        found = [d for d in detected if d is not None]
        if not missing:
            return "template", found
        if mode == "template":
            raise EngineError(
                f"{_pages_phrase(missing)} not recognised as an answer sheet for “{key.title}”. Check that the photo "
                "shows all four corner squares and the QR code, or grade it as ordinary pages."
            )
        if found:
            warnings.append(
                f"{_pages_phrase(missing)} not recognised as an answer sheet, so the whole page was read instead "
                "(every page of this script was read as an ordinary page)."
            )
        return "whole_page", []

    def _transcribe_template(
        self, key: AnswerKey, images: list[np.ndarray], detected: list[DetectedPage]
    ) -> TranscriptionResult:
        crops: dict[str, np.ndarray] = {}
        bboxes: dict[str, BBox] = {}
        seen: dict[int, int] = {}
        warnings: list[str] = []
        for upload_index, page in enumerate(detected):
            sheet_page = page.layout.page_index
            if sheet_page in seen:
                warnings.append(
                    f"Answer-sheet page {sheet_page + 1} was uploaded twice (pages {seen[sheet_page] + 1} and "
                    f"{upload_index + 1}); the later photo was used."
                )
            seen[sheet_page] = upload_index
            for qid, crop in crop_questions(page).items():
                crops[qid] = enhance(crop) if self.settings.enhance else crop
                box = _photo_bbox(page, qid, images[upload_index].shape, upload_index)
                bboxes[qid] = box or page.layout.bbox(qid).model_copy(update={"page": upload_index})
        transcriptions, usage, notes = self._transcriber.crops(key, crops, bboxes)
        return transcriptions, usage, warnings + notes

    def _grade_one(self, question: Question, transcription: Transcription) -> tuple[QuestionGrade, Usage]:
        try:
            return grade_question(question, transcription, self.provider)
        except Exception as e:  # a provider bug must not lose the whole script
            log.exception("grading %s failed", question.id)
            return model_error_grade(question, transcription, f"{type(e).__name__}: {e}"), Usage()

    def _flag(self, grade: QuestionGrade) -> QuestionGrade:
        return apply_review_flags(
            grade,
            transcription_threshold=self.settings.transcription_threshold,
            grade_threshold=self.settings.grade_threshold,
        )

    def _grade_all(
        self,
        key: AnswerKey,
        transcriptions: Mapping[str, Transcription],
        report: _Progress,
        *,
        start: float,
        end: float,
    ) -> tuple[list[QuestionGrade], Usage, list[str]]:
        """Grade every question (rubric calls concurrently); results in key order."""
        results: dict[str, tuple[QuestionGrade, Usage]] = {}
        total = len(key.questions)
        model_jobs = [q for q in key.questions if q.scheme == "rubric" and not transcriptions[q.id].is_blank]
        model_ids = {q.id for q in model_jobs}
        for q in key.questions:
            if q.id not in model_ids:
                results[q.id] = self._grade_one(q, transcriptions[q.id])
        report(MARKING, start + (end - start) * len(results) / total)
        if model_jobs:
            workers = min(self.settings.max_concurrency, len(model_jobs))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="scriptmark-grade") as pool:
                futures = {pool.submit(self._grade_one, q, transcriptions[q.id]): q.id for q in model_jobs}
                for future in as_completed(futures):
                    results[futures[future]] = future.result()
                    report(MARKING, start + (end - start) * len(results) / total)
        grades = [self._flag(results[q.id][0]) for q in key.questions]
        usage = sum((results[q.id][1] for q in key.questions), Usage())
        failed = [g.question_id for g in grades if any(r.startswith(MODEL_ERROR_PREFIX) for r in g.review_reasons)]
        warnings = []
        if failed:
            warnings.append(
                f"The AI model could not mark {join_ids(failed)}; "
                f"{'it has' if len(failed) == 1 else 'they have'} been given 0 and flagged for you to mark."
            )
        return grades, usage, warnings

    def _result(
        self,
        key: AnswerKey,
        mode: PageMode,
        pages: list[str],
        grades: list[QuestionGrade],
        usage: Usage,
        warnings: list[str],
        student_ref: str,
    ) -> ScriptResult:
        return ScriptResult(
            student_ref=student_ref,
            key_title=key.title,
            key_fingerprint=key.fingerprint(),
            mode=mode,
            pages=pages,
            grades=grades,
            usage=usage,
            model=self.provider.model,
            warnings=warnings,
            engine_version=scriptmark.__version__,
        )
