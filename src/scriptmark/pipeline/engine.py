"""GradingEngine: page photos (or typed answers) in, a reviewed-ready ``ScriptResult`` out.

The engine holds no mutable state besides the provider, so one instance can grade several scripts at once from
background threads.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import cv2
import numpy as np

import scriptmark
from scriptmark.imaging.preprocess import ImageError, enhance, load_image
from scriptmark.imaging.redact import DEFAULT_HEADER_FRACTION, blank_quad
from scriptmark.imaging.sheets import DetectedPage, crop_questions, detect_sheet, looks_like_template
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


NAME_BOX_MARGIN = 12
"""Canonical pixels added around a located sheet's name box before it is blanked for whole-page reading."""


def _unlocated_sheet_warning(page_number: int) -> str:
    return (
        f"Page {page_number} looks like an answer sheet but its corner markers could not all be found — please "
        "retake the photo with all four corners visible. Nothing from this script was sent to the AI model, so "
        "every question is blank and flagged; grade it again once the photo is retaken."
    )


def _unlocated_sheet_reason(page_numbers: list[int]) -> str:
    pages = ("page " if len(page_numbers) == 1 else "pages ") + join_ids([str(n) for n in page_numbers])
    return f"Not read: the answer sheet on {pages} could not be located — retake the photo and grade again."


def _unread_code_warning(page_number: int) -> str:
    return f"The exam code on page {page_number} could not be read; check this script belongs to this exam."


UNREAD_CODE_REASON = "The exam code on this answer sheet could not be read — check the script belongs to this exam."
KEY_EDITED_WARNING = (
    "The answer key was edited after these sheets were printed. If you did not change it, check these sheets "
    "belong to this exam."
)


KEY_CHANGED_WARNING = (
    "The answer key was edited after this script was graded, so some marks come from the old key and this one "
    "re-marked question from the new key. Grade the whole script again to mark everything the same way."
)


class EngineError(RuntimeError):
    """The script cannot be graded as asked (no pages, unreadable image, sheet not recognised...)."""


@dataclass(frozen=True)
class EngineSettings:
    transcription_threshold: float = 0.75
    grade_threshold: float = 0.70
    max_concurrency: int = 4
    enhance: bool = True
    header_fraction: float = DEFAULT_HEADER_FRACTION
    """Top strip of every whole page that is blanked before upload (where names are written)."""
    max_images_per_request: int = 16
    """Most answer-box crops sent in one model request (some endpoints cap images); 0 = no limit."""

    def __post_init__(self) -> None:
        for name in ("transcription_threshold", "grade_threshold"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if not 0.0 <= self.header_fraction <= 0.5:
            raise ValueError("header_fraction must be between 0 and 0.5")
        if self.max_images_per_request < 0:
            raise ValueError("max_images_per_request must not be negative")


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


def _source_digest(pages: Sequence[str | Path | bytes]) -> str:
    """sha256 of the original page bytes in upload order: identifies the script for offline replay (R6)."""
    digest = hashlib.sha256()
    for src in pages:
        digest.update(bytes(src) if isinstance(src, bytes | bytearray) else Path(src).read_bytes())
    return digest.hexdigest()


def _blank_name_box(img: np.ndarray, page: DetectedPage) -> np.ndarray:
    """Blank a located sheet's name box (projected back onto the photo, with a margin) before whole-page upload."""
    n, m = page.layout.name_box, NAME_BOX_MARGIN
    x0, y0, x1, y1 = n.x - m, n.y - m, n.x + n.w + m, n.y + n.h + m
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64).reshape(-1, 1, 2)
    try:
        pts = cv2.perspectiveTransform(corners, np.linalg.inv(page.homography)).reshape(-1, 2)
    except (np.linalg.LinAlgError, cv2.error):
        pts = None
    if pts is None or not np.isfinite(pts).all():
        raise EngineError("A located answer sheet's name box could not be blanked; nothing was sent.")
    return blank_quad(img, pts, margin=4)


def _with_reason(grade: QuestionGrade, reason: str) -> QuestionGrade:
    reasons = grade.review_reasons if reason in grade.review_reasons else [*grade.review_reasons, reason]
    return grade.model_copy(update={"needs_review": True, "review_reasons": reasons})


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


NO_ANSWER_FOUND = "No answer was found on the page for this question — check the script."
MODEL_FAILURE_WARNING = "The AI model could not mark "


def _blank_whole_page(grade: QuestionGrade) -> bool:
    return grade.transcription.is_blank and not grade.transcription.corrected_by_teacher


def _model_failure_warnings(grades: list[QuestionGrade]) -> list[str]:
    failed = [g.question_id for g in grades if any(r.startswith(MODEL_ERROR_PREFIX) for r in g.review_reasons)]
    if not failed:
        return []
    return [
        f"{MODEL_FAILURE_WARNING}{join_ids(failed)}; "
        f"{'it has' if len(failed) == 1 else 'they have'} been given 0 and flagged for you to mark."
    ]


def _unread_transcription(question_id: str, bbox: BBox | None = None) -> Transcription:
    return Transcription(
        question_id=question_id, text="", confidence=0.0, notes="Not read: the model call failed.", bbox=bbox
    )


class GradingEngine:
    """Transcribe → grade → flag. Thread-safe for concurrent scripts."""

    def __init__(self, provider: Provider | None, settings: EngineSettings | None = None) -> None:
        self.provider = provider
        self.settings = settings or EngineSettings()
        self._transcriber = (
            Transcriber(
                provider,
                header_fraction=self.settings.header_fraction,
                max_images_per_request=self.settings.max_images_per_request,
            )
            if provider is not None
            else None
        )
        # One limiter for every script this engine grades at once, so concurrent scripts share the model's rate limit.
        self._model_slots = threading.BoundedSemaphore(self.settings.max_concurrency)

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
        if isinstance(pages, str | Path | bytes | bytearray):
            raise EngineError("Give the pages as a list (one entry per page), not a single file path or image.")
        if not pages:
            raise EngineError("No pages were given for this script.")
        if len({isinstance(p, bytes | bytearray) for p in pages}) > 1:
            raise EngineError("Give either all file paths or all image bytes for a script, not a mix of both.")
        if self._transcriber is None:
            raise ProviderError("no AI provider is configured for reading handwriting")
        report = _Progress(progress)
        report(READING, 0.1)
        images = self._load(pages)
        warnings: list[str] = []
        stored = [str(p) for p in pages if not isinstance(p, bytes | bytearray)]
        page_mode, detected, unlocated = self._choose_mode(key, images, mode, warnings)
        if unlocated:
            # A page that looks like an answer sheet but could not be located: its name box cannot be blanked
            # reliably, so nothing from this script is sent anywhere (review T2-C1).
            return self._refuse_unlocated(key, unlocated, stored, warnings, student_ref, report)
        report(READING, 0.2)
        source_digest = _source_digest(pages)
        used = [d for d in detected if d is not None]
        template_boxes: dict[str, BBox] = {}
        try:
            if page_mode == "template":
                transcriptions, usage, notes = self._transcribe_template(
                    key, images, used, source_digest, template_boxes
                )
            else:
                prepared = [
                    img if d is None else _blank_name_box(img, d) for img, d in zip(images, detected, strict=True)
                ]
                if self.settings.enhance:
                    prepared = [enhance(img) for img in prepared]
                assert self._transcriber is not None
                transcriptions, usage, notes = self._transcriber.whole_page(key, prepared, source_digest=source_digest)
        except EngineError:
            raise
        except Exception as e:  # a provider/imaging bug must not lose the script: flag everything instead
            if isinstance(e, ProviderError):
                detail = str(e) or type(e).__name__
            else:
                log.exception("transcription failed unexpectedly")
                detail = f"unexpected {type(e).__name__}"
            log.warning("transcription failed: %s", detail)
            warnings.append(
                f"The handwriting could not be read because the AI model could not be reached or answered badly "
                f"({detail}). Every question has been flagged for you to mark by hand, or you can grade this "
                "script again later."
            )
            spent = getattr(e, "usage", None)
            usage = spent if isinstance(spent, Usage) else Usage()
            grades = [
                model_error_grade(q, _unread_transcription(q.id, template_boxes.get(q.id)), detail)
                for q in key.questions
            ]
            grades = self._check_sheet_identity(key, page_mode, detected, grades, warnings)
            report(DONE, 1.0)
            return self._result(key, page_mode, stored, grades, usage, warnings, student_ref)
        warnings += notes
        report(MARKING, 0.5)
        grades, grade_usage, grade_warnings = self._grade_all(key, transcriptions, report, start=0.5, end=0.95)
        warnings += grade_warnings
        if page_mode == "whole_page":
            # The model decides which handwriting belongs to which question, so a "blank" may be a misplaced answer.
            grades = [_with_reason(g, NO_ANSWER_FOUND) if _blank_whole_page(g) else g for g in grades]
        grades = self._check_sheet_identity(key, page_mode, detected, grades, warnings)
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
            corrected_by_teacher=True,
        )  # machine notes ("not read", "parts joined") and final_answer described the old text: dropped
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
        new.warnings = [w for w in new.warnings if not w.startswith(MODEL_FAILURE_WARNING)]
        new.warnings += _model_failure_warnings(new.grades)
        if key.fingerprint() != result.key_fingerprint and KEY_CHANGED_WARNING not in new.warnings:
            new.warnings.append(KEY_CHANGED_WARNING)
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

    @staticmethod
    def _looks_like_template(img: np.ndarray) -> bool:
        try:
            return looks_like_template(img)
        except Exception:  # fail closed: an unexpected error must not let a sheet's name box be uploaded
            log.warning("answer-sheet check failed; treating the page as an answer sheet", exc_info=True)
            return True

    def _choose_mode(
        self, key: AnswerKey, images: list[np.ndarray], mode: Mode, warnings: list[str]
    ) -> tuple[PageMode, list[DetectedPage | None], list[int]]:
        """``(page mode, detected sheet per image or None, 1-based pages that look like unlocatable sheets)``.

        Sheets are looked for in every mode: whole-page reading blanks a located sheet's name box, and refuses
        (third item non-empty) any page that looks like an answer sheet but cannot be located.
        """
        detected = [self._detect(img, key) for img in images]
        missing = [n for n, d in enumerate(detected, start=1) if d is None]
        if mode == "template" and missing:
            raise EngineError(
                f"{_pages_phrase(missing)} not recognised as an answer sheet for “{key.title}”. Check that the photo "
                "shows all four corner squares and the QR code, or grade it as ordinary pages."
            )
        unlocated = [n for n in missing if self._looks_like_template(images[n - 1])]
        if unlocated:
            return "template", detected, unlocated
        if mode == "auto" and not missing:
            return "template", detected, []
        if mode == "auto" and len(missing) < len(detected):
            warnings.append(
                f"{_pages_phrase(missing)} not recognised as an answer sheet, so the whole page was read instead "
                "(every page of this script was read as an ordinary page)."
            )
        return "whole_page", detected, []

    def _refuse_unlocated(
        self,
        key: AnswerKey,
        unlocated: list[int],
        stored: list[str],
        warnings: list[str],
        student_ref: str,
        report: _Progress,
    ) -> ScriptResult:
        """All questions blank and flagged, a re-photo warning per page, and no model call."""
        warnings += [_unlocated_sheet_warning(n) for n in unlocated]
        reason = _unlocated_sheet_reason(unlocated)
        note = "Not read: an answer-sheet page could not be located, so nothing was sent to the AI model."
        transcriptions = {
            q.id: Transcription(question_id=q.id, text="", confidence=0.0, notes=note) for q in key.questions
        }
        grades, usage, grade_warnings = self._grade_all(key, transcriptions, report, start=0.2, end=0.95)
        grades = [_with_reason(g, reason) for g in grades]
        report(DONE, 1.0)
        return self._result(key, "template", stored, grades, usage, warnings + grade_warnings, student_ref)

    def _check_sheet_identity(
        self,
        key: AnswerKey,
        page_mode: PageMode,
        detected: list[DetectedPage | None],
        grades: list[QuestionGrade],
        warnings: list[str],
    ) -> list[QuestionGrade]:
        """Warn and flag when a sheet's exam code was not read; note when the key changed since printing."""
        unread_pages = [n for n, d in enumerate(detected, start=1) if d is not None and not d.qr_read]
        flagged: set[str] = set()
        for n in unread_pages:
            warnings.append(_unread_code_warning(n))
            page = detected[n - 1]
            assert page is not None
            # In whole-page mode answers cannot be tied to a page, so the whole script is in doubt.
            flagged |= set(page.layout.question_boxes) if page_mode == "template" else set(key.question_ids)
        printed = {d.content_fingerprint for d in detected if d is not None and d.content_fingerprint is not None}
        if printed - {key.fingerprint()}:
            warnings.append(KEY_EDITED_WARNING)
        return [_with_reason(g, UNREAD_CODE_REASON) if g.question_id in flagged else g for g in grades]

    def _transcribe_template(
        self,
        key: AnswerKey,
        images: list[np.ndarray],
        detected: list[DetectedPage],
        source_digest: str,
        bboxes: dict[str, BBox],
    ) -> TranscriptionResult:
        """``bboxes`` is filled in as boxes are found, so the caller still has them if the model call fails."""
        crops: dict[str, np.ndarray] = {}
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
        assert self._transcriber is not None
        transcriptions, usage, notes = self._transcriber.crops(key, crops, bboxes, source_digest=source_digest)
        return transcriptions, usage, warnings + notes

    def _grade_one(self, question: Question, transcription: Transcription) -> tuple[QuestionGrade, Usage]:
        try:
            if question.scheme == "rubric":
                with self._model_slots:
                    return grade_question(question, transcription, self.provider)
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
        warnings = _model_failure_warnings(grades)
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
            model=self.provider.model if self.provider is not None else "rules",
            warnings=warnings,
            engine_version=scriptmark.__version__,
        )
