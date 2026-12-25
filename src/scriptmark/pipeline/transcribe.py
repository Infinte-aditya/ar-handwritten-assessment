"""Reading handwriting: one model call per script, normalised into one ``Transcription`` per question."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from functools import partial
from typing import Any, TypeVar

import numpy as np

from scriptmark.imaging.preprocess import encode_jpeg
from scriptmark.imaging.redact import blank_header
from scriptmark.llm.base import LLMRequest, Provider, ResponseFormatError
from scriptmark.models import AnswerKey, BBox, Transcription, Usage
from scriptmark.pipeline import prompts
from scriptmark.pipeline.normalize import (
    MERGED_NOTE,
    coerce_bbox,
    coerce_bool,
    coerce_confidence,
    coerce_number,
    coerce_page,
    coerce_str,
    coerce_text,
    match_question_id,
)

_T = TypeVar("_T")
TranscriptionResult = tuple[dict[str, Transcription], Usage, list[str]]

HEADER_FRACTION = 0.12
PAGE_MAX_SIDE = 1600
CROP_MAX_SIDE = 1200


def join_ids(ids: list[str]) -> str:
    """``["Q1"]`` → ``"Q1"``; ``["Q1", "Q2", "Q3"]`` → ``"Q1, Q2 and Q3"``."""
    return ids[0] if len(ids) == 1 else f"{', '.join(ids[:-1])} and {ids[-1]}"


def _entries(data: dict[str, Any]) -> list[tuple[Any, dict[str, Any]]]:
    """``(raw_id, item)`` pairs from ``{"answers": [...]}`` or ``{"answers": {"Q1": {...} | "text"}}``."""
    answers = data.get("answers")
    if isinstance(answers, list):
        return [
            (item.get("question_id", item.get("id", item.get("question"))), item)
            for item in answers
            if isinstance(item, dict)
        ]
    if isinstance(answers, dict):
        return [(k, v if isinstance(v, dict) else {"text": v}) for k, v in answers.items()]
    raise ResponseFormatError("the model's reply did not contain an 'answers' list")


def _merge(a: Transcription, b: Transcription) -> Transcription:
    """Join an answer that the model split into parts (e.g. continued on the next page)."""
    if b.is_blank:
        return a
    if a.is_blank:
        return b
    notes: list[str] = []
    for n in (a.notes, b.notes, MERGED_NOTE):
        if n and n not in notes:
            notes.append(n)
    return a.model_copy(
        update={
            "text": f"{a.text}\n{b.text}",
            "confidence": min(a.confidence, b.confidence),
            "legible": a.legible and b.legible,
            "notes": "; ".join(notes),
            "bbox": a.bbox or b.bbox,
            "final_answer": b.final_answer or a.final_answer,
        }
    )


def _raw_page(item: dict[str, Any]) -> float | None:
    raw_box = item.get("bbox")
    return coerce_number(item.get("page", raw_box.get("page") if isinstance(raw_box, dict) else None))


def parse_transcriptions(
    data: dict[str, Any], question_ids: Iterable[str], *, page_count: int | None = None
) -> tuple[dict[str, Transcription], list[str]]:
    """Normalise a transcription reply. ``page_count`` set → read ``page``/``bbox`` (whole-page mode).

    Returns the answers found (by key id) and warnings for unknown ids. Missing ids are left to the caller.
    """
    ids = list(question_ids)
    found: dict[str, Transcription] = {}
    unknown: list[str] = []
    entries = _entries(data)
    zero_based = bool(page_count) and any(_raw_page(item) == 0 for _, item in entries)
    for raw_id, item in entries:
        qid = match_question_id(raw_id, ids)
        if qid is None:
            unknown.append(str(raw_id))
            continue
        text, illegible_marker = coerce_text(item.get("text"))
        bbox: BBox | None = None
        if page_count:
            raw_box = item.get("bbox")
            page = coerce_page(_raw_page(item), page_count, zero_based=zero_based)
            bbox = coerce_bbox(raw_box, page) if page is not None else None
        t = Transcription(
            question_id=qid,
            text=text,
            confidence=coerce_confidence(item.get("confidence")),
            legible=coerce_bool(item.get("legible"), True) and not illegible_marker,
            bbox=bbox,
            notes=coerce_str(item.get("notes")),
            final_answer=coerce_text(item.get("final_answer"))[0],
        )
        found[qid] = _merge(found[qid], t) if qid in found else t
    warnings = []
    if unknown:
        names = join_ids([repr(u) for u in unknown])
        warnings.append(
            f"The model returned an answer for a question that is not in the answer key ({names}); it was ignored."
        )
    return found, warnings


def blank_transcription(question_id: str, note: str = "") -> Transcription:
    """A blank answer the pipeline is unsure about (confidence 0), so it is always flagged for review."""
    return Transcription(question_id=question_id, text="", confidence=0.0, notes=note)


def _replay_key(kind: str, key: AnswerKey, source_digest: str | None, qids: Iterable[str]) -> str | None:
    """Stable id of a logical request (independent of JPEG bytes); ``None`` without a ``source_digest``."""
    if not source_digest:
        return None
    raw = f"{kind}|{prompts.PROMPT_VERSION}|{key.fingerprint()}|{source_digest}|{','.join(qids)}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _parse_chunk(chunk: list[str], data: dict[str, Any]) -> tuple[dict[str, Transcription], list[str]]:
    return parse_transcriptions(data, chunk)


def _call(provider: Provider, request: LLMRequest, parse: Callable[[dict[str, Any]], _T]) -> tuple[_T, Usage]:
    """Run one transcription request and ``parse`` its reply.

    A reply that is not usable is forgotten by any response cache (so a later retry asks the model again), and
    the tokens it cost stay on the raised error (``usage``) so the engine can still count them.
    """
    try:
        response = provider.complete_json(request)
        try:
            return parse(response.data), response.usage
        except ResponseFormatError as e:
            e.usage = response.usage  # type: ignore[attr-defined]
            raise
    except ResponseFormatError:
        invalidate = getattr(provider, "invalidate", None)
        if callable(invalidate):
            invalidate(request)
        raise


class Transcriber:
    """Turns page images or answer-box crops into transcriptions with one model call. Stateless, thread-safe."""

    def __init__(
        self, provider: Provider, *, header_fraction: float = HEADER_FRACTION, max_images_per_request: int = 0
    ) -> None:
        self._provider = provider
        self._header_fraction = header_fraction
        self._max_images = max_images_per_request  # 0 = no limit

    def whole_page(
        self, key: AnswerKey, images: list[np.ndarray], source_digest: str | None = None
    ) -> TranscriptionResult:
        """Transcribe every question from whole pages (header band blanked on each page before upload)."""
        if not images:
            raise ValueError("no page images to transcribe")
        jpegs = [encode_jpeg(blank_header(img, self._header_fraction), max_side=PAGE_MAX_SIDE) for img in images]
        replay_key = _replay_key("whole_page", key, source_digest, key.question_ids)
        request = prompts.transcribe_whole_page_request(key, jpegs, replay_key)
        (found, warnings), usage = _call(
            self._provider,
            request,
            lambda data: parse_transcriptions(data, key.question_ids, page_count=len(images)),
        )
        missing = [q for q in key.question_ids if q not in found]
        if missing:
            warnings.append(
                f"The model returned no answer for {join_ids(missing)}; "
                f"{'it is' if len(missing) == 1 else 'they are'} treated as blank and flagged for review."
            )
        note = "The model did not return an answer for this question."
        out = {q: found.get(q) or blank_transcription(q, note) for q in key.question_ids}
        return out, usage, warnings

    def _chunks(self, ids: list[str]) -> list[list[str]]:
        size = self._max_images if self._max_images > 0 else max(1, len(ids))
        return [ids[i : i + size] for i in range(0, len(ids), size)]

    def crops(
        self,
        key: AnswerKey,
        crops: dict[str, np.ndarray],
        bboxes: dict[str, BBox],
        source_digest: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe answer-box crops (one labelled image per question); boxes come from ``bboxes``.

        With ``max_images_per_request`` set, the crops are sent in several requests and the replies merged.
        """
        ids = [q for q in key.question_ids if q in crops]
        warnings: list[str] = []
        usage = Usage()
        found: dict[str, Transcription] = {}
        for chunk in self._chunks(ids):
            jpegs = {q: encode_jpeg(crops[q], max_side=CROP_MAX_SIDE) for q in chunk}
            request = prompts.transcribe_crops_request(key, jpegs, _replay_key("crops", key, source_digest, chunk))
            try:
                (part, part_warnings), part_usage = _call(self._provider, request, partial(_parse_chunk, chunk))
            except ResponseFormatError as e:
                if usage.calls or usage.cached_calls:  # keep what the earlier requests cost
                    e.usage = usage + getattr(e, "usage", Usage())  # type: ignore[attr-defined]
                raise
            usage = usage + part_usage
            found.update(part)
            warnings += part_warnings
        returned_nothing = [q for q in ids if q not in found]
        if returned_nothing:
            warnings.append(
                f"The model returned no answer for {join_ids(returned_nothing)}; "
                f"{'it is' if len(returned_nothing) == 1 else 'they are'} treated as blank and flagged for review."
            )
        no_crop = [q for q in key.question_ids if q not in crops]
        if no_crop:
            warnings.append(
                f"{join_ids(no_crop)} {'was' if len(no_crop) == 1 else 'were'} not found on the uploaded answer "
                f"sheets (a page may be missing), so {'it is' if len(no_crop) == 1 else 'they are'} marked as blank "
                "and flagged for review."
            )
        out: dict[str, Transcription] = {}
        for q in key.question_ids:
            if q in found:
                out[q] = found[q].model_copy(update={"bbox": bboxes.get(q)})
            elif q in crops:
                out[q] = blank_transcription(q, "The model did not return an answer for this question.").model_copy(
                    update={"bbox": bboxes.get(q)}
                )
            else:
                out[q] = blank_transcription(q, "This question's answer box was not on any uploaded page.")
        return out, usage, warnings
