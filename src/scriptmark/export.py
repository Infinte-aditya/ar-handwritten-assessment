"""Teacher-facing exports: class CSV/summary, per-student feedback and annotated pages."""

from __future__ import annotations

import csv
import html
import json
import re
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scriptmark.imaging.overlay import OverlayItem, draw_overlay, to_png_bytes
from scriptmark.models import AnswerKey, ScriptResult, status_for

PASS_PERCENT = 50.0
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _fmt(value: float) -> str:
    return f"{value:g}"


def display_name(result: ScriptResult) -> str:
    return result.student_ref.strip() or f"Script {result.script_id}"


_WIN_RESERVED = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
)


def safe_filename(name: str) -> str:
    """Filesystem-safe stem: word characters, dots and dashes only (avoids Windows reserved names)."""
    cleaned = re.sub(r"[^\w.\-]+", "_", name.strip(), flags=re.UNICODE).strip("._")
    if not cleaned:
        return "script"
    if cleaned.split(".", 1)[0].casefold() in _WIN_RESERVED:
        cleaned = f"_{cleaned}"
    return cleaned[:80]


def _csv_text(value: str) -> str:
    return "'" + value if value.startswith(_FORMULA_PREFIXES) else value


# --------------------------------------------------------------------------
# Class level
# --------------------------------------------------------------------------


def class_rows(results: Sequence[ScriptResult], key: AnswerKey) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in results:
        row: dict[str, Any] = {"student": display_name(r), "script_id": r.script_id}
        for q in key.questions:
            row[q.id] = r.final_mark(q.id) if any(g.question_id == q.id for g in r.grades) else ""
        row.update(
            total=r.final_total,
            max=r.max_total,
            percentage=r.percentage,
            grade=r.grade_band,
            needs_review=r.needs_review_count,
            approved="yes" if r.fully_approved else "no",
            suggested_total=r.suggested_total,
        )
        rows.append(row)
    return rows


def write_class_csv(results: Sequence[ScriptResult], key: AnswerKey, path: Path | str) -> None:
    rows = class_rows(results, key)
    fields = ["student", "script_id", *[q.id for q in key.questions]]
    fields += ["total", "max", "percentage", "grade", "needs_review", "approved", "suggested_total"]
    with Path(path).open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for row in rows:
            out: list[str] = []
            for f in fields:
                v = row[f]
                if isinstance(v, float) and f != "percentage":
                    v = _fmt(v)
                out.append(_csv_text(v) if isinstance(v, str) and f == "student" else str(v))
            w.writerow(out)


def class_summary(results: Sequence[ScriptResult], key: AnswerKey) -> dict[str, Any]:
    n = len(results)
    summary: dict[str, Any] = {
        "count": n,
        "mean_percentage": 0.0,
        "median_percentage": 0.0,
        "min_percentage": 0.0,
        "max_percentage": 0.0,
        "pass_rate": 0.0,
        "per_question": {},
        "model_agreement": 0.0,
        "reviewed_questions": 0,
        "total_cost_usd": 0.0,
    }
    if not n:
        return summary
    pcts = [r.percentage for r in results]
    summary.update(
        mean_percentage=round(statistics.fmean(pcts), 2),
        median_percentage=statistics.median(pcts),
        min_percentage=min(pcts),
        max_percentage=max(pcts),
        pass_rate=sum(p >= PASS_PERCENT for p in pcts) / n,
        total_cost_usd=round(sum(r.usage.cost_usd for r in results), 8),
    )
    kept = reviewed = 0
    for q in key.questions:
        marks = [r.final_mark(q.id) for r in results if any(g.question_id == q.id for g in r.grades)]
        if marks:
            summary["per_question"][q.id] = {
                "mean_mark": statistics.fmean(marks),
                "pct_full_marks": sum(m >= q.marks - 1e-9 for m in marks) / len(marks),
                "max_marks": q.marks,
            }
    for r in results:
        for g in r.grades:
            ov = r.overrides.get(g.question_id)
            if ov is None or not (ov.approved or ov.awarded is not None):
                continue  # only questions a teacher has looked at say anything about agreement
            reviewed += 1
            kept += abs(r.final_mark(g.question_id) - g.awarded) < 1e-9
    summary["reviewed_questions"] = reviewed
    summary["model_agreement"] = kept / reviewed if reviewed else 0.0
    return summary


# --------------------------------------------------------------------------
# Per-student feedback
# --------------------------------------------------------------------------


def feedback_markdown(result: ScriptResult, key: AnswerKey) -> str:
    lines = [f"# {key.title}", "", f"**Student:** {display_name(result)}", ""]
    lines.append(
        f"**Total:** {_fmt(result.final_total)} / {_fmt(result.max_total)} "
        f"({result.percentage:g}%, grade {result.grade_band})"
    )
    for g in result.grades:
        prompt = key.question(g.question_id).prompt if g.question_id in key.question_ids else ""
        ov = result.overrides.get(g.question_id)
        lines += ["", f"## Question {g.question_id}", ""]
        if prompt:
            lines.append(f"*{prompt}*")
            lines.append("")
        lines.append(f"**What we read:** {g.transcription.text or '(blank)'}")
        lines.append(f"**Mark:** {_fmt(result.final_mark(g.question_id))} / {_fmt(g.max_marks)}")
        lines += [f"- {f}" for f in g.feedback]
        if ov and ov.comment:
            lines.append(f"**Teacher comment:** {ov.comment}")
    return "\n".join(lines) + "\n"


_CSS = (
    "body{font-family:system-ui,sans-serif;max-width:760px;margin:2em auto;padding:0 1em;color:#222}"
    "h1{font-size:1.5em}.q{border:1px solid #ccc;border-radius:6px;padding:.8em 1em;margin:1em 0;"
    "break-inside:avoid}.mark{float:right;font-weight:bold}.prompt{color:#555;font-style:italic}"
    ".read{background:#f6f6f6;padding:.4em .6em;border-radius:4px;white-space:pre-wrap}"
    ".comment{border-left:3px solid #b05;padding-left:.6em;margin-top:.5em}"
    "@media print{body{margin:0}}"
)


def feedback_html(result: ScriptResult, key: AnswerKey) -> str:
    e = html.escape
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>{e(key.title)} - {e(display_name(result))}</title><style>{_CSS}</style></head><body>",
        f"<h1>{e(key.title)}</h1><p><strong>Student:</strong> {e(display_name(result))}</p>",
        f"<p><strong>Total:</strong> {_fmt(result.final_total)} / {_fmt(result.max_total)} "
        f"({result.percentage:g}%, grade {e(result.grade_band)})</p>",
    ]
    for g in result.grades:
        prompt = key.question(g.question_id).prompt if g.question_id in key.question_ids else ""
        ov = result.overrides.get(g.question_id)
        parts.append(
            f"<div class='q'><span class='mark'>{_fmt(result.final_mark(g.question_id))} / {_fmt(g.max_marks)}</span>"
            f"<h2>Question {e(g.question_id)}</h2>"
        )
        if prompt:
            parts.append(f"<p class='prompt'>{e(prompt)}</p>")
        parts.append(f"<p>What we read:</p><div class='read'>{e(g.transcription.text) or '(blank)'}</div>")
        if g.feedback:
            parts.append("<ul>" + "".join(f"<li>{e(f)}</li>" for f in g.feedback) + "</ul>")
        if ov and ov.comment:
            parts.append(f"<div class='comment'><strong>Teacher comment:</strong> {e(ov.comment)}</div>")
        parts.append("</div>")
    parts.append("</body></html>")
    return "".join(parts)


# --------------------------------------------------------------------------
# Annotated pages
# --------------------------------------------------------------------------


def _read_image(path: str | Path) -> np.ndarray | None:
    """Decode an image; works for non-ASCII paths on Windows (``cv2.imread`` does not)."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def annotated_pages_numbered(result: ScriptResult, key: AnswerKey) -> list[tuple[int, bytes]]:
    """``(1-based page number, PNG)`` for each readable page with mark overlays.

    Contract: ``transcription.bbox`` is normalised to the *stored* page image (the engine projects
    template boxes onto the original photo), so boxes are drawn without any further transform.
    Missing or unreadable page files are skipped.
    """
    del key  # marks come from the result itself
    items: list[OverlayItem] = []
    for g in result.grades:
        bbox = g.transcription.bbox
        if bbox is None:
            continue
        final = result.final_mark(g.question_id)
        status = (
            "review" if g.needs_review and not result.is_approved(g.question_id) else status_for(final, g.max_marks)
        )
        items.append(OverlayItem(bbox=bbox, label=f"{_fmt(final)}/{_fmt(g.max_marks)}", status=status))
    out: list[tuple[int, bytes]] = []
    for n, path in enumerate(result.pages):
        img = _read_image(path)
        if img is None:
            continue
        out.append((n + 1, to_png_bytes(draw_overlay(img, items, page=n))))
    return out


def annotated_pages(result: ScriptResult, key: AnswerKey) -> list[bytes]:
    """PNG per readable page with mark overlays (see :func:`annotated_pages_numbered`)."""
    return [png for _, png in annotated_pages_numbered(result, key)]


def export_bundle(results: Sequence[ScriptResult], key: AnswerKey, out_dir: Path | str) -> Path:
    out = Path(out_dir)
    (out / "feedback").mkdir(parents=True, exist_ok=True)
    (out / "annotated").mkdir(exist_ok=True)
    write_class_csv(results, key, out / f"{safe_filename(key.title)}_results.csv")
    (out / "summary.json").write_text(json.dumps(class_summary(results, key), indent=2), encoding="utf-8")
    used: set[str] = set()
    for r in results:
        stem = safe_filename(display_name(r))
        if stem.casefold() in used:
            stem = f"{stem}_{r.script_id}"
        used.add(stem.casefold())
        (out / "feedback" / f"{stem}.html").write_text(feedback_html(r, key), encoding="utf-8")
        for num, png in annotated_pages_numbered(r, key):
            (out / "annotated" / f"{stem}_p{num}.png").write_bytes(png)
    return out
