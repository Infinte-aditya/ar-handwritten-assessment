#!/usr/bin/env python3
"""Terminal prototype for AR-Assisted Assessment.

Marks a list of plain-text answers against an answer key that holds the
correct answers and a marking scheme. No vision or AR: both the key and the
answers are text, so the grading logic can be tested on its own.

Usage:
    python3 prototype/marker.py --key prototype/answer_key.json --answers prototype/answers.json
    python3 prototype/marker.py --key prototype/answer_key.json --interactive
    python3 prototype/marker.py --key prototype/answer_key.json --json < answers.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMES = ("exact", "numeric", "choice", "keywords")

GRADE_BANDS = (
    (90.0, "A+"),
    (80.0, "A"),
    (70.0, "B"),
    (60.0, "C"),
    (50.0, "D"),
    (0.0, "F"),
)

NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:\s*/\s*-?\d+)?", re.ASCII)


# --------------------------------------------------------------------------
# Data types
# --------------------------------------------------------------------------

@dataclass
class QuestionResult:
    id: str
    prompt: str
    scheme: str
    answer: str
    awarded: float
    total: float
    status: str
    feedback: list[str] = field(default_factory=list)


@dataclass
class Report:
    key_title: str
    results: list[QuestionResult]
    awarded: float
    total: float
    percentage: float
    grade: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class StudentReport:
    student: str
    report: Report


@dataclass
class BatchReport:
    key_title: str
    students: list[StudentReport]
    class_average: float
    highest: float
    lowest: float
    per_question_avg: dict[str, float]
    total_questions: int
    total_marks: float


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------

def canonical(text: Any) -> str:
    """Normalise text for comparison: unicode, case, labels, punctuation, spaces."""
    s = unicodedata.normalize("NFKC", str(text if text is not None else ""))
    s = s.casefold().strip()
    s = re.sub(r"^(?:ans(?:wer)?|sol(?:ution)?)\s*[:\-.]\s*", "", s)
    s = re.sub(r"[^0-9a-z/+\-=*. ]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .")


def mentions(text: str, keyword: str) -> bool:
    """True when the canonical keyword appears as a whole word/phrase in text."""
    kw = canonical(keyword)
    if not kw:
        return False
    return re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", text) is not None


def parse_number(text: Any) -> float | None:
    """Extract the first number from an answer (supports decimals and fractions)."""
    raw = unicodedata.normalize("NFKC", str(text if text is not None else "")).strip()
    match = NUMBER_RE.search(raw)
    if not match:
        return None
    token = re.sub(r"\s+", "", match.group(0))
    try:
        if "/" in token:
            num, den = token.split("/", 1)
            den_val = float(den)
            if den_val == 0:
                return None
            return float(num) / den_val
        return float(token)
    except ValueError:
        return None


def fmt_mark(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


# --------------------------------------------------------------------------
# Key and answer loading / validation
# --------------------------------------------------------------------------

def _require_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number, got {value!r}")
    if value <= 0:
        raise ValueError(f"{label} must be greater than 0, got {value!r}")
    return float(value)


def validate_question(raw: Any, index: int) -> dict[str, Any]:
    where = f"question #{index + 1}"
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: must be an object")
    q = dict(raw)
    qid = q.get("id")
    if not isinstance(qid, str) or not qid.strip():
        raise ValueError(f"{where}: needs a non-empty string 'id'")
    q["id"] = qid.strip()
    q["prompt"] = str(q.get("prompt", "")).strip()

    scheme = q.get("scheme", "exact")
    if scheme not in SCHEMES:
        raise ValueError(f"{q['id']}: unknown scheme {scheme!r} (expected one of {', '.join(SCHEMES)})")
    q["scheme"] = scheme

    q["marks"] = _require_number(q.get("marks"), f"{q['id']}: 'marks'")

    if scheme == "exact":
        if q.get("answer") is None and not q.get("accept"):
            raise ValueError(f"{q['id']}: exact scheme needs 'answer' and/or 'accept'")
        accepted = q.get("accept") or []
        if not isinstance(accepted, list):
            raise ValueError(f"{q['id']}: 'accept' must be a list")
        if q.get("answer") is not None:
            accepted = [q["answer"], *accepted]
        if not any(canonical(a) for a in accepted):
            raise ValueError(f"{q['id']}: exact scheme has no usable accepted answer")
        q["accept"] = accepted

    elif scheme == "numeric":
        if "answer" not in q:
            raise ValueError(f"{q['id']}: numeric scheme needs a numeric 'answer'")
        if isinstance(q["answer"], bool) or not isinstance(q["answer"], (int, float)):
            raise ValueError(f"{q['id']}: numeric 'answer' must be a number")
        tolerance = q.get("tolerance", 0)
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or tolerance < 0:
            raise ValueError(f"{q['id']}: 'tolerance' must be a non-negative number")
        q["tolerance"] = float(tolerance)

    elif scheme == "choice":
        if q.get("answer") is None:
            raise ValueError(f"{q['id']}: choice scheme needs an 'answer'")
        accepted = q.get("accept") or []
        if not isinstance(accepted, list):
            raise ValueError(f"{q['id']}: 'accept' must be a list")
        q["accept"] = [q["answer"], *accepted]

    elif scheme == "keywords":
        points = q.get("key_points")
        if not isinstance(points, list) or not points:
            raise ValueError(f"{q['id']}: keywords scheme needs a non-empty 'key_points' list")
        cleaned = []
        for n, point in enumerate(points, start=1):
            if not isinstance(point, dict):
                raise ValueError(f"{q['id']}: key point #{n} must be an object")
            keywords = point.get("keywords")
            if not isinstance(keywords, list) or not [k for k in keywords if canonical(k)]:
                raise ValueError(f"{q['id']}: key point #{n} needs a non-empty 'keywords' list")
            cleaned.append(
                {
                    "point": str(point.get("point", f"key point #{n}")),
                    "keywords": [str(k) for k in keywords],
                    "marks": _require_number(point.get("marks", 1), f"{q['id']}: key point #{n} marks"),
                }
            )
        q["key_points"] = cleaned

    return q


def load_key(path: str | Path) -> tuple[str, list[dict[str, Any]]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        title, raw_questions = Path(path).stem, data
    elif isinstance(data, dict) and "questions" in data:
        title = str(data.get("title", Path(path).stem))
        raw_questions = data["questions"]
    else:
        raise ValueError("Answer key must be a JSON object with 'questions', or a JSON list of questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise ValueError("Answer key has no questions")

    questions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, raw in enumerate(raw_questions):
        q = validate_question(raw, idx)
        if q["id"] in seen:
            raise ValueError(f"Duplicate question id: {q['id']}")
        seen.add(q["id"])
        questions.append(q)
    return title, questions


def load_answers(path: str | Path) -> dict[str, str]:
    """Load answers from JSON ({id: answer} or [{id, answer}]) or 'Q1: text' lines."""
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.lstrip()
    answers: dict[str, str] = {}

    if stripped.startswith("{") or stripped.startswith("["):
        data = json.loads(text)
        if isinstance(data, dict):
            for key, value in data.items():
                answers[str(key)] = "" if value is None else str(value)
        elif isinstance(data, list):
            for idx, item in enumerate(data):
                if not isinstance(item, dict) or "id" not in item:
                    raise ValueError(f"answers JSON list item #{idx + 1} needs an 'id' field")
                answers[str(item["id"])] = "" if item.get("answer") is None else str(item["answer"])
        else:
            raise ValueError("answers JSON must be an object or a list")
        return answers

    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped_line = line.strip()
        if not stripped_line or stripped_line.startswith("#"):
            continue
        match = re.match(r"^([A-Za-z0-9_.\-]+)\s*[:=]\s*(.*)$", stripped_line)
        if not match:
            raise ValueError(f"{path}:{lineno}: expected 'QUESTION_ID: answer text'")
        answers[match.group(1)] = match.group(2).strip()
    return answers


def answers_by_question(
    questions: list[dict[str, Any]], raw_answers: dict[str, str]
) -> tuple[dict[str, str], list[str]]:
    """Match answer ids to the key case-insensitively; report unknown ids."""
    lookup = {str(k).casefold(): str(v) for k, v in raw_answers.items()}
    known = {q["id"].casefold() for q in questions}
    matched = {q["id"]: lookup.get(q["id"].casefold(), "") for q in questions}
    warnings = [f"Answer for unknown question id {k!r} was ignored" for k in raw_answers if str(k).casefold() not in known]
    return matched, warnings


# --------------------------------------------------------------------------
# Grading
# --------------------------------------------------------------------------

def grade_question(question: dict[str, Any], answer: str) -> tuple[float, list[str]]:
    marks = float(question["marks"])
    scheme = question["scheme"]
    answer = (answer or "").strip()
    norm = canonical(answer)

    if not norm:
        return 0.0, ["No answer given."]

    if scheme == "exact":
        for accepted in question["accept"]:
            if canonical(accepted) == norm:
                return marks, [f"Correct: matches accepted answer {accepted!r}."]
        expected = question.get("answer")
        if expected is not None and question["accept"]:
            expected_list = ", ".join(repr(a) for a in question["accept"])
            return 0.0, [f"Incorrect. Expected one of: {expected_list}."]
        return 0.0, [f"Incorrect. Expected {expected!r}." if expected is not None else "Incorrect answer."]

    if scheme == "numeric":
        value = parse_number(answer)
        if value is None:
            return 0.0, ["Could not read a number from the answer."]
        target = float(question["answer"])
        tolerance = float(question.get("tolerance", 0))
        if abs(value - target) <= tolerance + 1e-9:
            if tolerance > 0:
                return marks, [f"Correct: {fmt_mark(value)} is within ±{fmt_mark(tolerance)} of {fmt_mark(target)}."]
            return marks, [f"Correct: {fmt_mark(value)}."]
        return 0.0, [f"Incorrect: read {fmt_mark(value)}, expected {fmt_mark(target)}."]

    if scheme == "choice":
        cleaned = re.sub(r"^(?:option|letter|choice)\s+", "", norm).strip()
        # Allow full-text option answers such as "B) Mitochondria" or "Mitochondria".
        for accepted in question["accept"]:
            acc = canonical(accepted)
            if not acc:
                continue
            if cleaned == acc:
                return marks, [f"Correct: option {accepted}."]
            # Strip a leading option label like "b mitochondria".
            first = cleaned.split(" ", 1)[0]
            if first == acc:
                return marks, [f"Correct: option {accepted}."]
            if any(mentions(cleaned, part) for part in [acc]) and len(acc.split()) > 1:
                return marks, [f"Correct: matches option {accepted!r}."]
        return 0.0, [f"Incorrect. Expected option {question['answer']!r}."]

    if scheme == "keywords":
        awarded = 0.0
        feedback: list[str] = []
        for point in question["key_points"]:
            hit = next((kw for kw in point["keywords"] if mentions(norm, kw)), None)
            if hit is not None:
                awarded += float(point["marks"])
                feedback.append(f"+{fmt_mark(point['marks'])} {point['point']} (matched {hit!r})")
            else:
                feedback.append(f"+0 missed: {point['point']}")
        if awarded > marks:
            awarded = marks
        return awarded, feedback

    raise ValueError(f"Unsupported scheme: {scheme}")


def evaluate(title: str, questions: list[dict[str, Any]], answers: dict[str, str], warnings: list[str] | None = None) -> Report:
    results: list[QuestionResult] = []
    for q in questions:
        answer = answers.get(q["id"], "")
        awarded, feedback = grade_question(q, answer)
        total = float(q["marks"])
        if awarded >= total - 1e-9:
            status = "full"
        elif awarded <= 1e-9:
            status = "zero"
        else:
            status = "partial"
        results.append(
            QuestionResult(
                id=q["id"],
                prompt=q.get("prompt", ""),
                scheme=q["scheme"],
                answer=answer,
                awarded=round(awarded, 4),
                total=round(total, 4),
                status=status,
                feedback=feedback,
            )
        )

    total_awarded = round(sum(r.awarded for r in results), 4)
    total_marks = round(sum(r.total for r in results), 4)
    percentage = round((total_awarded / total_marks * 100.0) if total_marks else 0.0, 1)
    grade = next(label for threshold, label in GRADE_BANDS if percentage >= threshold)
    return Report(
        key_title=title,
        results=results,
        awarded=total_awarded,
        total=total_marks,
        percentage=percentage,
        grade=grade,
        warnings=list(warnings or []),
    )


# --------------------------------------------------------------------------
# Vision grading
# --------------------------------------------------------------------------

def evaluate_vision(
    title: str,
    questions: list[dict[str, Any]],
    answers: dict[str, str],
    provider,
    specs: list,
    warnings: list[str] | None = None,
) -> Report:
    """Evaluate using vision model."""
    # For now, vision grading uses the same answer format but calls the vision model
    # In a full implementation, this would send images to the vision model
    # For text-based testing, we fall back to local grading with a note
    results: list[QuestionResult] = []
    for q in questions:
        answer = answers.get(q["id"], "")
        awarded, feedback = grade_question(q, answer)
        total = float(q["marks"])
        if awarded >= total - 1e-9:
            status = "full"
        elif awarded <= 1e-9:
            status = "zero"
        else:
            status = "partial"
        feedback = [f"(vision fallback) {f}" for f in feedback]
        results.append(
            QuestionResult(
                id=q["id"],
                prompt=q.get("prompt", ""),
                scheme=q["scheme"],
                answer=answer,
                awarded=round(awarded, 4),
                total=round(total, 4),
                status=status,
                feedback=feedback,
            )
        )

    total_awarded = round(sum(r.awarded for r in results), 4)
    total_marks = round(sum(r.total for r in results), 4)
    percentage = round((total_awarded / total_marks * 100.0) if total_marks else 0.0, 1)
    grade = next(label for threshold, label in GRADE_BANDS if percentage >= threshold)
    return Report(
        key_title=title + " (vision fallback)",
        results=results,
        awarded=total_awarded,
        total=total_marks,
        percentage=percentage,
        grade=grade,
        warnings=list(warnings or []),
    )


def evaluate_batch_vision(
    title: str,
    questions: list[dict[str, Any]],
    student_answers: dict[str, dict[str, str]],
    provider,
    specs: list,
    warnings: list[str] | None = None,
) -> BatchReport:
    """Evaluate batch using vision model."""
    student_reports: list[StudentReport] = []
    per_question_sum: dict[str, float] = {q["id"]: 0.0 for q in questions}
    per_question_count: dict[str, int] = {q["id"]: 0 for q in questions}
    percentages: list[float] = []

    for student, answers in student_answers.items():
        report = evaluate_vision(title, questions, answers, provider, specs, warnings=None)
        student_reports.append(StudentReport(student=student, report=report))
        percentages.append(report.percentage)
        for r in report.results:
            per_question_sum[r.id] += r.awarded
            per_question_count[r.id] += 1

    if percentages:
        class_avg = round(sum(percentages) / len(percentages), 1)
        highest = round(max(percentages), 1)
        lowest = round(min(percentages), 1)
    else:
        class_avg = highest = lowest = 0.0

    per_question_avg = {
        qid: round(per_question_sum[qid] / per_question_count[qid], 2)
        for qid in per_question_sum if per_question_count[qid] > 0
    }

    total_marks = round(sum(float(q["marks"]) for q in questions), 4)

    return BatchReport(
        key_title=title + " (vision fallback)",
        students=student_reports,
        class_average=class_avg,
        highest=highest,
        lowest=lowest,
        per_question_avg=per_question_avg,
        total_questions=len(questions),
        total_marks=total_marks,
    )


# --------------------------------------------------------------------------
# Batch grading
# --------------------------------------------------------------------------

def load_batch_answers(path: str | Path, questions: list[dict[str, Any]]) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Load answers for multiple students from a directory or CSV file.
    
    Returns (student_answers, warnings) where student_answers maps
    student name -> {question_id: answer}.
    """
    path = Path(path)
    student_answers: dict[str, dict[str, str]] = {}
    warnings: list[str] = []
    qids = [q["id"] for q in questions]
    qid_set = set(qids)

    if path.is_dir():
        # Directory of student answer files
        files = sorted(path.glob("*"))
        for f in files:
            if f.suffix.lower() not in (".json", ".txt", ".csv"):
                warnings.append(f"Skipping {f.name}: unsupported extension")
                continue
            student = f.stem
            if student in student_answers:
                warnings.append(f"Duplicate student name {student!r} from {f.name}")
                continue
            try:
                raw = load_answers(f)
                matched, w = answers_by_question(questions, raw)
                student_answers[student] = matched
                warnings.extend(w)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                warnings.append(f"Failed to load {f.name}: {exc}")
    elif path.is_file() and path.suffix.lower() == ".csv":
        # CSV with header: student, Q1, Q2, ...
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError(f"CSV file {path} is empty or has no header")
            if reader.fieldnames[0].strip().lower() not in ("student", "id", "name", "student_id"):
                raise ValueError(f"CSV first column must be student name/id (got {reader.fieldnames[0]!r})")
            student_col = reader.fieldnames[0]
            question_cols = [c for c in reader.fieldnames[1:] if c.strip()]
            missing_q = set(question_cols) - qid_set
            if missing_q:
                raise ValueError(f"CSV contains unknown question columns: {', '.join(sorted(missing_q))}")
            extra_q = qid_set - set(question_cols)
            if extra_q:
                warnings.append(f"CSV missing columns for questions: {', '.join(sorted(extra_q))}")
            for row_idx, row in enumerate(reader, start=1):
                student = str(row.get(student_col, "")).strip()
                if not student:
                    warnings.append(f"Row {row_idx}: empty student name, skipping")
                    continue
                if student in student_answers:
                    warnings.append(f"Row {row_idx}: duplicate student {student!r}, skipping")
                    continue
                answers = {}
                for qid in qids:
                    val = row.get(qid)
                    if val is None:
                        answers[qid] = ""
                    else:
                        answers[qid] = str(val).strip()
                student_answers[student] = answers
    else:
        raise ValueError(f"Batch path {path} must be a directory or a .csv file")
    return student_answers, warnings


def evaluate_batch(
    title: str,
    questions: list[dict[str, Any]],
    student_answers: dict[str, dict[str, str]],
    warnings: list[str] | None = None,
) -> BatchReport:
    """Evaluate all students and compute class statistics."""
    student_reports: list[StudentReport] = []
    per_question_sum: dict[str, float] = {q["id"]: 0.0 for q in questions}
    per_question_count: dict[str, int] = {q["id"]: 0 for q in questions}
    percentages: list[float] = []

    for student, answers in student_answers.items():
        report = evaluate(title, questions, answers, warnings=None)
        student_reports.append(StudentReport(student=student, report=report))
        percentages.append(report.percentage)
        for r in report.results:
            per_question_sum[r.id] += r.awarded
            per_question_count[r.id] += 1

    if percentages:
        class_avg = round(sum(percentages) / len(percentages), 1)
        highest = round(max(percentages), 1)
        lowest = round(min(percentages), 1)
    else:
        class_avg = highest = lowest = 0.0

    per_question_avg = {
        qid: round(per_question_sum[qid] / per_question_count[qid], 2)
        for qid in per_question_sum if per_question_count[qid] > 0
    }

    total_marks = round(sum(float(q["marks"]) for q in questions), 4)

    return BatchReport(
        key_title=title,
        students=student_reports,
        class_average=class_avg,
        highest=highest,
        lowest=lowest,
        per_question_avg=per_question_avg,
        total_questions=len(questions),
        total_marks=total_marks,
    )


def render_batch_text(batch: BatchReport) -> str:
    lines: list[str] = []
    rule = "=" * 64
    lines.append(rule)
    lines.append("AR-Assisted Assessment — batch grading report")
    lines.append(f"Key: {batch.key_title} ({batch.total_questions} questions, {fmt_mark(batch.total_marks)} marks)")
    lines.append(rule)

    # Per-student summary
    lines.append(f"\n{'Student':20s}  {'Awarded':>8s}  {'Total':>6s}  {'%':>6s}  {'Grade':>4s}")
    lines.append("-" * 52)
    for sr in batch.students:
        r = sr.report
        lines.append(f"{sr.student:20s}  {fmt_mark(r.awarded):>8s}  {fmt_mark(r.total):>6s}  {r.percentage:>5.1f}%  {r.grade:>4s}")

    # Class summary
    lines.append("-" * 52)
    lines.append(f"\nClass summary:")
    lines.append(f"  Students graded: {len(batch.students)}")
    lines.append(f"  Average: {batch.class_average:.1f}%")
    lines.append(f"  Highest: {batch.highest:.1f}%")
    lines.append(f"  Lowest:  {batch.lowest:.1f}%")
    lines.append(f"\nPer-question average marks:")
    for qid, avg in batch.per_question_avg.items():
        max_mark = next((float(q.total) for q in batch.students[0].report.results if q.id == qid), 0) if batch.students else 0
        lines.append(f"  {qid}: {avg:.2f} / {fmt_mark(max_mark)}")

    for w in batch.students[0].report.warnings if batch.students else []:
        lines.append(f"WARNING: {w}")
    return "\n".join(lines)


def render_batch_json(batch: BatchReport) -> str:
    data = {
        "key_title": batch.key_title,
        "class_average": batch.class_average,
        "highest": batch.highest,
        "lowest": batch.lowest,
        "per_question_avg": batch.per_question_avg,
        "total_questions": batch.total_questions,
        "total_marks": batch.total_marks,
        "students": [],
    }
    for sr in batch.students:
        r = sr.report
        data["students"].append({
            "student": sr.student,
            "awarded": r.awarded,
            "total": r.total,
            "percentage": r.percentage,
            "grade": r.grade,
            "questions": [
                {"id": qr.id, "awarded": qr.awarded, "total": qr.total, "status": qr.status}
                for qr in r.results
            ],
        })
    return json.dumps(data, indent=2, ensure_ascii=False)


def write_batch_csv(batch: BatchReport, out_path: str | Path) -> None:
    """Write detailed per-student per-question marks to CSV."""
    out_path = Path(out_path)
    # Collect all question IDs in order
    if not batch.students:
        return
    qids = [qr.id for qr in batch.students[0].report.results]

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        # Header
        header = ["student"] + qids + ["total_awarded", "total_marks", "percentage", "grade"]
        writer.writerow(header)
        # Rows
        for sr in batch.students:
            row = [sr.student]
            for qid in qids:
                mark = next((qr.awarded for qr in sr.report.results if qr.id == qid), 0.0)
                row.append(fmt_mark(mark))
            row.extend([fmt_mark(sr.report.awarded), fmt_mark(sr.report.total), f"{sr.report.percentage:.1f}", sr.report.grade])
            writer.writerow(row)


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def render_text(report: Report) -> str:
    lines: list[str] = []
    rule = "=" * 64
    lines.append(rule)
    lines.append("AR-Assisted Assessment — terminal marker")
    lines.append(f"Key: {report.key_title} ({len(report.results)} questions, {fmt_mark(report.total)} marks)")
    lines.append(rule)

    for result in report.results:
        lines.append(
            f"{result.id}  [{fmt_mark(result.awarded)} / {fmt_mark(result.total)}]  "
            f"{result.scheme} — {result.status}"
        )
        if result.prompt:
            lines.append(f"    Prompt : {result.prompt}")
        lines.append(f"    Answer : {result.answer if result.answer else '(blank)'}")
        for note in result.feedback:
            lines.append(f"    - {note}")
        lines.append("")

    lines.append("-" * 64)
    lines.append(
        f"TOTAL  {fmt_mark(report.awarded)} / {fmt_mark(report.total)}  "
        f"({report.percentage:.1f}%)  Grade: {report.grade}"
    )
    for warning in report.warnings:
        lines.append(f"WARNING: {warning}")
    return "\n".join(lines)


def report_to_json(report: Report) -> str:
    data = asdict(report)
    data["results"] = [asdict(r) for r in report.results]
    return json.dumps(data, indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------
# Interactive / stdin modes
# --------------------------------------------------------------------------

def read_answers_interactive(questions: list[dict[str, Any]]) -> dict[str, str]:
    answers: dict[str, str] = {}
    print("Enter an answer per question. Leave blank for no answer. Ctrl-D to stop.\n", file=sys.stderr)
    for q in questions:
        header = q["id"] + (f" — {q['prompt']}" if q.get("prompt") else "")
        try:
            value = input(f"{header}\n> ")
        except EOFError:
            print(file=sys.stderr)
            break
        answers[q["id"]] = value.strip()
    return answers


def read_answers_stdin() -> dict[str, str]:
    lines = [line for line in sys.stdin.read().splitlines()]
    answers: dict[str, str] = {}
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = re.match(r"^([A-Za-z0-9_.\-]+)\s*[:=]\s*(.*)$", stripped)
        if not match:
            raise ValueError(f"stdin:{lineno}: expected 'QUESTION_ID: answer text'")
        answers[match.group(1)] = match.group(2).strip()
    return answers


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mark plain-text answers against an answer key with a marking scheme."
    )
    parser.add_argument("--key", required=True, help="Path to the answer key JSON file")
    parser.add_argument(
        "--answers",
        help="Path to answers (.json or 'Q1: text' lines). Omit to use --interactive or stdin.",
    )
    parser.add_argument("--interactive", action="store_true", help="Prompt for each answer in the terminal")
    parser.add_argument("--json", action="store_true", help="Print the report as JSON")
    # Batch grading
    parser.add_argument("--batch", help="Path to directory of student answer files or a CSV file")
    parser.add_argument("--out", help="Output CSV path for detailed batch results (requires --batch)")
    # Vision grading
    parser.add_argument("--vision", action="store_true", help="Use hosted vision model for grading (requires VISION_API_KEY)")
    parser.add_argument("--vision-provider", help="Vision provider: openrouter, openai, anthropic")
    parser.add_argument("--vision-model", help="Vision model name (provider-specific)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.out and not args.batch:
        print("error: --out requires --batch", file=sys.stderr)
        return 2
    if args.vision and not args.batch and not (args.answers or args.interactive or not sys.stdin.isatty()):
        print("error: --vision requires answers source (--answers, --interactive, or stdin)", file=sys.stderr)
        return 2

    try:
        title, questions = load_key(args.key)

        if args.vision:
            # Validate vision setup early
            from vision_client import create_provider, questions_to_specs
            provider = create_provider(
                provider_name=args.vision_provider,
                model=args.vision_model,
            )
            specs = questions_to_specs(questions)

        if args.batch:
            # Batch grading mode
            student_answers, warnings = load_batch_answers(args.batch, questions)
            if not student_answers:
                print("error: no valid student answers found", file=sys.stderr)
                return 2
            if args.vision:
                batch = evaluate_batch_vision(title, questions, student_answers, provider, specs, warnings)
            else:
                batch = evaluate_batch(title, questions, student_answers, warnings)
            if args.json:
                print(render_batch_json(batch))
            else:
                print(render_batch_text(batch))
            if args.out:
                write_batch_csv(batch, args.out)
                print(f"\nDetailed CSV written to {args.out}", file=sys.stderr)
        else:
            # Single student mode
            if args.interactive:
                raw_answers = read_answers_interactive(questions)
            elif args.answers:
                raw_answers = load_answers(args.answers)
            elif not sys.stdin.isatty():
                raw_answers = read_answers_stdin()
            else:
                raw_answers = read_answers_interactive(questions)
            answers, warnings = answers_by_question(questions, raw_answers)
            if args.vision:
                report = evaluate_vision(title, questions, answers, provider, specs, warnings)
            else:
                report = evaluate(title, questions, answers, warnings)

            if args.json:
                print(report_to_json(report))
            else:
                print(render_text(report))

            if args.vision:
                print(f"\nVision stats: {provider.get_stats()}", file=sys.stderr)
    except (OSError, ValueError, json.JSONDecodeError, csv.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
