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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        title, questions = load_key(args.key)
        if args.interactive:
            raw_answers = read_answers_interactive(questions)
        elif args.answers:
            raw_answers = load_answers(args.answers)
        elif not sys.stdin.isatty():
            raw_answers = read_answers_stdin()
        else:
            raw_answers = read_answers_interactive(questions)
        answers, warnings = answers_by_question(questions, raw_answers)
        report = evaluate(title, questions, answers, warnings)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(report_to_json(report))
    else:
        print(render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
