"""Deterministic grading rules for exact, numeric, choice and keywords questions."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from scriptmark.models import (
    ChoiceQuestion,
    CriterionResult,
    ExactQuestion,
    KeywordsQuestion,
    NumericQuestion,
    Question,
)

NUMBER_RE = re.compile(
    r"(?:(?<![\w)])-)?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*-?\d+(?:\.\d+)?)?",
    re.ASCII,
)
_THOUSANDS_RE = re.compile(r"(?<![\d,.])\d{1,3}(?:,\d{3})+(?!\d)", re.ASCII)
_DECIMAL_COMMA_RE = re.compile(r"(?<![\d,.])(\d+),(\d{1,2})(?![\d,])", re.ASCII)
_ANSWER_LINE_RE = re.compile(r"^\s*(?:(?:final\s+)?ans(?:wer)?\b|\u2234|therefore\b|hence\b|thus\b)", re.IGNORECASE)
_VAR_LINE_RE = re.compile(r"^\s*[a-z]\s*=", re.IGNORECASE)
_NOT_ANSWER_LINE_RE = re.compile(
    r"^\s*(?:(?:check|verify|verification|lhs|rhs|page)\b|\(?q(?:uestion)?\s*\d+\)?[.:]?\s*$|\(?[ivx]+\)[.:]?\s*$)",
    re.IGNORECASE,
)
"""Checking lines ("check: 2(3)+5 = 11"), LHS/RHS lines and bare labels ("(Q6)", "(ii)") never hold the answer."""
EXPECTED_IN_WORKING = (
    "The expected answer appears in the working but was not read as the final answer — "
    "check which answer the student meant."
)
_DASHES = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2012": "-", "\ufe63": "-", "\uff0d": "-"})
_KEEP_PUNCT = frozenset("/+-=*.")
_NEGATORS = frozenset(
    [
        "no",
        "not",
        "never",
        "none",
        "neither",
        "nor",
        "without",
        "cannot",
        "cant",
        "dont",
        "doesnt",
        "didnt",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "wont",
        "t",
        "n",
    ]
)
_LABEL_RE = re.compile(r"^[a-h]$")
_FILLER = frozenset({"or", "and", "either", "both", "option", "letter", "choice"})
UNUSUAL_CHARS = "answer could not be compared (unusual characters)"
MULTIPLE_OPTIONS = "more than one option given"


def _is_latin(ch: str) -> bool:
    try:
        return unicodedata.name(ch).startswith("LATIN")
    except ValueError:
        return False


def _strip_latin_accents(s: str) -> str:
    out: list[str] = []
    base_latin = False
    for ch in unicodedata.normalize("NFD", s):
        cat = unicodedata.category(ch)
        if cat == "Mn":
            if base_latin:
                continue
        else:
            base_latin = _is_latin(ch)
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def canonical(text: Any) -> str:
    """Normalise text for comparison: unicode, case, accents (Latin only), labels, punctuation, spaces.

    Letters, digits and combining marks of any script are kept (so Devanagari, Arabic or CJK answers compare).
    """
    s = unicodedata.normalize("NFKC", str(text if text is not None else "")).translate(_DASHES)
    s = _strip_latin_accents(s.casefold().strip())
    s = re.sub(r"^(?:ans(?:wer)?|sol(?:ution)?)\s*[:\-.]\s*", "", s)
    s = "".join(ch if unicodedata.category(ch)[0] in "LNM" or ch in _KEEP_PUNCT else " " for ch in s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .")


def _wordchar(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LNM"


def _find(text: str, keyword: str) -> re.Match[str] | None:
    """First whole-word/phrase occurrence of the (already canonical) keyword in ``text``."""
    for m in re.finditer(re.escape(keyword), text):
        before = text[m.start() - 1] if m.start() > 0 else " "
        after = text[m.end()] if m.end() < len(text) else " "
        if not _wordchar(before) and not _wordchar(after):
            return m
    return None


def mentions(text: str, keyword: str) -> bool:
    """True when the canonical keyword appears as a whole word/phrase in text."""
    kw = canonical(keyword)
    if not kw:
        return False
    return _find(text, kw) is not None


def _prep_numbers(text: Any) -> str:
    s = unicodedata.normalize("NFKC", str(text if text is not None else "")).translate(_DASHES)
    s = _THOUSANDS_RE.sub(lambda m: m.group(0).replace(",", ""), s)
    return _DECIMAL_COMMA_RE.sub(r"\1.\2", s)


def _numbers(text: Any) -> list[float]:
    """Every readable number in ``text`` in order (decimals, ``.5``, fractions, U+2212 minus, ``1,5``)."""
    out: list[float] = []
    for m in NUMBER_RE.finditer(_prep_numbers(text)):
        token = re.sub(r"\s+", "", m.group(0))
        try:
            if "/" in token:
                num, den = token.split("/", 1)
                den_val = float(den)
                if den_val == 0:
                    continue
                out.append(float(num) / den_val)
            else:
                out.append(float(token))
        except ValueError:  # pragma: no cover - regex guarantees a float
            continue
    return out


def parse_number(text: Any) -> float | None:
    """Extract the first number from an answer (supports decimals and fractions)."""
    nums = _numbers(text)
    return nums[0] if nums else None


def _distinct(values: list[float]) -> list[float]:
    out: list[float] = []
    for v in values:
        if not any(abs(v - o) < 1e-9 for o in out):
            out.append(v)
    return out


def _final_number(text: Any) -> tuple[float | None, bool]:
    """``(value, ambiguous)``: the student's final numeric answer, as a teacher reads shown working.

    Ignores check/verify/LHS/RHS lines and bare labels, prefers lines starting "Ans"/"Answer"/"therefore"/"∴",
    then lines like "x = 3", then the last line with a number; takes the last number after the last "=" on that
    line (the last number on it when there is no "="). ``ambiguous`` is True when the choice between
    several different numbers was a guess.
    """
    prepared = _prep_numbers(text)
    lines = [ln for ln in prepared.splitlines() if _numbers(ln)]
    if not lines:
        return None, False
    lines = [ln for ln in lines if not _NOT_ANSWER_LINE_RE.match(ln)] or lines
    answer_lines = [ln for ln in lines if _ANSWER_LINE_RE.match(ln)]
    var_lines = [ln for ln in lines if _VAR_LINE_RE.match(ln)]
    group = answer_lines or var_lines
    chosen = group or lines[-1:]
    last = chosen[-1]
    tail = last.rsplit("=", 1)[-1]
    nums = _numbers(tail) or _numbers(last)
    value = nums[-1]
    last_tail_ambiguous = len(_distinct(_numbers(tail))) > 1
    if answer_lines:
        ans_vals = [(_numbers(ln.rsplit("=", 1)[-1]) or _numbers(ln))[-1] for ln in answer_lines]
        ambiguous = last_tail_ambiguous or len(_distinct(ans_vals)) > 1
    elif var_lines:
        ambiguous = last_tail_ambiguous
    else:
        ambiguous = last_tail_ambiguous or len(_distinct(_numbers(prepared))) > 1
    return value, ambiguous


def parse_final_number(text: Any) -> float | None:
    """The final numeric answer in ``text`` (see :func:`_final_number`), or ``None`` when there is no number."""
    return _final_number(text)[0]


def fmt_mark(value: float) -> str:
    """Format a mark without a trailing ``.0``."""
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


@dataclass
class RuleResult:
    """Outcome of grading one answer with deterministic rules."""

    awarded: float
    feedback: list[str] = field(default_factory=list)
    criteria: list[CriterionResult] = field(default_factory=list)
    uncertain: list[str] = field(default_factory=list)  # reasons a teacher should look at this answer


def supports_rules(question: Question) -> bool:
    """True for every scheme except ``rubric`` (which needs the model)."""
    return question.scheme != "rubric"


def grade_rule(question: Question, answer: str) -> RuleResult:
    """Grade ``answer`` against a non-rubric question."""
    if not supports_rules(question):
        raise ValueError(f"{question.id}: scheme {question.scheme!r} cannot be graded by rules")
    answer = (answer or "").strip()
    norm = canonical(answer)
    if not answer:
        return RuleResult(0.0, ["No answer given."])
    if not norm:
        return RuleResult(0.0, ["Could not compare the answer."], uncertain=[UNUSUAL_CHARS])
    if isinstance(question, ExactQuestion):
        return _exact(question, norm)
    if isinstance(question, NumericQuestion):
        return _numeric(question, answer)
    if isinstance(question, ChoiceQuestion):
        return _choice(question, norm, answer)
    if isinstance(question, KeywordsQuestion):
        return _keywords(question, norm)
    raise ValueError(f"Unsupported scheme: {question.scheme}")  # pragma: no cover


def _exact(q: ExactQuestion, norm: str) -> RuleResult:
    accepted = q.accepted_answers
    for a in accepted:
        if canonical(a) == norm:
            return RuleResult(q.marks, [f"Correct: matches accepted answer {a!r}."])
    if q.answer is not None and len(accepted) > 1:
        return RuleResult(0.0, [f"Incorrect. Expected one of: {', '.join(repr(a) for a in accepted)}."])
    return RuleResult(0.0, [f"Incorrect. Expected {q.answer!r}." if q.answer is not None else "Incorrect answer."])


def _numeric(q: NumericQuestion, answer: str) -> RuleResult:
    value, ambiguous = _final_number(answer)
    if value is None:
        return RuleResult(0.0, ["Could not read a number from the answer."])
    uncertain = [f"more than one number in the answer (read {fmt_mark(value)})"] if ambiguous else []
    within = abs(value - q.answer) <= q.tolerance + 1e-9
    if not within and any(abs(n - q.answer) <= q.tolerance + 1e-9 for n in _numbers(answer)):
        uncertain.append(EXPECTED_IN_WORKING)
    if within:
        if q.tolerance > 0:
            msg = f"Correct: {fmt_mark(value)} is within ±{fmt_mark(q.tolerance)} of {fmt_mark(q.answer)}."
        else:
            msg = f"Correct: {fmt_mark(value)}."
        return RuleResult(q.marks, [msg], uncertain=uncertain)
    return RuleResult(0.0, [f"Incorrect: read {fmt_mark(value)}, expected {fmt_mark(q.answer)}."], uncertain=uncertain)


_PUNCT_LABEL_RE = re.compile(r"(?:^|[\s,/])([a-h])[).:]\s+\S", re.IGNORECASE)


def _option_labels(cleaned: str, raw: str = "") -> set[str]:
    tokens = [t for part in cleaned.split() for t in part.split("/") if t]
    non_filler = [t for t in tokens if t not in _FILLER]
    if non_filler and all(_LABEL_RE.match(t) for t in non_filler):
        return set(non_filler)
    return {m.group(1).casefold() for m in _PUNCT_LABEL_RE.finditer(raw)}


def _options_mentioned(q: ChoiceQuestion, cleaned: str) -> int:
    count = 0
    for opt in q.options:
        text = canonical(re.sub(r"^\s*\(?[A-Ha-h][).:]\s+", "", opt))
        if text and mentions(cleaned, text):
            count += 1
    return count


def _choice(q: ChoiceQuestion, norm: str, raw: str = "") -> RuleResult:
    cleaned = re.sub(r"^(?:option|letter|choice)\s+", "", norm).strip()
    if len(_option_labels(cleaned, raw)) > 1 or _options_mentioned(q, cleaned) > 1:
        return RuleResult(0.0, ["More than one option was given."], uncertain=[MULTIPLE_OPTIONS])
    for accepted in q.accepted_answers:
        acc = canonical(accepted)
        if not acc:
            continue
        if cleaned == acc or cleaned.split(" ", 1)[0] == acc:
            return RuleResult(q.marks, [f"Correct: option {accepted}."])
        if len(acc.split()) > 1 and mentions(cleaned, acc):
            return RuleResult(q.marks, [f"Correct: matches option {accepted!r}."])
    return RuleResult(0.0, [f"Incorrect. Expected option {q.answer!r}."])


def _negated(norm: str, keyword: str) -> bool:
    m = _find(norm, canonical(keyword))
    if m is None:
        return False
    return any(t in _NEGATORS for t in norm[: m.start()].split()[-3:])


def _keywords(q: KeywordsQuestion, norm: str) -> RuleResult:
    awarded = 0.0
    feedback: list[str] = []
    criteria: list[CriterionResult] = []
    uncertain: list[str] = []
    for n, point in enumerate(q.key_points, start=1):
        hit = next((kw for kw in point.keywords if mentions(norm, kw)), None)
        if hit is not None:
            awarded += point.marks
            if _negated(norm, hit):
                uncertain.append(f"negation near {hit!r}: the answer may deny the point")
            feedback.append(f"+{fmt_mark(point.marks)} {point.point} (matched {hit!r})")
        else:
            feedback.append(f"+0 missed: {point.point}")
        criteria.append(
            CriterionResult(
                criterion_id=f"kp{n}",
                description=point.point,
                awarded=point.marks if hit is not None else 0.0,
                max_marks=point.marks,
                evidence=hit or "",
            )
        )
    return RuleResult(min(awarded, q.marks), feedback, criteria, uncertain)
