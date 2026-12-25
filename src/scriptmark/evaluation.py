"""Evaluation of engine output against a teacher-labelled golden set (CER, agreement, QWK)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from scriptmark.models import ScriptResult
from scriptmark.rules import canonical

WRONG_BY = 0.5


class GoldenItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    script: str
    pages: list[str] = Field(default_factory=list)
    transcriptions: dict[str, str] = Field(default_factory=dict)
    teacher_marks: dict[str, float] = Field(default_factory=dict)


def load_golden(directory: Path | str) -> list[GoldenItem]:
    """Load ``golden.json`` from ``directory``; page paths are made absolute against it."""
    base = Path(directory)
    raw = json.loads((base / "golden.json").read_text(encoding="utf-8"))
    items = [GoldenItem.model_validate(x) for x in raw]
    for it in items:
        it.pages = [str(base / p) for p in it.pages]
    return items


def _levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate on canonicalised text."""
    ref, hyp = canonical(reference), canonical(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def qwk(a: list[float], b: list[float]) -> float:
    """Quadratic weighted kappa on marks discretised to 0.5 steps (1.0 when both constant and equal)."""
    if len(a) != len(b):
        raise ValueError("length mismatch")
    if not a:
        return 1.0
    x = np.rint(np.asarray(a, dtype=float) * 2).astype(int)
    y = np.rint(np.asarray(b, dtype=float) * 2).astype(int)
    lo = int(min(x.min(), y.min()))
    n = int(max(x.max(), y.max())) - lo + 1
    if n == 1:
        return 1.0
    obs = np.zeros((n, n))
    for i, j in zip(x - lo, y - lo, strict=True):
        obs[i, j] += 1
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / len(a)
    idx = np.arange(n)
    w = (idx[:, None] - idx[None, :]) ** 2 / (n - 1) ** 2
    denom = float((w * exp).sum())
    if denom == 0:
        return 1.0 if float((w * obs).sum()) == 0 else 0.0
    return 1.0 - float((w * obs).sum()) / denom


class EvalRow(BaseModel):
    script: str
    question_id: str
    cer: float
    suggested: float
    teacher: float
    flagged: bool


class EvalReport(BaseModel):
    n_scripts: int = 0
    n_answers: int = 0
    mean_cer: float = 0.0
    exact_agreement: float = 0.0
    within_half_mark: float = 0.0
    mae: float = 0.0
    qwk: float = 1.0
    qwk_per_question: dict[str, float] = Field(default_factory=dict)
    missing_scripts: list[str] = Field(default_factory=list)
    flagged_rate: float = 0.0
    flagged_precision: float = 0.0
    total_cost_usd: float = 0.0
    mean_latency_ms: float = 0.0
    rows: list[EvalRow] = Field(default_factory=list)


def evaluate_results(golden: list[GoldenItem], results: dict[str, ScriptResult]) -> EvalReport:
    """Compare *suggested* marks and transcriptions with the golden set (overrides are ignored)."""
    rows: list[EvalRow] = []
    scripts = 0
    missing: list[str] = []
    cost = 0.0
    latency: list[float] = []
    for item in golden:
        res = results.get(item.script)
        if res is None:
            missing.append(item.script)
            continue
        scripts += 1
        cost += res.usage.cost_usd
        latency.append(float(res.usage.latency_ms))
        for g in res.grades:
            qid = g.question_id
            if qid not in item.teacher_marks:
                continue
            ref = item.transcriptions.get(qid)
            rows.append(
                EvalRow(
                    script=item.script,
                    question_id=qid,
                    cer=cer(ref, g.transcription.text) if ref is not None else 0.0,
                    suggested=g.awarded,
                    teacher=item.teacher_marks[qid],
                    flagged=g.needs_review,
                )
            )
    n = len(rows)
    rep = EvalReport(n_scripts=scripts, n_answers=n, total_cost_usd=round(cost, 8), rows=rows, missing_scripts=missing)
    rep.mean_latency_ms = sum(latency) / len(latency) if latency else 0.0
    if not n:
        return rep
    sug = [r.suggested for r in rows]
    tea = [r.teacher for r in rows]
    diff = [abs(s - t) for s, t in zip(sug, tea, strict=True)]
    flagged = [r for r in rows if r.flagged]
    rep.mean_cer = sum(r.cer for r in rows) / n
    rep.exact_agreement = sum(d < 1e-9 for d in diff) / n
    rep.within_half_mark = sum(d <= WRONG_BY + 1e-9 for d in diff) / n
    rep.mae = sum(diff) / n
    rep.qwk = qwk(sug, tea)
    for qid in sorted({r.question_id for r in rows}):
        qrows = [r for r in rows if r.question_id == qid]
        rep.qwk_per_question[qid] = qwk([r.suggested for r in qrows], [r.teacher for r in qrows])
    rep.flagged_rate = len(flagged) / n
    rep.flagged_precision = (
        sum(abs(r.suggested - r.teacher) > WRONG_BY + 1e-9 for r in flagged) / len(flagged) if flagged else 0.0
    )
    return rep


def render_markdown(report: EvalReport) -> str:
    """Human-readable summary of an :class:`EvalReport`."""
    lines = [
        "# Evaluation report",
        "",
        f"- Scripts: {report.n_scripts}, answers: {report.n_answers}",
        f"- Mean CER: {report.mean_cer:.3f}",
        f"- Exact agreement: {report.exact_agreement:.1%}",
        f"- Within 0.5 mark: {report.within_half_mark:.1%}",
        f"- MAE: {report.mae:.3f}",
        f"- QWK: {report.qwk:.3f}",
        *[f"  - QWK {q}: {v:.3f}" for q, v in report.qwk_per_question.items()],
        *([f"- Missing scripts (no result): {', '.join(report.missing_scripts)}"] if report.missing_scripts else []),
        f"- Flagged for review: {report.flagged_rate:.1%} (precision {report.flagged_precision:.1%})",
        f"- Total cost: ${report.total_cost_usd:.4f}, mean latency: {report.mean_latency_ms:.0f} ms",
        "",
        "| Script | Q | CER | Suggested | Teacher | Flagged |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r.script} | {r.question_id} | {r.cer:.2f} | {r.suggested:g} | {r.teacher:g} | {'yes' if r.flagged else ''} |"  # noqa: E501
        for r in report.rows
    ]
    return "\n".join(lines) + "\n"
