"""Command-line interface: ``scriptmark grade | batch | text | sheet | eval | app``."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from pydantic import ValidationError

from scriptmark.config import Settings
from scriptmark.evaluation import evaluate_results, load_golden, render_markdown
from scriptmark.export import annotated_pages_numbered, export_bundle
from scriptmark.imaging.preprocess import ImageError
from scriptmark.imaging.sheets import render_sheets_pdf
from scriptmark.key import AnswerKeyError, load_key
from scriptmark.llm.base import Provider, ProviderError
from scriptmark.llm.factory import build_provider
from scriptmark.models import AnswerKey, ScriptResult
from scriptmark.pipeline import EngineError, GradingEngine
from scriptmark.pipeline.engine import EngineSettings
from scriptmark.pipeline.normalize import match_question_id
from scriptmark.rules import supports_rules
from scriptmark.store import SessionStore

EXIT_OK = 0
EXIT_USER = 1
EXIT_PROVIDER = 3

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEMO_RECORDINGS = Path("demo") / "recordings"


class CliError(Exception):
    """A user-facing problem: one line on stderr, exit code 1."""


# --------------------------------------------------------------------------------------------- output helpers


def _use_colour(stream: TextIO) -> bool:
    return bool(getattr(stream, "isatty", lambda: False)()) and not os.environ.get("NO_COLOR")


def _paint(text: str, code: str, on: bool) -> str:
    return f"\033[{code}m{text}\033[0m" if on else text


def _trunc(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def _fmt_marks(value: float) -> str:
    return f"{value:g}"


def format_result(result: ScriptResult, *, colour: bool = False) -> str:
    """Plain-text table of per-question marks plus the total."""
    rows = [("Q", "Read", "Mark", "Conf", "Review")]
    flags: list[bool] = [False]
    for g in result.grades:
        rows.append(
            (
                g.question_id,
                _trunc(g.transcription.text, 32) or "(blank)",
                f"{_fmt_marks(result.final_mark(g.question_id))}/{_fmt_marks(g.max_marks)}",
                f"{g.confidence:.0%}",
                "REVIEW" if g.needs_review else "",
            )
        )
        flags.append(g.needs_review)
    widths = [max(len(r[i]) for r in rows) for i in range(5)]
    lines = []
    for n, (row, flagged) in enumerate(zip(rows, flags, strict=True)):
        line = "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
        if n == 0:
            line = _paint(line, "1", colour)
        elif flagged:
            line = _paint(line, "33", colour)
        lines.append(line)
    who = f" for {result.student_ref}" if result.student_ref else ""
    lines.insert(0, _paint(f"{result.key_title}{who}", "1", colour))
    lines.append("")
    lines.append(
        f"Total: {_fmt_marks(result.final_total)}/{_fmt_marks(result.max_total)} "
        f"({result.percentage:g}%, {result.grade_band})  |  needs review: {result.needs_review_count}"
        f"  |  cost: ${result.usage.cost_usd:.4f}"
    )
    for w in result.warnings:
        lines.append(_paint(f"warning: {w}", "33", colour))
    return "\n".join(lines)


def _emit_result(result: ScriptResult, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))
    else:
        print(format_result(result, colour=_use_colour(sys.stdout)))


# --------------------------------------------------------------------------------------------- inputs


def load_answers(path: Path) -> dict[str, str]:
    """Typed answers: JSON ``{id: answer}``, JSON ``[{id, answer}]``, or ``Q1: answer`` lines."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise CliError(f"Cannot read answers file {path}: {e.strerror or e}") from e
    answers: dict[str, str] = {}
    if text.lstrip().startswith(("{", "[")):
        try:
            data = json.loads(text)
        except ValueError as e:
            raise CliError(f"{path}: invalid JSON ({e})") from e
        if isinstance(data, dict):
            for k, v in data.items():
                answers[str(k)] = "" if v is None else str(v)
        elif isinstance(data, list):
            for idx, item in enumerate(data):
                if not isinstance(item, dict) or "id" not in item:
                    raise CliError(f"{path}: list item #{idx + 1} needs an 'id' field")
                ans = item.get("answer")
                answers[str(item["id"])] = "" if ans is None else str(ans)
        else:
            raise CliError(f"{path}: answers JSON must be an object or a list")
        return answers
    for lineno, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+)\s*[:=]\s*(.*)$", s)
        if not m:
            raise CliError(f"{path}:{lineno}: expected 'QUESTION_ID: answer text'")
        answers[m.group(1)] = m.group(2).strip()
    return answers


def _load_key(path: str) -> AnswerKey:
    return load_key(path)


def _settings(args: argparse.Namespace) -> Settings:
    env = dict(os.environ)
    if args.provider:
        env["SCRIPTMARK_PROVIDER"] = args.provider
    try:
        s = Settings.from_env(env)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors())
        raise CliError(f"Invalid settings: {problems}") from None
    update: dict[str, Any] = {}
    if args.model:
        update["model"] = args.model
    if args.base_url:
        update["base_url"] = args.base_url
    replay: str | None = args.replay
    if args.offline:
        demo = DEMO_RECORDINGS.resolve()
        if replay is None:
            replay = str(demo)
    if replay is not None:
        if not Path(replay).is_dir():
            raise CliError(
                f"No demo recordings found at {replay}" if args.offline else f"Replay directory not found: {replay}"
            )
        update.update(provider="replay", replay_dir=Path(replay))
    elif args.record:
        update.update(record=True, replay_dir=Path(args.record))
    if not update:
        return s
    data = {name: getattr(s, name) for name in Settings.model_fields}
    data.update(update)
    try:
        return Settings.model_validate(data)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors())
        raise CliError(f"Invalid settings: {problems}") from None


def _engine(args: argparse.Namespace) -> GradingEngine:
    settings = _settings(args)
    provider: Provider = build_provider(settings)
    return GradingEngine(provider, EngineSettings(max_concurrency=settings.max_concurrency))


def _needs_model_for_text(key: AnswerKey, answers: Mapping[str, str]) -> bool:
    for raw_id, value in answers.items():
        if not (value or "").strip():
            continue
        qid = match_question_id(raw_id, key.question_ids)
        if qid is not None and not supports_rules(key.question(qid)):
            return True
    return False


def _add_provider_flags(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("model provider")
    g.add_argument(
        "--provider",
        choices=["nvidia", "openrouter", "openai", "anthropic", "openai-compatible"],
        help="nvidia, openrouter, openai, anthropic, openai-compatible",
    )
    g.add_argument("--model", help="model name (default depends on provider)")
    g.add_argument("--base-url", help="API base URL")
    g.add_argument("--replay", metavar="DIR", help="answer from recorded responses in DIR (no network)")
    g.add_argument("--record", metavar="DIR", help="record model responses into DIR")
    g.add_argument("--offline", action="store_true", help="replay the bundled demo recordings (demo/recordings)")


# --------------------------------------------------------------------------------------------- commands


def _cmd_grade(args: argparse.Namespace) -> int:
    key = _load_key(args.key)
    engine = _engine(args)
    result = engine.grade_script(key, args.pages, mode=args.mode, student_ref=args.student or "")
    if args.store:
        store = SessionStore(args.store)
        if args.assessment:
            try:
                store.get_assessment(args.assessment)
            except KeyError:
                raise CliError(f"Assessment {args.assessment!r} not found in {args.store}") from None
            aid = args.assessment
        else:
            aid = store.create_assessment(key).assessment_id
        result = store.add_script(aid, result, args.pages)
        print(f"Saved to {args.store} (assessment {aid}, script {result.script_id})", file=sys.stderr)
    if args.annotate:
        out = Path(args.annotate)
        out.mkdir(parents=True, exist_ok=True)
        for num, png in annotated_pages_numbered(result, key):
            (out / f"page_{num}.png").write_bytes(png)
    _emit_result(result, args.json)
    return EXIT_OK


def _students(scans: Path) -> list[tuple[str, list[Path]]]:
    if not scans.is_dir():
        raise CliError(f"Scans directory not found: {scans}")
    students: list[tuple[str, list[Path]]] = []
    for entry in sorted(scans.iterdir(), key=lambda p: p.name.casefold()):
        if entry.is_dir():
            pages = sorted(
                (p for p in entry.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES), key=lambda p: p.name.casefold()
            )
            if pages:
                students.append((entry.name, pages))
        elif entry.suffix.lower() in IMAGE_SUFFIXES:
            students.append((entry.stem, [entry]))
    if not students:
        raise CliError(f"No page images found in {scans}")
    return students


def _cmd_batch(args: argparse.Namespace) -> int:
    key = _load_key(args.key)
    students = _students(Path(args.scans))
    engine = _engine(args)
    results: list[ScriptResult] = []
    for n, (name, pages) in enumerate(students, start=1):
        print(f"[{n}/{len(students)}] grading {name} ({len(pages)} page(s))", file=sys.stderr)
        results.append(engine.grade_script(key, pages, student_ref=name))
    out = export_bundle(results, key, args.out)
    mean = sum(r.percentage for r in results) / len(results)
    flagged = sum(1 for r in results if r.needs_review_count)
    cost = sum(r.usage.cost_usd for r in results)
    print(f"Results written to {out}")
    print(f"{len(results)} script(s), mean {mean:.1f}%, {flagged} flagged for review, cost ${cost:.4f}")
    return EXIT_OK


def _cmd_text(args: argparse.Namespace) -> int:
    key = _load_key(args.key)
    answers = load_answers(Path(args.answers))
    settings = _settings(args)
    if _needs_model_for_text(key, answers):
        engine = GradingEngine(build_provider(settings), EngineSettings(max_concurrency=settings.max_concurrency))
    else:
        engine = GradingEngine(None, EngineSettings(max_concurrency=settings.max_concurrency))
    result = engine.grade_text(key, answers, student_ref=args.student or "")
    _emit_result(result, args.json)
    return EXIT_OK


def _cmd_sheet(args: argparse.Namespace) -> int:
    key = _load_key(args.key)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    layouts = render_sheets_pdf(key, out)
    print(f"Wrote {len(layouts)} answer sheet page(s) to {out}")
    return EXIT_OK


def _cmd_eval(args: argparse.Namespace) -> int:
    key = _load_key(args.key)
    try:
        golden = load_golden(args.golden)
    except (OSError, ValueError) as e:
        raise CliError(f"Cannot load golden set from {args.golden}: {e}") from e
    engine = _engine(args)
    results = {item.script: engine.grade_script(key, item.pages, student_ref=item.script) for item in golden}
    report = evaluate_results(golden, results)
    if args.json:
        print(json.dumps(report.model_dump(mode="json"), indent=2))
    else:
        print(render_markdown(report))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_markdown(report), encoding="utf-8")
        print(f"Report written to {out}", file=sys.stderr)
    return EXIT_OK


def _cmd_app(args: argparse.Namespace) -> int:
    try:
        app = importlib.import_module("scriptmark.ui.app")
    except ImportError as e:
        raise CliError(f"The desktop app could not be loaded ({e}). Is the UI installed?") from e
    app.run()
    return EXIT_OK


# --------------------------------------------------------------------------------------------- entry point


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scriptmark", description="AI-assisted marking of handwritten scripts.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    p = sub.add_parser("grade", help="grade one student's page images")
    p.add_argument("--key", required=True, help="answer key (.json/.yaml)")
    p.add_argument("pages", nargs="+", help="page images, in order")
    p.add_argument("--mode", choices=["auto", "whole_page", "template"], default="auto")
    p.add_argument("--student", help="student name or reference")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    p.add_argument("--annotate", metavar="OUT_DIR", help="write annotated page images here")
    p.add_argument("--store", metavar="DB", help="save the result in this session database")
    p.add_argument("--assessment", metavar="ID", help="add to this assessment in --store (default: create one)")
    _add_provider_flags(p)
    p.set_defaults(func=_cmd_grade)

    p = sub.add_parser("batch", help="grade a folder of scans and write an export bundle")
    p.add_argument("--key", required=True)
    p.add_argument("--scans", required=True, help="folder: one sub-folder per student, or one image per student")
    p.add_argument("--out", default="scriptmark_results", help="output folder (default: scriptmark_results)")
    _add_provider_flags(p)
    p.set_defaults(func=_cmd_batch)

    p = sub.add_parser("text", help="grade typed answers (no images)")
    p.add_argument("--key", required=True)
    p.add_argument("--answers", required=True, help="JSON {id: answer}, JSON [{id, answer}], or 'Q1: answer' lines")
    p.add_argument("--student")
    p.add_argument("--json", action="store_true")
    _add_provider_flags(p)
    p.set_defaults(func=_cmd_text)

    p = sub.add_parser("sheet", help="generate printable answer sheets (PDF)")
    p.add_argument("--key", required=True)
    p.add_argument("--out", default="sheets.pdf")
    p.set_defaults(func=_cmd_sheet)

    p = sub.add_parser("eval", help="evaluate the engine against a teacher-labelled golden set")
    p.add_argument("--key", required=True)
    p.add_argument("--golden", required=True, help="folder containing golden.json")
    p.add_argument("--out", help="write the Markdown report here")
    p.add_argument("--json", action="store_true")
    _add_provider_flags(p)
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("app", help="launch the desktop app")
    p.set_defaults(func=_cmd_app)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else EXIT_USER
    try:
        return int(args.func(args))
    except ProviderError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_PROVIDER
    except (CliError, AnswerKeyError, ImageError, EngineError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_USER
