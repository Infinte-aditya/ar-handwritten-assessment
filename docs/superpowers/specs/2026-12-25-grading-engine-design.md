# Grading Engine + Flet Review App — Design

Date: 2026-12-25 · Status: approved in conversation ("do everything today")

## Intent

Final-year major project (submission ≈ 3 months), to be piloted with real
teachers at one school. First review demo is tomorrow. This milestone builds
the **main engine** — photo of a handwritten script in, per-question
transcription + suggested mark + confidence + rationale out — and a **Flet
desktop app** where a teacher reviews, corrects and approves marks.

The teacher always decides the final mark. The engine suggests and flags
what it is unsure about.

## Goals

- Real image-based grading (the old `--vision` path never called a model).
- Two-stage pipeline: **transcribe** handwriting → **grade** the text.
  Objective schemes (`exact`, `numeric`, `choice`, `keywords`) graded by the
  existing deterministic rules; open-ended `rubric` questions graded by the
  model against criteria. Teacher edits a transcription → instant regrade.
- Two page modes behind one interface:
  - **Whole page** (any paper): model locates "Q1", "Q2"… itself. Header band
    is blanked before upload (best-effort redaction of name/roll no.).
  - **Template sheet**: generated printable sheet with ArUco corner markers,
    a sheet/exam ID and one box per question. Photo → marker detection →
    perspective warp → exact crops. The name box is never uploaded.
- Provider-agnostic model client (OpenAI-compatible: OpenRouter, OpenAI,
  NVIDIA NIM, any base URL; plus Anthropic), retries with backoff, timeouts,
  strict validation of model JSON, marks clamped to the question maximum,
  token/cost/latency accounting, on-disk response cache.
- **Offline demo mode**: replay recorded model responses so the review demo
  works with no network or key.
- Local persistence (SQLite) of scripts, suggested marks, teacher overrides
  and an append-only audit trail (model mark vs. final mark).
- Exports: class CSV, per-student feedback (Markdown/HTML), annotated scan
  (2D overlay of ticks/crosses/marks on the photo — the precursor to AR).
- Evaluation harness: transcription error (CER), mark agreement with teacher
  (exact %, MAE, within-tolerance %, quadratic-weighted kappa), cost, latency.
- CLI for everything the app does (scriptable, testable).
- Engineering: `pyproject.toml` (uv), `src/` layout, Pydantic models, ruff,
  mypy, pytest with coverage, GitHub Actions CI; no network in tests.

## Non-goals (this milestone)

Logins/accounts, web backend/API server, multi-school tenancy, live camera AR
and glasses (design keeps ArUco anchors so they can be added), LMS integration.

## Anti-goals

- Auto-publishing marks without teacher approval.
- Sending student names/IDs to a model when a template sheet is used.
- Silent failure: any unparsable/low-confidence result must be flagged for
  review, never shown as a confident mark.
- A demo that only works with live internet.

## Approaches considered

1. Handwriting → mark: **(A, chosen) two-stage transcribe-then-grade**;
   (B) single-shot image+rubric→mark — black box, can't separate reading vs
   judging errors, wastes the tested rule marker; (C) classic OCR — poor on
   handwriting, dropped.
2. Locating answers: **whole-page now + template sheets with ArUco**, both
   behind one `PageSource` interface; template sheets are the pilot default.

## Architecture

```
src/scriptmark/
  models.py        Pydantic domain types (AnswerKey, Question, Transcription,
                   QuestionGrade, ScriptResult, Override, AuditEvent, Usage)
  key.py           load/validate answer keys (JSON/YAML)
  rules.py         deterministic grading (ported from prototype/marker.py)
  config.py        Settings from env (provider, model, base_url, key, cache)
  imaging/
    preprocess.py  load, EXIF-orient, downscale, deskew, contrast, encode
    sheets.py      generate template sheet (PNG/PDF + layout JSON); detect
                   ArUco, warp, crop question boxes
    redact.py      blank header band / regions
    overlay.py     draw marks/ticks/boxes on the scan
  llm/
    base.py        Provider protocol, ImagePart/TextPart, ProviderError
    openai_compat.py, anthropic.py
    cache.py       disk cache keyed by request hash
    replay.py      record/replay provider for offline demo + tests
    factory.py     build provider from Settings
  pipeline/
    prompts.py     transcription + rubric prompts and JSON schemas
    transcribe.py  whole-page and crop transcription
    grade.py       route per scheme: rules vs. model rubric grading
    review.py      confidence combination → needs_review flags
    engine.py      GradingEngine: grade_script, regrade_question
  store.py         SQLite session store + audit trail
  export.py        CSV, feedback Markdown/HTML, annotated images
  evaluation.py    metrics vs. golden set
  cli.py           `scriptmark grade|sheet|eval|export|demo`
  ui/              Flet app (views + controller; controller is UI-free)
demo/              sample key, generated sheets, synthetic scripts, recordings
tests/             unit + integration (offline)
```

## Decisions left to the builder (made by Claude, correctable)

- Package name `scriptmark`. Rubric scheme name `rubric` with `criteria`
  list `{id, description, marks}`.
- needs_review if transcription confidence < 0.75, grade confidence < 0.7,
  illegible, missing answer, model/parse error, or rule vs. model disagreement.
- Default model for live use is configurable; NVIDIA NIM
  `nvidia/nemotron-3.5-super-vl-120b-a12b` used for recording demo responses.
- Synthetic demo scripts rendered with an OFL handwriting font for the
  offline demo; real teacher scripts replace them for evaluation.
- `prototype/` is superseded and removed once its tests are ported.
