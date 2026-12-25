# ScriptMark — AR-Assisted Assessment of Handwritten Examination Scripts

ScriptMark helps teachers mark handwritten exam scripts faster without giving up control. A teacher photographs
a student's pages. A vision model reads the handwriting, and ScriptMark suggests a mark for every question with
a confidence score and a reason. The teacher reviews the suggestions in a desktop app, fixes anything the AI
misread, and approves the final marks.

> **Status:** grading engine, CLI and Flet review app are working (offline demo mode included). Live AR overlay
> and AR-glasses rendering are the next milestones — the printed answer sheets already carry the corner markers
> they will anchor to. See [docs/FEATURES.md](docs/FEATURES.md).

## How it works

```
 phone photo ─► find the page ─► read the handwriting ─► mark each answer ─► teacher reviews ─► export
               (ArUco markers     (vision model,          (exact rules for     (approve / edit,
                or whole page)     exact transcription)    objective Qs; AI     every change in
                                                           rubric for essays)   an audit trail)
```

1. **Two stages, not a black box.** The model first writes down *exactly* what the student wrote. Objective
   questions (exact answer, number with tolerance, multiple choice, key points) are then marked by deterministic
   rules, so the same text always gets the same mark. Open-ended questions are marked by the model against the
   teacher's rubric, criterion by criterion, with a quoted piece of evidence for each.
2. **Printed answer sheets (recommended).** `scriptmark sheet` makes a PDF with four corner markers, a QR code and
   one box per question. ScriptMark straightens the photo and cuts out each box, so the model sees only the
   answers. **The name/roll-number box is never sent to the AI.** Ordinary paper also works (whole-page mode,
   with the top of each page blanked before upload).
3. **Flags, not silent guesses.** Low reading confidence, illegible or missing answers, answers with several
   numbers or several options, a model that did not follow the rubric, an unreadable exam code — each one
   flags the question for review with a reason the teacher can read.
4. **Teacher decides.** Suggestions and teacher decisions are stored separately; every change is written to an
   append-only audit trail (model mark vs. final mark), which is also the data for the accuracy evaluation.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv && uv pip install -e ".[dev]"

# Desktop app (demo mode is used automatically when no API key is set and demo/recordings exists)
.venv/bin/scriptmark app

# Command line
.venv/bin/scriptmark sheet --key demo/keys/science_quiz.json --out sheets.pdf          # printable answer sheets
.venv/bin/scriptmark grade --key demo/keys/science_quiz.json demo/scans/sana/page_*.jpg --annotate out/
.venv/bin/scriptmark batch --key demo/keys/science_quiz.json --scans demo/scans --out results/
.venv/bin/scriptmark eval  --key demo/keys/science_quiz.json --golden demo/golden --out report.md
.venv/bin/scriptmark text  --key demo/keys/science_quiz.json --answers answers.txt   # typed answers, no AI
```

Add `--offline` to any command to replay the recorded model responses in `demo/recordings` (no network, no key).

### Choosing a model

ScriptMark works with any vision model that speaks the OpenAI chat API, plus Anthropic's API.

| `SCRIPTMARK_PROVIDER` | Key variable | Default model |
|---|---|---|
| `nvidia` (default) | `NVIDIA_API_KEY` | `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| `openrouter` | `OPENROUTER_API_KEY` | `google/gemini-2.5-flash` |
| `openai` | `OPENAI_API_KEY` | `gpt-4.1-mini` |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-haiku-5-5` |
| `openai-compatible` | `SCRIPTMARK_API_KEY` + `SCRIPTMARK_BASE_URL` | set `SCRIPTMARK_MODEL` |

Other settings: `SCRIPTMARK_MODEL`, `SCRIPTMARK_DATA_DIR` (database, scans, cache), `SCRIPTMARK_MAX_CONCURRENCY`,
`SCRIPTMARK_TIMEOUT`, `SCRIPTMARK_REPLAY_DIR`, `SCRIPTMARK_RECORD=1` (save responses for later offline replay).
Responses are cached on disk, so grading the same script twice costs nothing.

## Answer keys

JSON or YAML. Each question has an `id`, `prompt`, `marks`, a `scheme`, and optional `answer_lines` (box height on
the printed sheet).

| Scheme | Fields | Marked by |
|---|---|---|
| `exact` | `answer`, `accept` list | rules — normalised text match (Unicode-aware) |
| `numeric` | `answer`, `tolerance`, `unit` | rules — the student's *final* answer within tolerance |
| `choice` | `answer` (letter), `accept`, `options` | rules — letter or option text; several options → 0 + flag |
| `keywords` | `key_points: [{point, keywords, marks}]` | rules — partial credit per key point; negation flagged |
| `rubric` | `criteria: [{id, description, marks}]`, `model_answer`, `guidance` | AI — per criterion, with evidence |

See [demo/keys/science_quiz.json](demo/keys/science_quiz.json).

## Project layout

```
src/scriptmark/
  models.py        domain types (answer key, transcription, grade, override, audit event)
  key.py, rules.py answer keys and deterministic marking
  imaging/         photo loading, answer-sheet generation + detection, redaction, mark overlay
  llm/             provider clients (OpenAI-compatible, Anthropic), retries, cache, offline replay
  pipeline/        prompts, transcription, grading, review flags, GradingEngine
  store.py         SQLite store: assessments, scripts, scans, overrides, audit trail
  export.py        class CSV, summary, printable feedback, annotated pages
  evaluation.py    accuracy vs. teacher marks (CER, agreement, MAE, QWK, flag precision)
  cli.py           `scriptmark` command
  ui/              Flet desktop app (controller is UI-free and unit-tested)
demo/              demo key, printable sheets, synthetic scans, golden teacher marks, recordings
scripts/           make_demo_data.py (regenerates the synthetic demo scans)
tests/             unit + integration tests (no network)
docs/              design spec, implementation plan, feature roadmap, evaluation reports
```

## Development

```bash
.venv/bin/pytest --cov          # tests + coverage
.venv/bin/ruff check src tests scripts && .venv/bin/ruff format --check src tests scripts
.venv/bin/mypy
SCRIPTMARK_WEB_PORT=8550 .venv/bin/python -m scriptmark.ui.app    # run the app in a browser
```

CI runs all of this on Python 3.11 and 3.13 (Linux) and 3.13 (Windows).

## Privacy

- Template sheets: only the answer boxes are uploaded; the name box never leaves the computer.
- Whole-page photos: the top of every page is blanked before upload; a page that looks like a template sheet but
  whose markers can't be found is **not** uploaded at all (the teacher is asked to retake the photo).
- The prompt tells the model never to transcribe a student's own name, roll number or signature.
- Scans, marks and the audit trail stay in a local SQLite database (`SCRIPTMARK_DATA_DIR`).
- API keys are read from the environment or typed into the app (kept in memory only), and never logged.

## Evaluation

The question that matters is "is it right enough to help?". `scriptmark eval` compares the engine's suggestions
with a teacher's marks: transcription error (CER), exact mark agreement, within-half-mark agreement, MAE,
quadratic-weighted kappa, how often it flags for review and how often those flags were right, cost and latency.
Reports live in [docs/evaluation/](docs/evaluation/). The bundled set is synthetic; the pilot replaces it with
real scripts marked by a teacher.

## Links

- GitHub: https://github.com/Infinte-aditya/ar-handwritten-assessment
- Hackathon: https://kepler.aichargelabs.com/hackathon/
