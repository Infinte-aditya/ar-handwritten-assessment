# Technical Guide

How ScriptMark is put together, and how to extend it. For the reasoning behind the design see
[superpowers/specs/2026-12-25-grading-engine-design.md](superpowers/specs/2026-12-25-grading-engine-design.md).

> This guide replaces the earlier Kepler + Ollama build note. A local Ollama server still works: it exposes an
> OpenAI-compatible API, so run it with `SCRIPTMARK_PROVIDER=openai-compatible`,
> `SCRIPTMARK_BASE_URL=http://localhost:11434/v1` and `SCRIPTMARK_MODEL=<a vision model>`.

## Data flow

```
pages (paths/bytes)
  │ imaging.preprocess.load_image        EXIF orientation, 16-bit → 8-bit, HEIC rejected with advice
  ▼
GradingEngine.grade_script(key, pages, mode="auto")
  │ imaging.sheets.detect_sheet          ArUco DICT_4X4_50 ids 0-3 + QR "SM1|layout_fp|page|content_fp"
  │   ├─ all pages detected ─► template mode: crop_questions() per box (name box excluded)
  │   ├─ none detected      ─► whole-page mode: redact.blank_header() on every page
  │   └─ looks like a sheet but unlocated ─► nothing uploaded, all questions flagged, "retake photo"
  ▼
pipeline.transcribe.Transcriber          one structured-JSON call: text, final_answer, confidence, legible, bbox
  ▼
pipeline.grade.grade_question            rules.grade_rule (exact/numeric/choice/keywords) or rubric call
  ▼
pipeline.review.apply_review_flags       needs_review + teacher-readable reasons
  ▼
ScriptResult  ──► store.SessionStore (SQLite + scans + audit) ──► ui / export / evaluation
```

## Key contracts

- `models.py` is the shared vocabulary. Engine output (`QuestionGrade`) never changes when a teacher acts; the
  teacher's decision is an `Override` and `ScriptResult.final_mark()` combines them.
- `llm.base.Provider.complete_json(LLMRequest) -> LLMResponse` is the only thing the pipeline knows about models.
  Providers retry transient failures themselves and raise `ProviderError` subclasses when they give up.
- `CachingProvider` wraps any provider: `readwrite` (cache), `replay` (offline demo), `write` (record).
  Replay files are keyed by `metadata["replay_key"]` (hash of the original photo bytes, prompt version, question
  ids), so recordings replay on any machine even if JPEG encoding differs.
- `SessionStore.set_override(...)` has merge semantics: omitted fields keep their values. `update_script(...)`
  re-reads inside a transaction and never overwrites the teacher's overrides on other questions.

## Extending

**A new marking scheme:** add a Pydantic question type to `models.Question`, a branch in `rules.grade_rule` (or a
model prompt in `pipeline/prompts.py` + parser in `pipeline/grade.py`), and tests in `tests/test_rules.py`.

**A new provider:** if it speaks the OpenAI chat API, use `openai-compatible` — no code. Otherwise implement
`Provider` in `llm/<name>.py` using the retry helper in `llm/openai_compat.py`, register it in
`llm/factory.py` and `config.Settings`, and test it with `httpx.MockTransport`.

**Changing a prompt:** bump `PROMPT_VERSION` in `pipeline/prompts.py` (it invalidates replay keys), re-record the
demo (`scriptmark batch ... --record demo/recordings`), and re-run `scriptmark eval` to compare.

## Testing

- `pytest` — about 460 tests, no network. Photo robustness tests synthesise perspective, rotation, low light and
  noise from rendered sheets (`tests/imaging/_synth.py`).
- `tests/fakes.FakeProvider` scripts model responses for pipeline tests.
- Live model tests are marked `@pytest.mark.live` and run only with `SCRIPTMARK_LIVE_TESTS=1`.
- `scripts/make_demo_data.py` regenerates the synthetic scans (deterministic seed); `demo/golden/golden.json`
  holds the true transcriptions and teacher marks for `scriptmark eval`.

## AR roadmap

The template sheet's four ArUco markers give a homography from the paper to the camera image. The live AR overlay
(Milestone 4) runs `detect_sheet`'s marker step per camera frame and projects each question's `BBox` — already
computed by the engine — onto the paper, drawing the same colours as `imaging/overlay.py`. The glasses path uses the
same anchors.
