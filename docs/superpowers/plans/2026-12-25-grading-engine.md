# Grading Engine + Flet Review App — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Photo of a handwritten script → per-question transcription, suggested mark, confidence and rationale → teacher review in a Flet app, with offline demo mode, persistence, exports and an evaluation harness.

**Architecture:** `src/scriptmark` package. Two-stage pipeline (transcribe with a vision model, then grade: deterministic rules for objective schemes, model rubric grading for `rubric`). Page sources: whole page or ArUco template sheets. Providers behind a `Provider` protocol with caching/replay. Flet UI over a UI-free controller.

**Tech Stack:** Python ≥3.11 (dev on 3.14), uv, Pydantic 2, OpenCV (`cv2.aruco`, `cv2.QRCodeEncoder/Detector`), Pillow, numpy, httpx, PyYAML, Flet 1.2, pytest, ruff, mypy.

**Spec:** `docs/superpowers/specs/2026-12-25-grading-engine-design.md`

## Global Constraints

- Foundation already exists and is the contract: `src/scriptmark/models.py`, `src/scriptmark/llm/base.py`, `pyproject.toml`. Do not change their public names; additive changes only, and say so in your report.
- Run tools via the venv: `.venv/bin/pytest`, `.venv/bin/ruff check src tests`, `.venv/bin/ruff format src tests`, `.venv/bin/mypy`. All must pass for your files.
- No network in tests. Tests that need a real API are marked `@pytest.mark.live` and skipped unless `SCRIPTMARK_LIVE_TESTS=1`.
- Never send student names/IDs to a model. `student_ref` stays local.
- Marks are always clamped to `[0, question.marks]`. Unparsable model output → `needs_review=True`, never a silent confident mark.
- Do **not** `git commit` (the coordinator commits after each wave). Only touch the files your task lists.
- Line length 120. Type hints on all public functions. Docstrings on public functions, short.

## Review Focus

1. Photo taken at an angle / rotated 90–180° / in dim light → template detection still finds markers (or cleanly falls back to whole page with a warning). Test in Task 2.
2. Model returns JSON wrapped in ``` fences, extra keys, missing questions, marks > max, confidence as string "0.9" or >1 → normalised, clamped, missing questions become blank + needs_review. Test in Tasks 3 and 4.
3. Student leaves a question blank or writes "?" → transcription blank, 0 marks, needs_review only if the model was unsure it was blank. Test in Task 4.
4. Teacher edits transcription then regrades; the teacher's own override on that question must survive a regrade only if they changed the mark (approval resets). Test in Tasks 4 and 7.
5. Provider down / 429 / timeout mid-batch → retried with backoff; after giving up the script is saved with error warnings and all questions flagged, not lost. Test in Tasks 3 and 4.

---

### Task 1: Answer keys and deterministic rules

**Files:** Create `src/scriptmark/key.py`, `src/scriptmark/rules.py`; Test `tests/test_key.py`, `tests/test_rules.py`; Create `demo/keys/science_quiz.json` (prototype key + one rubric question `Q8`).

**Interfaces:**
- Consumes: `scriptmark.models` (AnswerKey, Question subclasses).
- Produces:
  - `key.load_key(path: str | Path) -> AnswerKey` — `.json`, `.yaml`, `.yml`; accepts the prototype formats (object with `questions`, or bare list → title = file stem). Raises `AnswerKeyError(ValueError)` with a human message naming file and question (wrap pydantic errors; message like `Q3: numeric 'answer' must be a number`).
  - `key.save_key(key: AnswerKey, path: str | Path) -> None` (format by extension).
  - `rules.canonical(text) -> str`, `rules.mentions(text, keyword) -> bool`, `rules.parse_number(text) -> float | None`, `rules.fmt_mark(value) -> str` — ported verbatim in behaviour from `prototype/marker.py:89-131`.
  - `rules.RuleResult` dataclass: `awarded: float`, `feedback: list[str]`, `criteria: list[CriterionResult]` (keywords scheme → one CriterionResult per key point, `criterion_id=f"kp{n}"`).
  - `rules.grade_rule(question: Question, answer: str) -> RuleResult` — for exact/numeric/choice/keywords, same semantics as `prototype/marker.py:282-344`; raises `ValueError` for `rubric`.
  - `rules.supports_rules(question: Question) -> bool`.

- [ ] Step 1: Port the grading and canonicalisation tests from `prototype/test_marker.py` (CanonicalTests, GraderTests, key-validation tests) to pytest in `tests/test_rules.py` / `tests/test_key.py` against the new API. Add: YAML key loads; rubric criteria-sum mismatch error message contains `sum to`; duplicate ids case-insensitive rejected; numeric answer given as the string `"3"` loads as 3.0; `numeric` with `unit` loads; keywords awarded never exceeds `marks`.
- [ ] Step 2: Run, see failures. Step 3: implement. Step 4: run `.venv/bin/pytest tests/test_key.py tests/test_rules.py` → PASS; ruff + mypy clean.
- [ ] Step 5: Write `demo/keys/science_quiz.json`: the 7 prototype questions (give each `answer_lines`: 2 for short, 6 for Q4) plus `Q8` rubric, 4 marks, prompt "Explain why the moon has phases.", criteria `c1` "States that the moon reflects sunlight (does not make its own light)" 1, `c2` "Explains that half the moon is always lit by the sun" 1, `c3` "Links phases to the changing angle/position of the moon in its orbit around Earth" 2; `answer_lines` 6; `model_answer` one sentence. Title "Grade 8 General Science — Unit Test". Test that it loads with total 24.

### Task 2: Imaging — preprocessing, template sheets, redaction, overlay

**Files:** Create `src/scriptmark/imaging/{preprocess,sheets,redact,overlay}.py`; Test `tests/imaging/test_preprocess.py`, `test_sheets.py`, `test_redact.py`, `test_overlay.py`.

**Interfaces:**
- Consumes: `models.AnswerKey`, `models.BBox`, `models.Status`.
- Produces:
  - `preprocess.load_image(src: str | Path | bytes) -> np.ndarray` — BGR uint8, EXIF orientation applied (use Pillow `ImageOps.exif_transpose`, then convert). Raises `ImageError(ValueError)` for unreadable/empty/too small (< 200 px short side).
  - `preprocess.enhance(img) -> np.ndarray` — mild denoise + CLAHE on L channel; keeps colour and size.
  - `preprocess.encode_jpeg(img, *, max_side: int = 1600, quality: int = 85) -> bytes` — downscale keeping aspect, never upscale.
  - `sheets.SheetLayout` (pydantic): `exam_fp: str`, `page_index: int`, `page_count: int`, `width: int = 1240`, `height: int = 1754` (A4 @150dpi), `name_box: Rect`, `question_boxes: dict[str, Rect]` (ordered as key), with `Rect` = pydantic `x,y,w,h: int` in canonical pixels; method `bbox(question_id) -> BBox` normalised.
  - `sheets.generate_layouts(key: AnswerKey) -> list[SheetLayout]` — deterministic; boxes stacked vertically with height from `answer_lines` (≈ 42 px per line + 40 px header), paginating as needed; name/roll box at the top of every page; 4 ArUco markers (`DICT_4X4_50`, ids 0–3 = TL, TR, BR, BL) of 70 px at 40 px margin.
  - `sheets.render_sheet(key, layout) -> PIL.Image.Image` — white page: markers, header ("{title} — page i/n", exam fingerprint, a QR code with payload `SM1|{exam_fp}|{page_index}`), name box labelled "Name / Roll no. (not sent to AI)", each question box with label `"{id} ({marks:g} marks) {prompt}"` truncated to one line and faint ruled lines.
  - `sheets.render_sheets_pdf(key, path) -> list[SheetLayout]` — multipage PDF via Pillow `save(..., save_all=True, resolution=150)`.
  - `sheets.DetectedPage` dataclass: `layout: SheetLayout`, `warped: np.ndarray` (canonical size), `homography: np.ndarray` (photo → canonical), `markers_found: int`.
  - `sheets.detect_sheet(img, key) -> DetectedPage | None` — ArUco detect (try original, then enhanced, then grayscale-equalised); need all 4 markers, or 3 with the 4th inferred (parallelogram); use marker *outer corners* for homography to canonical marker positions; page index from QR (fallback: page 0 when single-page key). Returns None if not enough markers or QR exam_fp ≠ `key.fingerprint()` (mismatched exam → None, plus log warning).
  - `sheets.crop_questions(page: DetectedPage, *, pad: int = 6) -> dict[str, np.ndarray]` — question box crops from the warped image, excluding the label strip (top 34 px of each box).
  - `redact.blank_rect(img, rect_norm: BBox) -> np.ndarray` (fills white); `redact.blank_header(img, fraction: float = 0.12) -> np.ndarray`.
  - `overlay.OverlayItem` dataclass: `bbox: BBox`, `label: str` (e.g. "2/3"), `status: Status | Literal["review"]`, `note: str = ""`.
  - `overlay.draw_overlay(img: np.ndarray, items: list[OverlayItem], page: int = 0) -> np.ndarray` — semi-transparent fill + border: green full, amber partial, red zero, purple review; label badge with ✓/✗/~ glyph drawn as lines (no font dependency for glyphs), text with Pillow default font scaled to image width; items whose `bbox.page != page` skipped.
  - `overlay.to_png_bytes(img) -> bytes`.

- [ ] Step 1: Tests: `generate_layouts` deterministic and boxes inside page/no overlap; 30-question key paginates to >1 page; render → detect round-trip on the clean render finds 4 markers and the right page; **robustness** (Review Focus 1): render, put on a larger grey background, apply perspective warp (corners jittered ±8%), rotate 90/180, scale to 60%, darken (×0.55) + gaussian noise → `detect_sheet` still succeeds and the crop for Q1 has the expected shape ±3 px; a photo of a *different* key's sheet → None; a blank image → None; `crop_questions` excludes the name box (crop of name area never returned); `load_image` honours EXIF rotation (create JPEG with Orientation=6 via Pillow) and rejects tiny/garbage bytes with `ImageError`; `encode_jpeg` never upscales and respects max_side; overlay changes pixels inside bbox only (outside unchanged except within 4 px border) and skips other pages; `render_sheets_pdf` writes a file that Pillow can open with n frames.
- [ ] Step 2–4: fail → implement → pass; ruff/mypy clean.

### Task 3: Model providers, cache and replay

**Files:** Create `src/scriptmark/llm/{jsonparse,openai_compat,anthropic,caching,factory,pricing}.py`, `src/scriptmark/config.py`; Test `tests/llm/test_jsonparse.py`, `test_openai_compat.py`, `test_anthropic.py`, `test_caching.py`, `test_factory.py`, `tests/test_config.py`.

**Interfaces:**
- Consumes: `llm.base` (all), `models.Usage`.
- Produces:
  - `jsonparse.extract_json_object(text: str) -> dict` — strips ``` fences / prose, finds the outermost JSON object; raises `ResponseFormatError`.
  - `pricing.estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float` — table of a few current models, default 0.0 for unknown (cost is "estimated").
  - `openai_compat.OpenAICompatProvider(*, api_key: str, model: str, base_url: str, name: str = "openai-compatible", timeout: float = 90, max_retries: int = 3, client: httpx.Client | None = None, extra_headers: dict | None = None, json_mode: Literal["schema","object","none"] = "object")` implementing `Provider`. POST `{base_url}/chat/completions`; images as `{"type":"image_url","image_url":{"url":"data:<mt>;base64,..."}}`; system prompt also appends the JSON schema text and "Respond with a single JSON object only."; `response_format` per json_mode (`schema` → `{"type":"json_schema","json_schema":{"name","schema","strict":false}}`); if server returns 400 mentioning response_format, retry once with `json_mode="none"`. Retries: 408/409/429/5xx/timeouts/connection errors with exponential backoff `0.5 * 2**n` + jitter, honouring `Retry-After` (cap 20 s); `sleep` injectable via `self._sleep` for tests. 401/403 → `ProviderError("authentication failed — check the API key")`. Usage from `usage.prompt_tokens/completion_tokens`; latency measured; `calls=1`.
  - `anthropic.AnthropicProvider(*, api_key, model, timeout=90, max_retries=3, client=None, base_url="https://api.anthropic.com")` — `/v1/messages`, `anthropic-version: 2023-06-01`, images as base64 `source` blocks, same retry policy (also 529), parses `content[0].text` via `extract_json_object`.
  - `caching.CachingProvider(inner: Provider | None, directory: Path, *, mode: Literal["readwrite","read","replay"] = "readwrite")` implementing `Provider`. Files `directory/<request.cache_key()>.json` = `{"model", "data", "usage", "created_at", "schema_name"}`. `replay` mode: inner may be None; miss → `ProviderError("no recorded response for this request (demo mode)")`. Cached responses return `cached=True`, `usage` with `calls=0, cached_calls=1`, tokens preserved, cost 0. `name` = `"replay"` when inner is None else inner.name; `model` = inner.model or `"recorded"`. Atomic writes (tmp + rename).
  - `config.Settings` (pydantic BaseModel) fields: `provider: Literal["nvidia","openrouter","openai","anthropic","openai-compatible","replay"] = "nvidia"`, `model: str | None`, `base_url: str | None`, `api_key: SecretStr | None`, `cache_dir: Path`, `data_dir: Path`, `replay_dir: Path | None`, `record: bool = False`, `max_concurrency: int = 4`, `timeout: float = 90`. `Settings.from_env(env: Mapping[str,str] | None = None)` reads `SCRIPTMARK_PROVIDER|MODEL|BASE_URL|API_KEY|CACHE_DIR|DATA_DIR|REPLAY_DIR|RECORD|MAX_CONCURRENCY|TIMEOUT`; API key fallback by provider: nvidia→`NVIDIA_API_KEY`, openrouter→`OPENROUTER_API_KEY`, openai→`OPENAI_API_KEY`, anthropic→`ANTHROPIC_API_KEY`, then `VISION_API_KEY`. Defaults: data_dir `~/.local/share/scriptmark` (platform-appropriate via `Path.home()`), cache_dir `data_dir/cache`. Default models: nvidia `nvidia/nemotron-3.5-super-vl-120b-a12b` (base `https://integrate.api.nvidia.com/v1`), openrouter `google/gemini-2.5-flash` (base `https://openrouter.ai/api/v1`), openai `gpt-4.1-mini` (base `https://api.openai.com/v1`), anthropic `claude-haiku-5-5`. `Settings.resolved_model()`, `Settings.resolved_base_url()`.
  - `factory.build_provider(settings: Settings) -> Provider` — replay → `CachingProvider(None, replay_dir, mode="replay")`; otherwise real provider (missing key → `ProviderError` naming the env var to set), wrapped in `CachingProvider(real, cache_dir/<provider>/<safe-model>)`; if `record` and `replay_dir`, wrap so responses are also written to `replay_dir` (a second CachingProvider layer with mode readwrite).

- [ ] Step 1: Tests with `httpx.MockTransport` (no network): payload shape (image data URL, schema in system prompt, response_format); fenced JSON parsed; 429 with Retry-After then 200 → success and sleep called with ≥ that value; 3×503 → `RetryableProviderError` after max_retries; 401 → `ProviderError` message mentions API key; 400 response_format fallback; timeout → retried; anthropic payload shape + usage; caching: second call hits disk and doesn't call inner; replay miss raises; corrupt cache file is ignored and overwritten; config env parsing incl. fallbacks and that `api_key` never appears in `repr(settings)`; factory missing key error names `NVIDIA_API_KEY`.
- [ ] Step 2–4: fail → implement → pass; ruff/mypy clean.

### Task 4: Pipeline and engine

**Files:** Create `src/scriptmark/pipeline/{prompts,transcribe,grade,review,engine}.py`; Test `tests/pipeline/test_transcribe.py`, `test_grade.py`, `test_review.py`, `test_engine.py`, `tests/fakes.py` (shared `FakeProvider`).

**Interfaces:**
- Consumes: Task 1 (`rules.grade_rule`, `rules.supports_rules`), Task 2 (`preprocess.load_image/enhance/encode_jpeg`, `sheets.detect_sheet/crop_questions/SheetLayout.bbox`, `redact.blank_header`), Task 3 (`Provider` via `llm.base` only — no concrete provider imports), models.
- Produces:
  - `tests/fakes.FakeProvider(responder: Callable[[LLMRequest], dict] | list[dict], *, name="fake", model="fake-1", fail_times: int = 0, error: ProviderError | None = None)` records `self.requests`.
  - `prompts.TRANSCRIBE_SCHEMA`, `prompts.RUBRIC_SCHEMA` (JSON-schema dicts); `prompts.transcribe_whole_page_request(key, page_jpegs: list[bytes]) -> LLMRequest`; `prompts.transcribe_crops_request(key, crops: dict[str, bytes]) -> LLMRequest` (parts: for each question `TextPart("Answer region for {id}:")` then `ImagePart`); `prompts.rubric_request(question: RubricQuestion, answer_text: str) -> LLMRequest` (text-only). Prompts: transcribe *exactly* what is written (no correction of spelling/maths), `""` if blank, `legible=false` if unreadable, confidence 0–1 per answer, for whole-page also `page` and `bbox` `[x,y,w,h]` normalised; never include names; never grade in the transcription step. Rubric prompt: per criterion award 0..max in 0.5 steps with short evidence quote, overall confidence, one-sentence feedback for the student; be strict but fair; ignore spelling unless the criterion is about terminology. Key/question prompts included, but **no** student_ref.
  - `transcribe.Transcriber(provider)` with `.whole_page(key, images: list[np.ndarray]) -> tuple[dict[str, Transcription], Usage, list[str]]` (blank header band before encoding; bboxes validated & clipped; missing qids → blank Transcription confidence 0 with warning "model returned no answer for Q5"; unknown qids dropped with warning) and `.crops(key, crops: dict[str, np.ndarray], bboxes: dict[str, BBox]) -> same tuple`.
  - `grade.grade_question(question, transcription, provider | None) -> tuple[QuestionGrade, Usage]` — rules schemes: `source="rules"`, confidence = transcription.confidence; rubric: calls provider, clamps each criterion to [0,max] and rounds to 0.5, sums, `source="model"`, confidence = min(transcription conf, model conf); blank answer → 0 without a model call; provider failure → awarded 0, confidence 0, needs_review with reason `"model error: …"`.
  - `review.apply_review_flags(grade: QuestionGrade, *, transcription_threshold=0.75, grade_threshold=0.70) -> QuestionGrade` — sets `needs_review`/`review_reasons` per spec list (low transcription confidence, low grade confidence, illegible, blank-with-low-confidence, model error, partial credit on rubric with confidence < 0.85).
  - `engine.EngineSettings` (dataclass): `transcription_threshold=0.75`, `grade_threshold=0.70`, `max_concurrency=4`, `enhance=True`.
  - `engine.GradingEngine(provider: Provider, settings: EngineSettings | None = None)`:
    - `grade_script(key, pages: Sequence[str | Path | bytes], *, mode: Literal["auto","whole_page","template"] = "auto", student_ref: str = "", progress: Callable[[str, float], None] | None = None) -> ScriptResult` — auto: try `detect_sheet` on each page; all detected → template (crops from all pages merged; bboxes from layouts with page index), none → whole page, mixed → whole page + warning. Template mode required but not detected → `EngineError`. Rubric questions graded concurrently (ThreadPoolExecutor). Transcription failure after retries → ScriptResult with every question blank/needs_review and warning, not an exception. `pages` stored as given paths (bytes → not stored). `engine_version = scriptmark.__version__`, `model = provider.model`. progress called with ("Reading handwriting", 0.1..), ("Marking", ..), ("Done", 1.0).
    - `regrade_question(key, result, question_id, corrected_text: str) -> ScriptResult` — new Transcription(text, confidence 1.0, corrected_by_teacher=True, bbox kept), regrade, re-flag; returns a copy; drops the override's `approved` flag for that question but keeps `awarded` override only if it differs from the old suggested mark.
    - `grade_text(key, answers: Mapping[str, str], *, student_ref="") -> ScriptResult` — typed answers (case-insensitive ids), confidence 1.0, mode "whole_page", for CLI/back-compat.
  - `engine.EngineError(RuntimeError)`.

- [ ] Step 1: Tests with FakeProvider and synthetic images from `sheets.render_sheet` (template) and a plain white page (whole page): auto picks template for rendered sheet and whole_page for blank paper; crop request has one image per question and no image of the name box (assert number of ImageParts == number of questions and `TextPart` labels); whole-page response with fenced JSON / extra keys / missing Q / marks over max / confidence "0.9" string normalised (Review Focus 2); blank answers → 0, no rubric call (Review Focus 3); rubric criteria clamped & 0.5-rounded; regrade keeps changed override and resets approval (Review Focus 4); provider raising `RetryableProviderError` → result saved with warnings and all flagged (Review Focus 5); grade_text matches `rules` totals for the demo key; usage summed.
- [ ] Step 2–4: fail → implement → pass; ruff/mypy clean.

### Task 5: Store, exports, evaluation

**Files:** Create `src/scriptmark/store.py`, `src/scriptmark/export.py`, `src/scriptmark/evaluation.py`; Test `tests/test_store.py`, `tests/test_export.py`, `tests/test_evaluation.py`.

**Interfaces:**
- Consumes: models; Task 2 `overlay.OverlayItem/draw_overlay/to_png_bytes`, `preprocess.load_image`.
- Produces:
  - `store.Assessment` (pydantic): `assessment_id: str`, `title: str`, `key: AnswerKey`, `created_at`.
  - `store.SessionStore(path: Path)` — SQLite (stdlib `sqlite3`, WAL, `PRAGMA foreign_keys=ON`, schema version table, migrations list). Methods: `create_assessment(key) -> Assessment`, `list_assessments() -> list[Assessment]`, `get_assessment(id)`, `delete_assessment(id)`; `add_script(assessment_id, result: ScriptResult, page_images: Sequence[str|Path|bytes] = ()) -> ScriptResult` (copies images into `<path.parent>/scans/<script_id>/page_<n>.<ext>` and rewrites `result.pages` to those copies; logs `graded` audit event); `update_script(result, *, action: AuditAction, question_id: str | None = None, before: dict | None = None, after: dict | None = None) -> None` (logs event); `get_script(script_id) -> ScriptResult`; `list_scripts(assessment_id) -> list[ScriptResult]` (ordered by created_at); `delete_script(script_id)` (also removes scan dir, logs `delete`); `set_override(script_id, question_id, override: Override) -> ScriptResult` (logs `override`/`approve` with before/after marks); `audit_log(script_id: str | None = None) -> list[AuditEvent]`. Thread-safe (one connection per call or a lock).
  - `export.class_rows(results, key) -> list[dict]` and `export.write_class_csv(results, key, path)` — columns: `student`, `script_id`, each `Q<id>` final mark, `total`, `max`, `percentage`, `grade`, `needs_review`, `approved` (all questions approved), `suggested_total`.
  - `export.class_summary(results, key) -> dict` — count, mean/median/min/max percentage, pass rate (≥ 50%), per-question mean final mark and % full marks, model-vs-final agreement (share of questions where teacher kept the suggested mark), total cost.
  - `export.feedback_markdown(result, key) -> str` and `export.feedback_html(result, key) -> str` (self-contained, printable; HTML-escape all student text) — per question: prompt, what we read, mark final/max, feedback lines, teacher comment.
  - `export.annotated_pages(result, key) -> list[bytes]` (PNG per page using overlay; label `final/max`, status from final mark, `review` if needs_review and not approved; skip pages whose image file is missing, with no exception).
  - `export.export_bundle(results, key, out_dir) -> Path` — writes CSV, `summary.json`, `feedback/<student or script_id>.html`, `annotated/<…>_p<n>.png`; filenames sanitised.
  - `evaluation.GoldenItem` (pydantic): `script: str`, `pages: list[str]`, `transcriptions: dict[str,str]`, `teacher_marks: dict[str,float]`; `evaluation.load_golden(dir) -> list[GoldenItem]` from `golden.json` (pages relative to dir).
  - `evaluation.cer(reference: str, hypothesis: str) -> float` (Levenshtein on canonicalised text / len(ref); empty ref → 0 if hyp empty else 1).
  - `evaluation.EvalReport` (pydantic): per-question rows and aggregate: `n_scripts`, `n_answers`, `mean_cer`, `exact_agreement`, `within_half_mark`, `mae`, `qwk` (quadratic weighted kappa on marks discretised to 0.5 steps; 1.0 when both constant & equal), `flagged_rate`, `flagged_precision` (share of flagged answers that were actually wrong by > 0.5), `total_cost_usd`, `mean_latency_ms`.
  - `evaluation.evaluate_results(golden: list[GoldenItem], results: dict[str, ScriptResult]) -> EvalReport` (uses *suggested* marks, not overrides) and `evaluation.render_markdown(report) -> str`.

- [ ] Step 1: Tests: store round-trip (results equal after reload incl. overrides); scans copied & paths rewritten; audit events appended with before/after; delete removes files; reopening DB keeps data; concurrent writes from 4 threads don't raise; CSV header & values; HTML escaping of `<script>` in a transcription; annotated_pages with missing file skips; summary math on a hand-made 3-student set; cer known values ("kitten"/"sitting" = 3/6 after canonical); qwk perfect = 1.0, known small example; evaluate_results on hand-made golden.
- [ ] Step 2–4: fail → implement → pass; ruff/mypy clean.

### Task 6: CLI

**Files:** Create `src/scriptmark/cli.py`, `src/scriptmark/__main__.py`; Test `tests/test_cli.py`.

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces: `cli.main(argv: list[str] | None = None) -> int` (argparse, subcommands):
  - common provider flags: `--provider`, `--model`, `--base-url`, `--replay DIR`, `--record DIR`, `--offline` (= replay with `demo/recordings`).
  - `grade --key K PAGE... [--mode auto|whole_page|template] [--student S] [--json] [--annotate OUT_DIR] [--store DB --assessment ID]` — prints per-question table (id, read text truncated, mark, conf, review flag) + total.
  - `batch --key K --scans DIR [--out DIR]` — each sub-directory = one student (pages sorted by name), or each image file = one single-page student; writes export bundle.
  - `text --key K --answers FILE [--json]` — typed answers (prototype formats incl. `Q1: answer` lines) via `engine.grade_text`.
  - `sheet --key K --out sheets.pdf` — answer sheets.
  - `eval --key K --golden DIR [--out report.md] [--json]`.
  - `app` — launches the Flet UI (`scriptmark.ui.app.run()`).
  - Exit codes: 0 ok, 1 user error (message to stderr, no traceback), 2 argparse, 3 provider error.
- [ ] Tests with `--replay` against a temp recording dir populated through `CachingProvider` + FakeProvider responses; `text` on the demo key; `sheet` writes a PDF; bad key path → exit 1 with message.

### Task 7: Flet review app

**Files:** Create `src/scriptmark/ui/{controller,app,theme}.py`, `src/scriptmark/ui/views/{assessment,grade,review,results,settings}.py`; Test `tests/ui/test_controller.py`, `tests/ui/test_views_build.py`.

**Interfaces:**
- Consumes: Tasks 1–5, `config.Settings`, `factory.build_provider`.
- Produces:
  - `controller.AppController(store: SessionStore, settings: Settings, provider_factory=build_provider)` — UI-free; state: `assessment`, `scripts`, `selected_script_id`; methods `load_key(path) -> Assessment`, `open_assessment(id)`, `grade_pages(pages, student_ref, mode="auto", progress=None) -> ScriptResult` (persists), `regrade(script_id, qid, text) -> ScriptResult`, `set_mark(script_id, qid, awarded: float | None, comment: str | None = None)`, `approve(script_id, qid, approved=True)`, `approve_all_confident(script_id) -> int`, `next_needing_review() -> tuple[str, str] | None`, `export(out_dir) -> Path`, `write_sheets(path)`, `update_settings(**changes)` (rebuilds provider lazily), `demo_mode` property (provider == replay). Marks validated `0 ≤ m ≤ max` (raise `ValueError` with friendly text).
  - `app.run(view: str | None = None) -> None` and `app.main(page: ft.Page)` — `ft.run(main)`; NavigationRail: Assessment · Grade · Review · Results · Settings. Long work runs off the UI thread (`page.run_thread` or `asyncio.to_thread`) with a ProgressBar and SnackBar errors.
  - Review view: left list of scripts (needs-review count badge); centre `InteractiveViewer` with the annotated page PNG (bytes); right column of question cards: id + prompt, editable transcription `TextField` + "Re-mark" button, suggested mark + confidence chip (green ≥0.85, amber, red <0.7), feedback/criteria list, final mark field, comment, Approve toggle; top bar: "Next needing review" and "Approve all confident". Keyboard: `A` approve current, `N` next.
  - Grade view: FilePicker (multi images), student label, mode dropdown, Grade button, live progress, result summary card + "Open in review".
  - Assessment view: load key (JSON/YAML), list questions with scheme/marks, "Download answer sheets (PDF)".
  - Results view: DataTable of class rows, summary stats, Export button.
  - Settings view: provider dropdown, model, base URL, API key (password field; kept in memory only), Demo mode switch, concurrency.
- [ ] Controller tests with FakeProvider + temp store (grade → persisted; regrade; set_mark bounds; approve_all_confident counts only non-flagged; next_needing_review ordering). `test_views_build`: each view's `build(controller) -> ft.Control` constructs without a running page.

### Task 8 (coordinator): Demo data, recordings, CI, docs, cleanup

- Synthetic handwritten scripts: `scripts/make_demo_data.py` renders filled template sheets (OFL handwriting font in `demo/fonts/`) for 5 students with varied correctness, photo-like perspective/lighting, plus one whole-page script on lined paper; `demo/golden/golden.json` with true transcriptions and teacher marks.
- Record real model responses into `demo/recordings/` via NVIDIA provider; verify `scriptmark --offline batch` and the app in demo mode work with no network.
- `.github/workflows/ci.yml` (uv, ruff, mypy, pytest + coverage on 3.11 and 3.13).
- README rewrite, FEATURES roadmap update, remove `prototype/` and obsolete build guide content.
- End-to-end evaluation run → `docs/evaluation/2026-12-25-synthetic-baseline.md`.
