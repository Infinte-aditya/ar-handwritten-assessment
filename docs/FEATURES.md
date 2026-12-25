# Feature Roadmap

Legend: ✅ done · 🚧 in progress · ⬜ planned

Target: final-year project submission (≈ March 2027) with a pilot at one school.

## Milestone 1 — Answer keys ✅

- ✅ JSON and YAML answer keys, validated with readable errors (`scriptmark.key`)
- ✅ Five schemes: `exact`, `numeric` (final answer, tolerance, units), `choice`, `keywords`, `rubric` (AI-marked)
- ✅ Unicode-aware matching (accents, non-Latin scripts), atomic saves
- ⬜ Answer-key editor in the app (today: edit the JSON/YAML file)
- ⬜ Negative marking / bonus marks; "any two of" key points

## Milestone 2 — Grading engine ✅

- ✅ Two-stage pipeline: exact transcription → rules (objective) or rubric grading (open-ended)
- ✅ Printable answer sheets with ArUco markers + QR; robust detection (angle, rotation, dim light, 12 MP photos)
- ✅ Whole-page mode for ordinary paper
- ✅ Privacy: name box never uploaded; header blanking; unlocated sheets never uploaded
- ✅ Provider-agnostic clients (NVIDIA NIM, OpenRouter, OpenAI, Anthropic, any OpenAI-compatible URL)
- ✅ Retries with backoff, timeouts, truncated/draft-JSON rejection, API-key validation
- ✅ Disk cache; record/replay for an offline demo (machine-independent replay keys)
- ✅ Review flags with teacher-readable reasons; marks always clamped to the question maximum
- ✅ Teacher-corrected transcription → instant re-mark
- ⬜ Rule-vs-model cross-check on objective questions (second opinion)
- ⬜ Per-question model routing (cheap model for short answers, strong model for essays)

## Milestone 3 — Review workflow ✅

- ✅ Flet desktop app: Assessment · Grade · Review · Results · Settings
- ✅ Review queue: "next needing review", "approve all confident", keyboard shortcuts (A, N)
- ✅ Teacher overrides with merge semantics; append-only audit trail (model mark vs. final mark)
- ✅ Annotated page images (green/amber/red/purple boxes + marks) — the 2D precursor of the AR overlay
- ⬜ Batch grading from the app (folder of scans → whole class)
- ⬜ Undo for the last teacher action

## Milestone 4 — Camera and AR overlay ⬜ (next)

- ⬜ Live phone-camera view: detect the sheet's markers per frame, project marks onto the paper in real time
- ⬜ Capture straight from the camera inside the app (no separate photo step)
- ⬜ AR-glasses rendering path (WebXR / device SDK) using the same marker anchors

## Milestone 5 — Reports ✅ / ⬜

- ✅ Class CSV, summary statistics, printable per-student feedback (HTML/Markdown), export bundle
- ⬜ PDF feedback sheets, per-question difficulty analysis charts in the app

## Milestone 6 — Evaluation 🚧

- ✅ Evaluation harness: CER, exact / within-half agreement, MAE, QWK, flag rate and precision, cost, latency
- ✅ Synthetic golden set (6 scripts) for regression testing
- ⬜ 15–20 real scripts marked by a teacher (pilot) → accuracy and time-saved report
- ⬜ Model comparison on the real set (accuracy vs. cost)

## Milestone 7 — Quality and deployment

- ✅ src-layout package, ruff, mypy, pytest (≈ 94 % coverage), GitHub Actions CI (Linux + Windows)
- ⬜ Packaged desktop installers (`flet build windows|macos|linux`)
- ⬜ Data-retention setting (auto-delete scans after N days) and a privacy notice for the pilot
- ⬜ Logins / multi-teacher sync (only if the pilot needs it)

## Milestone 8 — Documentation and submission

- ✅ Design spec and implementation plan (`docs/superpowers/`)
- ⬜ Demo script and recorded walkthrough
- ⬜ Final project report and submission
