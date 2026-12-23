# Feature Roadmap

Legend: ✅ done · 🚧 in progress · ⬜ planned

## Current state

- ✅ Terminal marking prototype (`prototype/marker.py`): text answers graded against a JSON answer key with four schemes (`exact`, `numeric`, `choice`, `keywords`), per-question feedback, totals and grade bands, JSON output, interactive/stdin modes, 13 tests.
- ✅ Batch grading with CSV export: `--batch` (directory or CSV), `--out` CSV, class summary with averages, per-question stats (23 tests).

## Milestone 1 — Answer key and input pipeline

- ✅ JSON answer key format with four marking schemes
- ✅ Answer key validation with clear error messages
- ⬜ YAML / TOML answer key support
- ⬜ CSV/TSV answer key import and export
- ⬜ Interactive answer key builder wizard
- ⬜ Batch answers input: one CSV row per student or one file per student
- ⬜ Duplicate/invalid question detection and key lint command
- ⬜ Negative marking / bonus options

## Milestone 2 — Multimodal grading

- ⬜ Provider-agnostic hosted vision + reasoning model client (config via environment)
- ⬜ OCR/handwriting extraction into per-question answer text
- ⬜ Image preprocessing: crop, rotate, deskew, page detection
- ⬜ Model-assisted rubric grading for open-ended answers
- ⬜ Structured model output: mark, confidence, rationale
- ⬜ PII redaction (name, roll number, ID) before upload
- ⬜ Cost and token tracking, request caching, retry logic
- ⬜ Recorded fixtures so tests run offline without network

## Milestone 3 — Review and grading workflow

- ✅ Single-student grading report (per question + total)
- ✅ Batch grading of a class with class summary and CSV export
- ⬜ Human-in-the-loop review: approve, adjust marks, add comments
- ⬜ Missing/invalid answer detection and warnings
- ⬜ Audit trail of model marks vs. teacher overrides

## Milestone 4 — Camera and AR overlay

- ⬜ Webcam/phone camera capture UI (demo path)
- ⬜ Paper corner detection and alignment
- ⬜ 2D/3D overlay of marks anchored to question regions
- ⬜ Marker/image-tracking prototype (WebXR or MindAR)
- ⬜ AR glasses rendering path and device integration (target use case)

## Milestone 5 — Teacher dashboard and reports

- ⬜ Web dashboard: class overview, per-question statistics, score distribution
- ⬜ Student feedback sheet generation (Markdown/PDF)
- ⬜ Analytics: averages, pass rate, grading time saved
- ⬜ Export class results to spreadsheet

## Milestone 6 — Evaluation and quality

- ⬜ Annotated sample scripts (golden dataset)
- ⬜ Accuracy benchmark against teacher marks
- ⬜ End-to-end test suite and CI pipeline
- ⬜ Latency and cost benchmark per script

## Milestone 7 — Deployment and security

- ⬜ Backend API (FastAPI) with containerized deployment
- ⬜ Authentication for teachers/students
- ⬜ Privacy policy and data retention rules
- ⬜ Lint + test CI checks on pull requests

## Milestone 8 — Documentation and submission

- ⬜ Refresh `docs/TECHNICAL_BUILD_GUIDE.md` (remove old Ollama/Kepler framing)
- ⬜ Demo script and recorded walkthrough
- ⬜ Final project report and submission post

## Next up

1. Hosted vision model provider client with structured output (Milestone 2)
2. Image upload and preprocessing pipeline (Milestone 2)
3. YAML/TOML answer key support (Milestone 1)
4. Human-in-the-loop review: approve, adjust marks, add comments (Milestone 3)
