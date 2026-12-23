# AR-Assisted Assessment of Handwritten Examination Scripts

An AR system that helps educators evaluate handwritten exam scripts faster. The examiner looks at the paper through AR glasses and sees marks, corrections and feedback anchored directly to each answer.

> **Status:** early prototype — the text-based marking logic runs in the terminal (`prototype/`). Vision and AR are not implemented yet (see [Roadmap](#roadmap)).

## How it works

1. **Capture** — a camera views the handwritten answer sheet.
2. **Understand** — a frontier multimodal model with vision and reasoning reads each answer, compares it against the answer key, and proposes a mark with a confidence score and short justification.
3. **Overlay** — results are rendered in AR, anchored to the question regions on the paper: green (correct), amber (partial/uncertain), red (incorrect), with inline comments.
4. **Confirm** — the examiner reviews, adjusts, and approves. Final marks remain a human decision.

### Demo vs. target device

- **Demo (now):** a phone or webcam camera plus a screen showing the overlays. This stands in for the glasses' camera and display.
- **Real use case (target):** **AR glasses**, where the camera sees the paper in the examiner's field of view and the overlays appear in the lenses on the physical script — hands-free, no phone, no screen.

The phone demo exists to validate the pipeline before glasses hardware is involved.

## AI model

We use a **hosted, high-capability multimodal model** (strong vision + reasoning) rather than a local model. It is accurate enough for handwritten answers and reasoning-heavy subjects, and stays cost-efficient because each script is only a handful of images.

Design rules to keep it cheap and safe:

- Send **cropped question regions**, not full pages, wherever possible.
- **No student PII** in prompts — names, roll numbers and IDs are redacted before upload.
- **Structured output** (per-question mark, confidence, rationale) so results are predictable and easy to render in AR.
- The backend is **provider-agnostic**: any vision model with a JSON output mode can sit behind the same interface, so we can switch models on accuracy/cost.

## Problem

- Manual grading of handwritten exams is slow and inconsistent.
- Students wait days or weeks for feedback.
- Existing OCR tools struggle with handwriting, diagrams and partial credit.

## What makes it useful

- **AR glasses-first workflow** — the examiner keeps their hands on the paper and their eyes on the script.
- **Grading assist, not grading automation** — every mark carries a confidence score and evidence, and the human is always in the loop.
- **Explainable marks** — each overlay shows why a mark was given, which doubles as student feedback.
- **Privacy-conscious pipeline** — redaction before upload and local-only retention of original scans.

## Tech stack (proposed)

| Layer | Choice |
|-------|--------|
| Frontend | React |
| AR rendering | Three.js; WebXR / marker tracking for anchoring (glasses target) |
| Camera | WebRTC for the phone/webcam demo |
| AI | Hosted multimodal model with vision + reasoning (provider-agnostic) |
| Backend | API service that handles redaction, model calls, answer keys and results |

## Terminal prototype

A no-vision, no-AR prototype lives in `prototype/`. It marks plain-text answers against an answer key (correct answers + marking scheme) and prints a score per question plus a total.

```bash
python3 prototype/marker.py --key prototype/answer_key.json --answers prototype/answers.json
python3 prototype/marker.py --key prototype/answer_key.json --interactive
python3 prototype/marker.py --key prototype/answer_key.json --json < answers.txt
python3 -m unittest discover -s prototype -p 'test_*.py'
```

### Batch grading

Grade a whole class at once from a CSV file or a directory of student answer files.

```bash
# From a CSV (first column = student name, remaining = question IDs)
python3 prototype/marker.py --key prototype/answer_key.json --batch prototype/class_answers.csv

# With JSON output
python3 prototype/marker.py --key prototype/answer_key.json --batch prototype/class_answers.csv --json

# Export detailed per-question marks to CSV
python3 prototype/marker.py --key prototype/answer_key.json --batch prototype/class_answers.csv --out results.csv

# From a directory of answer files (one file per student, .json or .txt)
python3 prototype/marker.py --key prototype/answer_key.json --batch /path/to/answers_dir
```

Output includes per-student summary, class average/highest/lowest, and per-question average marks.

**Answer key format** — JSON with `title` and a `questions` list. Each question has `id`, `prompt`, `marks` and `scheme`:

| Scheme | Extra fields | How it marks |
|--------|--------------|--------------|
| `exact` | `answer`, optional `accept` list | Full marks if normalised answer equals an accepted answer |
| `numeric` | `answer`, optional `tolerance` | Full marks if the number in the answer is within tolerance |
| `choice` | `answer` (option letter), optional `accept` list | Full marks for the letter or accepted option text |
| `keywords` | `key_points` list of `{point, keywords, marks}` | Partial credit per key point whose keyword appears |

**Answers input** — a JSON object (`{"Q1": "answer", ...}`) or list of `{id, answer}`, a text file with one `Q1: answer` per line, or `--interactive` prompts.

### Vision model grading (experimental)

Use a hosted multimodal model (OpenRouter, OpenAI, Anthropic) for grading. Requires `VISION_API_KEY` environment variable.

```bash
# Single student with vision grading (falls back to local if no images)
export VISION_API_KEY=your_key_here
python3 prototype/marker.py --key prototype/answer_key.json --vision < answers.txt

# Specify provider and model
VISION_API_KEY=key python3 prototype/marker.py --key prototype/answer_key.json --vision --vision-provider openrouter --vision-model openai/gpt-4o-mini < answers.txt

# Batch grading with vision
VISION_API_KEY=key python3 prototype/marker.py --key prototype/answer_key.json --batch prototype/class_answers.csv --vision
```

Supported providers: `openrouter` (default), `openai`, `anthropic`.

> **Note:** Current implementation uses a text fallback for grading. Full image-based grading requires sending base64-encoded question images to the vision model (see `vision_client.py`).

## Repository structure

```
ar-handwritten-assessment/
├── README.md
├── docs/
│   ├── PROJECT_SUMMARY.md      # problem, timeline, success metrics
│   ├── TECHNICAL_BUILD_GUIDE.md # build note (still references the earlier Ollama setup)
│   └── FEATURES.md             # project feature roadmap
└── prototype/
    ├── marker.py               # terminal marker CLI (stdlib Python only)
    ├── vision_client.py        # provider-agnostic vision model client
    ├── answer_key.json         # sample key showing all four marking schemes
    ├── answers.json            # sample student answers
    ├── class_answers.csv       # sample batch grading input (5 students)
    └── test_marker.py          # unit + CLI tests (30 tests)
```

## Roadmap

| Phase | Deliverable |
|-------|-------------|
| 1. Setup | Repo cleanup, project scaffolding, model API integration test |
| 2. Vision | Answer-key format + per-question grading prompt with structured output |
| 3. Overlay | 2D overlay on captured image (phone/webcam demo) |
| 4. AR | Anchoring overlays to the paper; glasses-ready rendering path |
| 5. Evaluation | 15–20 real sample scripts scored by a teacher vs. the model; report agreement, accuracy and time saved |
| 6. Documentation | Final report, demo video, submission post |

## Evaluation

The project's core question is not "does it run" but "is it right enough to help". We will measure:

- Mark agreement with a teacher's grading on a held-out set of scripts
- Recognition accuracy on handwriting per question
- Time per script with and without the system
- Examiner-rated usefulness of the AR overlay

## Links

- GitHub: https://github.com/Infinte-aditya/ar-handwritten-assessment
- Hackathon: https://kepler.aichargelabs.com/hackathon/
