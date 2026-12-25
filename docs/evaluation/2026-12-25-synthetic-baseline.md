# Synthetic Evaluation Baseline (2026-12-25)

**Answer key:** `demo/keys/science_quiz.json` (8 questions, 24 marks total: 3 exact, 2 numeric, 1 choice, 1 keywords, 1 rubric)
**Golden set:** `demo/golden/golden.json` (6 synthetic scripts, 48 answers: 5 template-sheet scripts + 1 whole-page lined-paper script)

> **Important scope note:**
> - **Template detection, perspective warping, QR decoding, and cropping** ran live across all 11 synthetic desk photos (10/10 template pages detected with all 4 ArUco corners and valid exam codes; 1/1 lined-paper page routed to whole-page mode).
> - **Deterministic rule marking (Q1–Q7)** ran live on all 42 objective answers.
> - **Rubric marking (Q8)** ran live against `nvidia/nemotron-3.5-super-vl-120b-a12b` (6/6 calls succeeded, 100% exact agreement with teacher marks, QWK = 1.000, mean live rubric latency ~20.4 s; `RUBRIC_MAX_TOKENS` was bumped from 1500 to 4096 after `ishaan`'s borderline answer used 3,855 reasoning+JSON output tokens).
> - **Handwriting transcription (`step="transcribe"`)** in `demo/recordings/` was seeded from the known synthetic scripts because NVIDIA NIM's image content-safety screening endpoint returned HTTP 503 (`content safety screening is temporarily unavailable`) throughout the recording window. Therefore `Mean CER: 0.000` below reflects the seeded transcriptions, **not** live vision OCR accuracy.
>
> **To run a full end-to-end live vision evaluation** once NVIDIA's image endpoint recovers (or using OpenAI, OpenRouter, or Anthropic):
>
> ```bash
> .venv/bin/scriptmark batch --key demo/keys/science_quiz.json --scans demo/scans --record demo/recordings
> .venv/bin/scriptmark eval --key demo/keys/science_quiz.json --golden demo/golden --out docs/evaluation/2026-12-25-synthetic-baseline.md
> ```

---

## Evaluation report (replayed from `demo/recordings/`)

- Scripts: 6, answers: 48
- Mean CER: 0.000 *(seeded transcriptions; see scope note above)*
- Exact agreement: 100.0%
- Within 0.5 mark: 100.0%
- MAE: 0.000
- QWK: 1.000
  - QWK Q1 (`exact`): 1.000
  - QWK Q2 (`choice`): 1.000
  - QWK Q3 (`numeric`): 1.000
  - QWK Q4 (`keywords`): 1.000
  - QWK Q5 (`exact`): 1.000
  - QWK Q6 (`numeric`): 1.000
  - QWK Q7 (`exact`): 1.000
  - QWK Q8 (`rubric`, live `nvidia/nemotron-3.5-super-vl-120b-a12b`): 1.000
- Flagged for review: 6.2% (3/48 answers: `meera/Q7` low reading confidence on `"H20"`, `sana/Q2` multiple choice options `"B or C"`, `ishaan/Q8` partial rubric credit with moderate confidence)
- Replay cost: $0.0000

| Script | Mode | Q | CER | Suggested | Teacher | Flagged |
|---|---|---|---:|---:|---:|---|
| aarav | template | Q1 | 0.00 | 2 | 2 | |
| aarav | template | Q2 | 0.00 | 2 | 2 | |
| aarav | template | Q3 | 0.00 | 3 | 3 | |
| aarav | template | Q4 | 0.00 | 5 | 5 | |
| aarav | template | Q5 | 0.00 | 2 | 2 | |
| aarav | template | Q6 | 0.00 | 3 | 3 | |
| aarav | template | Q7 | 0.00 | 3 | 3 | |
| aarav | template | Q8 | 0.00 | 4 | 4 | |
| meera | template | Q1 | 0.00 | 2 | 2 | |
| meera | template | Q2 | 0.00 | 0 | 0 | |
| meera | template | Q3 | 0.00 | 3 | 3 | |
| meera | template | Q4 | 0.00 | 3 | 3 | |
| meera | template | Q5 | 0.00 | 0 | 0 | |
| meera | template | Q6 | 0.00 | 3 | 3 | |
| meera | template | Q7 | 0.00 | 0 | 0 | yes |
| meera | template | Q8 | 0.00 | 1 | 1 | |
| rohan | template | Q1 | 0.00 | 0 | 0 | |
| rohan | template | Q2 | 0.00 | 2 | 2 | |
| rohan | template | Q3 | 0.00 | 0 | 0 | |
| rohan | template | Q4 | 0.00 | 1 | 1 | |
| rohan | template | Q5 | 0.00 | 0 | 0 | |
| rohan | template | Q6 | 0.00 | 0 | 0 | |
| rohan | template | Q7 | 0.00 | 0 | 0 | |
| rohan | template | Q8 | 0.00 | 0 | 0 | |
| sana | template | Q1 | 0.00 | 2 | 2 | |
| sana | template | Q2 | 0.00 | 0 | 0 | yes |
| sana | template | Q3 | 0.00 | 3 | 3 | |
| sana | template | Q4 | 0.00 | 5 | 5 | |
| sana | template | Q5 | 0.00 | 2 | 2 | |
| sana | template | Q6 | 0.00 | 3 | 3 | |
| sana | template | Q7 | 0.00 | 3 | 3 | |
| sana | template | Q8 | 0.00 | 4 | 4 | |
| kabir | template | Q1 | 0.00 | 2 | 2 | |
| kabir | template | Q2 | 0.00 | 2 | 2 | |
| kabir | template | Q3 | 0.00 | 3 | 3 | |
| kabir | template | Q4 | 0.00 | 5 | 5 | |
| kabir | template | Q5 | 0.00 | 2 | 2 | |
| kabir | template | Q6 | 0.00 | 3 | 3 | |
| kabir | template | Q7 | 0.00 | 3 | 3 | |
| kabir | template | Q8 | 0.00 | 2 | 2 | |
| ishaan | whole_page | Q1 | 0.00 | 2 | 2 | |
| ishaan | whole_page | Q2 | 0.00 | 2 | 2 | |
| ishaan | whole_page | Q3 | 0.00 | 3 | 3 | |
| ishaan | whole_page | Q4 | 0.00 | 4 | 4 | |
| ishaan | whole_page | Q5 | 0.00 | 2 | 2 | |
| ishaan | whole_page | Q6 | 0.00 | 3 | 3 | |
| ishaan | whole_page | Q7 | 0.00 | 3 | 3 | |
| ishaan | whole_page | Q8 | 0.00 | 3 | 3 | yes |
