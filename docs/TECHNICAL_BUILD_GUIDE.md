# Technical Build Guide: Kepler + Ollama Integration

## Project: AR-Assisted Assessment of Handwritten Examination Scripts

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    Kepler Platform (SDLC)                        │
│  Auto-pilot: Discover → Plan → Build → Verify → Deliver         │
└─────────────────────────────────────────────────────────────────┘
                              ↕
              ┌─────────────────────────────────┐
              │  Ollama (local vision model)   │
              │  gemma3:12b — no API costs     │
              │  runs on your machine          │
              └─────────────────────────────────┘
                              ↕
┌─────────────────────────────────────────────────────────────────┐
│                    AR Frontend (Three.js + WebXR)                │
│  • Camera capture via WebRTC                                     │
│  • 3D overlays for correct answers                               │
│  • Real-time feedback indicators                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Build Steps with Kepler + Ollama

### Step 1: Ollama Setup

Install Ollama on your machine and pull the free vision model:

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull Gemma 3 12B vision model (free, runs locally)
ollama pull gemma3:12b

# Verify it's running
ollama list
```

### Step 2: Connect Ollama to Kepler

1. Open Kepler → Settings → Models
2. Pick `ollama` as the provider
3. Choose `gemma3:12b` from pulled models
4. Press "Test connection"
5. Verify the model appears in Kepler's model list

### Step 3: Register for Hackathon & Get Kepler Key

1. Go to: https://kepler.aichargelabs.com/hackathon/
2. Register free entry
3. Verify your email
4. Your Kepler licence key arrives by email
5. Paste key into Kepler → Activate licence

### Step 4: Build Your Project in Kepler

Create a new project pointing Kepler at your local folder:

```
mkdir ar-handwritten-assessment
cd ar-handwritten-assessment
# Point Kepler at this folder
```

Tell Kepler (via Co-pilot mode) what to build:

> "Create an AR app for handwritten exam script assessment with:
> - Camera input using WebRTC/WebXR
> - Handwriting extraction using Ollama gemma3:12b
> - Three.js 3D overlay showing correct answers
> - Teacher dashboard for viewing class results
> - Student view showing graded paper in AR"

Kepler will:
1. **Discover** your project folder and structure
2. **Plan** the architecture (steps + risks)
3. **Build** React components + Three.js scenes + API routes
4. **Verify** tests camera permissions & image uploads in real browser
5. **Deliver** pull request with explanation

### Step 5: Iterate with Ollama (Unlimited, Free)

Since Ollama runs locally with no daily limits, use it freely to:
- Test different vision prompts for handwriting recognition
- Compare OCR accuracy across sample images
- Fine-tune AR overlay responses
- Iterate without consuming Kepler's 4 run allowance

---

## Ollama Vision Model Selection

| Model | Size | Best For | Notes |
|-------|------|----------|-------|
| gemma3:12b | ~7GB | Handwriting + general vision | Recommended default |
| gemma3:27b | ~17GB | Complex handwriting | Slower, more accurate |
| qwen3.5:9b | ~6GB | Coding + vision | Good alternative |

Run multiple models side-by-side:
```bash
ollama pull gemma3:27b
ollama pull qwen3.5:9b
```

Switch between them in Kepler Settings → Models → Choose model.

---

## Kepler Run Allowance Management

You get **4 runs** during the hackathon. Use them strategically:

| Run | Purpose | Stage |
|-----|---------|-------|
| 1 | Project scaffolding | Discover → Plan → Build |
| 2 | Core AR overlay | Build → Verify → Deliver |
| 3 | Vision model integration | Build → Verify → Deliver |
| 4 | Final polish & submission | Verify → Deliver |

**Strategy**: Do unlimited experimentation with Ollama locally, then use Kepler runs for verified production builds.

---

## AR + Handwriting Vision Stack

### Camera Capture
- **WebRTC** — Access device camera from browser
- **WebXR** — AR overlay rendering in browser
- **Three.js** — 3D scene management

### Vision Processing
- **Ollama gemma3:12b** — Local handwriting recognition
- **Prompt template**: "Extract handwritten text from this image. Identify each answer and mark correct/incorrect against the provided answer key."

### AR Overlay
- **Three.js** — Floating 3D text over paper regions
- **Color coding** — Green (correct), Red (incorrect), Yellow (uncertain)
- **Annotations** — Teacher comments attached to specific handwriting areas

---

## Winning Strategy for Hackathon

### 1. Use Ollama to Pre-Build Everything
- Develop all logic locally with Ollama (unlimited runs)
- Test prompts, model responses, AR overlay text
- Only use Kepler runs for final verified builds

### 2. Co-pilot Mode
- Review Kepler's plan before any build stage
- Approve each step — keeps you in control
- Learn from each stage for your college project report

### 3. Documentation for College Project
- Kepler auto-generates READMEs and API docs
- Activity feed shows your development process
- PR history = version control evidence for thesis
- Testing screenshots from Verify stage = quality proof

### 4. Submission Requirements (Judging)
- Public GitHub repository ✅ (already created)
- LinkedIn post with project summary
- Instagram reel with project demo
- Short story about what you made

---

## File Structure

```
ar-handwritten-assessment/
├── README.md
├── docs/
│   ├── PROJECT_SUMMARY.md
│   └── TECHNICAL_BUILD_GUIDE.md
├── src/
│   ├── components/      # React UI components
│   ├── vision/          # Ollama integration code
│   ├── ar/              # Three.js AR overlays
│   ├── api/             # Backend routes
│   └── utils/           # Helpers
├── package.json
└── vite.config.js
```

---

## Next Immediate Steps

1. **Install Ollama** → `curl -fsSL https://ollama.com/install.sh | sh`
2. **Pull vision model** → `ollama pull gemma3:12b`
3. **Register Kepler hackathon** → Get your free licence key
4. **Connect Ollama to Kepler** → Settings → Models → ollama/gemma3:12b
5. **First Kepler run** → Build AR camera capture + vision integration
6. **Iterate locally** → Use Ollama unlimited for refinement
7. **Submit** → GitHub repo + LinkedIn post + Instagram reel
