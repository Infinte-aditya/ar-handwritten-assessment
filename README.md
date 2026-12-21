# AR-Assisted Assessment of Handwritten Examination Scripts Using Multimodal Vision Models

## Project Summary

A cutting-edge Augmented Reality (AR) system for automated assessment of handwritten examination scripts. This project combines computer vision, natural language processing, and AR overlays to help educators evaluate student handwriting in real-time.

## Key Features

1. **Camera-based Capture**: Capture handwritten exam scripts using device cameras
2. **Multimodal Vision Processing**: Extract text, handwriting, and content from images
3. **AR Overlay System**: Visualize assessment criteria and feedback in real-world view
4. **Automated Grading**: Compare handwriting against answer keys using vision models
5. **Analytics Dashboard**: Track student performance and common errors

## Tech Stack

- **Frontend**: React, Three.js, WebXR API
- **Backend**: Node.js, Python (for vision models)
- **Vision Models**: Ollama (Gemma 3 12B), OpenRouter models
- **AR**: WebXR, Three.js
- **Database**: SQLite/PostgreSQL

## Getting Started

```bash
# Clone repository
git clone https://github.com/Infinte-aditya/ar-handwritten-assessment.git

# Install dependencies
npm install

# Start development server
npm run dev
```

## Project Structure

```
src/
├── components/       # React components
├── vision/           # Vision model integration
├── ar/               # AR overlay components
├── api/              # Backend API endpoints
└── utils/            # Utility functions
```

## Links

- [GitHub Repository](https://github.com/Infinte-aditya/ar-handwritten-assessment)
- [Hackathon](https://kepler.aichargelabs.com/hackathon/)
- [Demo Video](https://youtu.be/WMrZNBXbtPs)
