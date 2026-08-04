# DeepReveal — Explainable AI Framework for Deepfake Detection

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.116-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![ViT](https://img.shields.io/badge/ViT--B%2F16-Vision%20Transformer-512BD4)

**DeepReveal** is a full-stack explainable AI system for detecting manipulated (deepfake) images. It employs a **dual-stream Vision Transformer (ViT-B/16)** architecture that jointly analyzes **RGB spatial features** and **Fast Fourier Transform (FFT) frequency-domain artifacts**, fused through a shared classifier. For flagged manipulations, **Grad-CAM** heatmaps reveal the regions that drove the model's decision—delivering both accuracy and interpretability.

---

## Architecture & Tech Stack

| Layer | Technologies |
|-------|-------------|
| **ML / Inference** | Python · PyTorch · ViT-B/16 · Fast Fourier Transform · Grad-CAM |
| **Backend API** | FastAPI · Uvicorn · Firebase Admin (auth) |
| **Frontend** | React · Tailwind CSS · Firebase Auth · React Dropzone |

**Inference pipeline:** Image upload → RGB + FFT preprocessing → dual ViT encoders → classifier → Grad-CAM overlay (fake detections only) → JSON response with prediction, confidence scores, and heatmap.

---

## Key Features

- **Multi-stream detection** — Parallel RGB and FFT ViT encoders capture spatial and frequency-domain manipulation cues.
- **Visual heatmap overlays** — Grad-CAM explainability highlights suspicious regions on fake classifications.
- **Full-stack web UI** — Authenticated React frontend with drag-and-drop upload, confidence visualization, and dark mode.

---

## Model Weights & Local Setup Note

> **Note on Model Weights & Infrastructure:** Due to repository file size limits and serverless cloud memory constraints (the ViT model weight is ~700MB), model artifacts are excluded via `.gitignore`. The complete system is designed for local execution with PyTorch/CUDA support.

**Required local artifacts (not in repo):**

| File | Location |
|------|----------|
| `deepfake_vit_stage2.pth` | `backend/` |
| `firebase-service-account.json` | `backend/` |

---

## Local Installation & Setup

### Prerequisites

- Python 3.10+
- Node.js 18+
- CUDA-capable GPU (recommended for faster inference)
- Firebase project with Authentication enabled

### 1. Clone the repository

```bash
git clone https://github.com/ANULALSN/DeepReveal-Vit-2.git
cd DeepReveal-Vit-2
```

### 2. Backend (FastAPI)

```bash
cd backend
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Place `deepfake_vit_stage2.pth` and `firebase-service-account.json` in the `backend/` directory, then start the API:

```bash
python main.py
```

The server runs at **http://127.0.0.1:8000**.

### 3. Frontend (React)

In a separate terminal:

```bash
cd frontend
npm install
npm start
```

The app opens at **http://localhost:3000**.

### 4. Usage

1. Sign up or log in via the Firebase-authenticated UI.
2. Navigate to **Try DeepReveal Now** and upload a JPEG or PNG image.
3. Review the **REAL / FAKE** prediction, confidence scores, and Grad-CAM heatmap (for fake results).

---

## Project Structure

```
DeepReveal_v5/
├── backend/
│   ├── main.py              # FastAPI app, ViT model, Grad-CAM inference
│   ├── requirements.txt     # Python dependencies
│   └── .gitignore
├── frontend/
│   ├── src/App.js           # React UI (auth, upload, results)
│   ├── package.json
│   └── .gitignore
└── README.md
```

---

## License

DeepReveal Project © 2026. See [GitHub](https://github.com/ANULALSN/DeepReveal-Final-Project) for source and contributions.
