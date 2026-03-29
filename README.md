# 🧠 Multimodal Stress Analyzer

A hybrid, state-of-the-art stress analysis system that combines **Machine Learning-based Questionnaire Analysis** with **Real-time Facial Micro-Expression Detection** to estimate stress levels accurately. Powered by **FastAPI**, **scikit-learn**, **MediaPipe Face Mesh**, and **OpenCV**.

---

## ✨ Features

The system utilizes a **Hybrid Approach** to evaluate stress, calculating a final score based on a 60/40 weighted fusion of two primary components:

### 1. ML-Driven Baseline Score (60% Weight)
A trained Random Forest model (achieving 93.27% accuracy) analyzes self-reported questionnaire data to establish a baseline stress level. Metrics include:
- Sleep quality
- Frequency of headaches
- Academic/Work performance
- Study/Work load
- Extracurricular activities

### 2. Facial Micro-Expression Analysis (40% Weight)
A 90-second live camera feed processes 478 facial landmarks per frame to extract behavioral indicators of stress:
| Capability | How it works |
|---|---|
| **Eyebrow movement** | Tracks vertical distance between brow landmarks and upper eyelid anchor |
| **Lip tension** | Computes mouth width / height ratio; clenched lips → high tension |
| **Blink rate** | Eye Aspect Ratio (EAR) per frame; counts blink events per minute |
| **Head micro-nods** | Frame-to-frame nose-tip Y delta normalized by head length |
| **Facial symmetry** | Left-cheek vs right-cheek distance to nose tip |

These signals are evaluated via a dynamic heuristic model and mapped to a 1-5 stress scale.

---

## 📁 Project Structure

```text
Multimodal-Stress-Analyzer/
├── hybrid_system/
│   ├── backend/
│   │   ├── main.py              # FastAPI application server
│   │   ├── video_analyzer.py    # OpenCV hybrid analysis logic
│   │   ├── train_model.py       # ML questionnaire model training script
│   │   └── ml_model.joblib      # Pre-trained ML model
│   └── frontend/                # Frontend application (UI)
├── face_mesh_module.py          # MediaPipe FaceLandmarker wrapper & camera stream
├── feature_engineering.py       # Extract 5 facial features from 478 landmarks
├── stress_model.py              # Weighted heuristic stress estimator
├── data_logger.py               # CSV session logger
├── dashbord.py                  # Terminal text dashboard
├── main.py                      # Original OpenCV visual overlay
└── README.md                    # Project documentation
```

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/Multimodal-Stress-Analyzer.git
cd Multimodal-Stress-Analyzer
```

### 2. Create a virtual environment & install dependencies

```bash
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows

pip install fastapi uvicorn mediapipe opencv-python numpy pandas scikit-learn joblib pydantic
```

### 3. Run the Hybrid System Backend

The system is now driven by a FastAPI backend. Start the server:

```bash
cd hybrid_system/backend
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`. You can test the hybrid analysis endpoint `POST /run_hybrid_analysis` using the interactive docs at `http://127.0.0.1:8000/docs`.

---

## 🖥️ OpenCV Live Dashboard (During Analysis)

When the `/run_hybrid_analysis` endpoint is triggered, a 90-second local OpenCV window will open displaying:
- Your live camera feed with 478 face-mesh landmark dots.
- Countdown timer for the reading duration.
- The ML Base Score pre-calculated from the questionnaire.

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **FastAPI** (REST API Backend)
- **scikit-learn & joblib** (ML Model inference)
- **MediaPipe** (Tasks API — `FaceLandmarker`, 478 landmarks)
- **OpenCV** (camera capture + visual overlay)
- **NumPy & Pandas** (Data manipulation and vector math)

---

## 📄 License

MIT — feel free to use, modify, and distribute.
