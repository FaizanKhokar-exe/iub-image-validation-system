# IUB Image Validator
### Staff Photo Validation System — The Islamia University of Bahawalpur

---

## What It Does

Validates and auto-corrects staff photos to IUB passport standards:

| Input | System Action |
|---|---|
| ✅ Face + chest (correct) | Accepted — background replaced with IUB blue |
| ✂️ Full body / too much | Cropped to face + chest |
| 🔧 Head only | Chest area generated and extended |
| ❌ No human / no face | Rejected with reason |

All processing is **100% local** — no API keys, no internet after model download.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend API | FastAPI |
| Human Detection | YOLOv8n (ultralytics) + MediaPipe fallback |
| Gender / Age / Emotion | DeepFace (local) |
| Pose / Threshold | MediaPipe Pose |
| Image Correction | OpenCV + Pillow |
| Background Removal | rembg (u2net model) |
| Database | SQLite via SQLAlchemy |
| Frontend | HTML / CSS / Vanilla JS |

---

## Setup

### 1. Install Python 3.10+

```bash
python --version   # should be 3.10 or newer
```

### 2. Create virtual environment (recommended)

```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Linux/Mac:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ First install downloads ~1.5GB of AI models. Subsequent runs are fast.

### 4. Run

```bash
python run.py
```

### 5. Open browser

- **Upload page:**  http://localhost:8000
- **Dashboard:**    http://localhost:8000/dashboard
- **API docs:**     http://localhost:8000/docs

---

## Project Structure

```
iub-image-validator/
├── backend/
│   ├── api.py                   ← FastAPI app + pipeline orchestrator
│   ├── modules/
│   │   ├── human_detector.py    ← YOLOv8 + MediaPipe human detection
│   │   ├── gender_detector.py   ← DeepFace gender/age/emotion
│   │   ├── threshold_checker.py ← MediaPipe pose analysis
│   │   ├── image_corrector.py   ← Crop / extend logic
│   │   ├── bg_processor.py      ← rembg + IUB blue background
│   │   └── face_features.py     ← Facial landmark extraction
│   ├── database/
│   │   ├── models.py            ← SQLAlchemy ORM models
│   │   └── db_handler.py        ← All DB operations
│   └── utils/
│       └── image_utils.py       ← Shared image helpers
├── frontend/
│   ├── index.html               ← Upload + validation UI
│   └── dashboard.html           ← Records + audit trail
├── storage/
│   ├── uploads/                 ← Original uploaded images
│   └── processed/               ← Final processed images
├── database/
│   └── iub_validator.db         ← SQLite database (auto-created)
├── requirements.txt
└── run.py                       ← Entry point
```

---

## Architecture Principles

- **High Cohesion** — each module does exactly one thing
- **Loose Coupling** — modules communicate only through dict interfaces
- **Modularity** — swap any module (e.g. replace OpenCV inpainting with SD) without touching others
- **Full Audit Trail** — every processing step logged with timing, confidence, result

---

## Upgrading for Production

| Change | What to do |
|---|---|
| Add GPU inpainting | Uncomment `_extend_with_sd()` in `image_corrector.py` |
| Switch to PostgreSQL | Change `DATABASE_URL` in `db_handler.py` |
| Scale to 200+ concurrent | Increase `workers` in `run.py`, deploy with gunicorn |
| Integrate into university site | Connect `/api/validate` endpoint from existing platform |

---

## Background Color

IUB Blue `#003865` is set in `bg_processor.py` as:
```python
IUB_BLUE_RGB = (0, 56, 101)
```
Change this one line to update the background color across the entire system.

---

*Built for The Islamia University of Bahawalpur — Staff Portal Image Validation System*
