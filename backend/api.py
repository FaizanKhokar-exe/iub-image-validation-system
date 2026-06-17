"""
api.py
──────
FastAPI application — orchestrates the full pipeline:
  1. Human detection
  2. Gender detection
  3. Threshold check
  4. Image correction (crop / extend)
  5. Background removal + IUB blue bg
  6. Facial feature extraction
  7. Database logging (every step)

Serves static frontend files and exposes REST endpoints.
"""

import os
import sys
import time
import base64

sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from database.db_handler import (
    init_db, get_db,
    create_image_record, update_image_record,
    save_facial_features, add_log,
    get_all_records, get_record_by_id,
    get_logs_for_record, get_facial_features,
    get_stats,
)
from modules import (
    human_detector,
    gender_detector,
    threshold_checker,
    image_corrector,
    bg_processor,
    face_features,
)
from utils.image_utils import save_upload, save_processed, bytes_to_cv2, image_to_base64

# ── App setup ──────────────────────────────────────────────────────────────────

app = FastAPI(
    title="IUB Image Validator",
    description="Passport-threshold image validation system for IUB staff uploads",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
STORAGE_DIR  = os.path.join(os.path.dirname(__file__), "..", "storage")

# Create directories immediately — must exist before StaticFiles mounts them
os.makedirs(os.path.join(STORAGE_DIR, "uploads"),   exist_ok=True)
os.makedirs(os.path.join(STORAGE_DIR, "processed"), exist_ok=True)
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "database"), exist_ok=True)

app.mount("/storage", StaticFiles(directory=STORAGE_DIR), name="storage")
app.mount("/static",  StaticFiles(directory=FRONTEND_DIR), name="static")

@app.on_event("startup")
def startup():
    init_db()


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
def serve_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/dashboard")
def serve_dashboard():
    return FileResponse(os.path.join(FRONTEND_DIR, "dashboard.html"))


@app.post("/api/validate")
async def validate_image(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Main pipeline endpoint.
    Accepts an image upload, runs the full validation + correction pipeline,
    logs every step, and returns the processed result.
    """
    t_start = time.time()

    # ── 1. Save upload ─────────────────────────────────────────────────────────
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(400, "Empty file")

    orig_path, orig_name = save_upload(file_bytes, file.filename)
    record = create_image_record(db, file.filename, orig_path)
    record_id = record.id

    image = bytes_to_cv2(file_bytes)
    if image is None:
        update_image_record(db, record_id, "rejected", rejection_reason="Cannot decode image file")
        add_log(db, record_id, "decode", "fail", "Cannot decode image file")
        return JSONResponse({"status": "rejected", "reason": "Cannot decode image file", "record_id": record_id})

    # ── 2. Human detection ─────────────────────────────────────────────────────
    human_result = human_detector.detect(image)
    add_log(
        db, record_id, "human_detection",
        "pass" if human_result["is_human"] else "fail",
        f"Method: {human_result['method']} | Human: {human_result['is_human']}",
        confidence=human_result.get("confidence"),
        duration_ms=human_result.get("duration_ms"),
    )
    if not human_result["is_human"]:
        update_image_record(db, record_id, "rejected", rejection_reason="No human detected in image")
        return JSONResponse({
            "status": "rejected",
            "reason": "No human detected in image",
            "record_id": record_id,
            "details": human_result,
        })

    # ── 3. Gender detection ────────────────────────────────────────────────────
    gender_result = gender_detector.detect(image)
    add_log(
        db, record_id, "gender_detection",
        "pass" if gender_result["success"] else "skipped",
        f"Gender: {gender_result['gender']} ({gender_result['gender_confidence']*100:.1f}%)",
        confidence=gender_result.get("gender_confidence"),
        duration_ms=gender_result.get("duration_ms"),
    )

    # ── 4. Threshold check ─────────────────────────────────────────────────────
    threshold_result = threshold_checker.check(image)
    eye_note = ""
    if threshold_result.get("eye_detected"):
        both = threshold_result.get("both_eyes", False)
        eye_note = f" | Eye-only detection: {'both eyes' if both else 'one eye'} (niqab/abaya/mask)"
    add_log(
        db, record_id, "threshold_check",
        "pass" if threshold_result["status"] == "pass" else "corrected",
        f"Status: {threshold_result['status']} | Action: {threshold_result['action']} | {threshold_result['message']}{eye_note}",
        duration_ms=threshold_result.get("duration_ms"),
    )

    if threshold_result["status"] == "no_face":
        update_image_record(db, record_id, "rejected", rejection_reason="No face detected")
        return JSONResponse({
            "status": "rejected",
            "reason": "No face detected in image",
            "record_id": record_id,
        })

    # ── 5. Image correction ────────────────────────────────────────────────────
    try:
        correction_result = image_corrector.correct(image, threshold_result, gender_result["gender"])
        corrected_image   = correction_result["corrected_image"]
        add_log(db, record_id, "image_correction", "pass",
                f"Action taken: {correction_result['action_taken']}",
                duration_ms=correction_result.get("duration_ms"))
    except Exception as e:
        print(f"[API] Image correction failed: {e}, using original")
        corrected_image = image.copy()
        add_log(db, record_id, "image_correction", "warning",
                f"Correction failed ({e}), using original image")

    # ── 6. Background removal + IUB blue ──────────────────────────────────────
    bg_result = bg_processor.process(corrected_image)
    final_image = bg_result["result_image"]
    add_log(
        db, record_id, "background_processing",
        "pass" if bg_result["success"] else "warning",
        f"BG removal: {'success' if bg_result['success'] else 'fallback used'}. "
        + (bg_result.get("warning", "") or bg_result.get("error", "")),
        duration_ms=bg_result.get("duration_ms"),
    )

    # ── 7. Save processed image ────────────────────────────────────────────────
    processed_path = save_processed(final_image, prefix=f"rec{record_id}")

    # ── 8. Facial feature extraction ──────────────────────────────────────────
    features_result = face_features.extract(image)
    add_log(
        db, record_id, "feature_extraction",
        "pass" if features_result["success"] else "partial",
        f"Eye dist: {features_result.get('eye_distance')} | "
        f"Face W/H: {features_result.get('face_width')}/{features_result.get('face_height')}",
        duration_ms=features_result.get("duration_ms"),
    )

    save_facial_features(db, record_id, {
        "detected_gender":   gender_result["gender"],
        "gender_confidence": gender_result["gender_confidence"],
        "face_confidence":   human_result.get("confidence"),
        "face_width":        features_result.get("face_width"),
        "face_height":       features_result.get("face_height"),
        "eye_distance":      features_result.get("eye_distance"),
        "dominant_emotion":  gender_result.get("dominant_emotion"),
        "estimated_age":     gender_result.get("age"),
        "face_embedding":    features_result.get("face_embedding", []),
        "landmarks":         features_result.get("landmarks", {}),
        "threshold_status":  threshold_result["status"],
    })

    # ── 9. Finalize record ─────────────────────────────────────────────────────
    final_status = "accepted" if threshold_result["action"] == "none" else "corrected"
    update_image_record(db, record_id, final_status, processed_path=processed_path)

    total_ms = (time.time() - t_start) * 1000
    add_log(db, record_id, "pipeline_complete", "pass",
            f"Total processing time: {total_ms:.0f}ms | Final status: {final_status}")

    # ── 10. Return result ──────────────────────────────────────────────────────
    processed_b64 = image_to_base64(processed_path)
    original_b64  = base64.b64encode(file_bytes).decode("utf-8")
    ext = os.path.splitext(processed_path)[-1].lstrip(".")

    return JSONResponse({
        "status":           final_status,
        "record_id":        record_id,
        "gender":           gender_result["gender"],
        "gender_confidence": f"{gender_result['gender_confidence']*100:.1f}%",
        "threshold_status": threshold_result["status"],
        "action_taken":     correction_result["action_taken"],
        "estimated_age":    gender_result.get("age"),
        "dominant_emotion": gender_result.get("dominant_emotion"),
        "eye_detected":     threshold_result.get("eye_detected", False),
        "both_eyes":        threshold_result.get("both_eyes", None),
        "original_image":   f"data:image/jpeg;base64,{original_b64}",
        "processed_image":  f"data:image/{ext};base64,{processed_b64}",
        "processing_time_ms": round(total_ms),
        "human_confidence": f"{human_result.get('confidence', 0)*100:.1f}%",
    })


# ── Colab URL Config ──────────────────────────────────────────────────────────

@app.post("/api/set-colab-url")
async def set_colab_url(payload: dict):
    url = payload.get("url", "").strip()
    if not url:
        raise HTTPException(400, "URL is required")
    from modules.image_corrector import set_colab_url
    set_colab_url(url)
    return {"status": "ok", "message": f"Colab URL set to: {url}"}

@app.get("/api/colab-status")
async def colab_status():
    from modules import image_corrector
    url = image_corrector.COLAB_URL
    if not url:
        return {"connected": False, "message": "No Colab URL set"}
    try:
        import requests
        r = requests.get(f"{url}/health", timeout=8)
        if r.status_code == 200:
            return {"connected": True, "url": url, "gpu": r.json().get("gpu")}
    except:
        pass
    return {"connected": False, "url": url, "message": "Cannot reach Colab server"}


# ── Dashboard API ──────────────────────────────────────────────────────────────────

@app.get("/api/records")
def list_records(db: Session = Depends(get_db)):
    records = get_all_records(db)
    result  = []
    for r in records:
        ff = get_facial_features(db, r.id)
        result.append({
            "id":               r.id,
            "filename":         r.original_filename,
            "status":           r.status,
            "timestamp":        r.upload_timestamp.isoformat() if r.upload_timestamp else None,
            "gender":           ff.detected_gender if ff else None,
            "age":              ff.estimated_age   if ff else None,
            "emotion":          ff.dominant_emotion if ff else None,
            "threshold_status": ff.threshold_status if ff else None,
            "processed_path":   r.processed_image_path,
        })
    return JSONResponse(result)


@app.get("/api/records/{record_id}")
def get_record(record_id: int, db: Session = Depends(get_db)):
    record = get_record_by_id(db, record_id)
    if not record:
        raise HTTPException(404, "Record not found")

    logs = get_logs_for_record(db, record_id)
    ff   = get_facial_features(db, record_id)

    original_b64  = None
    processed_b64 = None

    if record.original_image_path and os.path.exists(record.original_image_path):
        original_b64 = image_to_base64(record.original_image_path)

    if record.processed_image_path and os.path.exists(record.processed_image_path):
        processed_b64 = image_to_base64(record.processed_image_path)

    return JSONResponse({
        "record": {
            "id":               record.id,
            "filename":         record.original_filename,
            "status":           record.status,
            "timestamp":        record.upload_timestamp.isoformat(),
            "rejection_reason": record.rejection_reason,
            "original_image":   f"data:image/jpeg;base64,{original_b64}" if original_b64 else None,
            "processed_image":  f"data:image/png;base64,{processed_b64}"  if processed_b64 else None,
        },
        "facial_features": {
            "gender":           ff.detected_gender      if ff else None,
            "gender_confidence":ff.gender_confidence    if ff else None,
            "age":              ff.estimated_age        if ff else None,
            "emotion":          ff.dominant_emotion     if ff else None,
            "eye_distance":     ff.eye_distance         if ff else None,
            "face_width":       ff.face_width           if ff else None,
            "face_height":      ff.face_height          if ff else None,
            "threshold_status": ff.threshold_status     if ff else None,
        } if ff else None,
        "audit_trail": [
            {
                "step":        l.step,
                "result":      l.result,
                "message":     l.message,
                "confidence":  l.confidence,
                "duration_ms": l.duration_ms,
                "timestamp":   l.timestamp.isoformat(),
            }
            for l in logs
        ],
    })


@app.get("/api/stats")
def stats(db: Session = Depends(get_db)):
    return JSONResponse(get_stats(db))
