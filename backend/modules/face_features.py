"""
face_features.py
────────────────
Extracts and structures facial features for database storage:
  - Face embedding (for uniqueness / duplicate detection)
  - Geometric measurements (eye distance, face W/H)
  - MediaPipe face mesh landmarks (468 points → stored as JSON)

All local, no API.
"""

import cv2
import numpy as np
import time
import json

_face_mesh = None


def _get_mesh():
    global _face_mesh
    if _face_mesh is None:
        import mediapipe as mp
        _face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )
    return _face_mesh


def extract(image: np.ndarray) -> dict:
    """
    Returns
    -------
    {
        "face_embedding" : list[float]  (128-dim via DeepFace, or [] on failure)
        "eye_distance"   : float | None
        "face_width"     : float | None  (normalized 0-1)
        "face_height"    : float | None
        "landmarks"      : dict          (key points only, not all 468)
        "success"        : bool
        "duration_ms"    : float
    }
    """
    t0  = time.time()
    h, w = image.shape[:2]
    rgb  = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    result = {
        "face_embedding": [],
        "eye_distance":   None,
        "face_width":     None,
        "face_height":    None,
        "landmarks":      {},
        "success":        False,
        "duration_ms":    0,
    }

    # ── Face Mesh landmarks ────────────────────────────────────────────────────
    try:
        mesh_res = _get_mesh().process(rgb)
        if mesh_res.multi_face_landmarks:
            lm = mesh_res.multi_face_landmarks[0].landmark

            # Key landmark indices (MediaPipe Face Mesh)
            LEFT_EYE_INNER  = 133
            RIGHT_EYE_INNER = 362
            NOSE_TIP        = 4
            CHIN            = 152
            LEFT_CHEEK      = 234
            RIGHT_CHEEK     = 454

            def pt(idx):
                p = lm[idx]
                return {"x": round(p.x, 4), "y": round(p.y, 4), "z": round(p.z, 4)}

            key_lm = {
                "left_eye_inner":  pt(LEFT_EYE_INNER),
                "right_eye_inner": pt(RIGHT_EYE_INNER),
                "nose_tip":        pt(NOSE_TIP),
                "chin":            pt(CHIN),
                "left_cheek":      pt(LEFT_CHEEK),
                "right_cheek":     pt(RIGHT_CHEEK),
            }
            result["landmarks"] = key_lm

            # Eye distance (normalized)
            lex, ley = lm[LEFT_EYE_INNER].x, lm[LEFT_EYE_INNER].y
            rex, rey = lm[RIGHT_EYE_INNER].x, lm[RIGHT_EYE_INNER].y
            result["eye_distance"] = round(
                ((lex - rex) ** 2 + (ley - rey) ** 2) ** 0.5, 4
            )

            # Face width & height (cheek to cheek, eye to chin)
            lcx, rcy = lm[LEFT_CHEEK].x, lm[RIGHT_CHEEK].x
            result["face_width"]  = round(abs(lcx - rcy), 4)
            result["face_height"] = round(abs(lm[CHIN].y - lm[NOSE_TIP].y) * 2.2, 4)
            result["success"] = True

    except Exception as e:
        result["landmarks"] = {}

    # ── Face Embedding via DeepFace ────────────────────────────────────────────
    try:
        from deepface import DeepFace
        emb_result = DeepFace.represent(
            img_path=rgb,
            model_name="Facenet",
            enforce_detection=False,
        )
        if emb_result:
            result["face_embedding"] = emb_result[0]["embedding"]
            result["success"] = True
    except Exception:
        result["face_embedding"] = []

    result["duration_ms"] = (time.time() - t0) * 1000
    return result
