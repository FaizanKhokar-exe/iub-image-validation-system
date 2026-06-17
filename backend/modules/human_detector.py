"""
human_detector.py
─────────────────
Detects whether the image contains a human — including cases where
the face is fully or partially covered (niqab, burka, surgical mask,
sunglasses). Pakistani university staff may wear these, so face-only
detection is NOT enough; we add eye and body detection as additional
signals before rejecting an image.

Detection order (first success wins):
1. YOLOv8n person detection (works regardless of face visibility —
   detects body/clothing shape, so niqab/burka/mask wearers ARE
   detected here since YOLO looks at the whole person, not the face)
2. MediaPipe Face Detection (works for uncovered faces)
3. Eye-pair detection via OpenCV Haar cascade (works when only eyes
   are visible — niqab, burka, full mask with eye slit)
4. MediaPipe Pose (detects body/shoulder landmarks even with face
   fully covered)
"""

import cv2
import numpy as np
import time
from typing import Optional

_yolo_model: Optional[object] = None
_mp_face = None
_mp_pose = None
_eye_cascade = None


def _patch_torch_load():
    try:
        import torch
        import functools
        if getattr(_patch_torch_load, "_done", False):
            return
        _patch_torch_load._done = True
        _original_load = torch.load

        @functools.wraps(_original_load)
        def _patched_load(*args, **kwargs):
            if "weights_only" not in kwargs:
                kwargs["weights_only"] = False
            return _original_load(*args, **kwargs)

        torch.load = _patched_load
    except Exception:
        pass


def _load_yolo():
    global _yolo_model
    if _yolo_model is None:
        try:
            _patch_torch_load()
            from ultralytics import YOLO
            _yolo_model = YOLO("yolov8n.pt")
            print("[HumanDetector] YOLOv8 loaded successfully")
        except Exception as e:
            _yolo_model = False
            print(f"[HumanDetector] YOLOv8 load failed: {e}")
    return _yolo_model if _yolo_model else None


def _load_mediapipe_face():
    global _mp_face
    if _mp_face is None:
        try:
            import mediapipe as mp
            _mp_face = mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.4
            )
        except Exception as e:
            print(f"[HumanDetector] MediaPipe face load failed: {e}")
            _mp_face = False
    return _mp_face if _mp_face else None


def _load_mediapipe_pose():
    global _mp_pose
    if _mp_pose is None:
        try:
            import mediapipe as mp
            _mp_pose = mp.solutions.pose.Pose(
                static_image_mode=True,
                model_complexity=1,
                min_detection_confidence=0.4,
            )
        except Exception as e:
            print(f"[HumanDetector] MediaPipe pose load failed: {e}")
            _mp_pose = False
    return _mp_pose if _mp_pose else None


def _load_eye_cascade():
    """Haar cascade for eye-pair detection — works through niqab eye slits."""
    global _eye_cascade
    if _eye_cascade is None:
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
            _eye_cascade = cv2.CascadeClassifier(cascade_path)
            if _eye_cascade.empty():
                _eye_cascade = False
            else:
                print("[HumanDetector] Eye cascade loaded successfully")
        except Exception as e:
            print(f"[HumanDetector] Eye cascade load failed: {e}")
            _eye_cascade = False
    return _eye_cascade if _eye_cascade is not False else None


def _detect_eyes(gray_image: np.ndarray) -> list:
    """Detect eye pairs — works even when rest of face is covered."""
    cascade = _load_eye_cascade()
    if cascade is None:
        return []
    eyes = cascade.detectMultiScale(
        gray_image, scaleFactor=1.05, minNeighbors=4, minSize=(15, 15)
    )
    return list(eyes)


def detect(image: np.ndarray) -> dict:
    """
    Returns
    -------
    {
        "is_human"   : bool,
        "confidence" : float (0-1),
        "method"     : str,   # which detector confirmed human presence
        "boxes"      : list[dict],
        "duration_ms": float
    }
    """
    t0   = time.time()
    rgb  = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # ── 1. YOLOv8 person detection ────────────────────────────────────────────
    # This is the MOST RELIABLE method for covered faces — YOLO detects the
    # overall human body/clothing shape, not facial features, so it correctly
    # identifies people wearing niqab, burka, abaya, or masks.
    model = _load_yolo()
    if model:
        try:
            results  = model(rgb, verbose=False, classes=[0])
            boxes    = []
            max_conf = 0.0
            for r in results:
                for box in r.boxes:
                    conf = float(box.conf[0])
                    if conf > max_conf:
                        max_conf = conf
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": conf})
            if boxes:
                return {"is_human": True, "confidence": max_conf,
                        "method": "yolov8_person", "boxes": boxes,
                        "duration_ms": (time.time() - t0) * 1000}
        except Exception as e:
            print(f"[HumanDetector] YOLO inference error: {e}")

    # ── 2. MediaPipe Face Detection (uncovered face) ──────────────────────────
    face_det = _load_mediapipe_face()
    if face_det:
        try:
            res = face_det.process(rgb)
            if res.detections:
                best = max(res.detections, key=lambda d: d.score[0])
                conf = float(best.score[0])
                return {"is_human": True, "confidence": conf,
                        "method": "mediapipe_face", "boxes": [],
                        "duration_ms": (time.time() - t0) * 1000}
        except Exception as e:
            print(f"[HumanDetector] MediaPipe face error: {e}")

    # ── 3. Eye-pair detection (niqab / burka / mask with eyes visible) ────────
    try:
        eyes = _detect_eyes(gray)
        if len(eyes) >= 1:
            # Even a single eye region is a strong human signal when combined
            # with the fact that nothing else (YOLO, face) found a match —
            # this covers niqab/burka cases where only eyes are visible.
            conf = min(0.85, 0.55 + 0.15 * len(eyes))
            print(f"[HumanDetector] Detected {len(eyes)} eye region(s) — covered face assumed")
            return {"is_human": True, "confidence": conf,
                    "method": "eye_detection", "boxes": [],
                    "duration_ms": (time.time() - t0) * 1000}
    except Exception as e:
        print(f"[HumanDetector] Eye detection error: {e}")

    # ── 4. MediaPipe Pose (body shape, fully covered face) ────────────────────
    pose_model = _load_mediapipe_pose()
    if pose_model:
        try:
            res = pose_model.process(rgb)
            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                # Check shoulders/nose visibility as proxy confidence
                vis_scores = [lm[11].visibility, lm[12].visibility, lm[0].visibility]
                avg_vis = sum(vis_scores) / len(vis_scores)
                if avg_vis > 0.3:
                    print("[HumanDetector] Detected via body pose (face fully covered)")
                    return {"is_human": True, "confidence": round(avg_vis, 2),
                            "method": "pose_body", "boxes": [],
                            "duration_ms": (time.time() - t0) * 1000}
        except Exception as e:
            print(f"[HumanDetector] Pose detection error: {e}")

    # ── All methods failed — reject ────────────────────────────────────────────
    return {"is_human": False, "confidence": 0.0, "method": "none",
            "boxes": [], "duration_ms": (time.time() - t0) * 1000,
            "error": "No human, face, eyes, or body pose detected"}
