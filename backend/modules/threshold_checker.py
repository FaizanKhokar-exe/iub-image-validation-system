"""
threshold_checker.py
────────────────────
Checks whether an image meets passport threshold:
  - Face + chest/shoulders = PASS
  - Head only              = extend_needed
  - Full body / waist down = crop_needed
  - No face                = try eye-only detection (niqab/abaya/mask support)
  - No face AND no eyes    = rejected

Uses face-to-image ratio as primary signal.

NIQAB/ABAYA/MASK SUPPORT:
  If MediaPipe face detection fails (no face found), we fall back to
  eye-region detection using MediaPipe Face Mesh iris landmarks.
  Eyes are visible even when the rest of the face is covered.
  If eyes are detected, the photo is accepted as a valid identity photo.
"""

import cv2
import numpy as np
import time

_NOSE           = 0
_LEFT_SHOULDER  = 11
_RIGHT_SHOULDER = 12
_LEFT_HIP       = 23
_RIGHT_HIP      = 24
_LEFT_KNEE      = 25
_RIGHT_KNEE     = 26

# MediaPipe Face Mesh eye landmark indices (subset around eye region)
# Left eye contour indices
_LEFT_EYE_INDICES  = [33, 7, 163, 144, 145, 153, 154, 155, 133,
                       173, 157, 158, 159, 160, 161, 246]
# Right eye contour indices
_RIGHT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263,
                       466, 388, 387, 386, 385, 384, 398]

_pose_model     = None
_face_model     = None
_face_mesh      = None


def _get_pose():
    global _pose_model
    if _pose_model is None:
        import mediapipe as mp
        _pose_model = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            min_detection_confidence=0.4,
        )
    return _pose_model


def _get_face():
    global _face_model
    if _face_model is None:
        import mediapipe as mp
        _face_model = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.4
        )
    return _face_model


def _get_face_mesh():
    """Load MediaPipe Face Mesh — used for eye detection when full face is covered."""
    global _face_mesh
    if _face_mesh is None:
        try:
            import mediapipe as mp
            _face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,       # enables iris landmarks
                min_detection_confidence=0.3, # lower threshold for partial faces
                min_tracking_confidence=0.3,
            )
            print("[ThresholdChecker] Face Mesh loaded for eye detection")
        except Exception as e:
            print(f"[ThresholdChecker] Face Mesh load failed: {e}")
            _face_mesh = False
    return _face_mesh if _face_mesh else None


def _detect_eyes_only(image: np.ndarray) -> dict:
    """
    Try to detect eyes using MediaPipe Face Mesh.
    Used as fallback when full face detection fails (niqab, abaya, mask).

    Returns dict with:
      found        : bool
      eye_box      : approximate bounding box of eye region (relative coords)
      confidence   : float
      both_eyes    : bool — True if both eyes detected
    """
    mesh = _get_face_mesh()
    if mesh is None:
        return {"found": False, "eye_box": None, "confidence": 0.0, "both_eyes": False}

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]

    try:
        result = mesh.process(rgb)
        if not result.multi_face_landmarks:
            return {"found": False, "eye_box": None, "confidence": 0.0, "both_eyes": False}

        lm = result.multi_face_landmarks[0].landmark

        # Collect eye landmark positions
        left_eye_pts  = [(lm[i].x, lm[i].y) for i in _LEFT_EYE_INDICES
                         if 0 < lm[i].x < 1 and 0 < lm[i].y < 1]
        right_eye_pts = [(lm[i].x, lm[i].y) for i in _RIGHT_EYE_INDICES
                         if 0 < lm[i].x < 1 and 0 < lm[i].y < 1]

        all_eye_pts = left_eye_pts + right_eye_pts
        if not all_eye_pts:
            return {"found": False, "eye_box": None, "confidence": 0.0, "both_eyes": False}

        # Compute bounding box of eye region
        xs = [p[0] for p in all_eye_pts]
        ys = [p[1] for p in all_eye_pts]
        pad = 0.05  # add a little padding around eyes

        eye_box = {
            "x": max(0.0, min(xs) - pad),
            "y": max(0.0, min(ys) - pad),
            "w": min(1.0, max(xs) - min(xs) + 2 * pad),
            "h": min(1.0, max(ys) - min(ys) + 2 * pad),
        }

        both_eyes = len(left_eye_pts) >= 4 and len(right_eye_pts) >= 4
        confidence = 0.85 if both_eyes else 0.60

        print(f"[ThresholdChecker] Eye detection: left={len(left_eye_pts)} pts, "
              f"right={len(right_eye_pts)} pts, both={both_eyes}")

        return {
            "found":      True,
            "eye_box":    eye_box,
            "confidence": confidence,
            "both_eyes":  both_eyes,
        }

    except Exception as e:
        print(f"[ThresholdChecker] Eye detection error: {e}")
        return {"found": False, "eye_box": None, "confidence": 0.0, "both_eyes": False}


def check(image: np.ndarray) -> dict:
    t0    = time.time()
    h, w  = image.shape[:2]
    rgb   = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # ── 1. Face detection ──────────────────────────────────────────────────────
    face_box = None
    try:
        face_res = _get_face().process(rgb)
        if face_res.detections:
            det  = face_res.detections[0]
            bbox = det.location_data.relative_bounding_box
            face_box = {
                "x": max(0.0, bbox.xmin),
                "y": max(0.0, bbox.ymin),
                "w": bbox.width,
                "h": bbox.height,
            }
    except Exception as e:
        print(f"[ThresholdChecker] Face detection error: {e}")

    # ── 2. If no face found → try eye-only detection (niqab/abaya/mask) ───────
    if face_box is None:
        print("[ThresholdChecker] No face detected — trying eye-only detection (niqab/abaya/mask support)")
        eye_result = _detect_eyes_only(image)

        if eye_result["found"]:
            # Eyes detected — this is a valid identity photo
            # Build a synthetic face_box from eye region for downstream use
            eb = eye_result["eye_box"]
            # Estimate face box: eyes are roughly in the upper-middle of the face
            # Expand upward 40% and downward 60% of eye-region height to approximate face
            eye_h = eb["h"]
            synth_face_box = {
                "x": eb["x"],
                "y": max(0.0, eb["y"] - eye_h * 0.4),
                "w": eb["w"],
                "h": eye_h * 2.0,   # rough face height estimate
            }
            coverage_note = "both eyes" if eye_result["both_eyes"] else "one eye"
            print(f"[ThresholdChecker] Eye-only accepted ({coverage_note}) — niqab/abaya/mask photo")

            return _result(
                "pass",
                "none",
                f"Identity verified via eye detection ({coverage_note} visible). "
                f"Face covering (niqab/abaya/mask) accommodated.",
                synth_face_box,
                {},
                None,
                t0,
                eye_detected=True,
                eye_confidence=eye_result["confidence"],
                both_eyes=eye_result["both_eyes"],
            )
        else:
            # Neither face nor eyes detected → genuinely no usable identity
            return _result(
                "no_face",
                "none",
                "No face or eyes detected. Please upload a photo where at least your eyes are visible.",
                None, {}, None, t0
            )

    # ── 3. Normal flow: face was detected ─────────────────────────────────────
    face_h_ratio = face_box["h"]
    face_y_end   = face_box["y"] + face_box["h"]
    space_below  = 1.0 - face_y_end

    # ── 4. Pose landmarks ──────────────────────────────────────────────────────
    landmarks_out    = {}
    shoulder_visible = False
    hip_visible      = False
    knee_visible     = False
    avg_shoulder_y   = 0.5

    try:
        pose_res = _get_pose().process(rgb)
        if pose_res.pose_landmarks:
            lm = pose_res.pose_landmarks.landmark

            ls_vis = lm[_LEFT_SHOULDER].visibility
            rs_vis = lm[_RIGHT_SHOULDER].visibility
            lh_vis = lm[_LEFT_HIP].visibility
            rh_vis = lm[_RIGHT_HIP].visibility
            lk_vis = lm[_LEFT_KNEE].visibility
            rk_vis = lm[_RIGHT_KNEE].visibility

            shoulder_visible = (ls_vis > 0.45 or rs_vis > 0.45)
            hip_visible      = (lh_vis > 0.45 or rh_vis > 0.45)
            knee_visible     = (lk_vis > 0.40 or rk_vis > 0.40)
            avg_shoulder_y   = (lm[_LEFT_SHOULDER].y + lm[_RIGHT_SHOULDER].y) / 2

            landmarks_out = {
                "nose":           {"x": lm[_NOSE].x,           "y": lm[_NOSE].y},
                "left_shoulder":  {"x": lm[_LEFT_SHOULDER].x,  "y": lm[_LEFT_SHOULDER].y,  "vis": ls_vis},
                "right_shoulder": {"x": lm[_RIGHT_SHOULDER].x, "y": lm[_RIGHT_SHOULDER].y, "vis": rs_vis},
                "left_hip":       {"x": lm[_LEFT_HIP].x,       "y": lm[_LEFT_HIP].y,       "vis": lh_vis},
                "right_hip":      {"x": lm[_RIGHT_HIP].x,      "y": lm[_RIGHT_HIP].y,      "vis": rh_vis},
            }
    except Exception:
        pass

    # ── 5. Decision logic ──────────────────────────────────────────────────────
    def make_crop_box():
        chest_y     = int((avg_shoulder_y + 0.10) * h)
        head_top_px = max(0, int((face_box["y"] - 0.12) * h))
        face_cx     = (face_box["x"] + face_box["w"] / 2) * w
        face_w_px   = face_box["w"] * w
        half_w      = max(int(face_w_px * 1.1), int(w * 0.30))
        x1 = max(0, int(face_cx - half_w))
        x2 = min(w, int(face_cx + half_w))
        y2 = min(h, chest_y)
        return {"x1": x1, "y1": head_top_px, "x2": x2, "y2": y2}

    # CASE A: Knees visible → full body → crop
    if knee_visible:
        return _result("crop_needed", "crop",
                       "Full body detected. Cropping to face + chest.",
                       face_box, landmarks_out, make_crop_box(), t0)

    # CASE B: Hips visible → too much → crop
    if hip_visible:
        return _result("crop_needed", "crop",
                       "Body below chest detected. Cropping to passport size.",
                       face_box, landmarks_out, make_crop_box(), t0)

    # CASE C: Face takes up > 55% of image height → head-only → extend
    if face_h_ratio > 0.55:
        return _result("extend_needed", "extend",
                       f"Head-only photo (face={face_h_ratio:.0%} of image). Generating chest.",
                       face_box, landmarks_out, None, t0)

    # CASE D: Very little space below face and no shoulders → extend
    if space_below < 0.20 and not shoulder_visible:
        return _result("extend_needed", "extend",
                       f"Insufficient space below face ({space_below:.0%}). Generating chest.",
                       face_box, landmarks_out, None, t0)

    # CASE E: Shoulders visible, no hips → PASS
    if shoulder_visible and not hip_visible:
        return _result("pass", "none",
                       "Image meets passport threshold (face + chest).",
                       face_box, landmarks_out, None, t0)

    # CASE F: Enough space below → pass
    if space_below >= 0.30:
        return _result("pass", "none",
                       "Image meets passport threshold.",
                       face_box, landmarks_out, None, t0)

    # CASE G: No shoulders, face at top, little space → extend
    if not shoulder_visible and face_box["y"] < 0.25 and space_below < 0.35:
        return _result("extend_needed", "extend",
                       "Face at top with limited body below. Generating chest.",
                       face_box, landmarks_out, None, t0)

    # CASE H: Default pass
    return _result("pass", "none",
                   "Image meets passport threshold.",
                   face_box, landmarks_out, None, t0)


def _result(status, action, message, face_box, landmarks, crop_box, t0,
            eye_detected=False, eye_confidence=None, both_eyes=None):
    out = {
        "status":      status,
        "action":      action,
        "message":     message,
        "face_box":    face_box,
        "landmarks":   landmarks,
        "crop_box":    crop_box,
        "duration_ms": (time.time() - t0) * 1000,
    }
    if eye_detected:
        out["eye_detected"]    = True
        out["eye_confidence"]  = eye_confidence
        out["both_eyes"]       = both_eyes
    return out
