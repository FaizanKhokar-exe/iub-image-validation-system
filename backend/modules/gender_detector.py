"""
gender_detector.py
──────────────────
OpenCV DNN based gender/age detection — no TensorFlow needed.
Uses pre-trained Caffe models (gender_net, age_net).
DeepFace is tried first but skipped gracefully if TF not installed.
"""

import cv2
import numpy as np
import time
import os

# Model paths — relative to project root
_BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MODEL_DIR = os.path.join(_BASE, 'storage', 'models')

GENDER_LABELS = ['Male', 'Female']
AGE_MIDPOINTS = [1, 5, 10, 18, 28, 40, 50, 70]

_gender_net = None
_age_net    = None


def _load_nets():
    global _gender_net, _age_net
    if _gender_net is not None:
        return True
    try:
        gm = os.path.join(MODEL_DIR, 'gender_net.caffemodel')
        gp = os.path.join(MODEL_DIR, 'gender_deploy.prototxt')
        am = os.path.join(MODEL_DIR, 'age_net.caffemodel')
        ap = os.path.join(MODEL_DIR, 'age_deploy.prototxt')

        print(f'[Gender] Loading models from: {MODEL_DIR}')
        for f in [gm, gp, am, ap]:
            size = os.path.getsize(f) if os.path.exists(f) else 0
            print(f'[Gender]   {os.path.basename(f)}: {size} bytes')

        if not all(os.path.exists(f) and os.path.getsize(f) > 1000
                   for f in [gm, gp, am, ap]):
            print('[Gender] Model files missing or too small')
            return False

        _gender_net = cv2.dnn.readNet(gm, gp)
        _age_net    = cv2.dnn.readNet(am, ap)
        print('[Gender] OpenCV DNN models loaded successfully')
        return True
    except Exception as e:
        print(f'[Gender] Failed to load models: {e}')
        return False


def _get_face_crop(image: np.ndarray) -> np.ndarray:
    """Get face region for classification."""
    h, w = image.shape[:2]
    try:
        import mediapipe as mp
        fd  = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.4)
        res = fd.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        fd.close()
        if res.detections:
            bb  = res.detections[0].location_data.relative_bounding_box
            pad = 0.20
            x1  = max(0, int((bb.xmin - pad * bb.width) * w))
            y1  = max(0, int((bb.ymin - pad * bb.height) * h))
            x2  = min(w, int((bb.xmin + bb.width  * (1 + pad)) * w))
            y2  = min(h, int((bb.ymin + bb.height * (1 + pad)) * h))
            if x2 > x1 and y2 > y1:
                return image[y1:y2, x1:x2]
    except Exception as e:
        print(f'[Gender] Face crop error: {e}')

    # Fallback: center crop
    cx, cy = w // 2, h // 2
    half   = min(cx, cy, 180)
    return image[max(0, cy-half):cy+half, max(0,cx-half):cx+half]


def detect(image: np.ndarray) -> dict:
    t0 = time.time()

    # ── Try OpenCV DNN first (no TF needed) ───────────────────────────────────
    if _load_nets():
        try:
            face = _get_face_crop(image)
            if face.size == 0:
                raise ValueError('Empty face crop')

            blob = cv2.dnn.blobFromImage(
                face, 1.0, (227, 227),
                (78.4263377603, 87.7689143744, 114.895847746),
                swapRB=False
            )

            # Gender
            _gender_net.setInput(blob)
            g_preds    = _gender_net.forward()
            g_idx      = int(g_preds[0].argmax())
            g_conf     = float(g_preds[0][g_idx])
            gender     = GENDER_LABELS[g_idx]

            # Age
            _age_net.setInput(blob)
            a_preds    = _age_net.forward()
            a_idx      = int(a_preds[0].argmax())
            age        = AGE_MIDPOINTS[a_idx]

            print(f'[Gender] OpenCV DNN → {gender} ({g_conf:.1%}), age≈{age}')

            return {
                'gender':            gender,
                'gender_confidence': round(g_conf, 4),
                'age':               age,
                'dominant_emotion':  None,
                'success':           True,
                'method':            'opencv_dnn',
                'duration_ms':       (time.time() - t0) * 1000,
            }

        except Exception as e:
            print(f'[Gender] OpenCV DNN inference error: {e}')

    # ── Try DeepFace as fallback ──────────────────────────────────────────────
    try:
        from deepface import DeepFace
        rgb    = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = DeepFace.analyze(
            img_path=rgb,
            actions=['gender', 'age', 'emotion'],
            enforce_detection=False,
            silent=True,
            detector_backend='opencv',
        )
        if isinstance(result, list):
            result = result[0]

        gender     = 'Unknown'
        confidence = 0.0
        raw        = result.get('gender', {})

        if isinstance(raw, dict) and raw:
            normalized = {('Male' if k.lower() in ('man','male') else 'Female'): float(v)
                          for k, v in raw.items()}
            gender     = max(normalized, key=normalized.get)
            confidence = normalized[gender] / 100.0
        elif isinstance(raw, str) and raw:
            gender     = 'Male' if raw.lower() in ('man','male') else 'Female'
            confidence = 0.82

        if gender == 'Unknown':
            dg = result.get('dominant_gender', '')
            if dg:
                gender     = 'Male' if dg.lower() in ('man','male') else 'Female'
                confidence = 0.75

        age     = result.get('age')
        emotion = result.get('dominant_emotion')

        print(f'[Gender] DeepFace → {gender} ({confidence:.1%}), age={age}')
        return {
            'gender':            gender,
            'gender_confidence': round(confidence, 4),
            'age':               age,
            'dominant_emotion':  emotion,
            'success':           True,
            'method':            'deepface',
            'duration_ms':       (time.time() - t0) * 1000,
        }

    except Exception as e:
        print(f'[Gender] DeepFace also failed: {e}')

    # ── Both failed ───────────────────────────────────────────────────────────
    return {
        'gender':            'Unknown',
        'gender_confidence': 0.0,
        'age':               None,
        'dominant_emotion':  None,
        'success':           False,
        'error':             'All gender detection methods failed',
        'duration_ms':       (time.time() - t0) * 1000,
    }
