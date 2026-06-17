"""
image_corrector.py
──────────────────
crop   → tight passport crop
extend → Tries in order:
         1. Colab SDXL API (photorealistic, GPU)
         2. LaMa inpainting (local CPU fallback)
         3. Solid color fallback (last resort)

Set COLAB_URL in config.py or environment variable COLAB_INPAINT_URL
"""

import cv2
import numpy as np
import time
import os
import base64
import io

# ── Load Colab URL from config ────────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
try:
    from config import COLAB_INPAINT_URL as _COLAB_URL
    COLAB_URL = _COLAB_URL.strip().rstrip("/")
except Exception:
    COLAB_URL = os.environ.get("COLAB_INPAINT_URL", "").strip().rstrip("/")

_lama_model = None


def set_colab_url(url: str):
    """Call this to update the Colab URL at runtime."""
    global COLAB_URL
    COLAB_URL = url.strip().rstrip("/")
    print(f"[Corrector] Colab URL set to: {COLAB_URL}")


def _get_lama():
    global _lama_model
    if _lama_model is None:
        try:
            from simple_lama_inpainting import SimpleLama
            _lama_model = SimpleLama()
            print("[Corrector] LaMa model loaded")
        except Exception as e:
            print(f"[Corrector] LaMa not available: {e}")
            _lama_model = False
    return _lama_model if _lama_model else None


def correct(image: np.ndarray, checker_result: dict, gender: str = "Unknown") -> dict:
    t0     = time.time()
    action = checker_result.get("action", "none")

    if action == "none":
        return {"corrected_image": image.copy(), "action_taken": "none",
                "duration_ms": (time.time() - t0) * 1000}
    if action == "crop":
        return {"corrected_image": _crop(image, checker_result),
                "action_taken": "cropped",
                "duration_ms": (time.time() - t0) * 1000}
    if action == "extend":
        return {"corrected_image": _extend(image, checker_result, gender),
                "action_taken": "extended",
                "duration_ms": (time.time() - t0) * 1000}

    return {"corrected_image": image.copy(), "action_taken": "unknown",
            "duration_ms": (time.time() - t0) * 1000}


def _crop(image: np.ndarray, checker_result: dict) -> np.ndarray:
    h, w = image.shape[:2]
    fb   = checker_result.get("face_box")
    cb   = checker_result.get("crop_box")

    if cb:
        x1, y1 = max(0, cb["x1"]), max(0, cb["y1"])
        x2, y2 = min(w, cb["x2"]), min(h, cb["y2"])
        if x2 > x1 and y2 > y1:
            return image[y1:y2, x1:x2].copy()

    if not fb:
        return image.copy()

    fx  = int(fb["x"] * w)
    fy  = int(fb["y"] * h)
    fw  = int(fb["w"] * w)
    fh  = int(fb["h"] * h)

    y1 = max(0, fy - int(fh * 0.40))
    y2 = min(h, fy + fh + int(fh * 0.80))
    face_cx = fx + fw // 2
    half_w  = max(int(fw * 1.10), fw)
    x1 = max(0, face_cx - half_w)
    x2 = min(w, face_cx + half_w)
    return image[y1:y2, x1:x2].copy()


def _extend(image: np.ndarray, checker_result: dict, gender: str) -> np.ndarray:
    h, w    = image.shape[:2]
    fb      = checker_result.get("face_box")

    if fb:
        fx  = max(0, int(fb["x"] * w))
        fy  = max(0, int(fb["y"] * h))
        fw  = min(w - fx, int(fb["w"] * w))
        fh  = min(h - fy, int(fb["h"] * h))
    else:
        fw  = w // 2
        fh  = int(h * 0.60)
        fx  = (w - fw) // 2
        fy  = int(h * 0.05)

    face_cx     = fx + fw // 2
    face_bottom = fy + fh
    ext         = int(fh * 0.90)
    new_h       = h + ext

    # Build canvas with extended area
    canvas        = np.zeros((new_h, w, 3), dtype=np.uint8)
    canvas[:h, :] = image

    # Fill extension with bottom row pixels
    for row in range(h, new_h):
        canvas[row, :] = image[h - 1, :]

    # Build mask — only inpaint the extended area
    # Keep mask boundary sharp — no blur on original image area
    mask        = np.zeros((new_h, w), dtype=np.uint8)
    mask[h:new_h, :] = 255   # only the NEW area, not original pixels

    # ── Try 1: Colab SDXL ─────────────────────────────────────────────────────
    if COLAB_URL:
        result = _colab_inpaint(canvas, mask, gender, w, new_h)
        if result is not None:
            print("[Corrector] Used Colab SDXL inpainting")
            return result

    # ── Try 2: LaMa local ─────────────────────────────────────────────────────
    lama = _get_lama()
    if lama:
        result = _lama_inpaint(lama, canvas, mask, w, new_h)
        if result is not None:
            print("[Corrector] Used LaMa inpainting")
            return result

    # ── Try 3: Solid color fallback ───────────────────────────────────────────
    print("[Corrector] Using solid color fallback")
    return _solid_fallback(image, canvas, h, new_h, w, face_cx, fw, fh,
                           face_bottom, gender)


def _colab_inpaint(canvas, mask, gender, w, new_h):
    """Send to Colab SDXL server for photorealistic inpainting."""
    try:
        import requests
        from PIL import Image as PILImage

        # Check Colab is alive
        health = requests.get(f"{COLAB_URL}/health", timeout=10)
        if health.status_code != 200:
            print("[Corrector] Colab server not responding")
            return None

        print(f"[Corrector] Sending to Colab SDXL ({w}x{new_h})...")

        # Encode image
        pil_img  = PILImage.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        pil_mask = PILImage.fromarray(mask)

        buf_img  = io.BytesIO()
        buf_mask = io.BytesIO()
        pil_img.save(buf_img,  format="PNG")
        pil_mask.save(buf_mask, format="PNG")

        img_b64  = base64.b64encode(buf_img.getvalue()).decode()
        mask_b64 = base64.b64encode(buf_mask.getvalue()).decode()

        # Call Colab API
        resp = requests.post(
            f"{COLAB_URL}/inpaint",
            json={"image_b64": img_b64, "mask_b64": mask_b64, "gender": gender},
            timeout=120   # SDXL takes ~10-30s on T4
        )

        if resp.status_code == 200:
            result_b64 = resp.json()["result_b64"]
            result_bytes = base64.b64decode(result_b64)
            result_pil   = PILImage.open(io.BytesIO(result_bytes)).convert("RGB")
            result_cv2   = cv2.cvtColor(np.array(result_pil), cv2.COLOR_RGB2BGR)
            result_cv2   = cv2.resize(result_cv2, (w, new_h), interpolation=cv2.INTER_LANCZOS4)
            print("[Corrector] Colab SDXL inpainting complete!")
            return result_cv2
        else:
            print(f"[Corrector] Colab error: {resp.status_code} {resp.text[:200]}")
            return None

    except Exception as e:
        print(f"[Corrector] Colab request failed: {e}")
        return None


def _lama_inpaint(lama, canvas, mask, w, new_h):
    """Local LaMa inpainting."""
    try:
        from PIL import Image as PILImage

        MAX_W = 600
        scale = min(1.0, MAX_W / w)
        proc_w = int(w * scale)
        proc_h = int(new_h * scale)

        canvas_small = PILImage.fromarray(
            cv2.cvtColor(
                cv2.resize(canvas, (proc_w, proc_h), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB))
        mask_pil   = PILImage.fromarray(mask)
        mask_small = mask_pil.resize((proc_w, proc_h), PILImage.NEAREST)

        print(f"[Corrector] LaMa inpainting {proc_w}x{proc_h}...")
        result_small = lama(canvas_small, mask_small)
        result = cv2.cvtColor(np.array(result_small), cv2.COLOR_RGB2BGR)
        result = cv2.resize(result, (w, new_h), interpolation=cv2.INTER_LANCZOS4)
        return result

    except Exception as e:
        print(f"[Corrector] LaMa failed: {e}")
        return None


def _solid_fallback(image, canvas, h, new_h, w, cx, fw, fh, face_bottom, gender):
    """Clean solid color chest — last resort."""
    strip = image[max(0, h - 20):h, :]
    cloth_color = tuple(int(v) for v in
                        np.median(strip.reshape(-1, 3), axis=0)) if strip.size > 0 else (50, 50, 60)

    sk_y1 = max(0, face_bottom - 12)
    sk_y2 = min(h, face_bottom + 5)
    sk_x1 = max(0, cx - fw // 6)
    sk_x2 = min(w, cx + fw // 6)
    skin  = tuple(int(v) for v in
                  np.median(image[sk_y1:sk_y2, sk_x1:sk_x2].reshape(-1, 3), axis=0)) \
            if sk_y2 > sk_y1 else (185, 148, 118)

    canvas[h:new_h, :] = cloth_color

    nw = int(fw * 0.18)
    nh = int((new_h - h) * 0.25)
    for row in range(h, min(new_h, h + nh)):
        t = (row - h) / max(1, nh)
        c = tuple(int(skin[i] * (1-t) + cloth_color[i] * t) for i in range(3))
        canvas[row, max(0, cx-nw):min(w, cx+nw)] = c

    s1 = max(0, h - 15)
    s2 = min(new_h, h + 20)
    canvas[s1:s2] = cv2.GaussianBlur(canvas[s1:s2], (21, 21), 0)
    return canvas
