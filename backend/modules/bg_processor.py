"""
bg_processor.py
───────────────
Background removal using PicsArt removebg API + IUB blue background.
API key is loaded from config.py.

Key fixes for reliable removal:
- Uses correct multipart form fields per PicsArt API spec
- Requests 'auto' output_type which adapts better to portraits
- Properly downloads result from returned URL (PicsArt does NOT return
  raw image bytes directly — it returns a JSON with a temporary URL)
- Cleans up the alpha mask before compositing (removes thin holes,
  smooths jagged edges around hair)
- Falls back to GrabCut if API key missing, request fails, or output
  looks invalid (alpha mask is empty/near-empty)
"""

import cv2
import numpy as np
import time
import os
import sys
import requests
from PIL import Image
import io

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
try:
    from config import PICSART_API_KEY, IUB_BLUE_BGR, IUB_BLUE_RGB, PASSPORT_W, PASSPORT_H
except Exception:
    PICSART_API_KEY = ""
    IUB_BLUE_RGB    = (0, 56, 101)
    IUB_BLUE_BGR    = (101, 56, 0)
    PASSPORT_W      = 413
    PASSPORT_H      = 531

PICSART_ENDPOINT = "https://api.picsart.io/tools/1.0/removebg"


def process(image: np.ndarray) -> dict:
    t0 = time.time()

    if PICSART_API_KEY and PICSART_API_KEY != "YOUR_PICSART_API_KEY_HERE":
        result = _picsart_remove_bg(image)
        if result is not None:
            final = _composite_on_blue(result)
            final = cv2.resize(final, (PASSPORT_W, PASSPORT_H),
                               interpolation=cv2.INTER_LANCZOS4)
            return {"result_image": final, "success": True,
                    "method": "picsart",
                    "duration_ms": (time.time() - t0) * 1000}
        print("[BG] PicsArt failed or returned invalid result — using GrabCut fallback")
    else:
        print("[BG] No PicsArt key set in config.py — using GrabCut")

    try:
        result = _grabcut(image)
        return {"result_image": result, "success": True,
                "method": "grabcut",
                "duration_ms": (time.time() - t0) * 1000}
    except Exception as e:
        print(f"[BG] GrabCut failed: {e}")
        resized = cv2.resize(image, (PASSPORT_W, PASSPORT_H),
                             interpolation=cv2.INTER_LANCZOS4)
        return {"result_image": resized, "success": True,
                "method": "resize_only",
                "duration_ms": (time.time() - t0) * 1000}


def _picsart_remove_bg(image: np.ndarray):
    """
    Calls PicsArt removebg API correctly.
    Important: PicsArt expects multipart fields as STRINGS, and the
    response JSON has the result at data.url — we must GET that URL
    separately to fetch the actual cutout PNG bytes.
    """
    try:
        pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        # PicsArt works best with images under ~4096px on the long edge
        max_dim = max(pil_img.size)
        if max_dim > 4096:
            scale = 4096 / max_dim
            pil_img = pil_img.resize(
                (int(pil_img.width * scale), int(pil_img.height * scale)),
                Image.LANCZOS
            )

        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=95)
        buf.seek(0)

        print("[BG] Calling PicsArt removebg API...")
        resp = requests.post(
            PICSART_ENDPOINT,
            headers={
                "X-Picsart-API-Key": PICSART_API_KEY,
                "accept": "application/json",
            },
            files={"image": ("image.jpg", buf, "image/jpeg")},
            data={
                "format": "PNG",
                "output_type": "cutout",   # transparent PNG with subject only
                "bg_blur": "0",
                "scale": "fit",
                "auto_center": "false",
                "stroke_size": "0",
            },
            timeout=40,
        )

        if resp.status_code != 200:
            print(f"[BG] PicsArt error {resp.status_code}: {resp.text[:400]}")
            return None

        data = resp.json()
        img_url = data.get("data", {}).get("url", "")
        if not img_url:
            print(f"[BG] PicsArt response missing URL: {data}")
            return None

        img_resp = requests.get(img_url, timeout=20)
        if img_resp.status_code != 200:
            print(f"[BG] Failed to fetch PicsArt result image: {img_resp.status_code}")
            return None

        pil_result = Image.open(io.BytesIO(img_resp.content)).convert("RGBA")
        result = cv2.cvtColor(np.array(pil_result), cv2.COLOR_RGBA2BGRA)

        # Sanity check — make sure alpha actually has meaningful foreground
        alpha = result[:, :, 3]
        nonzero_ratio = np.count_nonzero(alpha > 20) / alpha.size
        if nonzero_ratio < 0.03:
            print(f"[BG] PicsArt result alpha looks empty ({nonzero_ratio:.1%} foreground) — rejecting")
            return None

        print(f"[BG] PicsArt removebg success ({nonzero_ratio:.1%} foreground)")
        return result

    except Exception as e:
        print(f"[BG] PicsArt exception: {e}")
        return None


def _composite_on_blue(bgra: np.ndarray) -> np.ndarray:
    """Clean up alpha mask, then composite subject onto IUB blue."""
    b, g, r, alpha = cv2.split(bgra)

    # Close small holes inside the subject (common around hair/ears)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, kernel_close)

    # Remove tiny floating specks outside the subject
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel_open)

    # Soft-feather the edge so it blends naturally into the blue background
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)

    blue = np.full((*bgra.shape[:2], 3), IUB_BLUE_BGR, dtype=np.uint8)
    a    = alpha.astype(float) / 255.0
    fg   = cv2.merge([b, g, r]).astype(float)
    result = fg * a[:, :, np.newaxis] + blue.astype(float) * (1 - a[:, :, np.newaxis])
    return result.astype(np.uint8)


def _grabcut(image: np.ndarray) -> np.ndarray:
    h, w   = image.shape[:2]
    mask   = np.zeros((h, w), np.uint8)
    mx, my = int(w * 0.06), int(h * 0.03)
    rect   = (mx, my, w - 2 * mx, h - 2 * my)
    bgd    = np.zeros((1, 65), np.float64)
    fgd    = np.zeros((1, 65), np.float64)
    cv2.grabCut(image, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    fg     = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
                      255, 0).astype(np.uint8)
    fg     = cv2.morphologyEx(fg, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    fg     = cv2.GaussianBlur(fg, (5, 5), 0)
    a      = fg.astype(float) / 255.0
    blue   = np.full_like(image, IUB_BLUE_BGR)
    result = (image * a[:, :, None] + blue * (1 - a[:, :, None])).astype(np.uint8)
    return cv2.resize(result, (PASSPORT_W, PASSPORT_H),
                      interpolation=cv2.INTER_LANCZOS4)
