import cv2
import numpy as np
from PIL import Image
import base64
import io
import os
import uuid
from datetime import datetime


UPLOAD_DIR    = os.path.join(os.path.dirname(__file__), "..", "..", "storage", "uploads")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "storage", "processed")

# IUB brand dark blue
IUB_BLUE = (0, 56, 101)   # RGB  →  BGR for OpenCV is (101, 56, 0)


def ensure_dirs():
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)


def save_upload(file_bytes: bytes, original_filename: str) -> tuple[str, str]:
    """Save raw upload. Returns (absolute_path, filename)."""
    ensure_dirs()
    ext  = os.path.splitext(original_filename)[-1].lower() or ".jpg"
    name = f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{ext}"
    path = os.path.join(UPLOAD_DIR, name)
    with open(path, "wb") as f:
        f.write(file_bytes)
    return path, name


def save_processed(image: np.ndarray, prefix: str = "proc") -> str:
    """Save processed OpenCV image. Returns absolute path."""
    ensure_dirs()
    name = f"{prefix}_{uuid.uuid4().hex[:8]}.png"
    path = os.path.join(PROCESSED_DIR, name)
    cv2.imwrite(path, image)
    return path


def load_cv2(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot load image: {path}")
    return img


def cv2_to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def pil_to_cv2(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def image_to_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def bytes_to_cv2(file_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(file_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def resize_to_passport(img: np.ndarray, width: int = 413, height: int = 531) -> np.ndarray:
    """Standard passport size: 35mm x 45mm at 300dpi ≈ 413x531 px."""
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_LANCZOS4)
