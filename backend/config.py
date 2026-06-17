"""
config.py — Central configuration for all API keys and settings
Edit this file to configure your API keys.
"""

# ── PicsArt API ────────────────────────────────────────────────────────────────
# Get free key from: https://developers.picsart.io
# 500 free credits/month
PICSART_API_KEY = ""

# ── Colab SDXL URL ─────────────────────────────────────────────────────────────
# Paste your ngrok URL after starting Colab notebook
# Example: "https://xxxx.ngrok-free.app"
COLAB_INPAINT_URL = ""

# ── IUB Blue Background ────────────────────────────────────────────────────────
IUB_BLUE_RGB = (0, 56, 101)
IUB_BLUE_BGR = (101, 56, 0)

# ── Passport Dimensions ────────────────────────────────────────────────────────
# 45mm @ 300dpi
PASSPORT_W  = 413
PASSPORT_H = 531