import os
import sys

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(BASE_DIR, "backend")

sys.path.insert(0, BACKEND_DIR)
sys.path.insert(0, BASE_DIR)
os.chdir(BACKEND_DIR)

from backend.api import app

import uvicorn

if __name__ == "__main__":
    print("=" * 55)
    print("  IUB Image Validator")
    print("=" * 55)
    print("  → Upload:    http://localhost:8000")
    print("  → Dashboard: http://localhost:8000/dashboard")
    print("  → API Docs:  http://localhost:8000/docs")
    print("=" * 55)

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
    )
