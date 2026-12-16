import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("DEMO_DATA_DIR", Path(__file__).parents[2] / "data"))
ORIGINS = os.environ.get("DEMO_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_FACE_IMAGES = 20
MAX_IMAGE_BYTES = 4 * 1024 * 1024
