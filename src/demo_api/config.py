import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("DEMO_DATA_DIR", Path(__file__).parents[2] / "data"))
ORIGINS = os.environ.get("DEMO_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_FACE_IMAGES = 20
MAX_IMAGE_BYTES = 4 * 1024 * 1024

# Only when hosted, for contributors.
MAX_CLIPS_EACH = 400
MAX_CONTRIBUTOR_UPLOAD_BYTES = (
    40 * 1024 * 1024
)  # 30 seconds at the dashboard's quality is half this
MIN_FREE_BYTES = 2 * 1024**3  # stop taking uploads before the disk fills up
