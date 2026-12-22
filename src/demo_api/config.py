import os
import platform
import shutil
from pathlib import Path

DATA_DIR = Path(os.environ.get("DEMO_DATA_DIR", Path(__file__).parents[2] / "data"))
ORIGINS = os.environ.get("DEMO_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
OWN_HOSTS = {"localhost", "127.0.0.1"}  # what the API is called on this computer
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
# Household footage: longer than a clip, and shrunk, as monitoring looks at 640 pixels anyway.
MAX_RECORDING_UPLOAD_BYTES = 2 * 1024**3
MAX_RECORDING_SECONDS = 600
MAX_RECORDING_SIDE = 1280  # pixels
MAX_FACE_IMAGES = 20  # in one request
MAX_FACE_SAMPLES = 60  # kept of one person; the oldest go first
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MIN_FREE_BYTES = 2 * 1024**3  # stop taking uploads before the disk fills up


def free_bytes(folder: Path) -> int:
    """Space left for `folder`. Inside Windows (WSL) the disk is a file that grows on the Windows
    drive, and says it has far more room than that drive does."""
    free = shutil.disk_usage(folder).free
    windows = Path("/mnt/c")
    if "microsoft" in platform.release().lower() and windows.is_mount():
        free = min(free, shutil.disk_usage(windows).free)
    return free


# Only when hosted, for contributors.
MAX_CLIPS_EACH = 400
MAX_CONTRIBUTOR_UPLOAD_BYTES = (
    40 * 1024 * 1024
)  # 30 seconds at the dashboard's quality is half this
