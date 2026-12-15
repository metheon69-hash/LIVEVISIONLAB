from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

RECORDINGS_DIR = DATA_DIR / "recordings"
METADATA_DIR = DATA_DIR / "metadata"
FRAMES_DIR = DATA_DIR / "frames"
VISUALIZED_DIR = DATA_DIR / "visualized"

for _dir in (RECORDINGS_DIR, METADATA_DIR, FRAMES_DIR, VISUALIZED_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


