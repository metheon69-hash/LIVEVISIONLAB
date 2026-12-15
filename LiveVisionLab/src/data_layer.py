import json
from paths import METADATA_DIR


def register_recording(recording_id, metadata):
    path = METADATA_DIR / f"{recording_id}.json"
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)
    return path

def load_metadata(recording_id):
   path = METADATA_DIR/f"{recording_id}.json"
   with open(path, "r") as f:
       return json.load(f)

def list_recordings():
    return sorted(
        p.stem for p in METADATA_DIR.glob("*.json")
        if "_faces" not in p.stem
    )

