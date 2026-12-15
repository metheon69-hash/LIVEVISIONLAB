import json
import os
from multiprocessing import Pool

import cv2 as cv

from data_layer import list_recordings
from paths import FRAMES_DIR, METADATA_DIR

_FACE_CASCADE = None


def _initialize_worker(cascade_path):
    global _FACE_CASCADE
    _FACE_CASCADE = cv.CascadeClassifier(cascade_path)
    if _FACE_CASCADE.empty():
        raise FileNotFoundError(f"Could not load face cascade: {cascade_path}")


def process_frame(frame_path):
    if _FACE_CASCADE is None:
        raise RuntimeError("Face detector worker was not initialized")

    frame = cv.imread(str(frame_path))
    if frame is None:
        raise ValueError(f"Could not read frame: {frame_path}")

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    faces = _FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
    )
    boxes = [[int(x), int(y), int(w), int(h)] for x, y, w, h in faces]
    return str(frame_path), boxes


def detect_faces(recording_id):
    frames_dir = FRAMES_DIR / recording_id
    frame_paths = sorted(frames_dir.glob("*.jpg"))
    if not frame_paths:
        raise SystemExit(f"No frames found in {frames_dir}")

    output_path = METADATA_DIR / f"{recording_id}_faces.json"
    cascade_path = os.path.join(
        cv.data.haarcascades,
        "haarcascade_frontalface_default.xml",
    )
    cascade = cv.CascadeClassifier(cascade_path)
    if cascade.empty():
        raise FileNotFoundError(f"Could not load face cascade: {cascade_path}")

    with Pool(
        processes=min(len(frame_paths), os.cpu_count() or 1),
        initializer=_initialize_worker,
        initargs=(cascade_path,),
    ) as pool:
        results_list = pool.map(process_frame, frame_paths)

    results = {frame_path: boxes for frame_path, boxes in results_list}
    total_faces = sum(len(boxes) for boxes in results.values())
    frames_with_faces = sum(bool(boxes) for boxes in results.values())
    output = {
        "recording_id": recording_id,
        "cascade": "haarcascade_frontalface_default.xml",
        "scale_factor": 1.1,
        "min_neighbors": 5,
        "frames": results,
        "total_faces": total_faces,
        "frames_with_faces": frames_with_faces,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(
        f"[{recording_id}] {total_faces} faces across "
        f"{frames_with_faces}/{len(frame_paths)} frames"
    )
    return output_path


if __name__ == "__main__":
    recording_ids = list_recordings()
    if not recording_ids:
        raise SystemExit("No recordings found")
    for recording_id in recording_ids:
        detect_faces(recording_id)
