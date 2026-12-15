import cv2 as cv 
from paths import FRAMES_DIR,RECORDINGS_DIR
from data_layer import load_metadata


def extract_frames(recording_id,step = 5):
 if step < 1:
    raise ValueError("step must be >= 1")

 meta = load_metadata(recording_id)

 out_dir = FRAMES_DIR / recording_id
 out_dir.mkdir(parents=True, exist_ok=True) 

 video_path = RECORDINGS_DIR / meta["filename"]
 cap = cv.VideoCapture(str(video_path))
 if not cap.isOpened():
  raise SystemExit(f"Could not open {meta['filename']}")

 frame_index = 0 
 saved = 0

 while True:
  ok, frame = cap.read()
  if not ok:
   break
  if frame_index % step == 0:
   cv.imwrite(str(out_dir / f"frame_{saved:04d}.jpg"), frame)
   saved += 1
  frame_index += 1

 cap.release()
 print(f"Extracted {saved} frames to {out_dir}")
 return out_dir

if __name__ == "__main__":
    from data_layer import list_recordings
    ids = list_recordings()
    if not ids:
        raise SystemExit("No recordings found")
    for rid in ids:
        print(f"Extracting frames from: {rid}")
        extract_frames(rid, step=5)












 
 
