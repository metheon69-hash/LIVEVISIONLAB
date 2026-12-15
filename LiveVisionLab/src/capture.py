import cv2 as cv
import math
import time
import os
from datetime import datetime
from paths import RECORDINGS_DIR
from untils import get_duration
from data_layer import register_recording


def capture_data(capture, writer, duration):
    start_time = time.perf_counter()
    frame_count = 0

    while True:
        istrue, frame = capture.read()
        if not istrue:
            print("failed to retrieve the frames\n")
            break

        writer.write(frame)
        frame_count += 1
        display = cv.flip(frame, 1)
        cv.imshow("recording", display)

        if cv.waitKey(1) & 0xFF in (ord("q"), 27):
            break

        if time.perf_counter() - start_time >= duration:
            break

    elapsed = time.perf_counter() - start_time
    print("The Data Has Been Captured\n")

    if elapsed > 0:
        print(
            f"Captured {frame_count} frames in {elapsed:.2f}s "
            f"(~{frame_count / elapsed:.1f} fps)"
        )
    else:
        print("No time elapsed — nothing captured.")
    return frame_count, elapsed


def run_capture(duration=None):
    if duration is None:
        duration = get_duration("Recording duration (seconds): ")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Recording duration must be a finite number greater than zero.")

    capture = cv.VideoCapture(0)
    if not capture.isOpened():
        capture.release()
        raise SystemExit("Could not access or open the webcam/camera\n")

    writer = None
    try:
        frame_width = int(capture.get(cv.CAP_PROP_FRAME_WIDTH))
        frame_height = int(capture.get(cv.CAP_PROP_FRAME_HEIGHT))

        recording_time = datetime.now()
        time_stamp = recording_time.strftime("%Y%m%d_%H%M%S")
        filename = str(RECORDINGS_DIR / f"{time_stamp}.mp4")
        fps = 29
        writer = cv.VideoWriter(
            filename,
            cv.VideoWriter_fourcc(*"mp4v"),
            fps,
            (frame_width, frame_height),
        )
        if not writer.isOpened():
            if os.path.exists(filename):
                os.remove(filename)
            raise SystemExit(f"VideoWriter failed to open: {filename}")

        frame_count, elapsed = capture_data(capture, writer, duration)
        metadata = {
            "id": time_stamp,
            "filename": f"{time_stamp}.mp4",
            "timestamp": recording_time.isoformat(),
            "duration_s": elapsed,
            "frames": frame_count,
            "fps_writer": fps,
            "fps_actual": frame_count / elapsed if elapsed > 0 else 0,
            "resolution": [frame_width, frame_height],
            "camera": 0,
            "notes": "",
        }
        register_recording(time_stamp, metadata)
        return time_stamp
    finally:
        if writer is not None:
            writer.release()
        capture.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    run_capture()

