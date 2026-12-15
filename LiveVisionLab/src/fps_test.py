import cv2 as cv
import time
from untils import get_duration

duration = get_duration("Duration of the FPS test (seconds): ")

capture = cv.VideoCapture(0)
if not capture.isOpened():
    raise SystemExit("Could not open camera.")

frame_count = 0
start_time = time.perf_counter()

try:
    while True:
        istrue, frame = capture.read()
        if not istrue:
            print("Failed to retrieve frame — stopping.")
            break

        frame = cv.flip(frame, 1)
        frame_count += 1

        cv.imshow("FPS Test — press q to stop", frame)
        if cv.waitKey(1) & 0xFF in (ord("q"), 27):  # q or ESC
            break

        if time.perf_counter() - start_time >= duration:
            break
        
finally:
    capture.release()
    cv.destroyAllWindows()

elapsed_time = time.perf_counter() - start_time
if elapsed_time > 0:
    fps = frame_count / elapsed_time
    print(f"Frames: {frame_count}")
    print(f"Elapsed: {elapsed_time:.2f} s")
    print(f"Average capture FPS: {fps:.2f}")
else:
    print("No time elapsed — nothing to measure.")