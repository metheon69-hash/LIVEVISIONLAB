import argparse
import json
import os
import tempfile
from pathlib import Path

import cv2 as cv

from paths import DATA_DIR, FRAMES_DIR, METADATA_DIR, VISUALIZED_DIR


BENCHMARK_ANNOTATIONS = (
    DATA_DIR / "review_samples" / "benchmark_30_annotations.json"
)
DETECTOR_COLORS = {
    "haar": (0, 165, 255),
    "yunet": (255, 0, 0),
    "mediapipe": (0, 255, 0),
}


def validate_boxes(boxes, image_width, image_height):
    if not isinstance(boxes, list):
        raise ValueError("Boxes must be a list of [x, y, width, height] values.")

    validated = []
    for box in boxes:
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(not isinstance(value, int) or isinstance(value, bool) for value in box)
        ):
            raise ValueError(f"Expected integer [x, y, width, height] box: {box}")
        x, y, width, height = box
        if (
            x < 0
            or y < 0
            or width <= 0
            or height <= 0
            or x + width > image_width
            or y + height > image_height
        ):
            raise ValueError(f"Box is outside the image bounds: {box}")
        validated.append([x, y, width, height])
    return validated


def save_review_boxes(annotation_path, document, frame_index, boxes):
    document["frames"][frame_index]["verified_boxes"] = boxes
    document["status"] = (
        "manually_verified"
        if all(frame.get("verified_boxes") is not None for frame in document["frames"])
        else "in_progress_manual_verification"
    )

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=annotation_path.parent,
            prefix=f".{annotation_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(document, temporary_file, indent=2)
            temporary_file.write("\n")
        os.replace(temporary_path, annotation_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


class BenchmarkReviewer:
    def __init__(self, annotation_path):
        self.annotation_path = Path(annotation_path)
        with self.annotation_path.open(encoding="utf-8") as annotation_file:
            self.document = json.load(annotation_file)

        self.frames = self.document.get("frames")
        if not isinstance(self.frames, list) or not self.frames:
            raise ValueError(
                f"Benchmark annotations must contain a non-empty 'frames' list: "
                f"{self.annotation_path}"
            )

        self.index = next(
            (
                index
                for index, frame in enumerate(self.frames)
                if frame.get("verified_boxes") is None
            ),
            0,
        )
        self.image = None
        self.image_width = 0
        self.image_height = 0
        self.display_width = 0
        self.display_height = 0
        self.boxes = []
        self.saved_boxes = []
        self.drag_start = None
        self.drag_end = None
        self._load_frame()

    def _load_frame(self):
        frame = self.frames[self.index]
        image_path = Path(frame["frame_path"])
        self.image = cv.imread(str(image_path))
        if self.image is None:
            raise ValueError(f"Could not read benchmark frame: {image_path}")

        self.image_height, self.image_width = self.image.shape[:2]
        saved = frame.get("verified_boxes")
        self.boxes = validate_boxes(
            [] if saved is None else saved, self.image_width, self.image_height
        )
        self.saved_boxes = [box[:] for box in self.boxes]
        self.empty_confirmed = saved == []
        self.drag_start = None
        self.drag_end = None

    def _display_to_image(self, point):
        x = round(point[0] * self.image_width / self.display_width)
        y = round(point[1] * self.image_height / self.display_height)
        return (
            min(max(x, 0), self.image_width - 1),
            min(max(y, 0), self.image_height - 1),
        )

    def _on_mouse(self, event, x, y, flags, _parameter):
        point = self._display_to_image((x, y))
        if event == cv.EVENT_LBUTTONDOWN:
            self.drag_start = point
            self.drag_end = point
        elif event == cv.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_end = point
        elif event == cv.EVENT_LBUTTONUP and self.drag_start is not None:
            x1, y1 = self.drag_start
            x2, y2 = point
            left, right = sorted((x1, x2))
            top, bottom = sorted((y1, y2))
            if right > left and bottom > top:
                self.boxes.append([left, top, right - left, bottom - top])
            self.drag_start = None
            self.drag_end = None
        elif event == cv.EVENT_RBUTTONDOWN:
            for index in range(len(self.boxes) - 1, -1, -1):
                box_x, box_y, width, height = self.boxes[index]
                if (
                    box_x <= point[0] <= box_x + width
                    and box_y <= point[1] <= box_y + height
                ):
                    del self.boxes[index]
                    break

    def _draw_boxes(self, image, boxes, color, thickness, label):
        for x, y, width, height in boxes:
            cv.rectangle(
                image, (x, y), (x + width, y + height), color, thickness
            )
            cv.putText(
                image,
                label,
                (x, max(y - 6, 18)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv.LINE_AA,
            )

    def _render(self):
        frame = self.frames[self.index]
        display = self.image.copy()
        detectors = frame.get("detector_boxes", {})
        for name, color in DETECTOR_COLORS.items():
            detector_boxes = validate_boxes(
                detectors.get(name, []), self.image_width, self.image_height
            )
            self._draw_boxes(display, detector_boxes, color, 1, name[0].upper())

        proposals = validate_boxes(
            frame.get("proposed_boxes", []), self.image_width, self.image_height
        )
        self._draw_boxes(display, proposals, (0, 255, 255), 2, "candidate")
        changed = self.boxes != self.saved_boxes
        annotation_label = "verified" if not changed else "working"
        self._draw_boxes(display, self.boxes, (255, 0, 255), 3, annotation_label)

        if self.drag_start is not None and self.drag_end is not None:
            cv.rectangle(
                display,
                self.drag_start,
                self.drag_end,
                (255, 255, 0),
                2,
            )

        scale = min(1400 / self.image_width, 820 / self.image_height, 1.0)
        self.display_width = max(1, round(self.image_width * scale))
        self.display_height = max(1, round(self.image_height * scale))
        if scale < 1:
            display = cv.resize(
                display, (self.display_width, self.display_height)
            )

        verified = frame.get("verified_boxes") is not None
        state = "VERIFIED" if verified else "NOT VERIFIED"
        if changed:
            state = "UNSAVED"
        elif not verified and not self.boxes and self.empty_confirmed:
            state = "EMPTY CONFIRMED (UNSAVED)"
        filename = Path(frame["frame_path"]).name
        lines = [
            f"{self.index + 1}/{len(self.frames)} {filename} "
            f"[{frame.get('candidate_source', 'unknown')}] {state}",
            "Drag left: add box | right-click box: remove | p: candidate | "
            "1/2/3: Haar/YuNet/MediaPipe | 0: confirm no face | x: clear",
            "s: save + next | n/b: navigate (discard edits) | q/ESC: quit",
        ]
        for index, text in enumerate(lines):
            cv.putText(
                display,
                text,
                (12, 26 + index * 26),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv.LINE_AA,
            )
        cv.imshow("Face benchmark review", display)

    def _move(self, offset):
        self.index = (self.index + offset) % len(self.frames)
        self._load_frame()

    def run(self):
        window_name = "Face benchmark review"
        cv.namedWindow(window_name, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(window_name, self._on_mouse)
        try:
            while True:
                self._render()
                key = cv.waitKey(0) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    if not self.boxes and not self.empty_confirmed:
                        print(
                            "No boxes selected. Press 0 to confirm no face, "
                            "or add/select boxes before saving."
                        )
                        continue
                    self.boxes = validate_boxes(
                        self.boxes, self.image_width, self.image_height
                    )
                    save_review_boxes(
                        self.annotation_path, self.document, self.index, self.boxes
                    )
                    self.saved_boxes = [box[:] for box in self.boxes]
                    if all(
                        frame.get("verified_boxes") is not None
                        for frame in self.frames
                    ):
                        print(f"All frames verified in {self.annotation_path}")
                        break
                    self._move(1)
                elif key == ord("n"):
                    self._move(1)
                elif key == ord("b"):
                    self._move(-1)
                elif key == ord("x"):
                    self.boxes = []
                    self.empty_confirmed = False
                elif key == ord("0"):
                    self.boxes = []
                    self.empty_confirmed = True
                elif key == ord("p"):
                    self.boxes = validate_boxes(
                        self.frames[self.index].get("proposed_boxes", []),
                        self.image_width,
                        self.image_height,
                    )
                    self.empty_confirmed = False
                elif key in (ord("1"), ord("2"), ord("3")):
                    detector_name = {
                        ord("1"): "haar",
                        ord("2"): "yunet",
                        ord("3"): "mediapipe",
                    }[key]
                    detections = self.frames[self.index].get("detector_boxes", {})
                    self.boxes = validate_boxes(
                        detections.get(detector_name, []),
                        self.image_width,
                        self.image_height,
                    )
                    self.empty_confirmed = False
        finally:
            cv.destroyAllWindows()


def visualize_faces(recording_id, source="haar"):
    if source not in {"haar", "refined", "mediapipe", "consensus"}:
        raise ValueError(f"Unsupported label source: {source}")

    suffixes = {
        "haar": "_faces.json",
        "refined": "_faces_refined.json",
        "mediapipe": "_faces_mediapipe.json",
        "consensus": "_faces_consensus.json",
    }
    suffix = suffixes[source]
    labels_path = METADATA_DIR / f"{recording_id}{suffix}"
    with labels_path.open() as labels_file:
        labels = json.load(labels_file)

    frames = labels.get("frames")
    if not isinstance(frames, dict):
        raise ValueError(f"Face labels must contain a 'frames' object: {labels_path}")

    output_dir = VISUALIZED_DIR / recording_id / source
    output_dir.mkdir(parents=True, exist_ok=True)

    for frame_path, boxes in frames.items():
        source_path = Path(frame_path)
        if not source_path.is_file():
            source_path = FRAMES_DIR / recording_id / source_path.name

        image = cv.imread(str(source_path))
        if image is None:
            raise ValueError(f"Could not read frame: {source_path}")

        for box in boxes:
            if len(box) != 4:
                raise ValueError(f"Expected [x, y, width, height] box: {box}")
            x, y, width, height = (int(value) for value in box)
            cv.rectangle(
                image,
                (x, y),
                (x + width, y + height),
                (0, 255, 0),
                2,
            )

        output_path = output_dir / source_path.name
        if not cv.imwrite(str(output_path), image):
            raise OSError(f"Could not write annotated frame: {output_path}")

    print(f"Saved annotated frames to {output_dir}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Visualize face detections or review benchmark annotations."
    )
    parser.add_argument(
        "recording_id",
        nargs="?",
        help="recording ID whose face labels to visualize",
    )
    parser.add_argument(
        "--review-benchmark",
        action="store_true",
        help="open the benchmark annotation editor",
    )
    parser.add_argument(
        "--benchmark-path",
        type=Path,
        default=BENCHMARK_ANNOTATIONS,
        help=f"annotation JSON to edit (default: {BENCHMARK_ANNOTATIONS})",
    )
    parser.add_argument(
        "--source",
        choices=("haar", "refined", "mediapipe", "consensus"),
        default="haar",
        help="detections to draw (default: Haar detections)",
    )
    args = parser.parse_args()
    if args.review_benchmark:
        if args.recording_id:
            parser.error("recording_id cannot be used with --review-benchmark")
        BenchmarkReviewer(args.benchmark_path).run()
        return
    if not args.recording_id:
        parser.error("recording_id is required unless --review-benchmark is used")
    visualize_faces(args.recording_id, source=args.source)


if __name__ == "__main__":
    main()
