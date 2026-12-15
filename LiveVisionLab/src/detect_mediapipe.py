import argparse
import json
from pathlib import Path

import cv2 as cv
import mediapipe as mp

from data_layer import list_recordings
from paths import FRAMES_DIR, METADATA_DIR, PROJECT_ROOT
from refine_faces import match_boxes

MEDIAPIPE_MODEL_PATH = PROJECT_ROOT / "models" / "blaze_face_short_range.tflite"
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_IOU_THRESHOLD = 0.35


def detect_review_frames(
    recording_id,
    confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
    overwrite=False,
):
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1")
    if not MEDIAPIPE_MODEL_PATH.is_file():
        raise FileNotFoundError(f"MediaPipe model not found: {MEDIAPIPE_MODEL_PATH}")

    labels_path = METADATA_DIR / f"{recording_id}_faces_refined.json"
    with labels_path.open() as labels_file:
        labels = json.load(labels_file)
    review_queue = labels.get("review_queue")
    if not isinstance(review_queue, dict):
        raise ValueError(f"Expected a 'review_queue' object in {labels_path}")

    output_path = METADATA_DIR / f"{recording_id}_faces_mediapipe.json"
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Use --overwrite to replace it."
        )

    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MEDIAPIPE_MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_detection_confidence=confidence_threshold,
    )
    frames = {}
    scores = {}
    frames_matching_haar = 0
    frames_matching_yunet = 0

    with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
        for frame_path, prior in review_queue.items():
            source_path = Path(frame_path)
            if not source_path.is_file():
                source_path = FRAMES_DIR / recording_id / source_path.name
            if not source_path.is_file():
                raise FileNotFoundError(f"Could not find frame: {source_path}")

            image = cv.imread(str(source_path))
            if image is None:
                raise ValueError(f"Could not read frame: {source_path}")

            image_height, image_width = image.shape[:2]
            rgb_image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
            result = detector.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
            )

            boxes = []
            frame_scores = []
            for detection in result.detections:
                if not detection.categories:
                    raise ValueError(
                        f"MediaPipe returned a detection without a score: {source_path}"
                    )
                box = detection.bounding_box
                left = max(0, box.origin_x)
                top = max(0, box.origin_y)
                right = min(image_width, box.origin_x + box.width)
                bottom = min(image_height, box.origin_y + box.height)
                if right <= left or bottom <= top:
                    continue
                boxes.append([left, top, right - left, bottom - top])
                frame_scores.append(float(detection.categories[0].score))

            frames[str(source_path)] = boxes
            scores[str(source_path)] = frame_scores

            haar_boxes = prior.get("haar_boxes")
            yunet_boxes = [
                detection["box"]
                for detection in prior.get("yunet_detections", [])
            ]
            haar_matches, _, _ = match_boxes(haar_boxes, boxes, DEFAULT_IOU_THRESHOLD)
            yunet_matches, _, _ = match_boxes(yunet_boxes, boxes, DEFAULT_IOU_THRESHOLD)
            frames_matching_haar += bool(haar_matches)
            frames_matching_yunet += bool(yunet_matches)

    summary = {
        "input_frames": len(review_queue),
        "frames_with_detections": sum(bool(boxes) for boxes in frames.values()),
        "frames_without_detections": sum(not boxes for boxes in frames.values()),
        "total_detections": sum(len(boxes) for boxes in frames.values()),
        "frames_matching_haar": frames_matching_haar,
        "frames_matching_yunet": frames_matching_yunet,
    }
    output = {
        "recording_id": recording_id,
        "method": "MediaPipe BlazeFace short-range; review-queue frames only",
        "model": MEDIAPIPE_MODEL_PATH.name,
        "confidence_threshold": confidence_threshold,
        "iou_threshold": DEFAULT_IOU_THRESHOLD,
        "frames": frames,
        "scores": scores,
        "summary": summary,
    }
    with output_path.open("w") as output_file:
        json.dump(output, output_file, indent=2)

    print(
        f"[{recording_id}] {summary['frames_with_detections']}/"
        f"{summary['input_frames']} review frames detected; "
        f"{summary['total_detections']} boxes. Saved separately to {output_path}"
    )
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run MediaPipe on flagged frames and save separate candidate detections; "
            "existing labels are not changed."
        ),
        epilog=(
            "Install requirements-mediapipe.txt in an isolated virtual environment "
            "to avoid changing the project's existing OpenCV environment."
        ),
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--recording-id", help="recording ID to process")
    selection.add_argument(
        "--all",
        action="store_true",
        help="process all recordings with existing refinement review queues",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="minimum MediaPipe confidence (default: 0.5)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing MediaPipe sidecar outputs",
    )
    args = parser.parse_args()

    recording_ids = list_recordings() if args.all else [args.recording_id]
    if not recording_ids:
        raise SystemExit("No recordings found")
    for recording_id in recording_ids:
        detect_review_frames(
            recording_id,
            confidence_threshold=args.confidence_threshold,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
