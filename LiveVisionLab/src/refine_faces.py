import argparse
import json
import math
from pathlib import Path

import cv2 as cv

from data_layer import list_recordings
from paths import FRAMES_DIR, METADATA_DIR, PROJECT_ROOT

YUNET_MODEL_PATH = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
DEFAULT_CONFIDENCE_THRESHOLD = 0.7
DEFAULT_IOU_THRESHOLD = 0.35


def box_iou(first, second):
    first_x, first_y, first_width, first_height = first
    second_x, second_y, second_width, second_height = second
    left = max(first_x, second_x)
    top = max(first_y, second_y)
    right = min(first_x + first_width, second_x + second_width)
    bottom = min(first_y + first_height, second_y + second_height)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = first_width * first_height + second_width * second_height - intersection
    return intersection / union if union > 0 else 0.0


def match_boxes(haar_boxes, yunet_boxes, iou_threshold=DEFAULT_IOU_THRESHOLD):
    possible_matches = sorted(
        (
            (box_iou(haar_box, yunet_box), haar_index, yunet_index)
            for haar_index, haar_box in enumerate(haar_boxes)
            for yunet_index, yunet_box in enumerate(yunet_boxes)
        ),
        reverse=True,
    )

    matches = []
    matched_haar = set()
    matched_yunet = set()
    for overlap, haar_index, yunet_index in possible_matches:
        if overlap < iou_threshold:
            break
        if haar_index in matched_haar or yunet_index in matched_yunet:
            continue
        matched_haar.add(haar_index)
        matched_yunet.add(yunet_index)
        matches.append((haar_index, yunet_index, overlap))

    unmatched_haar = [
        index for index in range(len(haar_boxes)) if index not in matched_haar
    ]
    unmatched_yunet = [
        index for index in range(len(yunet_boxes)) if index not in matched_yunet
    ]
    return matches, unmatched_haar, unmatched_yunet


def _resolve_frame_path(frame_path, recording_id):
    source_path = Path(frame_path)
    if not source_path.is_file():
        source_path = FRAMES_DIR / recording_id / source_path.name
    if not source_path.is_file():
        raise FileNotFoundError(f"Could not find frame: {source_path}")
    return source_path


def _yunet_detection(face, image_width, image_height):
    x, y, width, height = (float(value) for value in face[:4])
    confidence = float(face[-1])
    if not all(math.isfinite(value) for value in (x, y, width, height, confidence)):
        raise ValueError(f"YuNet returned non-finite detection values: {face}")
    if not 0 <= confidence <= 1:
        raise ValueError(f"YuNet returned invalid confidence: {confidence}")

    left = max(0, math.floor(x))
    top = max(0, math.floor(y))
    right = min(image_width, math.ceil(x + width))
    bottom = min(image_height, math.ceil(y + height))
    if right <= left or bottom <= top:
        raise ValueError(f"YuNet returned an empty or out-of-frame box: {face}")
    return [left, top, right - left, bottom - top], confidence


def refine_faces(
    recording_id,
    confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
    iou_threshold=DEFAULT_IOU_THRESHOLD,
):
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1")
    if not 0 <= iou_threshold <= 1:
        raise ValueError("IoU threshold must be between 0 and 1")
    if not YUNET_MODEL_PATH.is_file():
        raise FileNotFoundError(f"YuNet model not found: {YUNET_MODEL_PATH}")

    labels_path = METADATA_DIR / f"{recording_id}_faces.json"
    with labels_path.open() as labels_file:
        labels = json.load(labels_file)
    source_frames = labels.get("frames")
    if not isinstance(source_frames, dict) or not source_frames:
        raise ValueError(f"Expected a non-empty 'frames' object in {labels_path}")

    detector = cv.FaceDetectorYN.create(
        str(YUNET_MODEL_PATH),
        "",
        (320, 320),
        confidence_threshold,
        0.3,
        5000,
    )
    accepted_frames = {}
    review_queue = {}

    for frame_path, haar_boxes in source_frames.items():
        source_path = _resolve_frame_path(frame_path, recording_id)
        image = cv.imread(str(source_path))
        if image is None:
            raise ValueError(f"Could not read frame: {source_path}")

        image_height, image_width = image.shape[:2]
        detector.setInputSize((image_width, image_height))
        _, faces = detector.detect(image)
        yunet_detections = []
        if faces is not None:
            yunet_detections = [
                _yunet_detection(face, image_width, image_height)
                for face in faces
            ]
        yunet_boxes = [box for box, _ in yunet_detections]
        matches, unmatched_haar, unmatched_yunet = match_boxes(
            haar_boxes,
            yunet_boxes,
            iou_threshold,
        )

        if matches and not unmatched_haar and not unmatched_yunet:
            accepted_frames[str(source_path)] = [
                yunet_boxes[yunet_index]
                for _, yunet_index, _ in matches
            ]
            continue

        if not haar_boxes and not yunet_boxes:
            status = "no_detection"
        else:
            status = "disagreement"
        review_queue[str(source_path)] = {
            "status": status,
            "haar_boxes": haar_boxes,
            "yunet_detections": [
                {"box": box, "confidence": confidence}
                for box, confidence in yunet_detections
            ],
            "matches": [
                {
                    "haar_box": haar_boxes[haar_index],
                    "yunet_box": yunet_boxes[yunet_index],
                    "iou": overlap,
                }
                for haar_index, yunet_index, overlap in matches
            ],
            "unmatched_haar_boxes": [
                haar_boxes[index] for index in unmatched_haar
            ],
            "unmatched_yunet_boxes": [
                yunet_detections[index]
                for index in unmatched_yunet
            ],
        }

    output = {
        "recording_id": recording_id,
        "method": "Haar and YuNet agreement",
        "yunet_model": YUNET_MODEL_PATH.name,
        "confidence_threshold": confidence_threshold,
        "iou_threshold": iou_threshold,
        "frames": accepted_frames,
        "review_queue": review_queue,
        "summary": {
            "source_frames": len(source_frames),
            "consensus_frames": len(accepted_frames),
            "frames_for_review": len(review_queue),
            "no_detection_frames": sum(
                item["status"] == "no_detection"
                for item in review_queue.values()
            ),
        },
    }

    output_path = METADATA_DIR / f"{recording_id}_faces_refined.json"
    with output_path.open("w") as output_file:
        json.dump(output, output_file, indent=2)

    summary = output["summary"]
    print(
        f"[{recording_id}] {summary['consensus_frames']} consensus frames; "
        f"{summary['frames_for_review']} need review "
        f"({summary['no_detection_frames']} with no detections). "
        f"Saved candidates to {output_path}"
    )
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Create separate candidate face labels from Haar/YuNet agreement."
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--recording-id", help="recording ID to refine")
    selection.add_argument(
        "--all",
        action="store_true",
        help="refine every recording with face labels",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="minimum YuNet confidence (default: 0.7)",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=DEFAULT_IOU_THRESHOLD,
        help="minimum box overlap for detector agreement (default: 0.35)",
    )
    args = parser.parse_args()

    recording_ids = (
        list_recordings() if args.all else [args.recording_id]
    )
    if not recording_ids:
        raise SystemExit("No recordings found")
    for recording_id in recording_ids:
        refine_faces(
            recording_id,
            confidence_threshold=args.confidence_threshold,
            iou_threshold=args.iou_threshold,
        )


if __name__ == "__main__":
    main()
