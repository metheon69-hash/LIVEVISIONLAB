import argparse
import json

from data_layer import list_recordings
from paths import METADATA_DIR
from refine_faces import DEFAULT_IOU_THRESHOLD, match_boxes


def build_consensus(recording_id, overwrite=False):
    refined_path = METADATA_DIR / f"{recording_id}_faces_refined.json"
    mediapipe_path = METADATA_DIR / f"{recording_id}_faces_mediapipe.json"

    with refined_path.open() as labels_file:
        refined = json.load(labels_file)

    accepted_frames = refined.get("frames")
    review_queue = refined.get("review_queue")
    if not isinstance(accepted_frames, dict) or not isinstance(review_queue, dict):
        raise ValueError(f"Invalid refined labels in {refined_path}")
    if set(accepted_frames) & set(review_queue):
        raise ValueError(f"Accepted frames overlap the review queue for {recording_id}")

    mediapipe = {}
    mediapipe_frames = {}
    if review_queue:
        with mediapipe_path.open() as labels_file:
            mediapipe = json.load(labels_file)
        mediapipe_frames = mediapipe.get("frames")
        if not isinstance(mediapipe_frames, dict):
            raise ValueError(f"Invalid MediaPipe labels in {mediapipe_path}")
        if set(mediapipe_frames) != set(review_queue):
            raise ValueError(
                f"MediaPipe frames do not match the review queue for {recording_id}"
            )

    output_path = METADATA_DIR / f"{recording_id}_faces_consensus.json"
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Use --overwrite to replace it."
        )

    frames = dict(accepted_frames)
    frame_sources = {frame_path: "haar_yunet" for frame_path in accepted_frames}
    unresolved = {}

    for frame_path, review_item in review_queue.items():
        yunet_detections = review_item.get("yunet_detections")
        mediapipe_boxes = mediapipe_frames[frame_path]
        if not isinstance(yunet_detections, list) or not isinstance(
            mediapipe_boxes, list
        ):
            raise ValueError(f"Invalid detector results for {frame_path}")
        yunet_boxes = [detection["box"] for detection in yunet_detections]
        matches, unmatched_yunet, unmatched_mediapipe = match_boxes(
            yunet_boxes,
            mediapipe_boxes,
            DEFAULT_IOU_THRESHOLD,
        )

        if (
            yunet_boxes
            and matches
            and not unmatched_yunet
            and not unmatched_mediapipe
        ):
            frames[frame_path] = yunet_boxes
            frame_sources[frame_path] = "yunet_mediapipe"
        else:
            unresolved[frame_path] = review_item

    output = {
        "recording_id": recording_id,
        "method": (
            "Existing Haar/YuNet consensus plus complete YuNet/MediaPipe "
            "agreement on flagged frames"
        ),
        "iou_threshold": DEFAULT_IOU_THRESHOLD,
        "mediapipe_confidence_threshold": mediapipe.get("confidence_threshold"),
        "frames": frames,
        "frame_sources": frame_sources,
        "review_queue": unresolved,
        "summary": {
            "source_frames": len(accepted_frames) + len(review_queue),
            "previously_accepted_frames": len(accepted_frames),
            "added_consensus_frames": len(frames) - len(accepted_frames),
            "consensus_frames": len(frames),
            "frames_for_review": len(unresolved),
            "no_detection_frames": sum(
                item.get("status") == "no_detection"
                for item in unresolved.values()
            ),
        },
    }
    with output_path.open("w") as output_file:
        json.dump(output, output_file, indent=2)

    summary = output["summary"]
    print(
        f"[{recording_id}] {summary['added_consensus_frames']} added by "
        f"YuNet/MediaPipe agreement; {summary['consensus_frames']} total "
        f"candidate frames; {summary['frames_for_review']} remain flagged. "
        f"Saved separately to {output_path}"
    )
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build a separate consensus candidate without changing source labels "
            "or YOLO datasets."
        )
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--recording-id", help="recording ID to process")
    selection.add_argument(
        "--all",
        action="store_true",
        help="build consensus candidates for all recordings",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing consensus sidecar outputs",
    )
    args = parser.parse_args()

    recording_ids = list_recordings() if args.all else [args.recording_id]
    if not recording_ids:
        raise SystemExit("No recordings found")
    for recording_id in recording_ids:
        build_consensus(recording_id, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
