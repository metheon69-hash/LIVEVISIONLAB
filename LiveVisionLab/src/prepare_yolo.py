import argparse
import json
import math
import re
import shutil
from pathlib import Path

import cv2 as cv

from paths import DATA_DIR, FRAMES_DIR, METADATA_DIR, PROJECT_ROOT

DATASET_DIR = PROJECT_ROOT / "yolo_dataset"
REFINED_DATASET_DIR = PROJECT_ROOT / "yolo_dataset_refined"
CONSENSUS_DATASET_DIR = PROJECT_ROOT / "yolo_dataset_consensus"
BENCHMARK_ANNOTATIONS = (
    DATA_DIR / "review_samples" / "benchmark_30_annotations.json"
)
VALIDATION_FRACTION = 0.2
DEFAULT_EXCLUSION_GAP = 5
FRAME_INDEX_PATTERN = re.compile(r"frame_(\d+)")


def convert_boxes_to_yolo(boxes, image_width, image_height):
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive")

    lines = []
    for box in boxes:
        if len(box) != 4:
            raise ValueError(f"Expected [x, y, width, height] box: {box}")

        x, y, width, height = (float(value) for value in box)
        if not all(math.isfinite(value) for value in (x, y, width, height)):
            raise ValueError(f"Box values must be finite: {box}")
        if (
            x < 0
            or y < 0
            or width <= 0
            or height <= 0
            or x + width > image_width
            or y + height > image_height
        ):
            raise ValueError(f"Box is outside the image bounds: {box}")

        x_center = (x + width / 2) / image_width
        y_center = (y + height / 2) / image_height
        normalized_width = width / image_width
        normalized_height = height / image_height
        lines.append(
            f"0 {x_center:.6f} {y_center:.6f} "
            f"{normalized_width:.6f} {normalized_height:.6f}"
        )
    return lines


def _choose_validation_recording(frame_counts, candidate_recordings=None):
    if len(frame_counts) < 2:
        raise ValueError("At least two recordings are needed for a recording-level split")

    candidates = (
        frame_counts
        if candidate_recordings is None
        else {
            recording_id: frame_counts[recording_id]
            for recording_id in candidate_recordings
            if recording_id in frame_counts
        }
    )
    if not candidates:
        raise ValueError("At least one recording must be eligible for validation")

    total_frames = sum(frame_counts.values())
    target_frames = total_frames * VALIDATION_FRACTION
    return min(
        candidates,
        key=lambda recording_id: (
            abs(candidates[recording_id] - target_frames),
            recording_id,
        ),
    )


def _resolve_frame_path(frame_path, recording_id):
    source_path = Path(frame_path)
    if not source_path.is_file():
        source_path = FRAMES_DIR / recording_id / source_path.name
    if not source_path.is_file():
        raise FileNotFoundError(f"Could not find frame: {source_path}")
    return source_path


def _frame_index(frame_path):
    match = FRAME_INDEX_PATTERN.fullmatch(Path(frame_path).stem)
    if match is None:
        raise ValueError(f"Expected a frame_NNNN image filename: {frame_path}")
    return int(match.group(1))


def _load_benchmark(annotation_path, allow_provisional=False):
    with Path(annotation_path).open(encoding="utf-8") as annotation_file:
        benchmark = json.load(annotation_file)
    benchmark_frames = benchmark.get("frames")
    if not isinstance(benchmark_frames, list) or not benchmark_frames:
        raise ValueError(f"Expected benchmark frames in {annotation_path}")
    if any(not isinstance(frame, dict) for frame in benchmark_frames):
        raise ValueError(f"Invalid benchmark frame entry in {annotation_path}")

    verified_count = sum(
        frame.get("verified_boxes") is not None for frame in benchmark_frames
    )
    is_verified = (
        benchmark.get("status") == "manually_verified"
        and verified_count == len(benchmark_frames)
    )
    if not is_verified and not allow_provisional:
        raise ValueError(
            "Consensus training requires a fully manually verified benchmark; "
            f"found {verified_count}/{len(benchmark_frames)} verified frames "
            f"with status {benchmark.get('status')!r}."
        )

    indexed_frames = {}
    for frame in benchmark_frames:
        recording_id = frame.get("recording_id")
        frame_path = frame.get("frame_path")
        if not isinstance(recording_id, str) or not isinstance(frame_path, str):
            raise ValueError(f"Invalid benchmark frame entry: {frame}")
        key = (recording_id, Path(frame_path).name)
        if key in indexed_frames:
            raise ValueError(f"Duplicate benchmark frame: {key}")
        indexed_frames[key] = (frame_path, frame["verified_boxes"])
    return benchmark, indexed_frames, is_verified


def _write_yolo_sample(frame_path, recording_id, boxes, image_dir, label_dir):
    source_path = _resolve_frame_path(frame_path, recording_id)
    image = cv.imread(str(source_path))
    if image is None:
        raise ValueError(f"Could not read frame: {source_path}")

    image_height, image_width = image.shape[:2]
    label_lines = convert_boxes_to_yolo(boxes, image_width, image_height)
    output_name = f"{recording_id}_{source_path.name}"
    output_image = image_dir / output_name
    output_label = label_dir / f"{Path(output_name).stem}.txt"
    if output_image.exists() or output_label.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing dataset sample: {output_name}"
        )
    shutil.copy2(source_path, output_image)
    output_label.write_text("\n".join(label_lines), encoding="utf-8")


def _prepare_consensus_dataset(
    dataset_dir,
    benchmark_path,
    exclusion_gap=DEFAULT_EXCLUSION_GAP,
    allow_provisional=False,
):
    if exclusion_gap < 0:
        raise ValueError("Frame exclusion gap must be non-negative")

    _, benchmark_frames, benchmark_verified = _load_benchmark(
        benchmark_path, allow_provisional=allow_provisional
    )
    exclusions = {}
    for (recording_id, _), (frame_path, _) in benchmark_frames.items():
        frame_index = _frame_index(frame_path)
        exclusions.setdefault(recording_id, set()).update(
            range(max(0, frame_index - exclusion_gap), frame_index + exclusion_gap + 1)
        )

    labels_paths = sorted(METADATA_DIR.glob("*_faces_consensus.json"))
    if not labels_paths:
        raise SystemExit(f"No consensus face-label JSON files found in {METADATA_DIR}")

    recordings = {}
    excluded_count = 0
    for labels_path in labels_paths:
        recording_id = labels_path.name.removesuffix("_faces_consensus.json")
        with labels_path.open(encoding="utf-8") as labels_file:
            labels = json.load(labels_file)
        frames = labels.get("frames")
        if not isinstance(frames, dict):
            raise ValueError(f"Expected a 'frames' object in {labels_path}")

        filtered_frames = {}
        excluded_indices = exclusions.get(recording_id, set())
        for frame_path, boxes in frames.items():
            if _frame_index(frame_path) in excluded_indices:
                excluded_count += 1
                continue
            filtered_frames[frame_path] = boxes
        if filtered_frames:
            recordings[recording_id] = filtered_frames

    if not recordings:
        raise ValueError("No consensus training frames remain after benchmark exclusions")
    frame_counts = {
        recording_id: len(frames) for recording_id, frames in recordings.items()
    }
    newest_recording = max(recordings)
    validation_candidates = set(recordings) - {newest_recording}
    validation_recording = _choose_validation_recording(
        frame_counts,
        candidate_recordings=validation_candidates,
    )

    dataset_dir = Path(dataset_dir)
    if dataset_dir.exists() and any(dataset_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty dataset directory: {dataset_dir}. "
            "Choose a new --output-dir."
        )

    split_dirs = {
        "train": (dataset_dir / "images" / "train", dataset_dir / "labels" / "train"),
        "val": (dataset_dir / "images" / "val", dataset_dir / "labels" / "val"),
    }
    if benchmark_verified:
        split_dirs["test"] = (
            dataset_dir / "images" / "test",
            dataset_dir / "labels" / "test",
        )
    for image_dir, label_dir in split_dirs.values():
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

    training_frames = 0
    for recording_id, frames in recordings.items():
        split = "val" if recording_id == validation_recording else "train"
        image_dir, label_dir = split_dirs[split]
        for frame_path, boxes in frames.items():
            _write_yolo_sample(
                frame_path, recording_id, boxes, image_dir, label_dir
            )
            training_frames += 1

    if benchmark_verified:
        test_image_dir, test_label_dir = split_dirs["test"]
        for (recording_id, _), (frame_path, boxes) in benchmark_frames.items():
            _write_yolo_sample(
                frame_path, recording_id, boxes, test_image_dir, test_label_dir
            )

    shutil.copy2(benchmark_path, dataset_dir / "benchmark_30_annotations.json")
    data_yaml = (
        f"path: /content/{dataset_dir.name}\n"
        "train: images/train\n"
        "val: images/val\n"
        + ("test: images/test\n" if benchmark_verified else "")
        + "nc: 1\n"
        + 'names: ["face"]\n'
    )
    (dataset_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")

    validation_frames = frame_counts[validation_recording]
    print(
        f"Prepared {training_frames} consensus frames and "
        f"{len(benchmark_frames) if benchmark_verified else 0} benchmark test "
        f"frames in {dataset_dir}. "
        f"Validation recording: {validation_recording} "
        f"({validation_frames} frames); excluded {excluded_count} nearby frames. "
        + (
            "Benchmark test split is manually verified."
            if benchmark_verified
            else "Validation scores will measure agreement with detector consensus, "
            "not accuracy."
        )
    )
    return dataset_dir


def prepare_dataset(
    dataset_dir=None,
    labels_source="haar",
    benchmark_path=BENCHMARK_ANNOTATIONS,
    exclusion_gap=DEFAULT_EXCLUSION_GAP,
    allow_provisional=False,
):
    if labels_source not in {"haar", "refined", "consensus"}:
        raise ValueError(f"Unsupported labels source: {labels_source}")
    if dataset_dir is None:
        dataset_dir = {
            "haar": DATASET_DIR,
            "refined": REFINED_DATASET_DIR,
            "consensus": CONSENSUS_DATASET_DIR,
        }[labels_source]
    if labels_source == "consensus":
        return _prepare_consensus_dataset(
            dataset_dir, benchmark_path, exclusion_gap, allow_provisional
        )

    labels_suffix = (
        "_faces.json" if labels_source == "haar" else "_faces_refined.json"
    )
    labels_paths = sorted(METADATA_DIR.glob(f"*{labels_suffix}"))
    if not labels_paths:
        raise SystemExit(
            f"No {labels_source} face-label JSON files found in {METADATA_DIR}"
        )

    recordings = {}
    for labels_path in labels_paths:
        recording_id = labels_path.name.removesuffix(labels_suffix)
        with labels_path.open() as labels_file:
            labels = json.load(labels_file)

        frames = labels.get("frames")
        if not isinstance(frames, dict):
            raise ValueError(f"Expected a 'frames' object in {labels_path}")
        if not frames and labels_source == "refined":
            print(f"Skipping {recording_id}: no consensus frames to train on")
            continue
        if not frames:
            raise ValueError(f"Expected non-empty frames in {labels_path}")
        recordings[recording_id] = frames

    if not recordings:
        raise ValueError(f"No usable {labels_source} labels found")

    frame_counts = {
        recording_id: len(frames) for recording_id, frames in recordings.items()
    }
    validation_recording = _choose_validation_recording(frame_counts)

    split_dirs = {
        "train": (dataset_dir / "images" / "train", dataset_dir / "labels" / "train"),
        "val": (dataset_dir / "images" / "val", dataset_dir / "labels" / "val"),
    }
    for image_dir, label_dir in split_dirs.values():
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

    total_frames = 0
    for recording_id, frames in recordings.items():
        split = "val" if recording_id == validation_recording else "train"
        image_dir, label_dir = split_dirs[split]

        for frame_path, boxes in frames.items():
            source_path = Path(frame_path)
            if not source_path.is_file():
                source_path = FRAMES_DIR / recording_id / source_path.name

            image = cv.imread(str(source_path))
            if image is None:
                raise ValueError(f"Could not read frame: {source_path}")

            image_height, image_width = image.shape[:2]
            label_lines = convert_boxes_to_yolo(boxes, image_width, image_height)
            output_name = f"{recording_id}_{source_path.name}"
            shutil.copy2(source_path, image_dir / output_name)
            (label_dir / f"{Path(output_name).stem}.txt").write_text(
                "\n".join(label_lines)
            )
            total_frames += 1

    validation_frames = frame_counts[validation_recording]
    print(
        f"Prepared {total_frames} frames in {dataset_dir}. "
        f"Validation recording: {validation_recording} "
        f"({validation_frames}/{total_frames} frames)."
    )
    config_path = dataset_dir / "data.yaml"
    if not config_path.exists():
        config_path.write_text(
            f"path: /content/{dataset_dir.name}\n"
            "train: images/train\n"
            "val: images/val\n"
            "nc: 1\n"
            'names: ["face"]\n'
        )
    return dataset_dir


def main():
    parser = argparse.ArgumentParser(
        description="Convert face-box JSON labels into a YOLO dataset."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="dataset output directory (defaults by label source)",
    )
    parser.add_argument(
        "--labels-source",
        choices=("haar", "refined", "consensus"),
        default="haar",
        help="use Haar, Haar/YuNet-refined, or three-detector consensus labels",
    )
    parser.add_argument(
        "--benchmark-path",
        type=Path,
        default=BENCHMARK_ANNOTATIONS,
        help=(
            "benchmark JSON used to exclude benchmark and nearby frames; "
            "a test split requires manual verification"
        ),
    )
    parser.add_argument(
        "--exclude-nearby-frames",
        type=int,
        default=DEFAULT_EXCLUSION_GAP,
        help=(
            "exclude this many sampled frame indices on either side of each "
            "benchmark frame (default: 5)"
        ),
    )
    parser.add_argument(
        "--allow-provisional",
        action="store_true",
        help=(
            "build a train/validation baseline before manual benchmark verification; "
            "validation scores are only detector-label agreement, not accuracy"
        ),
    )
    args = parser.parse_args()
    prepare_dataset(
        args.output_dir,
        labels_source=args.labels_source,
        benchmark_path=args.benchmark_path,
        exclusion_gap=args.exclude_nearby_frames,
        allow_provisional=args.allow_provisional,
    )


if __name__ == "__main__":
    main()
