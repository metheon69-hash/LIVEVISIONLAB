import argparse
import importlib.util
import json
import math
import os
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

from build_consensus import build_consensus
from capture import run_capture
from data_layer import list_recordings, load_metadata
from detect import detect_faces
from extract_frame import extract_frames
from paths import FRAMES_DIR, METADATA_DIR, PROJECT_ROOT, RECORDINGS_DIR
from prepare_yolo import prepare_dataset
from refine_faces import refine_faces

FINAL_DATASET_DIR = PROJECT_ROOT / "final_refined_dataset"


def _read_json(path):
    with Path(path).open(encoding="utf-8") as source_file:
        return json.load(source_file)


def _frame_names(frames):
    return {path.name for path in frames}


def _sidecar_matches(path, expected_names, required_sections=("frames",)):
    path = Path(path)
    if not path.is_file():
        return False

    try:
        sidecar = _read_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read existing sidecar {path}: {exc}") from exc
    if not isinstance(sidecar, dict):
        raise ValueError(f"Expected a JSON object in {path}")

    sections = []
    for section in required_sections:
        values = sidecar.get(section)
        if not isinstance(values, dict):
            raise ValueError(f"Expected a {section!r} object in {path}")
        sections.append(values)

    actual_names = {
        Path(frame_path).name
        for section in sections
        for frame_path in section
    }
    if actual_names != expected_names:
        raise ValueError(
            f"Existing sidecar does not cover the current frames: {path}. "
            "Move the stale sidecar aside before rerunning."
        )
    return True


def _ensure_frames(recording_id, frame_step):
    metadata = load_metadata(recording_id)
    raw_frame_count = metadata.get("frames")
    if not isinstance(raw_frame_count, int) or raw_frame_count < 1:
        raise ValueError(f"Invalid source frame count for recording {recording_id}")
    expected_count = math.ceil(raw_frame_count / frame_step)
    frames_dir = FRAMES_DIR / recording_id
    frames = sorted(frames_dir.glob("frame_*.jpg"))

    if frames:
        if len(frames) != expected_count:
            raise ValueError(
                f"{frames_dir} contains {len(frames)} frames; expected "
                f"{expected_count} for --frame-step {frame_step}. "
                "Move the old frame folder aside before rerunning."
            )
        print(f"[{recording_id}] Reusing {len(frames)} extracted frames")
        return frames

    extract_frames(recording_id, step=frame_step)
    frames = sorted(frames_dir.glob("frame_*.jpg"))
    if len(frames) != expected_count:
        raise ValueError(
            f"Frame extraction produced {len(frames)} images; expected {expected_count} "
            f"for recording {recording_id}"
        )
    return frames


def _ensure_haar_labels(recording_id, expected_names):
    labels_path = METADATA_DIR / f"{recording_id}_faces.json"
    if labels_path.exists():
        if _sidecar_matches(labels_path, expected_names):
            print(f"[{recording_id}] Reusing Haar labels")
            return labels_path
    return detect_faces(recording_id)


def _ensure_refined_labels(recording_id, expected_names):
    labels_path = METADATA_DIR / f"{recording_id}_faces_refined.json"
    if labels_path.exists():
        if _sidecar_matches(
            labels_path,
            expected_names,
            required_sections=("frames", "review_queue"),
        ):
            print(f"[{recording_id}] Reusing Haar/YuNet candidates")
            return labels_path
    return refine_faces(recording_id)


def _run_mediapipe(recording_id, python_executable=None):
    if python_executable:
        script_path = Path(__file__).with_name("detect_mediapipe.py")
        subprocess.run(
            [
                python_executable,
                str(script_path),
                "--recording-id",
                recording_id,
            ],
            check=True,
            cwd=PROJECT_ROOT,
        )
        return

    if importlib.util.find_spec("mediapipe") is None:
        raise RuntimeError(
            "MediaPipe is needed for unresolved frames, but is not installed in "
            "this Python environment. Install requirements-mediapipe.txt in its "
            "isolated environment, then pass that environment's Python with "
            "--mediapipe-python."
        )

    from detect_mediapipe import detect_review_frames

    detect_review_frames(recording_id)


def _ensure_mediapipe_labels(recording_id, refined_path, python_executable=None):
    refined = _read_json(refined_path)
    review_queue = refined["review_queue"]
    if not isinstance(review_queue, dict):
        raise ValueError(f"Expected a 'review_queue' object in {refined_path}")
    if not review_queue:
        print(f"[{recording_id}] No flagged frames; skipping MediaPipe")
        return

    review_names = _frame_names(Path(frame_path) for frame_path in review_queue)
    labels_path = METADATA_DIR / f"{recording_id}_faces_mediapipe.json"
    if labels_path.exists():
        if _sidecar_matches(labels_path, review_names):
            print(f"[{recording_id}] Reusing MediaPipe candidates")
            return
    _run_mediapipe(recording_id, python_executable)
    _sidecar_matches(labels_path, review_names)


def _ensure_consensus_labels(recording_id, expected_names):
    labels_path = METADATA_DIR / f"{recording_id}_faces_consensus.json"
    if labels_path.exists():
        if _sidecar_matches(
            labels_path,
            expected_names,
            required_sections=("frames", "review_queue"),
        ):
            print(f"[{recording_id}] Reusing consensus candidates")
            return labels_path
    return build_consensus(recording_id, overwrite=labels_path.exists())


def _backup_path():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = FINAL_DATASET_DIR.with_name(
        f"{FINAL_DATASET_DIR.name}_backup_{timestamp}"
    )
    suffix = 1
    while candidate.exists():
        candidate = FINAL_DATASET_DIR.with_name(
            f"{FINAL_DATASET_DIR.name}_backup_{timestamp}_{suffix}"
        )
        suffix += 1
    return candidate


def _validate_dataset(dataset_dir):
    dataset_dir = Path(dataset_dir)
    if not (dataset_dir / "data.yaml").is_file():
        raise ValueError(f"Dataset config is missing from {dataset_dir}")

    for split in ("train", "val", "test"):
        image_dir = dataset_dir / "images" / split
        label_dir = dataset_dir / "labels" / split
        if not image_dir.exists() and not label_dir.exists():
            continue
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise ValueError(f"Incomplete {split} split in {dataset_dir}")

        images = {
            image.stem
            for image in image_dir.iterdir()
            if image.suffix.lower() in {".jpg", ".jpeg", ".png"}
        }
        labels = {label.stem for label in label_dir.glob("*.txt")}
        if not images or images != labels:
            raise ValueError(
                f"Invalid {split} split in {dataset_dir}: "
                f"{len(images)} images and {len(labels)} labels"
            )

    for required_split in ("train", "val"):
        if not (dataset_dir / "images" / required_split).is_dir():
            raise ValueError(f"Required {required_split} split is missing in {dataset_dir}")


def _write_colab_dataset_root(dataset_dir, final_dir):
    data_yaml_path = Path(dataset_dir) / "data.yaml"
    data_yaml = data_yaml_path.read_text(encoding="utf-8")
    staging_root = f"path: /content/{Path(dataset_dir).name}\n"
    if staging_root not in data_yaml:
        raise ValueError(f"Could not update Colab dataset path in {data_yaml_path}")
    data_yaml_path.write_text(
        data_yaml.replace(staging_root, f"path: /content/{final_dir.name}\n", 1),
        encoding="utf-8",
    )


def _prepare_final_dataset():
    final_dir = FINAL_DATASET_DIR
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    if final_dir.exists() and not final_dir.is_dir():
        raise NotADirectoryError(f"Final dataset path is not a directory: {final_dir}")

    with tempfile.TemporaryDirectory(
        prefix=f".{final_dir.name}_staging_",
        dir=final_dir.parent,
    ) as temporary_directory:
        staging_dir = Path(temporary_directory)
        prepare_dataset(
            dataset_dir=staging_dir,
            labels_source="consensus",
            allow_provisional=True,
        )
        _validate_dataset(staging_dir)
        _write_colab_dataset_root(staging_dir, final_dir)

        backup_dir = None
        if final_dir.exists():
            backup_dir = _backup_path()
            os.replace(final_dir, backup_dir)

        try:
            os.replace(staging_dir, final_dir)
        except OSError:
            if backup_dir is not None and backup_dir.exists():
                os.replace(backup_dir, final_dir)
            raise

    if backup_dir is not None:
        print(f"Previous final dataset archived at: {backup_dir}")
    return final_dir


def run_training_pipeline(
    recording_ids,
    frame_step=5,
    output_dir=None,
    mediapipe_python=None,
):
    if not recording_ids:
        raise SystemExit("No recordings found. Add videos before running the pipeline.")

    for recording_id in recording_ids:
        recording_metadata = load_metadata(recording_id)
        video_path = RECORDINGS_DIR / recording_metadata["filename"]
        if not video_path.is_file():
            raise FileNotFoundError(f"Recording video not found: {video_path}")

        print(f"\n[{recording_id}] Preparing source frames and labels")
        frames = _ensure_frames(recording_id, frame_step)
        expected_names = _frame_names(frames)
        _ensure_haar_labels(recording_id, expected_names)
        refined_path = _ensure_refined_labels(recording_id, expected_names)
        _ensure_mediapipe_labels(
            recording_id,
            refined_path,
            python_executable=mediapipe_python,
        )
        _ensure_consensus_labels(recording_id, expected_names)

    if output_dir is None:
        dataset_dir = _prepare_final_dataset()
    else:
        dataset_dir = prepare_dataset(
            dataset_dir=Path(output_dir),
            labels_source="consensus",
            allow_provisional=True,
        )
        _validate_dataset(dataset_dir)
    print(
        f"\nTraining-ready provisional dataset: {dataset_dir}\n"
        "Unresolved detector disagreements are excluded. Any validation score "
        "is pseudo-label agreement, not verified accuracy."
    )
    return dataset_dir


def _positive_int(value):
    try:
        step = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("frame step must be an integer") from exc
    if step < 1:
        raise argparse.ArgumentTypeError("frame step must be at least 1")
    return step


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Process all registered recordings through frame extraction, "
            "face-label consensus, and YOLO dataset preparation."
        )
    )
    parser.add_argument(
        "--frame-step",
        type=_positive_int,
        default=5,
        help="save every Nth video frame (default: 5)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "write a separate dataset to this directory instead of updating "
            "final_refined_dataset"
        ),
    )
    parser.add_argument(
        "--mediapipe-python",
        help=(
            "Python executable from the isolated MediaPipe environment; only "
            "needed when flagged frames exist and no matching MediaPipe sidecar "
            "is already available"
        ),
    )
    parser.add_argument(
        "--capture",
        action="store_true",
        help="record one new webcam video before processing all recordings",
    )
    parser.add_argument(
        "--duration",
        type=float,
        help="new webcam recording duration in seconds (requires --capture)",
    )
    args = parser.parse_args()
    if args.duration is not None and not args.capture:
        parser.error("--duration requires --capture")
    if args.duration is not None and (
        not math.isfinite(args.duration) or args.duration <= 0
    ):
        parser.error("--duration must be a finite number greater than zero")

    recording_ids = list_recordings()
    if args.capture:
        new_recording_id = run_capture(args.duration)
        if new_recording_id not in recording_ids:
            recording_ids.append(new_recording_id)

    run_training_pipeline(
        recording_ids,
        frame_step=args.frame_step,
        output_dir=args.output_dir,
        mediapipe_python=args.mediapipe_python,
    )


if __name__ == "__main__":
    main()
