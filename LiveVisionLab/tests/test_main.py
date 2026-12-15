import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import build_consensus
import main
import prepare_yolo


class ConsensusTests(unittest.TestCase):
    def test_builds_from_refined_accepts_when_no_frames_need_review(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            metadata_dir = Path(temporary_directory)
            refined_path = metadata_dir / "recording_faces_refined.json"
            refined_path.write_text(
                json.dumps(
                    {
                        "frames": {"frame_0000.jpg": [[1, 2, 3, 4]]},
                        "review_queue": {},
                    }
                ),
                encoding="utf-8",
            )

            with patch("build_consensus.METADATA_DIR", metadata_dir):
                output_path = build_consensus.build_consensus("recording")

            output = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(output["frames"], {"frame_0000.jpg": [[1, 2, 3, 4]]})
            self.assertEqual(output["summary"]["frames_for_review"], 0)


class TrainingPipelineTests(unittest.TestCase):
    def test_promotes_cumulative_dataset_and_archives_previous_final(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            final_dir = root / "final_refined_dataset"
            final_dir.mkdir()
            (final_dir / "previous.txt").write_text("keep", encoding="utf-8")

            def create_dataset(dataset_dir, **kwargs):
                self.assertEqual(
                    kwargs,
                    {"labels_source": "consensus", "allow_provisional": True},
                )
                for split in ("train", "val"):
                    image_dir = dataset_dir / "images" / split
                    label_dir = dataset_dir / "labels" / split
                    image_dir.mkdir(parents=True)
                    label_dir.mkdir(parents=True)
                    (image_dir / "sample.jpg").write_bytes(b"image")
                    (label_dir / "sample.txt").write_text("", encoding="utf-8")
                (dataset_dir / "data.yaml").write_text(
                    f"path: /content/{dataset_dir.name}\n"
                    "train: images/train\nval: images/val\n",
                    encoding="utf-8",
                )
                return dataset_dir

            with ExitStack() as stack:
                stack.enter_context(patch("main.FINAL_DATASET_DIR", final_dir))
                stack.enter_context(
                    patch("main.prepare_dataset", side_effect=create_dataset)
                )
                result = main._prepare_final_dataset()

            self.assertEqual(result, final_dir)
            self.assertTrue((final_dir / "data.yaml").is_file())
            self.assertIn(
                "path: /content/final_refined_dataset\n",
                (final_dir / "data.yaml").read_text(encoding="utf-8"),
            )
            backups = list(root.glob("final_refined_dataset_backup_*"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(
                (backups[0] / "previous.txt").read_text(encoding="utf-8"),
                "keep",
            )

    def test_runs_stages_for_each_recording_before_preparing_dataset(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for recording_id in ("recording_a", "recording_b"):
                (root / f"{recording_id}.mp4").touch()

            calls = []

            def record_stage(stage, result=None):
                def run(*args):
                    calls.append((stage, args[0]))
                    return result

                return run

            def ensure_frames(recording_id, frame_step):
                self.assertEqual(frame_step, 5)
                calls.append(("extract", recording_id))
                return [Path("frame_0000.jpg")]

            def ensure_mediapipe(recording_id, refined_path, python_executable=None):
                self.assertEqual(refined_path, "refined.json")
                self.assertIsNone(python_executable)
                calls.append(("mediapipe", recording_id))

            with ExitStack() as stack:
                stack.enter_context(patch(
                    "main.load_metadata",
                    side_effect=lambda recording_id: {
                        "filename": f"{recording_id}.mp4"
                    },
                ))
                stack.enter_context(patch("main.RECORDINGS_DIR", root))
                stack.enter_context(patch(
                    "main._ensure_frames",
                    side_effect=ensure_frames,
                ))
                stack.enter_context(patch(
                    "main._ensure_haar_labels",
                    side_effect=record_stage("haar"),
                ))
                stack.enter_context(patch(
                    "main._ensure_refined_labels",
                    side_effect=record_stage("refined", "refined.json"),
                ))
                stack.enter_context(patch(
                    "main._ensure_mediapipe_labels",
                    side_effect=ensure_mediapipe,
                ))
                stack.enter_context(patch(
                    "main._ensure_consensus_labels",
                    side_effect=record_stage("consensus"),
                ))
                prepare = stack.enter_context(
                    patch("main.prepare_dataset", return_value=root / "dataset")
                )
                stack.enter_context(patch("main._validate_dataset"))
                result = main.run_training_pipeline(
                    ["recording_a", "recording_b"],
                    output_dir=root / "dataset",
                )

        self.assertEqual(result, root / "dataset")
        self.assertEqual(
            calls,
            [
                ("extract", "recording_a"),
                ("haar", "recording_a"),
                ("refined", "recording_a"),
                ("mediapipe", "recording_a"),
                ("consensus", "recording_a"),
                ("extract", "recording_b"),
                ("haar", "recording_b"),
                ("refined", "recording_b"),
                ("mediapipe", "recording_b"),
                ("consensus", "recording_b"),
            ],
        )
        prepare.assert_called_once_with(
            dataset_dir=root / "dataset",
            labels_source="consensus",
            allow_provisional=True,
        )


class DatasetSplitTests(unittest.TestCase):
    def test_validation_can_exclude_newest_recording(self):
        frame_counts = {
            "recording_001": 5,
            "recording_002": 20,
            "recording_003": 100,
        }

        validation_recording = prepare_yolo._choose_validation_recording(
            frame_counts,
            candidate_recordings={"recording_001", "recording_002"},
        )

        self.assertEqual(validation_recording, "recording_002")


if __name__ == "__main__":
    unittest.main()
