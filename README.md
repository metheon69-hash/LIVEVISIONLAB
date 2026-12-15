# LiveVisionLab

LiveVisionLab is an end-to-end face-detection data pipeline written in Python.
It captures webcam recordings, extracts sampled frames, generates face boxes
with several detectors, keeps only conservative detector consensus,
converts those boxes to YOLO labels, and prepares a training dataset for
YOLOv8 in Google Colab.

This project detects **faces**, not identities. It does not recognize a person,
store a person's identity, or perform face matching.

> **Important:** detector-generated labels are pseudo-labels. The current
> pipeline is designed to produce a usable provisional dataset, not to claim
> verified real-world accuracy. A separate manually reviewed benchmark should
> be used for independent evaluation.

---

## Contents

- [What the project does](#what-the-project-does)
- [Non-technical overview](#non-technical-overview)
- [System architecture](#system-architecture)
- [End-to-end workflow](#end-to-end-workflow)
- [How face consensus works](#how-face-consensus-works)
- [Repository structure](#repository-structure)
- [File-by-file reference](#file-by-file-reference)
- [Data and file formats](#data-and-file-formats)
- [Installation](#installation)
- [Running the pipeline](#running-the-pipeline)
- [Training in Google Colab](#training-in-google-colab)
- [Benchmark and evaluation](#benchmark-and-evaluation)
- [Testing](#testing)
- [Privacy, limitations, and safety](#privacy-limitations-and-safety)
- [Technology summary](#technology-summary)

---

## What the project does

LiveVisionLab turns raw webcam video into a YOLO face-detection dataset:

1. Records an MP4 video from a webcam or uses existing recordings.
2. Samples frames from each video.
3. Runs a Haar cascade to produce initial face boxes.
4. Runs YuNet to compare against the Haar boxes.
5. Sends only unresolved frames to MediaPipe BlazeFace.
6. Builds consensus labels when detectors agree.
7. Excludes unresolved disagreements.
8. Creates train/validation YOLO folders.
9. Trains and validates YOLOv8 in Colab.

The pipeline is intentionally conservative: if detectors do not completely
agree, that frame is left out of the training dataset rather than guessing.

---

## Non-technical overview

Think of the project as a quality-controlled labeling factory.

The raw input is a video. The system takes pictures from that video at a
regular interval. Three face detectors inspect those pictures:

- **Haar** gives a fast first opinion.
- **YuNet** gives a second opinion.
- **MediaPipe** is called only when the first two opinions disagree or cannot
  find a face.

A picture is accepted as training data only when the relevant detectors agree
about the face boxes. If they disagree, the picture is flagged and excluded.
This reduces the chance of teaching the YOLO model from a clearly incorrect
box.

The accepted pictures and boxes are copied into a YOLO dataset. YOLO learns
from the training recording(s), while a separate recording is held out for
validation. The result is a model that detects faces in images, but it is not
a model that identifies who the person is.

---

## System architecture

### Architecture diagram

```mermaid
flowchart LR
    A[Webcam or existing MP4] --> B[Capture / recording metadata]
    B --> C[Frame sampler]
    C --> D[Haar face detector]
    D --> E[YuNet face detector]
    E --> F{Haar and YuNet<br/>complete agreement?}
    F -->|Yes| G[Accepted Haar/YuNet labels]
    F -->|No| H[Review queue]
    H --> I[MediaPipe BlazeFace<br/>review frames only]
    I --> J{YuNet and MediaPipe<br/>complete agreement?}
    J -->|Yes| K[Additional consensus labels]
    J -->|No| L[Remain unresolved<br/>excluded from training]
    G --> M[Consensus JSON]
    K --> M
    M --> N[YOLO dataset builder]
    N --> O[Train / validation folders]
    O --> P[YOLOv8 training in Colab]
    P --> Q[Best model weights]
```

### Layered architecture

#### 1. Capture and metadata layer

- `capture.py` opens webcam camera index `0`.
- `data_layer.py` writes and reads JSON recording metadata.
- `paths.py` defines all project directories.

The capture layer records an MP4 and creates metadata such as:

- recording ID
- filename
- timestamp
- duration
- source frame count
- writer FPS
- actual FPS
- resolution
- camera index

#### 2. Frame extraction layer

- `extract_frame.py` reads the MP4.
- It saves every Nth frame as a JPG.
- The default sampling step is `5`.

For example, `--frame-step 5` saves frames `0, 5, 10, 15, ...`.

#### 3. Detector layer

The project uses three face detectors:

| Detector | File | Purpose |
|---|---|---|
| Haar cascade | `src/detect.py` | Fast initial face boxes |
| YuNet | `src/refine_faces.py` | Second opinion and refinement |
| MediaPipe BlazeFace | `src/detect_mediapipe.py` | Third opinion on unresolved frames |

#### 4. Consensus layer

- `refine_faces.py` compares Haar and YuNet boxes using IoU.
- `build_consensus.py` compares YuNet and MediaPipe boxes for the review queue.
- Frames with complete agreement become candidate labels.
- Unresolved frames remain in a review queue and are excluded from training.

#### 5. Dataset layer

- `prepare_yolo.py` validates boxes, normalizes coordinates, copies images,
  writes YOLO label files, and creates `data.yaml`.
- It uses recording-level train/validation splitting.
- The newest recording is kept in training; an older recording is selected
  for validation.
- A provisional benchmark can be copied into the dataset, but no test split
  is created until the benchmark is fully manually verified.

#### 6. Training and evaluation layer

- `train_yolo.ipynb` runs in Google Colab.
- It uses a T4 GPU, YOLOv8 nano, and a 640-pixel training size.
- It can load previous best weights from Google Drive.
- It evaluates on the validation split or, when available, the verified test
  split.

#### 7. Review and visualization layer

- `visualize.py` draws detector boxes on images.
- It also includes an interactive benchmark reviewer for manually checking
  selected frames.

---

## End-to-end workflow

### Step 1: Capture or register a recording

The main pipeline can capture a new webcam recording:

```bash
python src/main.py --capture --duration 10
```

The capture code:

1. Opens camera `0`.
2. Creates a timestamped MP4 filename.
3. Writes frames using `mp4v`.
4. Stores the writer FPS as `29`.
5. Records actual elapsed time and frame count.
6. Writes `data/metadata/<recording_id>.json`.

The main pipeline can also process existing registered recordings without
capturing:

```bash
python src/main.py
```

### Step 2: Extract sampled frames

For each recording, `main.py` checks whether the expected frame count already
exists.

- The expected count is calculated from the metadata frame count and
  `--frame-step`.
- Existing frames are reused if their count is correct.
- If there are no frames, `extract_frame.py` creates them.
- If a folder exists but has the wrong count, the pipeline stops instead of
  silently mixing old and new sampling settings.

### Step 3: Run Haar detection

`detect.py` reads all JPG frames and uses OpenCV's:

```text
haarcascade_frontalface_default.xml
```

The Haar settings are:

- `scaleFactor = 1.1`
- `minNeighbors = 5`

The detector runs with multiprocessing. Output is written to:

```text
data/metadata/<recording_id>_faces.json
```

### Step 4: Compare Haar and YuNet

`refine_faces.py` loads the Haar sidecar and runs OpenCV YuNet:

```text
models/face_detection_yunet_2023mar.onnx
```

The current settings are:

- YuNet confidence threshold: `0.7`
- IoU threshold: `0.35`
- NMS threshold: `0.3`
- top K: `5000`

For each frame:

1. Haar boxes are loaded.
2. YuNet returns detected boxes and confidence scores.
3. Boxes are greedily matched using IoU.
4. A frame is accepted only when every Haar box is matched to one YuNet box
   and every YuNet box is matched to one Haar box.
5. Frames with unmatched boxes, missing detections, or disagreement are placed
   in `review_queue`.

The result is:

```text
data/metadata/<recording_id>_faces_refined.json
```

### Step 5: Run MediaPipe on review frames

MediaPipe is intentionally isolated in a separate environment. It runs only on
the frames in the YuNet/Haar review queue.

The model is:

```text
models/blaze_face_short_range.tflite
```

The current settings are:

- MediaPipe confidence threshold: `0.5`
- IoU threshold: `0.35`

The result is:

```text
data/metadata/<recording_id>_faces_mediapipe.json
```

This sidecar includes:

- boxes
- per-detection confidence scores
- summary counts
- comparison counts for Haar and YuNet

### Step 6: Build three-detector consensus

`build_consensus.py` starts with all accepted Haar/YuNet frames.

For each unresolved frame:

1. Read YuNet detections from the refined review queue.
2. Read MediaPipe boxes from the MediaPipe sidecar.
3. Match YuNet and MediaPipe boxes using IoU.
4. Accept the frame only if there is a complete one-to-one match with no
   unmatched YuNet or MediaPipe boxes.
5. Keep unresolved frames in the consensus review queue.

The result is:

```text
data/metadata/<recording_id>_faces_consensus.json
```

### Step 7: Create the YOLO dataset

`prepare_yolo.py` reads all consensus sidecars and creates:

```text
final_refined_dataset/
├── data.yaml
├── benchmark_30_annotations.json
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

Each accepted frame becomes:

- one copied JPG
- one matching TXT label file

The image and label filenames are the same except for their extensions.

### Step 8: Promote the final dataset

`main.py` does not write directly into the final folder.

It:

1. Builds the dataset in a temporary staging directory.
2. Checks that `data.yaml` exists.
3. Checks that train/validation image and label sets match.
4. Changes the dataset root in `data.yaml` to the Colab path.
5. Renames an existing final dataset to a timestamped backup.
6. Moves the staging dataset into `final_refined_dataset`.
7. Restores the backup if promotion fails.

This prevents a partially generated dataset from replacing the last working
dataset.

---

## How face consensus works

### Box format

Every detector output uses pixel-space boxes:

```text
[x, y, width, height]
```

- `x`: left coordinate
- `y`: top coordinate
- `width`: box width
- `height`: box height

### IoU matching

Intersection-over-union measures how much two boxes overlap:

```text
IoU = intersection area / union area
```

The current threshold is `0.35`.

The matching algorithm:

1. Creates every possible pair of boxes.
2. Sorts pairs by IoU from highest to lowest.
3. Accepts pairs at or above `0.35`.
4. Ensures each box is used only once.

This is a greedy matching process. It is intentionally simple and
deterministic.

### Acceptance rules

#### Haar + YuNet

A frame becomes accepted only if:

- both detectors have detections,
- every Haar box matches a YuNet box,
- every YuNet box matches a Haar box,
- no box remains unmatched.

If both detectors find no face, that frame is placed in the review queue with
status `no_detection`.

#### YuNet + MediaPipe

For each flagged frame:

- YuNet boxes are read from the refined review queue.
- MediaPipe boxes are read from the MediaPipe sidecar.
- The frame is accepted only if YuNet and MediaPipe have complete one-to-one
  agreement.
- A frame with no YuNet detections is not accepted by this stage.

### Why unresolved frames are excluded

The pipeline uses a conservative rule:

> If the available detectors cannot completely agree, do not use the frame as
> a training label.

This avoids turning a detector disagreement into a confident pseudo-label.
The cost is that some usable frames are discarded.

---

## Repository structure

```text
LiveVisionLab/
├── src/
│   ├── main.py
│   ├── capture.py
│   ├── data_layer.py
│   ├── paths.py
│   ├── extract_frame.py
│   ├── detect.py
│   ├── refine_faces.py
│   ├── detect_mediapipe.py
│   ├── build_consensus.py
│   ├── prepare_yolo.py
│   ├── visualize.py
│   ├── fps_test.py
│   └── untils.py
├── tests/
│   └── test_main.py
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   ├── blaze_face_short_range.tflite
│   ├── LICENSE
│   └── MEDIAPIPE_LICENSE.txt
├── requirements-mediapipe.txt
├── train_yolo.ipynb
└── README.md
```

Runtime data directories are created automatically:

```text
data/
├── recordings/
├── metadata/
├── frames/
├── review_samples/
└── visualized/

final_refined_dataset/
```

These directories can become large and may contain personal recordings or
frames. They should not be shared without checking privacy and consent.

---

## File-by-file reference

### `src/main.py`

The primary orchestration entry point.

Responsibilities:

- parse command-line arguments
- optionally capture a new recording
- discover registered recordings
- validate source videos
- extract/reuse frames
- run/reuse Haar labels
- run/reuse refined labels
- run/reuse MediaPipe labels
- run/reuse consensus labels
- build and validate the final dataset
- archive the previous final dataset

Key command-line options:

```text
--capture
--duration <seconds>
--frame-step <N>
--output-dir <directory>
--mediapipe-python <python executable>
```

### `src/capture.py`

Captures a webcam recording.

- camera: index `0`
- preview: mirrored OpenCV window
- writer codec: `mp4v`
- writer FPS: `29`
- stop keys: `q` or `ESC`
- duration: command-line duration or interactive prompt

It creates the recording metadata through `data_layer.register_recording()`.

### `src/data_layer.py`

The project has a simple JSON-based data layer.

- `register_recording()` writes metadata.
- `load_metadata()` reads metadata.
- `list_recordings()` discovers recording IDs from metadata JSON files.

It does not use a database.

### `src/paths.py`

Defines all project paths relative to the repository root:

- `PROJECT_ROOT`
- `DATA_DIR`
- `RECORDINGS_DIR`
- `METADATA_DIR`
- `FRAMES_DIR`
- `VISUALIZED_DIR`

It creates required directories during import.

### `src/extract_frame.py`

Reads a recording and saves sampled frames.

- default step: `5`
- output: `frame_0000.jpg`, `frame_0001.jpg`, ...
- frame numbering is based on the saved sample sequence, not the original
  video frame number.

### `src/detect.py`

Runs Haar face detection using multiprocessing.

- grayscale conversion
- `detectMultiScale`
- scale factor `1.1`
- minimum neighbors `5`
- one worker process per frame batch

### `src/refine_faces.py`

Runs YuNet and compares it with Haar.

It also contains:

- `box_iou()`
- `match_boxes()`
- YuNet detection validation
- review queue creation
- accepted/refined sidecar creation

### `src/detect_mediapipe.py`

Runs MediaPipe BlazeFace on review frames.

It:

- loads the TFLite model
- converts BGR images to RGB
- creates a MediaPipe `FaceDetector`
- saves boxes and confidence scores
- compares MediaPipe boxes to Haar/YuNet candidates

It is intended to run in a separate Python environment because MediaPipe and
the main OpenCV environment can have dependency conflicts.

### `src/build_consensus.py`

Combines existing Haar/YuNet consensus with complete YuNet/MediaPipe agreement.

It creates a separate consensus sidecar and does not modify the source
Haar, refined, or MediaPipe files.

### `src/prepare_yolo.py`

Converts accepted face boxes into YOLO label files.

It:

- validates pixel boxes
- calculates normalized YOLO coordinates
- checks image dimensions
- copies images
- writes TXT labels
- creates train/validation split directories
- creates `data.yaml`
- excludes benchmark frames and nearby frame indices
- supports provisional and fully verified benchmark behavior

YOLO label format:

```text
0 x_center y_center width height
```

All coordinates are normalized to `[0, 1]`.

### `src/visualize.py`

Creates annotated frame images and provides a benchmark review UI.

The review UI supports:

- left-drag to draw a box
- right-click to remove a box
- `p` to use the proposed box
- `1`, `2`, `3` to use Haar, YuNet, or MediaPipe boxes
- `0` to confirm no face
- `x` to clear
- `s` to save
- `n` / `b` to move through frames
- `q` / `ESC` to quit

### `src/fps_test.py`

Standalone webcam FPS test.

It:

- prompts for duration
- opens camera `0`
- displays a mirrored preview
- reports frame count and average FPS

### `src/untils.py`

Contains `get_duration()`, a small interactive positive-number prompt.

The filename is intentionally preserved because it is used by existing imports.

### `tests/test_main.py`

Focused unit tests for:

- consensus generation with no unresolved frames
- final dataset promotion
- previous dataset backup
- pipeline stage order
- validation recording selection

---

## Data and file formats

### Recording metadata

`data/metadata/<recording_id>.json`:

```json
{
  "id": "recording_id",
  "filename": "recording_id.mp4",
  "timestamp": "ISO timestamp",
  "duration_s": 10.0,
  "frames": 279,
  "fps_writer": 29,
  "fps_actual": 27.8,
  "resolution": [1920, 1080],
  "camera": 0,
  "notes": ""
}
```

### Detector sidecars

```text
<recording_id>_faces.json
<recording_id>_faces_refined.json
<recording_id>_faces_mediapipe.json
<recording_id>_faces_consensus.json
```

The main object in each sidecar is a `frames` dictionary:

```json
{
  "frames": {
    "/path/to/frame_0000.jpg": [
      [x, y, width, height]
    ]
  }
}
```

The refined and consensus files also contain `review_queue`.

### YOLO label file

For an image with one face:

```text
0 0.512345 0.421234 0.187000 0.341000
```

The fields are:

```text
class_id x_center y_center width height
```

The class ID is `0`, and the class name is `"face"`.

### `data.yaml`

```yaml
path: /content/final_refined_dataset
train: images/train
val: images/val
nc: 1
names: ["face"]
```

The path is changed to `/content/final_refined_dataset` for Colab.

---

## Installation

### Recommended local environment

Python 3.9 or newer is recommended.

Create a virtual environment:

```bash
cd /path/to/LiveVisionLab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install opencv-python numpy
```

The main environment needs OpenCV support for:

- `cv2.VideoCapture`
- `cv2.VideoWriter`
- `cv2.CascadeClassifier`
- `cv2.FaceDetectorYN`

### MediaPipe environment

MediaPipe is optional until the pipeline encounters a review queue.

Create a separate environment:

```bash
python3 -m venv .venv-mediapipe
source .venv-mediapipe/bin/activate
python -m pip install -r requirements-mediapipe.txt
```

The current MediaPipe requirement is:

```text
mediapipe==1.2.3
```

The main pipeline can call that environment through:

```bash
--mediapipe-python .venv-mediapipe/bin/python
```

This avoids forcing MediaPipe and the main OpenCV environment to share one
Python environment.

---

## Running the pipeline

Run from the repository root.

### Process all registered recordings

```bash
.venv/bin/python src/main.py
```

### Capture a new recording and process everything

```bash
.venv/bin/python src/main.py \
  --capture \
  --duration 10 \
  --mediapipe-python .venv-mediapipe/bin/python
```

### Change frame sampling

```bash
.venv/bin/python src/main.py --frame-step 10
```

### Write a separate output dataset

```bash
.venv/bin/python src/main.py \
  --output-dir custom_dataset \
  --mediapipe-python .venv-mediapipe/bin/python
```

### Run individual stages

Extract frames:

```bash
.venv/bin/python src/extract_frame.py
```

Run Haar detection:

```bash
.venv/bin/python src/detect.py
```

Refine all recordings:

```bash
.venv/bin/python src/refine_faces.py --all
```

Run MediaPipe on all review queues:

```bash
.venv-mediapipe/bin/python src/detect_mediapipe.py --all
```

Build consensus:

```bash
.venv/bin/python src/build_consensus.py --all
```

Prepare a consensus dataset:

```bash
.venv/bin/python src/prepare_yolo.py \
  --labels-source consensus \
  --allow-provisional
```

Visualize consensus boxes:

```bash
.venv/bin/python src/visualize.py <recording_id> --source consensus
```

Open the benchmark reviewer:

```bash
.venv/bin/python src/visualize.py --review-benchmark
```

Run the webcam FPS test:

```bash
.venv/bin/python src/fps_test.py
```

---

## Training in Google Colab

`train_yolo.ipynb` contains the Colab workflow.

The notebook:

1. Checks for a GPU.
2. Loads the dataset from Google Drive or a prepared runtime location.
3. Checks the dataset and benchmark status.
4. Installs Ultralytics.
5. Loads previous best weights if available.
6. Trains YOLOv8 nano for 50 epochs.
7. Saves the best model to Google Drive.
8. Evaluates the model.

The current training settings are:

- model: `yolov8n.pt`
- epochs: `50`
- image size: `640`
- device: GPU `0`
- workers: `2`

The notebook can continue from:

```text
My Drive/LiveVisionLab/models/latest_best.pt
```

It also keeps dated copies:

```text
My Drive/LiveVisionLab/models/best_<timestamp>.pt
```

This is **fine-tuning from previous weights**, not exact resume of the prior
epoch/optimizer state.

---

## Benchmark and evaluation

The project includes a benchmark workflow intended to separate:

- detector agreement
- manually verified accuracy

The benchmark file is:

```text
data/review_samples/benchmark_30_annotations.json
```

Its `verified_boxes` field is the ground-truth candidate. `[]` means a human
confirmed that no face is present.

The benchmark is ready only when:

- `status == "manually_verified"`
- the frame list is non-empty
- every frame has a non-null `verified_boxes` value

When the benchmark is incomplete:

- the pipeline still builds a provisional train/validation dataset
- validation scores describe agreement with detector pseudo-labels
- those scores must not be called real accuracy

When the benchmark is complete:

- benchmark frames and nearby sampled indices are excluded from training
- a test split is created
- Colab evaluates on the test split

The default benchmark exclusion gap is five sampled frame indices on each side
of every benchmark frame.

---

## Testing

Run from the repository root:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The current tests cover:

- consensus creation when no review queue remains
- final dataset staging and promotion
- previous dataset backup
- pipeline stage order
- newest-recording validation split selection

Tests use temporary directories and mocked paths so they do not overwrite
real recordings or datasets.

---

## Privacy, limitations, and safety

### Privacy

The pipeline records webcam video and creates face-containing frames. Before
sharing a repository or dataset:

- obtain consent from recorded people
- remove personal recordings and frames
- avoid publishing metadata with timestamps or camera details
- check local privacy laws and platform terms
- do not upload private data to Colab or Drive without authorization

### Data quality

- Detector agreement is not human ground truth.
- Haar, YuNet, and MediaPipe can all make the same mistake.
- The pipeline does not verify identity.
- The project has no person-level class.
- Unresolved frames are excluded, which can create selection bias.
- The dataset may contain limited camera angles, environments, and subjects.
- Validation may measure pseudo-label agreement rather than real accuracy.

### Generalization

The model should be tested on:

- new people
- new camera positions
- new lighting
- new backgrounds
- partially visible faces
- side profiles
- small faces
- occlusion
- motion blur

Do not claim strong generalization from a small or same-environment dataset.

### Dataset splitting

The consensus builder chooses one older recording for validation and keeps the
newest recording in training. This is a recording-level split:

- frames from one recording stay together
- the model does not train on the validation recording
- temporal neighboring frames may still be similar

This is a simple split, not a randomized frame-level split.

### Model and license notes

The repository includes detector assets and license files:

- YuNet model and MIT license
- MediaPipe BlazeFace model and Apache license text

Review the applicable licenses and model terms before redistribution or
commercial use.

---

## Technology summary

| Area | Technology |
|---|---|
| Language | Python |
| Video and image processing | OpenCV |
| Initial detector | Haar cascade |
| Second detector | YuNet ONNX |
| Third detector | MediaPipe BlazeFace TFLite |
| Consensus matching | IoU-based greedy matching |
| Dataset format | YOLO TXT labels + `data.yaml` |
| Training framework | Ultralytics YOLOv8 |
| Training environment | Google Colab with NVIDIA T4 |
| Persistent model storage | Google Drive |
| Metadata storage | JSON files |
| Tests | Python `unittest` |

---

## Project status

This repository is a working experimental pipeline, not a production face
identification service.

Its strengths are:

- clear staged architecture
- reproducible sidecar files
- conservative detector consensus
- recording-level dataset splitting
- dataset validation
- staged dataset promotion
- previous dataset backup
- isolated MediaPipe environment
- optional Colab training

Its next quality gates should be:

1. Complete manual benchmark verification.
2. Generate a verified test split.
3. Evaluate on unseen people and environments.
4. Add stronger dataset documentation.
5. Add formal dependency manifests.
6. Add CI tests for detector and dataset behavior.
