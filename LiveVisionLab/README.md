# LiveVisionLab

A computer-vision pipeline for collecting webcam recordings, extracting
frames, generating face-detection candidates with OpenCV Haar, YuNet, and
MediaPipe, building conservative detector consensus, and preparing a YOLO
dataset.

This portfolio copy contains the pipeline and required detector assets, but
does not contain personal recordings, frames, annotations, generated datasets,
or trained model weights.

## Pipeline overview

1. Capture MP4 recordings and register recording metadata.
2. Sample video frames at a configurable interval.
3. Generate Haar face-detection boxes.
4. Compare Haar and YuNet detections using intersection-over-union (IoU).
5. Run MediaPipe BlazeFace on frames that need review.
6. Accept complete YuNet/MediaPipe agreement as additional candidate labels;
   leave unresolved disagreements out of the training dataset.
7. Convert accepted pixel boxes into YOLO labels and split by recording.
8. Optionally upload the generated dataset to Colab and train YOLOv8.

Detector agreement creates **pseudo-labels**, not ground truth. Evaluation
against those labels measures agreement with the detectors; it is not an
independent accuracy measurement. Manually verify a separate benchmark before
making accuracy claims.

## Project layout

- `src/` — capture, extraction, detectors, consensus, review, and dataset code
- `tests/` — focused unit tests
- `models/` — YuNet and MediaPipe detector assets with their license files
- `train_yolo.ipynb` — Colab training workflow; outputs are cleared in this copy
- `requirements.txt` — core local Python dependency
- `requirements-mediapipe.txt` — isolated MediaPipe dependency

## Local setup

Use Python 3.9 or newer and install the core dependency:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the unit tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Capture a recording and process registered recordings:

```bash
python src/main.py --capture --duration 10
```

If MediaPipe is needed for review frames, install it in an isolated compatible
Python environment using `requirements-mediapipe.txt`, then pass that
environment's Python executable:

```bash
python src/main.py --capture --duration 10 \
  --mediapipe-python /path/to/mediapipe/python
```

The pipeline writes recordings, frames, and metadata below `data/`, and builds
the dataset in `final_refined_dataset/`. Those data directories are intentionally
not included in this portfolio copy.

## Colab training

The notebook expects a prepared `final_refined_dataset.zip` in Google Drive at
`My Drive/LiveVisionLab/final_refined_dataset.zip`. It copies and extracts the
dataset in the Colab runtime and saves model checkpoints in the Drive folder
`My Drive/LiveVisionLab/models/`. Provide your own recordings, labels, and
dataset; none are included here.

The included detector assets are accompanied by their upstream license files.
Review those licenses and any applicable dataset/model terms before
redistribution or commercial use.
