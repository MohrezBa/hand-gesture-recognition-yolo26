# Real-Time Hand Gesture Recognition with YOLO26


A real-time **15-class hand gesture detection** system built with **Ultralytics YOLO26** (`YOLO26n` and `YOLO26s`). Trained on a self-collected dataset using MediaPipe auto-labeling, exported to **ONNX**, and deployed on an RTX 3050 6GB GPU at up to **114.4 FPS**.

---

## Project Overview

This project builds a complete hand gesture object detection pipeline that locates the hand(s) in real time and classifies 15 distinct gestures.

- **Self-collected dataset** labeled automatically with MediaPipe and cleaned via visual inspection.
- **Model comparison** between `YOLO26n` (2.39M params) and `YOLO26s` (9.47M params) via transfer learning.
- **ONNX Runtime GPU deployment** benchmarked on 495 unseen test images and tested live on a webcam.

---

## Supported 15 Hand Gestures

The model detects **15 gesture classes** (merging `Stop Sign` and `Extended Thumb` into `stop_sign`) plus a negative background class (`99_background`) to reduce false positives.

<p align="center">
  <img src="assets/gestures.png" alt="15 Supported Hand Gestures" width="520" />
</p>


---

## Dataset Collection & Auto-Labeling Pipeline

The entire dataset was recorded locally on a 720p / 30 FPS webcam and processed in four steps:

### 1. Video Recording
- **Train videos (`v1`, `v2`):** Recorded per class at varying distances, angles, and screen positions for the `train` split.
- **Evaluation video (`val_v3`):** Recorded separately per class exclusively for `val` and `test` to avoid data leakage.
- **Both hands included:** Single-hand gestures were recorded using both the **right and left hands**.
- **Background clips (`99_background`):** Empty scenes and non-gesture frames with empty `.txt` labels to prevent false detections.

### 2. Automated Labeling (`extract_and_label.py`)
- Uses **MediaPipe Tasks (`vision.HandLandmarker`)** to detect 21 hand landmarks per hand and convert them into padded YOLO bounding boxes `(cx, cy, w, h)`.
- Automatically merges both hands into one bounding box for two-handed gestures (`wave` and `steepling_hands`).
- Saves annotated thumbnails in `preview_check/` for quick visual verification.

### 3. Leakage-Free Temporal Splitting (`assign_val_test_split`)
- `train` and `val`/`test` are separated strictly at the **video level** (`v1`/`v2` vs. `val_v3`).
- Each `val_v3` video is split into two halves; from each half, the first **65%** goes to `val` and the last **35%** goes to `test`, with 3 buffer frames skipped at each boundary to prevent temporal overlap.

### 4. Visual Quality Control (`sync_dataset.py`)
- Blurry or misaligned frames (**44 images**) were deleted after inspecting `preview_check/`, and `sync_dataset.py` automatically removed their matching images and `.txt` labels.

### Dataset Summary

| Split | Source Videos | Raw Extracted | Approx. Share | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Train** | `v1` + `v2` | 4,539 | ~75.7% | 252–292 per gesture + 303 background |
| **Validation** | `val_v3` (65% per half) | 965 | ~16.1% | 52–67 per class |
| **Test** | `val_v3` (35% per half) | 495 | ~8.2% | 27–34 per class (466 gestures + 29 backgrounds) |
| **Total** | — | **5,999 → 5,955** | **100%** | **44 noisy frames removed via QC** |

<p align="center">
  <img src="assets/labels.jpg" alt="Dataset Label Distribution" width="680" />
</p>


---

## Model Architecture & Training Strategy

Both **`YOLO26n`** and **`YOLO26s`** were fine-tuned from COCO-pretrained weights using **Transfer Learning** at `imgsz=640`:

- **Environment:** NVIDIA GeForce RTX 3050 6GB Laptop GPU, Python 3.14, PyTorch `2.11.0+cu128`, Ultralytics `8.4`, ONNX `1.24`, ONNX Runtime GPU `1.26` (`CUDAExecutionProvider`), `onnxslim`.
- **Gesture-Safe Augmentations:**

| Parameter | Value | Reason |
| :--- | :---: | :--- |
| `fliplr` | `0.5` | Horizontal flip naturally augments left/right hand variation |
| `degrees` | `10.0` | Handles slight ±10° wrist tilt |
| `flipud` | `0.0` | Disabled so `thumbs_up` is never flipped into `thumbs_down` |

- **Training Summary:**
  - **`YOLO26s`:** 50 epochs (1.43h), best checkpoint at **Epoch 46** (`val mAP@50 = 0.990`, `mAP@50-95 = 0.816`).
  - **`YOLO26n`:** 36 epochs with EarlyStopping (`patience=15`, 0.58h), best checkpoint at **Epoch 21** (`val mAP@50 = 0.998`, `mAP@50-95 = 0.818`).

---

## Benchmark Results

Both models were exported to **ONNX** (simplified with `onnxslim`, input `(1, 3, 640, 640)` → output `(1, 19, 8400)`) and evaluated on all **495 unseen test images** on the RTX 3050 6GB GPU:

| Model | Format | Params | GFLOPs | File Size | Test Precision | Test Recall | Test mAP@50 | Test mAP@50-95 | Latency | Speed (FPS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO26n** | `.pt` | 2.39M | 5.4 | 5.19 MB | 0.987 | 0.959 | **0.997** | 0.816 | 9.12 ms | 109.7 |
| **YOLO26n** | `.onnx` | 2.39M | 5.4 | 9.41 MB | 0.965 | 0.965 | 0.994 | 0.812 | **8.74 ms** | **114.4** |
| **YOLO26s** | `.pt` | 9.47M | 20.8 | 19.37 MB | 0.972 | **0.985** | 0.989 | 0.827 | 17.25 ms | 58.0 |
| **YOLO26s** | `.onnx` | 9.47M | 20.8 | 36.41 MB | **0.979** | **0.985** | 0.988 | **0.831** | 17.40 ms | 57.5 |

<p align="center">
  <img src="assets/model_comparison.png" alt="YOLO26n vs YOLO26s Benchmark" width="820" />
</p>

### Key Takeaways
- **Real-Time Ready:** Both models run well above the 30 FPS webcam threshold (`57.5–114.4 FPS`).
- **Speed vs. Accuracy:** `YOLO26n (.onnx)` is **~2× faster** (114.4 FPS) and **~3.9× smaller** (9.41 MB), making it ideal for lightweight or edge devices. `YOLO26s (.onnx)` delivers the highest box localization accuracy (`mAP@50-95 = 0.831`) while still running at **57.5 FPS**.
- **Clean ONNX Export:** Exporting to ONNX preserves accuracy with no meaningful drop, while removing the PyTorch dependency. (`.onnx` files are ~2× larger than `.pt` because they store FP32 weights instead of FP16.)

---

## Training Progress

<p align="center">
  <img src="assets/training_curves_comparison.png" alt="Training Curves Comparison" width="820" />
</p>

*(Per-model training curves and normalized test confusion matrices are also available in the `assets/` folder.)*

---

## Real-Time Webcam Inference

`webcam_demo.py` runs the exported **`.onnx`** model live on a webcam (`cv2.VideoCapture(0)`) or video file:
- **Smoothed FPS HUD** using Exponential Moving Average (EMA).
- **Live confidence control:** Press **`+`** / **`-`** to adjust `conf` on the fly, and **`q`** or **`ESC`** to exit.

---

## Project Structure

```text
├── extract_and_label.py   # MediaPipe auto-labeling & leakage-free train/val/test splitting
├── sync_dataset.py        # Syncs image/label deletions after preview_check inspection
├── train.py               # Transfer learning script for YOLO26n / YOLO26s
├── export_model.py        # ONNX export (with onnxslim) & PyTorch vs. ONNX benchmarking
├── webcam_demo.py         # Real-time ONNX webcam demo with smoothed FPS & +/- conf controls
├── plot_comparison.py     # Generates benchmark & training comparison charts
├── assets/                # Gesture chart, benchmark plots, training curves & confusion matrices
├── requirements.txt       # Python dependencies
└── .gitignore             # Excludes raw_videos/, dataset/, runs/, weights & local IDE files
```

---

## Quick Start

1. **Install dependencies** (install PyTorch with CUDA from [pytorch.org](https://pytorch.org/get-started/locally/) first):
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the webcam demo** (set `MODEL_PATH` in `webcam_demo.py` to your `.onnx` model):
   ```bash
   python webcam_demo.py
   ```
3. **Reproduce the full pipeline** (download [`hand_landmarker.task`](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) and place videos in `raw_videos/`):
   ```bash
   python extract_and_label.py
   python sync_dataset.py
   python train.py
   python export_model.py
   python plot_comparison.py
   ```
