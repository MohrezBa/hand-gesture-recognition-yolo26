import glob
import os
import shutil
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ================= Configuration =================
RAW_VIDEOS_DIR = "raw_videos"
DATASET_DIR = "dataset"
PREVIEW_DIR = "preview_check"
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

SAMPLE_FPS = 3.0            # Sample ~3 frames per second (~90 for 30s, ~180 for 60s)
MAX_SAMPLES_PER_VIDEO = 220 # Upper cap per video to keep classes balanced
PADDING_RATIO = 0.15        # 15% bounding-box padding around landmarks
MIN_CONFIDENCE = 0.45       # Hand detection confidence threshold
TRIM_SECONDS = 1.0          # Seconds trimmed from start and end of each video
VAL_PREFIX = "val_"         # Videos starting with this prefix go to val/test
SAVE_PREVIEW = True         # Save annotated copies for quick visual inspection

CLASSES = [
    ("00_wave", "wave"),
    ("01_thumbs_up", "thumbs_up"),
    ("02_thumbs_down", "thumbs_down"),
    ("03_victory", "victory"),
    ("04_rock_on", "rock_on"),
    ("05_stop_sign", "stop_sign"),
    ("06_pointing", "pointing"),
    ("07_ok_sign", "ok_sign"),
    ("08_come_here", "come_here"),
    ("09_shaka", "shaka"),
    ("10_knocking_fist", "knocking_fist"),
    ("11_pinching", "pinching"),
    ("12_hush", "hush"),
    ("13_fingers_crossed", "fingers_crossed"),
    ("14_steepling_hands", "steepling_hands"),
]

TWO_HAND_FOLDERS = {"00_wave", "14_steepling_hands"}
VIDEO_EXTS = ("*.mp4", "*.avi", "*.mov", "*.mkv")


def ensure_model():
    """Download the MediaPipe HandLandmarker model once if missing."""
    if not os.path.exists(MODEL_PATH):
        print(f"[INFO] Downloading {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[INFO] Model downloaded successfully.")


def reset_output_dirs():
    """Clean previous outputs and create fresh train/val/test directories."""
    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)
    if SAVE_PREVIEW and os.path.exists(PREVIEW_DIR):
        shutil.rmtree(PREVIEW_DIR)

    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(DATASET_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DIR, "labels", split), exist_ok=True)
    if SAVE_PREVIEW:
        os.makedirs(PREVIEW_DIR, exist_ok=True)


def get_yolo_bbox(hands_landmarks, padding=PADDING_RATIO):
    """Compute a normalized YOLO bounding box (cx, cy, w, h) covering all detected hands."""
    xs = [lm.x for hand in hands_landmarks for lm in hand]
    ys = [lm.y for hand in hands_landmarks for lm in hand]

    x_min, x_max = max(0.0, min(xs)), min(1.0, max(xs))
    y_min, y_max = max(0.0, min(ys)), min(1.0, max(ys))

    pad_w = (x_max - x_min) * padding
    pad_h = (y_max - y_min) * padding

    x_min = max(0.0, x_min - pad_w)
    x_max = min(1.0, x_max + pad_w)
    y_min = max(0.0, y_min - pad_h)
    y_max = min(1.0, y_max + pad_h)

    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    w = x_max - x_min
    h = y_max - y_min
    return cx, cy, w, h, (x_min, y_min, x_max, y_max)


def assign_val_test_split(idx, total):
    """
    Split val_ videos into val (65%) and test (35%) using contiguous blocks
    from both halves (right/left hand), skipping 3 buffer frames at boundaries.
    """
    if total < 10:
        return "val"
    half = total // 2
    local_idx = idx if idx < half else idx - half
    local_len = half if idx < half else total - half
    cut = int(local_len * 0.65)

    if local_idx < cut - 1:
        return "val"
    if local_idx >= cut + 2:
        return "test"
    return None


def process_video(video_path, class_id, class_name, folder_name, detector, is_background=False):
    """Sample frames from a video, run MediaPipe hand detection, and write YOLO files."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Failed to open video: {video_path}")
        return {"train": 0, "val": 0, "test": 0}

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = int(fps * TRIM_SECONDS)
    end_frame = max(start_frame + 1, total_frames - int(fps * TRIM_SECONDS))

    usable_frames = end_frame - start_frame
    usable_seconds = usable_frames / fps
    target_samples = min(MAX_SAMPLES_PER_VIDEO, max(10, int(usable_seconds * SAMPLE_FPS)))
    step = max(1, usable_frames // target_samples)

    valid_items = []
    frame_idx = start_frame

    while frame_idx < end_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        if is_background:
            valid_items.append((frame_idx, frame, None))
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)
            hands_list = result.hand_landmarks

            expected_hands = 2 if folder_name in TWO_HAND_FOLDERS else 1
            if len(hands_list) == expected_hands:
                bbox_data = get_yolo_bbox(hands_list)
                valid_items.append((frame_idx, frame, bbox_data))

        frame_idx += step

    cap.release()

    video_name = os.path.basename(video_path)
    video_stem = os.path.splitext(video_name)[0]
    is_val_video = video_name.lower().startswith(VAL_PREFIX)

    counts = {"train": 0, "val": 0, "test": 0}
    total_valid = len(valid_items)

    if SAVE_PREVIEW and not is_background:
        os.makedirs(os.path.join(PREVIEW_DIR, folder_name), exist_ok=True)

    for i, (f_idx, frame, bbox_data) in enumerate(valid_items):
        split = assign_val_test_split(i, total_valid) if is_val_video else "train"
        if split is None:
            continue

        file_base = f"{class_name}_{video_stem}_f{f_idx:05d}"
        img_out = os.path.join(DATASET_DIR, "images", split, f"{file_base}.jpg")
        lbl_out = os.path.join(DATASET_DIR, "labels", split, f"{file_base}.txt")

        # Save clean raw image (no annotations drawn)
        cv2.imwrite(img_out, frame)

        # Save YOLO label file
        if is_background:
            open(lbl_out, "w", encoding="utf-8").close()
        else:
            cx, cy, bw, bh, (x1, y1, x2, y2) = bbox_data
            with open(lbl_out, "w", encoding="utf-8") as f:
                f.write(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

            if SAVE_PREVIEW:
                vis = frame.copy()
                h_img, w_img, _ = vis.shape
                cv2.rectangle(
                    vis,
                    (int(x1 * w_img), int(y1 * h_img)),
                    (int(x2 * w_img), int(y2 * h_img)),
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    vis,
                    f"{class_name} ({split})",
                    (int(x1 * w_img), max(25, int(y1 * h_img) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.imwrite(os.path.join(PREVIEW_DIR, folder_name, f"{file_base}.jpg"), vis)

        counts[split] += 1

    return counts


def write_data_yaml():
    """Generate YOLO data.yaml with train, val, and test paths."""
    yaml_path = os.path.join(DATASET_DIR, "data.yaml")
    abs_dataset = os.path.abspath(DATASET_DIR).replace("\\", "/")
    lines = [
        f"path: {abs_dataset}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(CLASSES)}",
        "names:",
    ]
    for idx, (_, name) in enumerate(CLASSES):
        lines.append(f"  {idx}: {name}")

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[INFO] Generated {yaml_path}")


def main():
    ensure_model()
    reset_output_dirs()

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=MIN_CONFIDENCE,
        min_hand_presence_confidence=MIN_CONFIDENCE,
    )

    print("\n[INFO] Extracting frames and generating YOLO dataset...")
    print("-" * 66)
    totals = {"train": 0, "val": 0, "test": 0}

    with vision.HandLandmarker.create_from_options(options) as detector:
        for class_id, (folder_name, class_name) in enumerate(CLASSES):
            folder_path = os.path.join(RAW_VIDEOS_DIR, folder_name)
            videos = []
            for ext in VIDEO_EXTS:
                videos.extend(glob.glob(os.path.join(folder_path, ext)))

            c_counts = {"train": 0, "val": 0, "test": 0}
            for v in sorted(videos):
                res = process_video(v, class_id, class_name, folder_name, detector)
                for k in c_counts:
                    c_counts[k] += res[k]

            for k in totals:
                totals[k] += c_counts[k]
            print(
                f"{folder_name:<22} | train: {c_counts['train']:4d} | "
                f"val: {c_counts['val']:3d} | test: {c_counts['test']:3d}"
            )

        # Process background videos if available
        bg_folder = os.path.join(RAW_VIDEOS_DIR, "99_background")
        if os.path.exists(bg_folder):
            bg_videos = []
            for ext in VIDEO_EXTS:
                bg_videos.extend(glob.glob(os.path.join(bg_folder, ext)))
            b_counts = {"train": 0, "val": 0, "test": 0}
            for v in sorted(bg_videos):
                res = process_video(v, -1, "bg", "99_background", detector, is_background=True)
                for k in b_counts:
                    b_counts[k] += res[k]
            for k in totals:
                totals[k] += b_counts[k]
            print(
                f"{'99_background':<22} | train: {b_counts['train']:4d} | "
                f"val: {b_counts['val']:3d} | test: {b_counts['test']:3d}"
            )

    print("-" * 66)
    print(
        f"{'TOTAL':<22} | train: {totals['train']:4d} | "
        f"val: {totals['val']:3d} | test: {totals['test']:3d}"
    )
    write_data_yaml()


if __name__ == "__main__":
    main()