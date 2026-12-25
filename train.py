import os
import torch
from ultralytics import YOLO

# ================= Training Configuration =================
DATA_YAML = os.path.abspath("dataset/data.yaml")
MODEL_VARIANT = "yolo26s.pt"   # Options: "yolo26n.pt", "yolo26s.pt", "yolo26m.pt", "yolo26l.pt"
EPOCHS = 50
IMG_SIZE = 640
PATIENCE = 15                  # Early stopping patience
WORKERS = 4                    # DataLoader workers

# Safe batch sizes tuned for RTX 3050 6GB VRAM
BATCH_SIZE_MAP = {
    "yolo26n.pt": 16,
    "yolo26s.pt": 12,
    "yolo26m.pt": 8,
    "yolo26l.pt": 4,
}


def train_and_evaluate():
    """Fine-tune a pretrained YOLO26 model (transfer learning) and evaluate on the test split."""
    if not os.path.exists(DATA_YAML):
        raise FileNotFoundError(f"Dataset config not found: {DATA_YAML}")

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    batch_size = BATCH_SIZE_MAP.get(MODEL_VARIANT, 8)
    run_name = f"hand_gesture_{os.path.splitext(MODEL_VARIANT)[0]}"

    print("=" * 60)
    print(f"[INFO] Device       : {device_name} (device={device})")
    print(f"[INFO] Model        : {MODEL_VARIANT} (Transfer Learning)")
    print(f"[INFO] Batch Size   : {batch_size} | Image Size: {IMG_SIZE}")
    print(f"[INFO] Epochs       : {EPOCHS} (Early Stopping Patience: {PATIENCE})")
    print(f"[INFO] Run Name     : {run_name}")
    print("=" * 60)

    # Load pretrained YOLO26 checkpoint
    model = YOLO(MODEL_VARIANT)

    # Train with gesture-safe augmentations (no vertical flip, limited rotation)
    train_results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=batch_size,
        device=device,
        workers=WORKERS,
        patience=PATIENCE,
        amp=True,
        plots=True,
        project="runs/detect",
        name=run_name,
        exist_ok=False,
        # Augmentation settings
        flipud=0.0,       # Disabled: preserves thumbs_up vs. thumbs_down orientation
        fliplr=0.5,       # Enabled: mirrors right/left hand symmetry for 15-class setup
        degrees=10.0,     # Mild rotation only
        translate=0.1,
        scale=0.4,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.35,
    )

    best_weights = os.path.join(str(train_results.save_dir), "weights", "best.pt")
    print(f"\n[INFO] Training finished. Best weights saved at: {best_weights}")

    # Evaluate best checkpoint on the held-out test split
    print("\n[INFO] Evaluating best model on the test split...")
    best_model = YOLO(best_weights)
    metrics = best_model.val(
        data=DATA_YAML,
        split="test",
        imgsz=IMG_SIZE,
        batch=batch_size,
        device=device,
        plots=True,
        project="runs/detect",
        name=f"{run_name}_test",
    )

    print("\n" + "=" * 60)
    print(f"[RESULT] Test mAP@50    : {metrics.box.map50:.4f}")
    print(f"[RESULT] Test mAP@50-95 : {metrics.box.map:.4f}")
    print(f"[RESULT] Test Precision : {metrics.box.mp:.4f}")
    print(f"[RESULT] Test Recall    : {metrics.box.mr:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    train_and_evaluate()