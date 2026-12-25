import argparse
import os
import time

import numpy as np
import torch
from ultralytics import YOLO

DEFAULT_WEIGHTS = r"runs/detect/runs/detect/hand_gesture_yolo26s/weights/best.pt"
DEFAULT_DATA = os.path.abspath("dataset/data.yaml")


def get_size_mb(path):
    """Return file size in megabytes."""
    return os.path.getsize(path) / (1024 * 1024)


def benchmark_speed(model_path, imgsz=640, device=0, warmup=10, runs=50):
    """Measure average inference latency (ms) and FPS on dummy 640x640 frames."""
    model = YOLO(model_path, task="detect")
    dummy_img = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)

    for _ in range(warmup):
        model.predict(dummy_img, imgsz=imgsz, device=device, verbose=False)

    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(runs):
        model.predict(dummy_img, imgsz=imgsz, device=device, verbose=False)

    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    avg_ms = (elapsed / runs) * 1000.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    return avg_ms, fps


def export_and_compare(weights_path, export_format, imgsz, half, data_yaml, run_val):
    """Export trained YOLO26 weights and compare size, speed, and test accuracy."""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"

    print("=" * 65)
    print(f"[INFO] Source Weights : {weights_path}")
    print(f"[INFO] Target Format  : {export_format} (imgsz={imgsz}, half={half})")
    print(f"[INFO] Device         : {torch.cuda.get_device_name(0) if use_cuda else 'CPU'}")
    print("=" * 65)

    model = YOLO(weights_path)

    # Export the model for target hardware
    export_kwargs = {
        "format": export_format,
        "imgsz": imgsz,
        "device": device,
    }
    if export_format == "onnx":
        export_kwargs["simplify"] = True
    elif export_format == "engine":
        export_kwargs["half"] = half

    exported_path = str(model.export(**export_kwargs))
    print(f"\n[INFO] Export completed: {exported_path}")

    # Benchmark PyTorch (.pt) vs Exported model
    print("\n[INFO] Benchmarking inference speed...")
    pt_ms, pt_fps = benchmark_speed(weights_path, imgsz=imgsz, device=device)
    exp_ms, exp_fps = benchmark_speed(exported_path, imgsz=imgsz, device=device)

    pt_size = get_size_mb(weights_path)
    exp_size = get_size_mb(exported_path)

    print("\n" + "=" * 65)
    print(f"{'Model':<22} | {'Size (MB)':>10} | {'Latency (ms)':>12} | {'FPS':>8}")
    print("-" * 65)
    print(f"{'PyTorch (.pt)':<22} | {pt_size:>10.2f} | {pt_ms:>12.2f} | {pt_fps:>8.1f}")
    print(f"{f'Exported ({export_format})':<22} | {exp_size:>10.2f} | {exp_ms:>12.2f} | {exp_fps:>8.1f}")
    print("=" * 65)

    if run_val and os.path.exists(data_yaml):
        print(f"\n[INFO] Validating exported model ({export_format}) on test split...")
        exp_model = YOLO(exported_path, task="detect")
        metrics = exp_model.val(data=data_yaml, split="test", imgsz=imgsz, device=device, verbose=False)
        print(f"[RESULT] Exported Test mAP@50    : {metrics.box.map50:.4f}")
        print(f"[RESULT] Exported Test mAP@50-95 : {metrics.box.map:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Export YOLO26 model and benchmark performance.")
    parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS, help="Path to trained best.pt")
    parser.add_argument("--format", type=str, default="onnx", choices=["onnx", "engine", "openvino"],
                        help="Export format (onnx, engine for TensorRT, openvino)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--half", action="store_true", default=True, help="Enable FP16 for TensorRT")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA, help="Path to data.yaml")
    parser.add_argument("--val", action="store_true", help="Also run test-set validation on exported model")
    args = parser.parse_args()

    export_and_compare(args.weights, args.format, args.imgsz, args.half, args.data, args.val)


if __name__ == "__main__":
    main()