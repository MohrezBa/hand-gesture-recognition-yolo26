import argparse
import os
import time

import cv2
import torch
from ultralytics import YOLO

DEFAULT_MODEL = r"runs/detect/runs/detect/hand_gesture_yolo26s/weights/best.onnx"


def run_inference(model_path, source, conf_thresh, imgsz, save_path):
    """Run real-time hand gesture detection on a live webcam or video file."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    model = YOLO(model_path, task="detect")

    is_webcam = str(source).isdigit()
    cap = cv2.VideoCapture(int(source) if is_webcam else source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")

    if is_webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

    writer = None
    if save_path:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_path, fourcc, fps_out, (w, h))
        print(f"[INFO] Recording output video to: {save_path}")

    model_name = os.path.basename(model_path)
    print(f"[INFO] Loaded model: {model_name} on {'CUDA' if use_cuda else 'CPU'}")
    print("[INFO] Controls: Press '+' / '-' to adjust confidence | Press 'q' or ESC to quit.")

    prev_time = time.perf_counter()
    fps_smooth = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror webcam feed for natural live interaction
        if is_webcam:
            frame = cv2.flip(frame, 1)

        # Run YOLO26 inference
        results = model.predict(
            frame,
            imgsz=imgsz,
            conf=conf_thresh,
            device=device,
            verbose=False,
        )

        # Render bounding boxes and class labels
        annotated = results[0].plot(line_width=2, font_size=0.8)

        # Compute smoothed real-time FPS
        now = time.perf_counter()
        inst_fps = 1.0 / max(1e-6, now - prev_time)
        prev_time = now
        fps_smooth = inst_fps if fps_smooth == 0.0 else (0.9 * fps_smooth + 0.1 * inst_fps)

        # Draw compact status HUD in top-left corner
        hud_text = f"FPS: {fps_smooth:5.1f} | Conf: {conf_thresh:.2f} | Model: {model_name}"
        cv2.rectangle(annotated, (10, 10), (540, 48), (20, 20, 20), -1)
        cv2.putText(
            annotated,
            hud_text,
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        if writer is not None:
            writer.write(annotated)

        cv2.imshow("YOLO26 Real-Time Hand Gesture Recognition", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):  # 'q' or ESC
            break
        elif key in (ord("+"), ord("=")):
            conf_thresh = min(0.95, round(conf_thresh + 0.05, 2))
        elif key == ord("-"):
            conf_thresh = max(0.10, round(conf_thresh - 0.05, 2))

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print("[INFO] Inference session closed.")


def main():
    parser = argparse.ArgumentParser(description="Real-time YOLO26 Hand Gesture Demo.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Path to .pt, .onnx, or .engine model")
    parser.add_argument("--source", type=str, default="0", help="Webcam index (0) or path to a video file")
    parser.add_argument("--conf", type=float, default=0.50, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--save", type=str, default="", help="Optional output .mp4 path to record demo")
    args = parser.parse_args()

    run_inference(args.model, args.source, args.conf, args.imgsz, args.save)


if __name__ == "__main__":
    main()