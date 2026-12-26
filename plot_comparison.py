import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ================= Paths & Measured Benchmark Data =================
ASSETS_DIR = "assets"
NANO_CSV = r"runs/detect/runs/detect/hand_gesture_yolo26n/results.csv"
SMALL_CSV = r"runs/detect/runs/detect/hand_gesture_yolo26s/results.csv"

BENCHMARKS = {
    "labels": ["YOLO26n\n(.pt)", "YOLO26n\n(.onnx)", "YOLO26s\n(.pt)", "YOLO26s\n(.onnx)"],
    "size_mb": [5.19, 9.41, 19.37, 36.41],
    "latency_ms": [9.12, 8.74, 17.25, 17.40],
    "fps": [109.7, 114.4, 58.0, 57.5],
    "map50": [0.9967, 0.9936, 0.9891, 0.9876],
    "map50_95": [0.8159, 0.8119, 0.8269, 0.8312],
}

COLORS = ["#2563EB", "#60A5FA", "#059669", "#34D399"]


def plot_benchmark_dashboard():
    """Generate a 2x2 benchmark comparison figure for YOLO26n vs YOLO26s."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)
    fig.suptitle(
        "YOLO26n vs. YOLO26s — Hand Gesture Recognition Benchmark (RTX 3050 6GB)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(BENCHMARKS["labels"]))

    # 1. Test Accuracy (mAP@50 & mAP@50-95)
    ax = axes[0, 0]
    width = 0.36
    bars1 = ax.bar(x - width / 2, BENCHMARKS["map50"], width, label="Test mAP@50", color="#1D4ED8")
    bars2 = ax.bar(x + width / 2, BENCHMARKS["map50_95"], width, label="Test mAP@50-95", color="#10B981")
    ax.set_title("Test Set Accuracy (495 Unseen Images)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(BENCHMARKS["labels"], fontsize=9)
    ax.set_ylim(0.70, 1.04)
    ax.set_ylabel("Score")
    ax.legend(loc="lower right")
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    # 2. Inference Speed (FPS)
    ax = axes[0, 1]
    bars = ax.bar(x, BENCHMARKS["fps"], color=COLORS, width=0.55)
    ax.set_title("Inference Speed (Higher is Better)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(BENCHMARKS["labels"], fontsize=9)
    ax.set_ylim(0, 135)
    ax.set_ylabel("Frames Per Second (FPS)")
    ax.axhline(30, color="#DC2626", linestyle="--", linewidth=1.2, label="Real-Time Webcam (30 FPS)")
    ax.legend(loc="upper right")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # 3. Model Size (MB)
    ax = axes[1, 0]
    bars = ax.bar(x, BENCHMARKS["size_mb"], color=COLORS, width=0.55)
    ax.set_title("Model File Size (Lower is Better)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(BENCHMARKS["labels"], fontsize=9)
    ax.set_ylim(0, 44)
    ax.set_ylabel("Size (MB)")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.2f} MB", ha="center", va="bottom", fontsize=9)

    # 4. Accuracy vs. Speed Trade-off (ONNX & PyTorch)
    ax = axes[1, 1]
    sizes = [s * 18 for s in BENCHMARKS["size_mb"]]
    ax.scatter(BENCHMARKS["fps"], BENCHMARKS["map50_95"], s=sizes, c=COLORS, alpha=0.85, edgecolors="black", linewidth=1.2)
    offsets = [(0, 10), (-12, -18), (6, 10), (6, -16)]
    for i, label in enumerate(BENCHMARKS["labels"]):
        clean_lbl = label.replace("\n", " ")
        ax.annotate(
            clean_lbl,
            (BENCHMARKS["fps"][i], BENCHMARKS["map50_95"][i]),
            textcoords="offset points",
            xytext=offsets[i],
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_title("Speed vs. Localization Accuracy (Bubble = Size)", fontweight="bold")
    ax.set_xlabel("Inference Speed (FPS)")
    ax.set_ylabel("Test mAP@50-95")
    ax.set_xlim(40, 130)
    ax.set_ylim(0.800, 0.842)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(ASSETS_DIR, "model_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved benchmark chart to: {out_path}")


def plot_training_curves():
    """Plot validation mAP@50, mAP@50-95, and cls_loss curves from both results.csv files."""
    if not (os.path.exists(NANO_CSV) and os.path.exists(SMALL_CSV)):
        print("[WARN] results.csv not found for one or both runs; skipping training curves.")
        return

    df_n = pd.read_csv(NANO_CSV)
    df_s = pd.read_csv(SMALL_CSV)
    df_n.columns = df_n.columns.str.strip()
    df_s.columns = df_s.columns.str.strip()

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)
    fig.suptitle("Training Progress Comparison: YOLO26n vs. YOLO26s", fontsize=13, fontweight="bold")

    metrics = [
        ("metrics/mAP50(B)", "Validation mAP@50", "mAP@50"),
        ("metrics/mAP50-95(B)", "Validation mAP@50-95", "mAP@50-95"),
        ("val/cls_loss", "Validation Classification Loss", "Loss"),
    ]

    for ax, (col, title, ylabel) in zip(axes, metrics):
        if col in df_n.columns and col in df_s.columns:
            ax.plot(df_n["epoch"], df_n[col], label="YOLO26n (EarlyStop @36)", color="#2563EB", linewidth=2)
            ax.plot(df_s["epoch"], df_s[col], label="YOLO26s (50 Epochs)", color="#059669", linewidth=2)
            ax.set_title(title, fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(ASSETS_DIR, "training_curves_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved training curves chart to: {out_path}")


def main():
    os.makedirs(ASSETS_DIR, exist_ok=True)
    plot_benchmark_dashboard()
    plot_training_curves()


if __name__ == "__main__":
    main()