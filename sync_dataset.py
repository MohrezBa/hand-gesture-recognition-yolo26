import glob
import os

DATASET_DIR = "dataset"
PREVIEW_DIR = "preview_check"


def main():
    # Collect all remaining preview image stems
    kept_stems = {
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(os.path.join(PREVIEW_DIR, "*", "*.jpg"))
    }

    removed = 0
    for split in ("train", "val", "test"):
        img_dir = os.path.join(DATASET_DIR, "images", split)
        lbl_dir = os.path.join(DATASET_DIR, "labels", split)

        for img_path in glob.glob(os.path.join(img_dir, "*.jpg")):
            stem = os.path.splitext(os.path.basename(img_path))[0]
            # Never remove background images (they are not stored in preview_check)
            if stem.startswith("bg_"):
                continue

            if stem not in kept_stems:
                os.remove(img_path)
                lbl_path = os.path.join(lbl_dir, f"{stem}.txt")
                if os.path.exists(lbl_path):
                    os.remove(lbl_path)
                removed += 1

    print(f"[INFO] Sync complete. Removed {removed} image/label pairs from '{DATASET_DIR}'.")


if __name__ == "__main__":
    main()