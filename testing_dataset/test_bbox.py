import os
import cv2
import shutil
from pathlib import Path

# ==============================
# KONFIGURASI PATH
# ==============================
# INPUT_ROOT = "../dataset_light_sorted"
INPUT_ROOT = "../data_modification/normal_light_aug/"
OUTPUT_ROOT = "../data_modification/normal_light_aug/test_bbox"

# SPLITS = ["train", "val", "test"]  # otomatis proses semua split

# ==============================
# FUNGSI KONVERSI YOLO -> PIXEL
# ==============================
def yolo_to_pixel_bbox(x_center, y_center, width, height, img_w, img_h):
    x_center *= img_w
    y_center *= img_h
    width *= img_w
    height *= img_h

    x1 = int(x_center - width / 2)
    y1 = int(y_center - height / 2)
    x2 = int(x_center + width / 2)
    y2 = int(y_center + height / 2)

    return x1, y1, x2, y2


# ==============================
# PROSES DATASET
# ==============================
# for split in SPLITS:
#     input_images = Path(INPUT_ROOT) / split / "images"
#     input_labels = Path(INPUT_ROOT) / split / "labels"
#
#     output_images = Path(OUTPUT_ROOT) / split / "images"
#     output_labels = Path(OUTPUT_ROOT) / split / "labels"
#
#     output_images.mkdir(parents=True, exist_ok=True)
#     output_labels.mkdir(parents=True, exist_ok=True)
#
#     print(f"\nProcessing split: {split}")
input_images = Path(INPUT_ROOT) / "images"
input_labels = Path(INPUT_ROOT) / "labels"

output_images = Path(OUTPUT_ROOT) / "images"
output_labels = Path(OUTPUT_ROOT) / "labels"

output_images.mkdir(parents=True, exist_ok=True)
output_labels.mkdir(parents=True, exist_ok=True)

for img_file in input_images.glob("*.*"):
    label_file = input_labels / (img_file.stem + ".txt")

    # Skip jika tidak ada label
    if not label_file.exists():
        continue

    img = cv2.imread(str(img_file))
    if img is None:
        print(f"Gagal baca gambar: {img_file}")
        continue

    img_h, img_w = img.shape[:2]

    with open(label_file, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()

        # Pastikan format benar
        if len(parts) != 5:
            continue

        class_id, x_center, y_center, width, height = parts
        x_center = float(x_center)
        y_center = float(y_center)
        width = float(width)
        height = float(height)

        x1, y1, x2, y2 = yolo_to_pixel_bbox(
            x_center, y_center, width, height, img_w, img_h
        )

        # Gambar bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 4)
        cv2.putText(
            img,
            f"ID:{class_id}",
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2,
        )

    # Simpan gambar dengan bbox
    cv2.imwrite(str(output_images / img_file.name), img)

    # Copy label asli ke output
    shutil.copy(label_file, output_labels / label_file.name)

print("\nSelesai! Dataset dengan bounding box sudah dibuat.")