import os
import shutil
from pathlib import Path

# =========================
# CONFIG
# =========================

# Folder dataset utama
dataset_root = "../grogol_data"

# Folder output
output_folder = "grogol_8k"

# Nama file TANPA ekstensi
names = [
    "9e3cff71-Grogol_Location_3_2018-05-08_13-45-00-05_cam3",
    "77de00ed-Grogol_Location_2_2018-05-12_11-30-00-05_cam2",
    "cc8f5b71-Grogol_Location_2_2018-05-12_14-00-00-05_cam2",
    "fe56fd4c-Grogol_Location_3_2018-05-03_14-15-00-05_cam8",
    "7ad52830-Grogol_Location_3_2018-05-08_12-45-00-05_cam3",
    "bc297f90-Grogol_Location_3_2018-05-05_13-00-00-05_cam3",
    "545479d1-Grogol_Location_3_2018-05-08_13-15-00-05_cam3",
    "81294dcb-Grogol_Location_3_2018-05-08_11-15-00-05_cam3",
    "2dba3a27-Grogol_Location_2_2018-05-11_16-00-00-05_cam2",
    "fe56fd4c-Grogol_Location_3_2018-05-03_14-15-00-05_cam8",
    "c95b86cf-Grogol_Location_3_2018-05-03_12-15-00-05_cam8",
    "76fecb66-Grogol_Location_4_2018-05-02_11-45-00-05_cam9",
    "5af8cc6e-Grogol_Location_2_2018-05-12_11-45-00-05_cam2",
    "e72ae96c-Grogol_Location_1_2018-05-08_10-45-00-05_cam1",
]

# Format gambar yang didukung
image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

# =========================
# CREATE OUTPUT FOLDERS
# =========================

output_images = os.path.join(output_folder, "images")
output_labels = os.path.join(output_folder, "labels")

os.makedirs(output_images, exist_ok=True)
os.makedirs(output_labels, exist_ok=True)

# =========================
# SEARCH AND MOVE FILES
# =========================

# Folder split YOLO
splits = ["train", "val", "test"]

for name in names:
    found = False

    # for split in splits:
    #     image_dir = os.path.join(dataset_root, split, "images")
    #     label_dir = os.path.join(dataset_root, split, "labels")
    #
    #     # Cari gambar dengan berbagai ekstensi
    #     image_path = None
    #
    #     for ext in image_extensions:
    #         candidate = os.path.join(image_dir, name + ext)
    #
    #         if os.path.exists(candidate):
    #             image_path = candidate
    #             break
    #
    #     # Cari label
    #     label_path = os.path.join(label_dir, name + ".txt")
    #
    #     # Jika gambar ditemukan
    #     if image_path is not None:
    #         found = True
    #
    #         # Copy gambar
    #         shutil.copy2(
    #             image_path,
    #             os.path.join(output_images, os.path.basename(image_path))
    #         )
    #
    #         print(f"[IMAGE] Copied: {image_path}")
    #
    #     # Jika label ditemukan
    #     if os.path.exists(label_path):
    #         found = True
    #
    #         shutil.copy2(
    #             label_path,
    #             os.path.join(output_labels, os.path.basename(label_path))
    #         )
    #
    #         print(f"[LABEL] Copied: {label_path}")

    image_dir = os.path.join(dataset_root, "images")
    label_dir = os.path.join(dataset_root, "labels")

    # Cari gambar dengan berbagai ekstensi
    image_path = None

    for ext in image_extensions:
        candidate = os.path.join(image_dir, name + ext)

        if os.path.exists(candidate):
            image_path = candidate
            break

    # Cari label
    label_path = os.path.join(label_dir, name + ".txt")

    # Jika gambar ditemukan
    if image_path is not None:
        found = True

        # Copy gambar
        shutil.copy2(
            image_path,
            os.path.join(output_images, os.path.basename(image_path))
        )

        print(f"[IMAGE] Copied: {image_path}")

    # Jika label ditemukan
    if os.path.exists(label_path):
        found = True

        shutil.copy2(
            label_path,
            os.path.join(output_labels, os.path.basename(label_path))
        )

        print(f"[LABEL] Copied: {label_path}")

    if not found:
        print(f"[NOT FOUND] {name}")

print("\nDone!")