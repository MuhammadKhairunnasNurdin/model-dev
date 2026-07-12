import os
import csv


def count_yolo_classes(
    labels_folder: str,
    class_names: dict = None
):
    """
    Menghitung total object per class
    pada folder labels YOLO.

    Parameters
    ----------
    labels_folder : str
        Path folder labels

    class_names : dict
        Contoh:
        {
            0: "non-plastik",
            1: "plastik"
        }
    """
    if class_names is None:
        class_names = {
            0: "non-plastik",
            1: "plastik"
        }
    class_counts = {}
    total_labels = 0
    total_files = 0

    for filename in os.listdir(labels_folder):
        if not filename.endswith(".txt"):
            continue
        total_files += 1
        label_path = os.path.join(
            labels_folder,
            filename
        )
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                # skip invalid line
                if len(parts) != 5:
                    continue
                try:
                    cls = int(parts[0])
                except:
                    continue
                class_counts[cls] = (
                    class_counts.get(cls, 0) + 1
                )
                total_labels += 1

    print("\n===== HASIL PERHITUNGAN =====")
    print(f"Total file label : {total_files}")
    print(f"Total object     : {total_labels}\n")
    for cls_id in sorted(class_counts.keys()):
        class_name = class_names.get(
            cls_id,
            f"class-{cls_id}"
        )
        count = class_counts[cls_id]
        percentage = (
            count / total_labels * 100
            if total_labels > 0 else 0
        )
        print(
            f"Class {cls_id} "
            f"({class_name})"
        )
        print(f"Jumlah : {count}")
        print(f"Persen : {percentage:.2f}%\n")


# =========================================================
# MAIN
# =========================================================
def export_yolo_counts(
    labels_folder: str,
    images_folder: str = None,
    class_names: dict = None,
    output_csv: str = "class_counts.csv",
):
    if class_names is None:
        class_names = {0: "non-plastik", 1: "plastik"}

    # Prepare structures
    per_image = []
    total_by_class = {k: 0 for k in class_names.keys()}
    total_objects = 0
    total_files = 0

    # helper: find image path if images_folder provided
    def find_image_path(base_name):
        if not images_folder:
            return ""
        exts = [".jpg", ".jpeg", ".png", ".bmp", ".tif"]
        for e in exts:
            candidate = os.path.join(images_folder, base_name + e)
            if os.path.exists(candidate):
                return candidate
        return ""

    for filename in os.listdir(labels_folder):
        if not filename.endswith(".txt"):
            continue

        total_files += 1
        label_path = os.path.join(labels_folder, filename)
        per_class_counts = {k: 0 for k in class_names.keys()}
        file_total = 0

        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                try:
                    cls = int(parts[0])
                except Exception:
                    continue
                if cls in per_class_counts:
                    per_class_counts[cls] += 1
                else:
                    # record unknown class too
                    per_class_counts[cls] = per_class_counts.get(cls, 0) + 1
                file_total += 1

        total_objects += file_total
        for k, v in per_class_counts.items():
            total_by_class[k] = total_by_class.get(k, 0) + v

        base_name = os.path.splitext(filename)[0]
        image_path = find_image_path(base_name)

        # build record with human-readable class names
        record = {
            "label_file": filename,
            "image_file": os.path.basename(image_path) if image_path else "",
            "image_path": image_path,
            "total_objects": file_total,
            "per_class": {
                class_names.get(k, f"class-{k}"): v
                for k, v in per_class_counts.items()
            }
        }

        per_image.append(record)

    # Prepare CSV
    # columns: label_file, image_file, total_objects, then one column per class name
    class_cols = [class_names[k] for k in sorted(class_names.keys())]

    with open(output_csv, "w", newline='', encoding="utf-8") as csvf:
        writer = csv.writer(csvf)
        header = ["label_file", "image_file", "total_objects"] + class_cols
        writer.writerow(header)

        for rec in per_image:
            row = [rec["label_file"], rec["image_file"], rec["total_objects"]]
            for cn in class_cols:
                row.append(rec["per_class"].get(cn, 0))
            writer.writerow(row)

        # Append summary section to CSV
        # Blank line then a Summary block similar to the console output
        writer.writerow([])
        writer.writerow(["Summary:"])
        writer.writerow(["Total files", total_files])
        writer.writerow(["Total objects", total_objects])

        # Per-class totals (use human readable names)
        for k in sorted(total_by_class.keys()):
            cname = class_names.get(k, f"class-{k}")
            cnt = total_by_class.get(k, 0)
            writer.writerow([cname, cnt])

    # Print summary to console (CSV already saved)
    summary = {
        "total_files": total_files,
        "total_objects": total_objects,
        "total_by_class": {
            class_names.get(k, f"class-{k}"): total_by_class.get(k, 0)
            for k in sorted(total_by_class.keys())
        }
    }

    print(f"Exported CSV: {output_csv}")
    print("Summary:")
    print(f"  Total files: {summary['total_files']}")
    print(f"  Total objects: {summary['total_objects']}")
    for cname, cnt in summary["total_by_class"].items():
        print(f"  {cname}: {cnt}")

if __name__ == "__main__":

    # labels_folder = "../data-grogol"
    # output_path = "../data-grogol/"

    # count_yolo_classes(
    #     labels_folder=labels_folder,
    #
    #     class_names={
    #         0: "non-plastik",
    #         1: "plastik"
    #     }
    # )

    # Export per-image breakdown to CSV
    try:
        # base_folder = "../data_augmentation/plastic_grogol_copy-aug/"
        # base_folder = "../data_augmentation/plastic_only_grogol/"
        # base_folder = "../data_augmentation/grogol-data_flip/"
        # base_folder = "../final_data/distance-shot_raw/"
        # base_folder = "../final_data/close-up_raw/"
        # base_folder = "../data_augmentation/low-light_flip/"
        # base_folder = "../data_augmentation/grogol_10k/"
        # base_folder = "../data_augmentation/grogol_8k/"
        # base_folder = "../data_modification/low_data/"
        # base_folder = "../data_modification/distance_non-low/"
        # base_folder = "../data_modification/combined&prep_dataset/"
        # base_folder = "../data_modification/golden-hour_aug/"
        # base_folder = "../final_data/combined-prep_dataset/golden_aug_class_count/"
        # base_folder = "../final_data/combined-prep_dataset/added_data/"
        # base_folder = "added-data/"
        # base_folder = "../final_data/combined-prep_dataset/combined_prep_dataset-v2/"
        # base_folder = "new data_plastic"
        # base_folder = "copy-non-plastic-2"
        # base_folder = "../data_augmentation/grogol_aug/grogol_8k/"
        # base_folder = "../data_modification/distance_non-low/"
        # base_folder = "../data_modification/low_data/"
        # base_folder = "../data_modification/combined-prep_dataset_V3/"
        # base_folder = "../data_modification/normal_light_aug/"
        # base_folder = "../data_modification/golden_aug_removed in V1/"
        base_folder = "E:/experiment_model_dev_river_waste/data-river/close_up/"
        images_folder = os.path.join(base_folder, "images")
        labels_folder = os.path.join(base_folder, "labels")

        export_yolo_counts(
            labels_folder=labels_folder,
            images_folder=images_folder,
            class_names={
                0: "non-plastik",
                1: "plastik"
            },
            output_csv=os.path.join(os.path.dirname(base_folder), "class_counts.csv"),
        )

    except NameError:
        print("Error: output_path variable not defined. Please set output_path to the desired CSV output location.")

