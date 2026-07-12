import os
import cv2
import argparse

# ====== CONFIG (default folders) ======
# input (source) folders
# input_base = "grogol-data_copy/"
# input_base = "low-light_copy"
# input_base = "golden-hour_copy"
input_base = "../testing_dataset/copy-non-plastic-1/"
image_folder = os.path.join(input_base, "images")
label_folder = os.path.join(input_base, "labels")

# output (augmented) folders
# output_base = "grogol-data_flip-copy/"
output_base = "../testing_dataset/copy-non-plastic-1-flip-x-y/"
output_image_folder = os.path.join(output_base, "images")
output_label_folder = os.path.join(output_base, "labels")

# create output folders if need 11ed
os.makedirs(output_image_folder, exist_ok=True)
os.makedirs(output_label_folder, exist_ok=True)

# ====== FUNCTION: Flip Label YOLO ======
def flip_label_horizontal(label_lines):
    flipped_labels = []
    for line in label_lines:
        parts = line.strip().split()
        class_id = parts[0]
        x_center = float(parts[1])
        y_center = float(parts[2])
        width = float(parts[3])
        height = float(parts[4])

        x_center = 1.0 - x_center

        flipped_labels.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
        )
    return flipped_labels


def flip_label_vertical(label_lines):
    flipped_labels = []
    for line in label_lines:
        parts = line.strip().split()
        class_id = parts[0]
        x_center = float(parts[1])
        y_center = float(parts[2])
        width = float(parts[3])
        height = float(parts[4])
        #inverse coordinate
        y_center = 1.0 - y_center

        flipped_labels.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
        )
    return flipped_labels

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flip images dan adjust YOLO labels. Pilih --horizontal dan/atau --vertical untuk menjalankan flip tertentu.")
    parser.add_argument("--horizontal", "-x", action="store_true", help="Lakukan flip horizontal")
    parser.add_argument("--vertical", "-y", action="store_true", help="Lakukan flip vertical")
    parser.add_argument("--input", "-i", default=input_base, help="Folder input (default: output_copy)")
    parser.add_argument("--output", "-o", default=output_base, help="Folder output (default: output_flip)")

    args = parser.parse_args()

    # update folders from args
    image_folder = os.path.join(args.input, "images")
    label_folder = os.path.join(args.input, "labels")
    output_image_folder = os.path.join(args.output, "images")
    output_label_folder = os.path.join(args.output, "labels")
    os.makedirs(output_image_folder, exist_ok=True)
    os.makedirs(output_label_folder, exist_ok=True)

    do_h = args.horizontal
    do_v = args.vertical
    # jika tidak ada flip yang dipilih, beritahu user
    if not (do_h or do_v):
        print("Tidak ada flip yang dipilih. Gunakan -x untuk horizontal, -y untuk vertical, atau -x -y untuk keduanya.")
        exit(0)

    print(f"Input folder: {args.input}")
    print(f"Output folder: {args.output}")
    print(f"Flip horizontal: {do_h}, Flip vertical: {do_v}")

    # ====== PROCESS ======
    for filename in os.listdir(image_folder):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            image_path = os.path.join(image_folder, filename)
            label_path = os.path.join(label_folder, filename.rsplit(".", 1)[0] + ".txt")

            if not os.path.exists(label_path):
                print(f"Label tidak ditemukan untuk {filename}, dilewati.")
                continue

            image = cv2.imread(image_path)

            with open(label_path, "r") as f:
                label_lines = [l for l in f.readlines() if l.strip()]

            # ===== Horizontal Flip =====
            if do_h:
                img_hflip = cv2.flip(image, 1)
                labels_hflip = flip_label_horizontal(label_lines)

                hflip_img_name = filename.rsplit(".", 1)[0] + "_hflip.jpg"
                hflip_lbl_name = filename.rsplit(".", 1)[0] + "_hflip.txt"

                cv2.imwrite(os.path.join(output_image_folder, hflip_img_name), img_hflip)
                with open(os.path.join(output_label_folder, hflip_lbl_name), "w") as f:
                    f.write("\n".join(labels_hflip))

            # ===== Vertical Flip =====
            if do_v:
                img_vflip = cv2.flip(image, 0)
                labels_vflip = flip_label_vertical(label_lines)

                vflip_img_name = filename.rsplit(".", 1)[0] + "_vflip.jpg"
                vflip_lbl_name = filename.rsplit(".", 1)[0] + "_vflip.txt"

                cv2.imwrite(os.path.join(output_image_folder, vflip_img_name), img_vflip)
                with open(os.path.join(output_label_folder, vflip_lbl_name), "w") as f:
                    f.write("\n".join(labels_vflip))

            print(f"Processed: {filename}")

    print("Selesai augmentasi flip.")
