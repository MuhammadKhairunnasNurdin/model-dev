import os
import random
from typing import List, Tuple

from PIL import Image, ImageOps


# =========================================================
# IOU FUNCTION
# =========================================================
def iou(box1: List[float], box2: List[float]) -> float:
    """
    Hitung IoU
    box format:
    [x_center, y_center, width, height]
    normalized
    """

    x1_c, y1_c, w1, h1 = box1
    x2_c, y2_c, w2, h2 = box2

    x1_min = x1_c - w1 / 2
    x1_max = x1_c + w1 / 2
    y1_min = y1_c - h1 / 2
    y1_max = y1_c + h1 / 2

    x2_min = x2_c - w2 / 2
    x2_max = x2_c + w2 / 2
    y2_min = y2_c - h2 / 2
    y2_max = y2_c + h2 / 2

    inter_xmin = max(x1_min, x2_min)
    inter_xmax = min(x1_max, x2_max)

    inter_ymin = max(y1_min, y2_min)
    inter_ymax = min(y1_max, y2_max)

    if inter_xmax <= inter_xmin or inter_ymax <= inter_ymin:
        return 0.0

    inter_area = (
        (inter_xmax - inter_xmin)
        * (inter_ymax - inter_ymin)
    )

    area1 = w1 * h1
    area2 = w2 * h2

    union = area1 + area2 - inter_area

    return inter_area / union if union > 0 else 0.0


# =========================================================
# SAFE CLAMP
# =========================================================
def clamp(value, min_value, max_value):
    return max(min_value, min(value, max_value))


# =========================================================
# PASTE OBJECT
# =========================================================
def paste_object(
    img_target: Image.Image,
    src_img: Image.Image,
    src_box_norm: List[float],
    dst_center_norm: Tuple[float, float]
):

    src_w, src_h = src_img.size
    dst_img_w, dst_img_h = img_target.size

    xc_src, yc_src, ws, hs = src_box_norm

    # =========================================
    # SOURCE CROP COORDINATE
    # =========================================
    left_src = int((xc_src - ws / 2) * src_w)
    top_src = int((yc_src - hs / 2) * src_h)

    right_src = int((xc_src + ws / 2) * src_w)
    bottom_src = int((yc_src + hs / 2) * src_h)

    # =========================================
    # CLAMP SOURCE
    # =========================================
    left_src = clamp(left_src, 0, src_w - 1)
    top_src = clamp(top_src, 0, src_h - 1)

    right_src = clamp(right_src, 1, src_w)
    bottom_src = clamp(bottom_src, 1, src_h)

    # invalid crop
    if right_src <= left_src or bottom_src <= top_src:
        return

    # =========================================
    # CROP OBJECT
    # =========================================
    crop = src_img.crop(
        (
            left_src,
            top_src,
            right_src,
            bottom_src
        )
    )

    # empty crop
    if crop.size[0] <= 1 or crop.size[1] <= 1:
        return

    # =========================================
    # DESTINATION POSITION
    # =========================================
    dst_xc, dst_yc = dst_center_norm

    dst_w = int(ws * dst_img_w)
    dst_h = int(hs * dst_img_h)

    # minimal resize size
    dst_w = max(2, dst_w)
    dst_h = max(2, dst_h)

    left_dst = int(dst_xc * dst_img_w - dst_w / 2)
    top_dst = int(dst_yc * dst_img_h - dst_h / 2)

    # =========================================
    # RESIZE
    # =========================================
    if crop.size != (dst_w, dst_h):
        crop = crop.resize(
            (dst_w, dst_h),
            Image.Resampling.LANCZOS
        )

    # =========================================
    # PASTE
    # =========================================
    img_target.paste(crop, (left_dst, top_dst))


# =========================================================
# COPY OBJECTS
# =========================================================
def copy_objects(
    image_path: str,
    label_path: str,
    output_image_path: str,
    output_label_path: str,

    region: Tuple[float, float, float, float] = (0, 1, 0, 1),

    copies_per_object: int = 3,

    movement_direction: str = "right",

    step_distance: float = 0.08,
    jitter: float = 0.01,

    iou_threshold: float = 0.05,
):

    # =========================================
    # LOAD IMAGE + FIX EXIF ORIENTATION
    # =========================================
    img_original = ImageOps.exif_transpose(
        Image.open(image_path).convert("RGB")
    )

    img_result = img_original.copy()

    img_w, img_h = img_original.size

    # =========================================
    # LOAD LABEL
    # =========================================
    original_boxes = []

    with open(label_path, "r") as f:

        for line in f:

            parts = line.strip().split()

            if len(parts) != 5:
                continue

            cls = int(parts[0])

            box = [float(v) for v in parts[1:]]

            xc, yc, w, h = box

            # =========================================
            # INVALID BBOX CHECK
            # =========================================
            if (
                w <= 0 or
                h <= 0 or
                xc < 0 or
                yc < 0 or
                xc > 1 or
                yc > 1
            ):
                continue

            # =========================================
            # SMALL BBOX FILTER
            # =========================================
            pixel_w = w * img_w
            pixel_h = h * img_h

            MIN_PIXEL = 2

            if (
                pixel_w < MIN_PIXEL or
                pixel_h < MIN_PIXEL
            ):
                continue

            original_boxes.append([cls] + box)

    print(f"Jumlah objek asli: {len(original_boxes)}")

    # =========================================
    # SAVE ALL BOXES
    # =========================================
    all_boxes = [b[:] for b in original_boxes]

    # =========================================
    # DIRECTION MAP
    # =========================================
    direction_map = {
        "right": (1, 0),
        "left": (-1, 0),
        "up": (0, -1),
        "down": (0, 1),
    }

    if movement_direction not in direction_map:
        raise ValueError(
            "movement_direction harus:"
            " right/left/up/down"
        )

    dx_unit, dy_unit = direction_map[movement_direction]

    # =========================================
    # COPY LOOP
    # =========================================
    for obj in original_boxes:
        cls, xc, yc, w, h = obj
        src_box_norm = [xc, yc, w, h]
        for copy_idx in range(1, copies_per_object + 1):
            distance = random.uniform(step_distance * 0.5, step_distance * 1.5) * copy_idx
            # main direction
            new_x = xc + dx_unit * distance
            new_y = yc + dy_unit * distance
            # perpendicular movement
            perp_x = -dy_unit
            perp_y = dx_unit
            side_offset = random.uniform(-jitter * 5,jitter * 5)
            new_x += perp_x * side_offset
            new_y += perp_y * side_offset
            x_min_r, x_max_r, y_min_r, y_max_r = region
            if (
                new_x - w / 2 < x_min_r or
                new_x + w / 2 > x_max_r or
                new_y - h / 2 < y_min_r or
                new_y + h / 2 > y_max_r
            ):
                continue
            new_box = [cls, new_x, new_y, w, h]

            # collision check
            collision = False
            for existing in all_boxes:
                if iou(new_box[1:], existing[1:]) > iou_threshold:
                    collision = True
                    break
            if collision:
                continue
            # paste objek
            paste_object(
                img_target=img_result,
                src_img=img_original,
                src_box_norm=src_box_norm,
                dst_center_norm=(new_x, new_y)
            )
            # save new label
            all_boxes.append(new_box)

            print(
                f"Class {cls} "
                f"copy-{copy_idx} "
                f"-> ({new_x:.3f}, {new_y:.3f})"
            )

    # =========================================
    # SAVE IMAGE
    # =========================================
    img_result.save(output_image_path)

    # =========================================
    # SAVE LABEL
    # =========================================
    with open(output_label_path, "w") as f:

        for box in all_boxes:

            cls, xc, yc, w, h = box

            f.write(
                f"{cls} "
                f"{xc:.6f} "
                f"{yc:.6f} "
                f"{w:.6f} "
                f"{h:.6f}\n"
            )

    print(f"Hasil image: {output_image_path}")
    print(f"Hasil label: {output_label_path}")


# =========================================================
# PROCESS DATASET FOLDER
# =========================================================
def process_dataset_folder(
    folder_path: str,
    output_folder: str,
    **copy_kwargs
):

    images_path = os.path.join(folder_path, "images")
    labels_path = os.path.join(folder_path, "labels")

    output_images = os.path.join(output_folder, "images")
    output_labels = os.path.join(output_folder, "labels")

    os.makedirs(output_images, exist_ok=True)
    os.makedirs(output_labels, exist_ok=True)

    for filename in os.listdir(images_path):

        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        image_path = os.path.join(
            images_path,
            filename
        )

        label_name = (
            os.path.splitext(filename)[0]
            + ".txt"
        )

        label_path = os.path.join(
            labels_path,
            label_name
        )

        if not os.path.exists(label_path):
            print(f"Label tidak ditemukan: {filename}")
            continue

        output_img_name = (
            filename.rsplit(".", 1)[0]
            + "_aug.jpg"
        )

        output_lbl_name = (
            filename.rsplit(".", 1)[0]
            + "_aug.txt"
        )

        output_image_path = os.path.join(
            output_images,
            output_img_name
        )

        output_label_path = os.path.join(
            output_labels,
            output_lbl_name
        )

        print(f"\nMemproses: {filename}")

        copy_objects(
            image_path=image_path,
            label_path=label_path,
            output_image_path=output_image_path,
            output_label_path=output_label_path,
            **copy_kwargs
        )


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":

    # dataset_folder = "plastic_only_grogol"
    # dataset_folder = "../low-light_data"
    # dataset_folder = "../golden-hour_data"
    # dataset_folder = "golden-hour_aug-3"
    # output_folder = "golden-hour_aug-4"
    dataset_folder = "../testing_dataset/copy-non-plastic-2"
    output_folder = "../testing_dataset/copy-non-plastic-3"

    # plastic only grogol
    area_sungai = (
        # x_min, x_max, y_min, y_max
        0.05,
        0.95,
        0.05,
        0.95
    )

    process_dataset_folder(
        folder_path=dataset_folder,
        output_folder=output_folder,

        region=area_sungai,

        copies_per_object=10,

        movement_direction="up",

        step_distance=0.2,

        jitter=0.01,

        iou_threshold=0.01
    )


# =========================================================
# MAIN
# =========================================================
# if __name__ == "__main__":
#
#     dataset_folder = "output_plastik"
#     output_folder = "output_copy"

    # # # short img
    # area_sungai = (0.05, 0.95, 0.05, 0.95)
    # process_dataset_folder(
    #     folder_path=dataset_folder,
    #     output_folder=output_folder,
    #
    #     region=area_sungai,
    #     copies_per_object=6,
    #
    #     movement_direction="up",
    #     step_distance=0.09,
    #     jitter=0.02,
    #
    #     iou_threshold=0.01
    # )

    # # long img
    # area_sungai = (0.09, 0.91, 0.12, 0.98)
    # process_dataset_folder(
    #     folder_path=dataset_folder,
    #     output_folder=output_folder,
    #
    #     region=area_sungai,
    #     copies_per_object=3,
    #
    #     movement_direction="up",
    #     step_distance=0.09,
    #     jitter=0.02,
    #
    #     iou_threshold=0.01
    # )