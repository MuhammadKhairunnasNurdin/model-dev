import re
from pathlib import Path

def rename_and_sort_dataset(root_dir="normal_light_aug", sort_by="name"):
    """
    Rename file gambar dan label YOLO dari nama asli ke format:
    - normal_plastik_aug-XXX (untuk file normal-*_copyaug)
    - normal_non_plastik_aug-XXX (untuk file *-train*_aug)
    Kemudian mengurutkan ulang nomor agar berurutan dari 001 tanpa loncatan.

    Parameters:
    - root_dir: folder utama dataset (berisi subfolder images/ dan labels/)
    - sort_by: cara pengurutan, "name" (berdasarkan nama asli) atau "date" (waktu modifikasi)
    """
    images_dir = Path(root_dir) / "images"
    labels_dir = Path(root_dir) / "labels"

    if not images_dir.exists():
        print(f"Folder '{images_dir}' tidak ditemukan.")
        return

    # Kumpulkan semua file gambar
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    all_images = []
    for ext in image_extensions:
        all_images.extend(images_dir.glob(ext))

    if not all_images:
        print("Tidak ada file gambar.")
        return

    # Kelompokkan berdasarkan pola asli
    plastic_raw = []   # normal-*_copyaug
    non_plastic_raw = []  # *-train*_aug

    for img in all_images:
        name = img.stem
        if "normal-" in name and "_copyaug" in name:
            plastic_raw.append(img)
        elif "-train" in name and "_aug" in name:
            non_plastic_raw.append(img)
        else:
            print(f"Pola tidak dikenali (akan diabaikan): {img.name}")

    print(f"Plastic (asli): {len(plastic_raw)} file")
    print(f"Non-plastic (asli): {len(non_plastic_raw)} file")

    def safe_rename(old_path, new_path):
        """Rename dengan penanganan konflik (tambah _dup jika perlu)."""
        if not old_path.exists():
            return False
        counter = 1
        final_path = new_path
        while final_path.exists():
            stem = new_path.stem
            suffix = new_path.suffix
            final_path = new_path.parent / f"{stem}_dup{counter}{suffix}"
            counter += 1
        old_path.rename(final_path)
        print(f"  Rename: {old_path.name} -> {final_path.name}")
        return final_path

    # Step 1: Rename semua ke format sementara dengan nomor urut sesuai kelompok (belum final)
    # Kita akan rename dulu ke prefix baru dengan nomor urut berdasarkan urutan saat ini (acak)
    # Tapi nanti akan diurutkan ulang, jadi nomor sementara tidak masalah.
    print("\n=== Rename ke format baru (sementara) ===")

    def rename_group(file_list, prefix):
        if not file_list:
            return []
        # Urutkan dulu agar konsisten (berdasarkan nama asli)
        file_list.sort(key=lambda p: p.name)
        renamed_paths = []
        for idx, img_path in enumerate(file_list, start=1):
            new_img_name = f"{prefix}-tmp{idx:03d}{img_path.suffix}"
            new_img_path = img_path.parent / new_img_name
            renamed_img = safe_rename(img_path, new_img_path)
            if renamed_img:
                # Rename label
                label_path = labels_dir / f"{img_path.stem}.txt"
                if label_path.exists():
                    new_label_name = f"{prefix}-tmp{idx:03d}.txt"
                    new_label_path = labels_dir / new_label_name
                    safe_rename(label_path, new_label_path)
                renamed_paths.append(renamed_img)
        return renamed_paths

    plastic_tmp = rename_group(plastic_raw, "normal_plastik_aug")
    non_plastic_tmp = rename_group(non_plastic_raw, "normal_non_plastik_aug")

    # Step 2: Urutkan ulang nomor secara final (hilangkan "tmp" dan urutkan rapi)
    print("\n=== Pengurutan nomor final ===")

    def final_sort_and_rename(file_list, final_prefix, digits=3):
        if not file_list:
            return
        # Urutkan berdasarkan parameter (name atau date)
        if sort_by == "date":
            file_list.sort(key=lambda p: p.stat().st_mtime)
        else:  # name
            file_list.sort(key=lambda p: p.name)

        for new_idx, img_path in enumerate(file_list, start=1):
            final_img_name = f"{final_prefix}-{new_idx:0{digits}d}{img_path.suffix}"
            final_img_path = img_path.parent / final_img_name
            if img_path.name == final_img_name:
                continue  # sudah benar

            # Rename gambar
            renamed_img = safe_rename(img_path, final_img_path)
            if renamed_img:
                # Rename label yang sesuai (label saat ini memiliki nama sementara yang sama dengan img_path.stem)
                label_path = labels_dir / f"{img_path.stem}.txt"
                if label_path.exists():
                    final_label_name = f"{final_prefix}-{new_idx:0{digits}d}.txt"
                    final_label_path = labels_dir / final_label_name
                    safe_rename(label_path, final_label_path)

    # Kumpulkan semua file sementara
    plastic_final = list(images_dir.glob("normal_plastik_aug-tmp*.jpg")) + \
                    list(images_dir.glob("normal_plastik_aug-tmp*.jpeg")) + \
                    list(images_dir.glob("normal_plastik_aug-tmp*.png"))
    non_plastic_final = list(images_dir.glob("normal_non_plastik_aug-tmp*.jpg")) + \
                        list(images_dir.glob("normal_non_plastik_aug-tmp*.jpeg")) + \
                        list(images_dir.glob("normal_non_plastik_aug-tmp*.png"))

    # Urutkan dan rename final
    final_sort_and_rename(plastic_final, "normal_plastik_aug")
    final_sort_and_rename(non_plastic_final, "normal_non_plastik_aug")

    print("\n=== Selesai ===")
    print(f"Hasil: plastic {len(plastic_final)} file, non-plastic {len(non_plastic_final)} file")
    print("Semua file telah dinamai dengan nomor urut berurutan dari 001.")

if __name__ == "__main__":
    # Ganti path jika perlu, dan pilih sort_by="name" atau "date"
    rename_and_sort_dataset("normal_light_aug", sort_by="name")