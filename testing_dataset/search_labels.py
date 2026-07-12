import shutil
from pathlib import Path

def copy_labels(secondary_data_path="secondary_data", new_data_path="testing_dataset/new_data_non-plastic"):
    """
    Menyalin file label dari secondary_data/labels ke new_data_non-plastic/labels
    berdasarkan gambar yang ada di new_data_non-plastic/images.
    """
    src_labels = Path(secondary_data_path) / "labels"
    dst_images = Path(new_data_path) / "images"
    dst_labels = Path(new_data_path) / "labels"

    # Validasi folder
    if not dst_images.exists():
        print(f"❌ Folder images tidak ditemukan: {dst_images}")
        print("Pastikan gambar yang diambil random sudah disalin ke folder ini.")
        return

    if not src_labels.exists():
        print(f"❌ Folder label sumber tidak ditemukan: {src_labels}")
        return

    dst_labels.mkdir(parents=True, exist_ok=True)

    # Ekstensi gambar yang didukung
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    # Cari semua gambar di folder tujuan
    gambar_list = [f for f in dst_images.iterdir() if f.suffix.lower() in image_exts]

    if not gambar_list:
        print("⚠️ Tidak ada file gambar di folder images.")
        return

    copied = 0
    missing = 0

    for img_path in gambar_list:
        stem = img_path.stem   # nama file tanpa ekstensi
        label_txt = src_labels / f"{stem}.txt"
        label_json = src_labels / f"{stem}.json"

        if label_txt.exists():
            label_file = label_txt
        elif label_json.exists():
            label_file = label_json
        else:
            print(f"⚠️ Label tidak ditemukan untuk gambar: {img_path.name}")
            missing += 1
            continue

        shutil.copy2(label_file, dst_labels / label_file.name)
        print(f"✅ Disalin: {label_file.name}")
        copied += 1

    print(f"\n📊 Ringkasan: {copied} label berhasil disalin, {missing} gambar tanpa label.")

if __name__ == "__main__":
    # Sesuaikan path jika struktur folder berbeda
    copy_labels(
        secondary_data_path="../secodary_data",
        new_data_path="new data_non-plastic"
    )