import os
import shutil
from pathlib import Path

# ========== KONFIGURASI ==========
FOLDER_A = r"C:\Skirpsi\model-dev\data_modification\golden-hour_aug"  # Sumber asli (berisi subfolder images & labels)
FOLDER_B = r"E:\dataset_river_waste\combined-prep-stratified_dataset\test"  # Hasil preprocessing (berisi subfolder images & labels)
FOLDER_C = r"C:\Skirpsi\model-dev\prep_img_test\test-golden-hour"

# Ekstensi yang didukung
IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
LABEL_EXTS = ('.txt', '.xml', '.json', '.csv')  # Sesuaikan ekstensi label Anda


# ==================================

def get_base_names_from_folder_b(folder_b):
    """Ambil semua base name dari file GAMBAR dan LABEL di Folder B (hanya dari subfolder images & labels)"""
    base_names = set()

    # 1. Scan dari B/images
    img_path_b = os.path.join(folder_b, 'images')
    if os.path.exists(img_path_b):
        for file in os.listdir(img_path_b):
            if file.lower().endswith(IMAGE_EXTS):
                base_names.add(Path(file).stem)
    else:
        print(f"⚠️  Folder tidak ditemukan: {img_path_b}")

    # 2. Scan dari B/labels
    lbl_path_b = os.path.join(folder_b, 'labels')
    if os.path.exists(lbl_path_b):
        for file in os.listdir(lbl_path_b):
            if file.lower().endswith(LABEL_EXTS):
                base_names.add(Path(file).stem)
    else:
        print(f"⚠️  Folder tidak ditemukan: {lbl_path_b}")

    if not base_names:
        print("❌ Tidak ditemukan file gambar atau label di Folder B. Periksa path.")
    else:
        print(f"✅ Ditemukan {len(base_names)} base name unik dari Folder B.")
        print(f"   Contoh 5 nama pertama: {list(base_names)[:5]}")
    return base_names


def copy_matched_pairs(folder_a, folder_c, base_names):
    """Salin gambar & label dari Folder A ke Folder C berdasarkan base name yang cocok"""

    # Sumber di A
    src_images = os.path.join(folder_a, 'images')
    src_labels = os.path.join(folder_a, 'labels')

    # Tujuan di C
    dst_images = os.path.join(folder_c, 'images')
    dst_labels = os.path.join(folder_c, 'labels')

    # Buat folder tujuan
    os.makedirs(dst_images, exist_ok=True)
    os.makedirs(dst_labels, exist_ok=True)

    # Validasi folder sumber
    if not os.path.exists(src_images):
        print(f"❌ ERROR: Folder sumber tidak ditemukan: {src_images}")
        return
    if not os.path.exists(src_labels):
        print(f"❌ ERROR: Folder sumber tidak ditemukan: {src_labels}")
        return

    copied_img = 0
    copied_lbl = 0
    missing_img = []
    missing_lbl = []

    print("\n🔄 Memulai penyalinan...")
    for base in base_names:
        # --- Cari dan salin GAMBAR ---
        found_img = False
        for ext in IMAGE_EXTS:
            img_file = base + ext
            src_path = os.path.join(src_images, img_file)
            if os.path.exists(src_path):
                shutil.copy2(src_path, os.path.join(dst_images, img_file))
                copied_img += 1
                found_img = True
                break
        if not found_img:
            missing_img.append(base)

        # --- Cari dan salin LABEL ---
        found_lbl = False
        for ext in LABEL_EXTS:
            lbl_file = base + ext
            src_path = os.path.join(src_labels, lbl_file)
            if os.path.exists(src_path):
                shutil.copy2(src_path, os.path.join(dst_labels, lbl_file))
                copied_lbl += 1
                found_lbl = True
                break
        if not found_lbl:
            missing_lbl.append(base)

    # Ringkasan hasil
    print("\n" + "=" * 50)
    print(f"✅ GAMBAR berhasil disalin : {copied_img} file")
    print(f"✅ LABEL berhasil disalin  : {copied_lbl} file")
    if missing_img:
        print(f"⚠️  GAMBAR tidak ditemukan di A/images untuk {len(missing_img)} nama: {missing_img[:5]}...")
    if missing_lbl:
        print(f"⚠️  LABEL tidak ditemukan di A/labels untuk {len(missing_lbl)} nama: {missing_lbl[:5]}...")
    print(f"📁 Hasil lengkap tersimpan di: {folder_c}")


# Jalankan fungsi utama
if __name__ == "__main__":
    # Ambil semua base name dari Folder B (gambar + label)
    base_names = get_base_names_from_folder_b(FOLDER_B)

    if base_names:
        copy_matched_pairs(FOLDER_A, FOLDER_C, base_names)
    else:
        print("❌ Proses dihentikan karena tidak ada nama yang ditemukan di Folder B.")