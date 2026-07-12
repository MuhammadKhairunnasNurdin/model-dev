import os
import cv2
import numpy as np
import math
from pathlib import Path
import shutil

def preprocess_normal(image_bgr: np.ndarray) -> np.ndarray:
    # Di sini hanya return copy karena normalisasi nilai pixel ke [0,1] biasanya dilakukan internal oleh YOLO saat training/inferensi.
    return image_bgr.copy()

def white_balance_gray_world(image_bgr: np.ndarray) -> np.ndarray:
    """
    White Balance koreksi dengan metode Gray World Assumption.
    Asumsi: rata-rata semua channel warna mendekati abu-abu netral.
    Referensi: Kınlı & Kıraç (2025)
    """

    # Konversi ke float32 untuk perhitungan.
    img_float = image_bgr.astype(np.float32)
    # Hitung rata-rata setiap channel B, G, R.
    b_mean = np.mean(img_float[:, :, 0])
    g_mean = np.mean(img_float[:, :, 1])
    r_mean = np.mean(img_float[:, :, 2])
    # Rata-rata abu-abu = rata-rata dari ketiga channel → sesuai Gray World Assumption.
    gray_mean = (b_mean + g_mean + r_mean) / 3.0
    # Hitung skala koreksi per channel.
    b_scale = gray_mean / (b_mean + 1e-6)
    g_scale = gray_mean / (g_mean + 1e-6)
    r_scale = gray_mean / (r_mean + 1e-6)
    # Koreksi warna dengan mengalikan setiap channel dengan skalanya.
    corrected = img_float.copy()
    corrected[:, :, 0] = np.clip(img_float[:, :, 0] * b_scale, 0, 255)
    corrected[:, :, 1] = np.clip(img_float[:, :, 1] * g_scale, 0, 255)
    corrected[:, :, 2] = np.clip(img_float[:, :, 2] * r_scale, 0, 255)
    return corrected.astype(np.uint8)

def adaptive_gamma_correction(image_bgr: np.ndarray) -> np.ndarray:
    # Konversi ke LAB
    lab   = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    # ambil channel L, normalisasi ke 0–1.
    L     = lab[:, :, 0].astype(np.float32) / 255.0
    # Hitung rata-rata luminance.
    mean_L = float(np.mean(L))

    # Hitung gamma optimal: turunkan jika gelap, naikkan jika terang berlebih
    # Jika mean_L kecil (gelap) → gamma < 1 → mencerahkan.
    # Jika mean_L besar (terang) → gamma > 1 → menggelapkan.
    gamma = math.log(0.5) / (math.log(mean_L) if mean_L > 0 else math.log(1e-4))
    gamma = float(np.clip(gamma, 0.4, 2.5))  # batas aman

    # Build LUT
    # Buat Look-Up Table (LUT) untuk mempercepat komputasi.
    # Terapkan gamma correction ke seluruh citra (3 channel BGR).
    lut = np.array([min(255, int(((i / 255.0) ** gamma) * 255))
                    for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image_bgr, lut)

def preprocess_golden_hours(image_bgr: np.ndarray) -> np.ndarray:
    """
    Pipeline Golden Hours:
    1. White Balance Correction (Gray World Assumption)
    2. Adaptive Gamma Correction (Retinex-inspired)
    """

    # "Kombinasi adaptive gamma correction berbasis Retinex decomposition dan White balance correction".
    # Urutan: koreksi warna dulu → lalu koreksi kecerahan.

    # Langkah 1: White Balance untuk koreksi warna kemerahan.
    balanced = white_balance_gray_world(image_bgr)
    # Langkah 2: Adaptive Gamma Correction untuk menyesuaikan kontras dan kecerahan.
    # enhanced = adaptive_gamma_correction(balanced)
    # return enhanced
    return balanced

CLAHE_CLIP_LIMIT   = 3.0    # optimal 2.0-4.0
CLAHE_TILE_GRID    = (8, 8) # optimal 8×8 atau 16×16

def preprocess_low_light(image_bgr: np.ndarray):
    """
    CLAHE pada channel L di color space LAB.
    - Meningkatkan kontras lokal tanpa amplifikasi noise berlebihan
    - Menghindari color shift vs penerapan langsung pada RGB
    Referensi: Wang et al. (2020)
    """

    # Konversi ke LAB → pisahkan L, A, B. "Penerapan CLAHE pada channel luminance (L dalam LAB atau V dalam HSV) lebih efektif dibandingkan RGB".
    lab   = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)

    # clip_limit = 2.0–4.0 *"Nilai optimal berkisar 2.0-4.0 untuk menyeimbangkan peningkatan kontras dengan peredaman noise"*.
    # tile_grid_size = 8×8 atau 16×16.
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    L_eq  = clahe.apply(L)

    # Gabungkan kembali lalu konversi ke BGR untuk deteksi YOLO.
    lab_eq = cv2.merge([L_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

# Threshold berdasarkan karakteristik pencahayaan (perlu kalibrasi dengan data lapangan)
LOW_LIGHT_THRESHOLD = 85      # mean luminance < 85 → low-light
GOLDEN_HOUR_THRESHOLD = 145   # mean luminance antara 85-145 + rb_ratio > 1.15 → golden hours

def detect_lighting_condition(image_bgr: np.ndarray):
    # Konversi BGR ke LAB color space
    lab   = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    # Ekstraksi channel L (luminance/intensitas cahaya).
    luminance_channel     = lab[:, :, 0]           # channel luminance (0–255)
    # Hitung rata-rata luminance untuk menentukan gelap/terang.
    mean_luminance = float(np.mean(luminance_channel))

    # Hitung rasio R/B untuk mendeteksi golden hours (cahaya kemerahan saat matahari terbit/terbenam).
    # dengan "karakteristik pencahayaan kemerahan" pada golden hours.
    b, g, r = cv2.split(image_bgr.astype(np.float32))
    mean_r, mean_b = float(np.mean(r)), float(np.mean(b))
    rb_ratio = mean_r / (mean_b + 1e-6)  # golden hours: merah dominan

    if mean_luminance < LOW_LIGHT_THRESHOLD:
        # print("low light")
        return preprocess_low_light(image_bgr)
    elif mean_luminance < GOLDEN_HOUR_THRESHOLD and rb_ratio > 1.15:
        # print("golden hours")
        return preprocess_golden_hours(image_bgr)
    else:
        # print("normal hours")
        return preprocess_normal(image_bgr)
    # if mean_luminance < GOLDEN_HOUR_THRESHOLD and rb_ratio > 1.15:
    #     # print("golden hours")
    #     return image_bgr, 1
    # else:
    #     # print("normal hours")
    #     return image_bgr, 0

# Konfigurasi path - gunakan salah satu struktur berikut:

# Struktur 1: Dengan splits (train/val/test)
# src_root = Path('/content/close-up_dataset')
# dst_root = Path('/content/dataset_preprocessed')
# use_splits = True

# Struktur 2: Tanpa splits (combined&prep_dataset - flat structure)
# src_root = Path('C:\\Skirpsi\\model-dev\\data_preparation_v2\\combined&prep_dataset')
# dst_root = Path('C:\\Skirpsi\\model-dev\\data_preparation_v2\\combined&prep_dataset_preprocessed')
src_root = Path('C:\\Skirpsi\\model-dev\\golden-low-sample')
dst_root = Path('C:\\Skirpsi\\model-dev\\golden-low-proces')
use_splits = False

# Buat folder utama
if dst_root.exists():
    shutil.rmtree(dst_root)
dst_root.mkdir(parents=True, exist_ok=True)

# Copy class_counts.csv jika ada
src_csv = src_root / 'class_counts.csv'
if src_csv.exists():
    shutil.copy(src_csv, dst_root / 'class_counts.csv')
    print(f"✓ Copied class_counts.csv")

image_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']

if use_splits:
    # Proses dengan struktur splits (train/val/test)
    for split in ['train', 'val', 'test']:
        src_split_dir = src_root / split
        dst_split_dir = dst_root / split

        # Labels
        src_labels = src_split_dir / 'labels'
        dst_labels = dst_split_dir / 'labels'

        if src_labels.exists():
            shutil.copytree(src_labels, dst_labels, dirs_exist_ok=True)

        # Images
        src_images = src_split_dir / 'images'
        dst_images = dst_split_dir / 'images'

        if src_images.exists():
            dst_images.mkdir(parents=True, exist_ok=True)
            count = 0

            for img_path in src_images.glob('*'):
                if img_path.suffix.lower() not in image_exts:
                    continue

                img_bgr = cv2.imread(str(img_path))

                if img_bgr is None:
                    print(f'✗ Gagal baca: {img_path}')
                    continue

                processed = detect_lighting_condition(img_bgr)
                dst_path = dst_images / img_path.name

                success = cv2.imwrite(str(dst_path), processed)

                if not success:
                    print(f'✗ Gagal menyimpan: {dst_path}')
                else:
                    count += 1

            print(f"✓ Processed {split}: {count} images")
else:
    # Proses dengan struktur flat (tanpa splits)
    # Copy labels
    src_labels = src_root / 'labels'
    dst_labels = dst_root / 'labels'

    if src_labels.exists():
        shutil.copytree(src_labels, dst_labels, dirs_exist_ok=True)
        print(f"✓ Copied labels folder")

    # Process images
    src_images = src_root / 'images'
    dst_images = dst_root / 'images'

    if src_images.exists():
        dst_images.mkdir(parents=True, exist_ok=True)
        count = 0
        low_light_count = 0
        golden_hour_count = 0
        normal_count = 0

        print("\nProcessing images with lighting condition detection...")
        for idx, img_path in enumerate(sorted(src_images.glob('*')), 1):
            if img_path.suffix.lower() not in image_exts:
                continue

            img_bgr = cv2.imread(str(img_path))

            if img_bgr is None:
                print(f'✗ [{idx}] Gagal baca: {img_path.name}')
                continue

            # Detect lighting condition
            lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
            luminance_channel = lab[:, :, 0]
            mean_luminance = float(np.mean(luminance_channel))

            b, g, r = cv2.split(img_bgr.astype(np.float32))
            mean_r, mean_b = float(np.mean(r)), float(np.mean(b))
            rb_ratio = mean_r / (mean_b + 1e-6)

            # Apply preprocessing
            # processed = detect_lighting_condition(img_bgr)
            processed = detect_lighting_condition(img_bgr)
            # if isGolden == 0:
            #     continue

            dst_path = dst_images / img_path.name

            success = cv2.imwrite(str(dst_path), processed)

            if success:
                count += 1
                if mean_luminance < LOW_LIGHT_THRESHOLD:
                    low_light_count += 1
                elif mean_luminance < GOLDEN_HOUR_THRESHOLD and rb_ratio > 1.15:
                    golden_hour_count += 1
                else:
                    normal_count += 1
                # if mean_luminance < GOLDEN_HOUR_THRESHOLD and rb_ratio > 1.15:
                #     golden_hour_count += 1


                if idx % 100 == 0:
                    print(f'  [{idx}] Processed: {img_path.name}')
            else:
                print(f'✗ [{idx}] Gagal menyimpan: {img_path.name}')

        print(f"\n✓ Processing completed!")
        print(f"  Total images processed: {count}")
        print(f"  - Low-light: {low_light_count}")
        print(f"  - Golden hour: {golden_hour_count}")
        print(f"  - Normal: {normal_count}")
