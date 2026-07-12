import cv2
import numpy as np


def create_camera_matrix(frame_shape):
    height, width = frame_shape[:2]
    # Focal length yang proporsional dengan ukuran frame
    fx = fy = max(width, height)
    # Principal point di tengah frame
    px = width / 2
    py = height / 2

    camera_matrix = np.array([[fx, 0, px],
                              [0, fy, py],
                              [0, 0, 1]], dtype=np.float32)

    return camera_matrix


class CameraCalibration:
    def __init__(self, dist_coeffs, frame_shape, alpha):
        self.dist_coeffs = dist_coeffs
        self.frame_shape = frame_shape
        self.alpha = alpha
        self.camera_matrix = create_camera_matrix(frame_shape)
        self.roi = None
        self.map1 = None
        self.map2 = None
        self.init_undistort()

    def init_undistort(self):
        height, width = self.frame_shape[:2]

        new_camera_matrix, self.roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, (width, height), self.alpha, (width, height))

        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.camera_matrix, self.dist_coeffs, None, new_camera_matrix, (width, height), cv2.CV_16SC2)

    def undistort(self, frame):
        undistorted = cv2.remap(frame, self.map1, self.map2, interpolation=cv2.INTER_LINEAR)

        if self.alpha == 1.0:
            x, y, w, h = self.roi
            return undistorted[y:y+h, x:x+w]

        return undistorted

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

import math


def adaptive_gamma_correction(image_bgr: np.ndarray) -> np.ndarray:
    """
    Adaptive Gamma Correction berbasis analisis histogram.
    Gamma dihitung otomatis dari mean luminance:
      gamma < 1 → cerahkan (low-light)
      gamma > 1 → gelapkan (overexposed)
    Referensi: Li et al. (2020), Yu et al. (2021)
    """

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
    enhanced = adaptive_gamma_correction(balanced)
    return enhanced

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
        return preprocess_low_light(image_bgr), "low_light"
    elif mean_luminance < GOLDEN_HOUR_THRESHOLD and rb_ratio > 1.15:
        # print("golden hours")
        return preprocess_golden_hours(image_bgr), "golden_hours"
    else:
        # print("normal hours")
        return preprocess_normal(image_bgr), "normal"


def get_accurate_measurement_v2(frame: np.ndarray, yolo_bbox: tuple) -> tuple:
    """
    Adaptive accurate measurement untuk deteksi sampah meso (0.5-2.5cm) dan
    macro (2.5-100cm).

    Strategi adaptif berdasarkan ukuran ROI:
    - ROI kecil  (meso-like)  → blur ringan, adaptive threshold, kernel (3,3)
    - ROI besar  (macro-like) → tanpa blur, threshold fixed+Otsu, kernel (5,5)

    Seleksi kontur terbaik via scoring multi-kriteria:
    - Area (proporsi relatif terhadap ROI)
    - Sentralitas (seberapa dekat pusat kontur ke pusat ROI)
    - Rasio aspek (hindari bbox terlalu pipih atau lonjong)

    Returns:
        (x1, y1, x2, y2, width, height) dalam koordinat frame asli
    """
    x1, y1, x2, y2 = yolo_bbox
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(frame.shape[1], x2); y2 = min(frame.shape[0], y2)

    if x2 <= x1 or y2 <= y1:
        return x1, y1, x2, y2, x2 - x1, y2 - y1

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return x1, y1, x2, y2, x2 - x1, y2 - y1

    roi_h, roi_w = roi.shape[:2]
    roi_area = roi_h * roi_w
    roi_cx, roi_cy = roi_w / 2.0, roi_h / 2.0

    # Threshold 40x40 px sebagai pemisah meso / macro
    IS_SMALL_THRESHOLD = 40 * 40 # 1600 px² → meso, di atas itu macro
    is_small = roi_area < IS_SMALL_THRESHOLD

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # --- Preprocessing adaptif ---
    if is_small:
        # Blur ringan: meredam noise tanpa menghapus tepi objek kecil
        gray_proc = cv2.GaussianBlur(gray, (3, 3), 0)
        morph_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        min_area = max(30, int(roi_area * 0.01))   # 1%, min 30 px
    else:
        # Blur sedang: cukup untuk noise kamera tanpa mengaburkan tepi besar
        gray_proc = cv2.GaussianBlur(gray, (5, 5), 0)
        morph_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        min_area = max(100, int(roi_area * 0.02))  # 2%, min 100 px

    max_area = roi_area * 0.92  # Mencegah ekspansi ke seluruh background

    # --- Kumpulan metode threshold ---
    # Selalu gunakan adaptive (robust terhadap variasi pencahayaan)
    methods = [
        # Adaptive Gaussian (teruji terbaik untuk objek buram/tidak jelas)
        cv2.adaptiveThreshold(gray_proc, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2),
        # Otsu (bimodal histogram — cocok saat objek kontras dengan background)
        cv2.threshold(gray_proc, 0, 255,
            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1],
        cv2.threshold(gray_proc, 0, 255,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1],
    ]

    best_contour = None
    best_score = -1.0

    for thresh in methods:
        # Morphological closing: menyambung bagian kontur yang terputus
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, morph_k)
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area or area > max_area:
                continue

            cx_c, cy_c, cw, ch = cv2.boundingRect(contour)
            if cw <= 0 or ch <= 0:
                continue

            # Pusat kontur
            cont_cx = cx_c + cw / 2.0
            cont_cy = cy_c + ch / 2.0

            # --- Komponen skor ---

            # 1. Area score: preferensi kontur yang lebih besar (tapi tetap dalam batas)
            #    Dinormalisasi agar tidak mendominasi
            area_score = area / max_area

            # 2. Centrality score: objek yang dideteksi YOLO seharusnya mendekati
            #    pusat ROI. Jauh dari pusat = kemungkinan noise atau tepi frame.
            dist = np.sqrt((cont_cx - roi_cx) ** 2 + (cont_cy - roi_cy) ** 2)
            max_dist = np.sqrt(roi_cx ** 2 + roi_cy ** 2)
            centrality_score = 1.0 - (dist / max_dist) if max_dist > 0 else 1.0

            # 3. Aspect ratio score: sampah umumnya tidak terlalu pipih
            #    Rasio aspek ideal < 5:1. Lebih dari itu → penalti.
            aspect = max(cw, ch) / max(min(cw, ch), 1)
            aspect_score = 1.0 / (1.0 + max(0.0, aspect - 5.0) * 0.25)

            # --- Bobot skor ---
            # Sentralitas diberi bobot cukup rendah karena YOLO bbox tidak cukup akurat, terutama objek kecil
            # dalam posisi — kita hanya memperhalus ukurannya.
            score = (0.55 * area_score +
                     0.30 * centrality_score +
                     0.15 * aspect_score)

            if score > best_score:
                best_score = score
                best_contour = contour

    if best_contour is not None:
        cx, cy, cw, ch = cv2.boundingRect(best_contour)
        return x1 + cx, y1 + cy, x1 + cx + cw, y1 + cy + ch, cw, ch

    # Fallback: kembalikan bbox YOLO asli tanpa perubahan
    return x1, y1, x2, y2, x2 - x1, y2 - y1


def get_accurate_measurement(frame, yolo_bbox):
    """
    Menggunakan contour detection dalam YOLO ROI untuk pengukuran akurat
    """
    x1, y1, x2, y2 = yolo_bbox

    # Pastikan koordinat valid
    x1, y1 = max(0, x1), max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)

    if x2 <= x1 or y2 <= y1:
        return x1, y1, x2, y2, x2-x1, y2-y1

    # Crop ROI dari YOLO bbox
    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        return x1, y1, x2, y2, x2-x1, y2-y1

    # Convert to grayscale
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Multiple threshold methods
    methods = [
        cv2.threshold(gray_roi, 100, 255, cv2.THRESH_BINARY_INV)[1],
        cv2.threshold(gray_roi, 127, 255, cv2.THRESH_BINARY_INV)[1],
        cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(gray_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    ]

    best_contour = None
    best_area = 0

    for thresh in methods:
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)

            if area > 100 and area > best_area:
                best_area = area
                best_contour = largest

    if best_contour is not None:
        x, y, w, h = cv2.boundingRect(best_contour)
        accurate_x1 = x1 + x
        accurate_y1 = y1 + y
        accurate_x2 = accurate_x1 + w
        accurate_y2 = accurate_y1 + h
        return accurate_x1, accurate_y1, accurate_x2, accurate_y2, w, h

    return x1, y1, x2, y2, x2-x1, y2-y1

from decimal import Decimal, ROUND_HALF_UP

def round_half_up(value, decimals=4):
    factor = Decimal('0.1') ** decimals # or Decimal('0.0001')
    # Using string conversion to avoid binary float representation error
    return float(Decimal(str(value)).quantize(factor, rounding=ROUND_HALF_UP))

def constanta_size_calibration(resolution):
    # Untuk resolusi lain, gunakan pendekatan invers yang lebih fisikal
    # C = base_k * base_resolution / actual_resolution
    base_res = 1080
    base_k = 0.0011
    constanta = (base_k * base_res) / resolution

    return round_half_up(constanta, decimals=4)

class SizeCalibration:
    def __init__(self, resolution, camera_distance):
        self.scale_factor = round_half_up((camera_distance * constanta_size_calibration(resolution)), 2)

    def pixel_to_cm(self, pixel_length):
        return pixel_length * self.scale_factor

    def classify_size(self, bbox_width_px, bbox_height_px):
        max_size = self.pixel_to_cm(max(bbox_width_px, bbox_height_px))

        if 0.5 <= max_size <= 2.5:
            return "meso"
        elif 2.5 < max_size <= 100.0:
            return "macro"
        else:
            return "lain"


import json
import datetime
from pathlib import Path
import time
from collections import defaultdict

class SnapshotManager:
    def __init__(self, interval_sec: float, save_dir: Path, save_images: bool):
        self.interval    = interval_sec
        self.save_dir    = save_dir
        self.save_images = save_images
        self.last_time   = time.time()  # Waktu snapshot terakhir
        self.snap_count  = 0
        self.log         = []

        # Akumulasi counter per kategori
        self.total_counts = defaultdict(int)

        if save_images:
            save_dir.mkdir(parents=True, exist_ok=True)

    def is_snapshot_time(self, current_time: float) -> bool:
        """Cek apakah sudah waktunya snapshot"""
        return (current_time - self.last_time) >= self.interval

    def record_snapshot(self, frame: np.ndarray, detections: list,
                        condition: str, timestamp: float):
        """
        Record snapshot dengan frame yang sudah di-annotate
        """
        # UPDATE last_time ke waktu sekarang (BUKAN timestamp parameter)
        self.last_time = timestamp
        self.snap_count += 1
        ts_str = datetime.datetime.fromtimestamp(timestamp).strftime("%Y%m%d_%H%M%S")

        # Hitung per kategori dalam snapshot ini
        snap_counts = defaultdict(int)
        for det in detections:
            key = f"{det['class']}_{det['size']}"
            snap_counts[key] += 1
            self.total_counts[key] += 1

        # Simpan gambar snapshot (sudah di-annotate)
        filename = None
        if self.save_images and frame is not None:
            filename = f"snap_{self.snap_count:04d}_{ts_str}.jpg"
            cv2.imwrite(str(self.save_dir / filename), frame)
            print(f"    💾 Snapshot saved: {filename}")  # Debug

        # Log entry
        entry = {
            "snapshot_id" : self.snap_count,
            "timestamp"   : ts_str,
            "condition"   : condition,
            "detections"  : len(detections),
            "counts"      : dict(snap_counts),
            "image"       : filename,
        }
        self.log.append(entry)
        return snap_counts

    def save_log(self, log_file: Path):
        summary = {
            "total_snapshots"    : self.snap_count,
            "snapshot_interval_s": self.interval,
            "cumulative_counts"  : dict(self.total_counts),
            "snapshots"          : self.log,
        }
        with open(log_file, 'w') as f:
            json.dump(summary, f, indent=2)
        # print(f"\n💾 Log tersimpan: {log_file}")

# ─────────────────────────────────────────────────────────────────────────────
#  DISPLAY OVERLAY (Refactored)
# ─────────────────────────────────────────────────────────────────────────────
COLORS = {
    ("plastic",    "macro") : (0,   200, 255),   # kuning
    ("plastic",    "meso")  : (0,   140, 255),   # oranye
    ("nonplastic", "macro") : (50,  200,  50),   # hijau
    ("nonplastic", "meso")  : (50,  255, 150),   # hijau muda
}
CONDITION_COLORS = {
    'normal'       : (0, 220, 0),
    'low_light'    : (255, 160, 0),
    'golden_hours' : (0, 180, 255),
}
CONDITION_LABELS = {
    'normal'       : 'Normal',
    'low_light'    : 'Low-light',
    'golden_hours' : 'Golden Hours',
}

def draw_detections(frame: np.ndarray, detections: list,
                    condition: str, snap_manager: SnapshotManager,
                    next_snap_in: float, fps: float,
                    is_snapshot: bool = False) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    # ===== SKALA ADAPTIF =====
    base = 720
    scale = min(w, h) / base
    scale = max(0.4, min(1.2, scale))

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Ukuran font untuk berbagai elemen
    font_scale_panel = 0.5 * scale          # untuk panel kiri bawah
    font_scale_condition = 0.8 * scale      # kondisi & FPS (diperbesar)
    font_scale_label = 0.55 * scale         # label di atas bbox (diperbesar)
    font_scale_flash = 1.0 * scale          # teks SNAPSHOT!

    thickness_panel = max(1, int(scale * 1.2))
    thickness_condition = max(1, int(scale * 1.5))
    margin = int(8 * scale)
    line_spacing = int(18 * scale)

    # ===== PANEL KIRI BAWAH =====
    lines = [("Snapshot #{}".format(snap_manager.snap_count), (255, 255, 100)),
             ("Next in: {:.1f}s".format(next_snap_in), (160, 160, 160)), ("", None)]
    categories = [
        ("plastic_macro", "Plastik Makro", (0, 200, 255)),
        ("plastic_meso", "Plastik Meso", (0, 140, 255)),
        ("nonplastic_macro", "Non-plastik Makro", (50, 200, 50)),
        ("nonplastic_meso", "Non-plastik Meso", (50, 255, 150)),
    ]
    for key, label, color in categories:
        count = snap_manager.total_counts.get(key, 0)
        lines.append(("{}: {}".format(label, count), color))
    total = sum(snap_manager.total_counts.values())
    lines.append(("TOTAL: {}".format(total), (255, 255, 255)))

    # Hitung dimensi panel
    text_infos = []
    max_w = 0
    total_h = 0
    for text, color in lines:
        if not text:
            total_h += int(line_spacing * 0.3)
            continue
        (tw, th), _ = cv2.getTextSize(text, font, font_scale_panel, thickness_panel)
        max_w = max(max_w, tw)
        total_h += th + line_spacing
        text_infos.append((text, color, tw, th))

    panel_w = max_w + 2 * margin
    panel_h = total_h + 2 * margin
    panel_x = margin
    panel_y = h - panel_h - margin

    # Gambar background panel
    cv2.rectangle(out, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 0, 0), -1)
    cv2.rectangle(out, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (200, 200, 200), 1)

    # Tulis teks panel
    cur_y = panel_y + margin + (text_infos[0][3] if text_infos else 0)
    for text, color, tw, th in text_infos:
        if not text:
            cur_y += int(line_spacing * 0.3)
            continue
        x = panel_x + panel_w - margin - tw
        cv2.putText(out, text, (x, cur_y), font, font_scale_panel, color, thickness_panel, cv2.LINE_AA)
        cur_y += th + line_spacing

    # ===== BOUNDING BOX & LABEL =====
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det['bbox']]
        key = (det['class'], det['size'])
        color = COLORS.get(key, (200, 200, 200))
        label = f"{det['class']} {det['size']} {det['size_cm']:.1f}cm {det['conf']:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, font, font_scale_label, 1)
        cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4), font, font_scale_label, (0, 0, 0), 1, cv2.LINE_AA)

    # ===== KONDISI & FPS (dengan background yang pas) =====
    y_cond = int(30 * scale)

    # Siapkan teks dan ukuran
    texts = [
        (f"Kondisi: {CONDITION_LABELS.get(condition, condition)}",
         font_scale_condition,
         CONDITION_COLORS.get(condition, (200, 200, 200)),
         thickness_condition),
        (f"FPS: {fps:.1f}",
         font_scale_condition * 0.8,
         (180, 180, 180),
         thickness_condition - 1)
    ]

    # Hitung ukuran setiap baris dan posisi baseline
    sizes = []
    baselines = []
    current_y = y_cond
    for i, (text, fs, color, thick) in enumerate(texts):
        (tw, th), _ = cv2.getTextSize(text, font, fs, thick)
        sizes.append((tw, th))
        baselines.append(current_y)
        if i < len(texts) - 1:
            # baseline berikutnya = baseline sekarang + tinggi baris + jarak antar baris
            current_y += th + line_spacing

    # Tentukan bounding box gabungan untuk background
    margin_bg = int(5 * scale)
    x_base = int(10 * scale)
    x_bg = x_base - margin_bg

    # y_top = minimal dari (baseline - tinggi) dikurangi margin
    y_top = min(baselines[i] - sizes[i][1] for i in range(len(sizes))) - margin_bg
    # y_bottom = maksimal dari (baseline) ditambah margin (untuk mengakomodasi descenders)
    y_bottom = max(baselines) + margin_bg

    max_text_w = max(tw for tw, th in sizes)

    # Gambar background persegi panjang (hitam + border)
    cv2.rectangle(out,
                  (x_bg, y_top),
                  (x_bg + max_text_w + 2 * margin_bg, y_bottom),
                  (0, 0, 0), -1)
    cv2.rectangle(out,
                  (x_bg, y_top),
                  (x_bg + max_text_w + 2 * margin_bg, y_bottom),
                  (200, 200, 200), 1)

    # Tulis teks di atas background
    for i, (text, fs, color, thick) in enumerate(texts):
        cv2.putText(out, text, (x_base, baselines[i]),
                    font, fs, color, thick, cv2.LINE_AA)

    # ===== SNAPSHOT FLASH DI TENGAH AGK ATAS =====
    if next_snap_in < 0.5 and not is_snapshot:
        cv2.rectangle(out, (0, 0), (w, h), (0, 0, 255), 4)
        flash_text = "SNAPSHOT!"
        (tw, th), _ = cv2.getTextSize(flash_text, font, font_scale_flash, 2)
        x_center = (w - tw) // 2
        y_center = int(h * 0.25)   # 25% dari tinggi (tengah agak atas)
        cv2.putText(out, flash_text, (x_center, y_center + th // 2),
                    font, font_scale_flash, (0, 0, 255), 2, cv2.LINE_AA)

    return out

from ultralytics import YOLO

def main():
    # Path & configuration misc
    model_path = "training_model/model/Train-RiverWaste_yolo26s-dataset-v3/weights/best.pt"
    OUT_DIR = Path("result_detections")
    CAM_DIST = 80
    # stream_path = "video/testing perhitungan manual.mp4"
    stream_path = "video/distance-80cm.mp4"
    # CAM_DIST = 100.0
    # stream_path = "../videos/short-video.mp4"
    INTERVAL_SEC = 5.0
    CONF_THRESHOLD = 0.5
    # IMG_SIZE = 640
    SAVE_SNAPSHOT = False

    # kosongkan result deteksi yang lalu
    if OUT_DIR.exists() and OUT_DIR.is_dir():
        for file in OUT_DIR.iterdir():
            if file.is_file():
                file.unlink()

    # Baca data video
    video_cap = cv2.VideoCapture(stream_path)
    frame_width = int(video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_rate = video_cap.get(cv2.CAP_PROP_FPS)

    # Inisialisasi Kalibrasi Kamera, Kalibrasi Ukuran, Snapshot Manager, dan model
    cam_calib = CameraCalibration(
        dist_coeffs=np.array([-0.644281113, 0.372875800, -0.002035462, -0.000529546, -0.07368451]),
        frame_shape=(frame_height, frame_width),
        alpha=1.0
    )
    size_calib = SizeCalibration(
        resolution=frame_height,
        camera_distance=CAM_DIST,
    )
    snap_manager = SnapshotManager(
        interval_sec=INTERVAL_SEC,
        save_dir=OUT_DIR,
        save_images=SAVE_SNAPSHOT
    )
    model = YOLO(
        model_path
    )

    prev_time = time.time()
    fps_display = 0.0
    frame_count = 0



    try:
        while True:
            ret, frame_raw = video_cap.read()
            if not ret:
                # # restart video (loop)
                # video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                # continue

                # atau jika tidak ingin loop, maka break
                break

            now = time.time()
            frame_count += 1
            snapshot_taken_this_frame = False

            # Kalibrasi kamera (undistort)
            und_frame = cam_calib.undistort(frame_raw)

            # Deteksi kondisi pencahayaan dan preprocessing
            prep_frame, condition = detect_lighting_condition(und_frame)

            # Yolo Interference
            detections = []
            result_detection = model.predict(
                prep_frame,
                conf=CONF_THRESHOLD,
                # imgsz=IMG_SIZE,
                verbose=False
            )
            if result_detection and len(result_detection) > 0 and result_detection[0].boxes is not None:
                for bbox in result_detection[0].boxes:
                    # Ambil koordinat bbox, confidence, class id, dan nama kelas
                    x1, y1, x2, y2 = map(int, bbox.xyxy[0].tolist())
                    conf = float(bbox.conf[0])
                    cls_id = int(bbox.cls[0])
                    cls_name = model.names[cls_id]

                    if conf < CONF_THRESHOLD:
                        continue

                    # lakukan contour agar hasil bounding box lebih akurat
                    acc_x1, acc_y1, acc_x2, acc_y2, acc_width, acc_height = get_accurate_measurement_v2(prep_frame, (x1, y1, x2, y2))

                    # Kalibrasi ukuran (pixel → cm)
                    size_cm = size_calib.pixel_to_cm(max(acc_width, acc_height))
                    size_category = size_calib.classify_size(acc_width, acc_height)

                    # append data detection
                    detections.append({
                        "class": cls_name,
                        "size": size_category,
                        "conf": conf,
                        "bbox": [acc_x1, acc_y1, acc_x2, acc_y2],
                        "size_cm": size_cm,
                    })

            # snapshot counting
            is_snapshot_time = snap_manager.is_snapshot_time(now)
            if is_snapshot_time and not snapshot_taken_this_frame:
                 # Gunakan frame_proc yang sudah diproses untuk snapshot
                snapshot_frame = draw_detections(
                    prep_frame, detections, condition,
                    snap_manager, INTERVAL_SEC, fps_display,
                    is_snapshot=True
                )

                # Record snapshot dengan detections yang valid
                snap_counts = snap_manager.record_snapshot(
                    snapshot_frame if SAVE_SNAPSHOT else None,
                    detections, condition, now
                )

            # FPS calculation
            dt = now - prev_time
            if dt > 0:
                fps_display = 0.9 * fps_display + 0.1 * (1.0 / dt)
            prev_time = now
            # Hitung waktu untuk next snapshot display
            next_snap_in = max(0.0, INTERVAL_SEC - (now - snap_manager.last_time))

            # Render frame dengan overlay
            if detections:
                # Ada deteksi - tampilkan dengan HUD lengkap
                display = draw_detections(
                    prep_frame, detections, condition,
                    snap_manager, next_snap_in, fps_display,
                    is_snapshot=is_snapshot_time
                )
                cv2.imshow("Deteksi sampah", display)
                key = cv2.waitKey(1) & 0xFF
            else:
                # Tidak ada deteksi - tampilkan tanpa deteksi box, hanya HUD dasar
                display = draw_detections(
                    prep_frame, [], condition,
                    snap_manager, next_snap_in, fps_display,
                    is_snapshot=False
                )
                cv2.imshow("Deteksi sampah", display)
                key = cv2.waitKey(1) & 0xFF

            # interupt dengan tombol 'q', 'Q', atau ESC
            if key in (ord('q'), ord('Q'), 27):
                print("\n⛔  Dihentikan oleh pengguna.")
                break
    except KeyboardInterrupt:
        print("\n⛔  Dihentikan (KeyboardInterrupt)")


    finally:
        video_cap.release()
        cv2.destroyAllWindows()
if __name__ == "__main__":
    main()