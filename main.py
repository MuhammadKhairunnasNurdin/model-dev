import cv2
import numpy as np
import time
from ultralytics import YOLO
import sys
import os
import json
import paho.mqtt.client as mqtt
import subprocess
from dotenv import load_dotenv
import math
from decimal import Decimal, ROUND_HALF_UP



# Load environment variables
load_dotenv()
mqtt_broker = os.getenv('MQTT_BROKER', '127.0.0.1')
mqtt_port = int(os.getenv('MQTT_PORT', '1883'))
mqtt_topic = os.getenv('MQTT_TOPIC', 'waste/detections')
mqtt_username = os.getenv('MQTT_USERNAME', None)
mqtt_password = os.getenv('MQTT_PASSWORD', None)
mqtt_client = None
mqtt_connected = False
last_mqtt_publish = 0
mqtt_publish_interval = 1.0  # Publish every 1 second

print(f"MQTT Config:")
print(f"   - Broker: {mqtt_broker}")
print(f"   - Port: {mqtt_port}")
print(f"   - Topic: {mqtt_topic}")

def setup_mqtt():
    global mqtt_client, mqtt_connected
    try:
        # mqtt_client = mqtt.Client(transport="websockets")
        mqtt_client = mqtt.Client()

        # Pasang callback
        mqtt_client.on_connect = on_mqtt_connect
        mqtt_client.on_disconnect = on_mqtt_disconnect
        mqtt_client.on_publish = on_mqtt_publish

        # Set username & password
        if mqtt_username and mqtt_password:
            mqtt_client.username_pw_set(mqtt_username, mqtt_password)
            print(f"🔑 Using MQTT authentication with username '{mqtt_username}'")
        else:
            print("⚠️ No MQTT username/password provided, connecting without authentication")

        # TLS wajib kalau di MQTT Explorer tadi encryption ON
        # mqtt_client.tls_set()

        # Connect (host TIDAK pakai ws://)
        print(f"🔗 Connecting to MQTT broker: {mqtt_broker}:{mqtt_port}")
        mqtt_client.connect(mqtt_broker, mqtt_port, 60)
        mqtt_client.loop_start()

        # Tunggu sampai connect
        timeout = 10
        start_time = time.time()
        while not mqtt_connected and (time.time() - start_time) < timeout:
            time.sleep(0.1)

        if not mqtt_connected:
            raise Exception(f"❌ Failed to connect to MQTT broker {mqtt_broker}:{mqtt_port} within {timeout} seconds")

    except Exception as e:
        print(f"MQTT Error: {e}")
        if mqtt_client:
            mqtt_client.loop_stop()
        raise SystemExit(f"MQTT Connection Failed: {e}")

def on_mqtt_connect(client, userdata, flags, rc):
    """Callback when MQTT client connects"""
    global mqtt_connected
    if rc == 0:
        mqtt_connected = True
        print(f"✅ Connected to MQTT broker successfully!")
        print(f"📡 Publishing to topic: {mqtt_topic}")
    else:
        mqtt_connected = False
        print(f"❌ Failed to connect to MQTT broker. Code: {rc}")

def on_mqtt_disconnect(client, userdata, rc):
    """Callback when MQTT client disconnects"""
    global mqtt_connected
    mqtt_connected = False
    print(f"⚠️  Disconnected from MQTT broker. Code: {rc}")

def on_mqtt_publish(client, userdata, mid):
    """Callback when message is published"""
    # Optional: can be used for debugging publish success
    pass

def publish_mqtt_data(data_counter):
    """Publish simplified counting data to MQTT"""
    global last_mqtt_publish, mqtt_connected
    if not mqtt_client or not mqtt_connected:
        return

    current_time = time.time()

    # Check if enough time has passed since last publish
    if current_time - last_mqtt_publish < mqtt_publish_interval:
        return

    try:
        # Publish the simplified data
        json_data = json.dumps(data_counter)
        result = mqtt_client.publish(mqtt_topic, json_data)

        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            last_mqtt_publish = current_time
            # Data published successfully (silent mode)
        else:
            print(f"❌ Failed to publish MQTT data. Error code: {result.rc}")

    except Exception as e:
        print(f"❌ Error publishing MQTT data: {e}")
        # If publishing fails, try to reconnect
        mqtt_connected = False

def cleanup_mqtt():
    """Clean up MQTT connection"""
    if mqtt_client:
        try:
            mqtt_client.loop_stop()
            mqtt_client.disconnect()
            print("🔌 MQTT connection closed")
        except Exception as e:
            print(f"Error closing MQTT connection: {e}")

rtmp_url = os.getenv('RTMP_URL', 'rtmp://127.0.0.1:1935/hls/test')
ffmpeg_process = None
ffmpeg_cmd = None
streaming_enabled = True  # Enable streaming by default
stream_width = 854
stream_height = 480
# stream_fps = 15
stream_fps = 30
frames_streamed = 0
restart_attempts = 0
max_restart_attempts = 3

print(f"RTMP Configuration:")
print(f"   - URL: {rtmp_url}")
print(f"   - Resolution: {stream_width}x{stream_height}")
print(f"   - FPS: {stream_fps}")


def setup_rtmp_streaming():
    """Initialize RTMP streaming with FFmpeg"""
    global ffmpeg_process, streaming_enabled, ffmpeg_cmd
    try:
        # Test FFmpeg availability
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)

        ffmpeg_cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{stream_width}x{stream_height}",
            "-r", str(stream_fps), "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-tune", "zerolatency", "-profile:v", "baseline",
            "-level", "3.0", "-b:v", "400k", "-maxrate", "400k", "-bufsize", "800k",
            "-pix_fmt", "yuv420p", "-g", "30", "-keyint_min", "15",
            "-sc_threshold", "0", "-x264-params", "nal-hrd=cbr:force-cfr=1",
            "-f", "flv", rtmp_url
        ]

        ffmpeg_process = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0
        )

        print(f"✅ RTMP streaming initialized successfully")

    except subprocess.CalledProcessError:
        print(f"❌ FFmpeg not found. RTMP streaming disabled.")
        streaming_enabled = False
    except Exception as e:
        print(f"❌ RTMP streaming setup failed: {e}")
        streaming_enabled = False


def stream_frame(frame):
    """Stream frame to RTMP server"""
    global ffmpeg_process, frames_streamed
    if not streaming_enabled or not ffmpeg_process:
        return

    try:
        # Check if ffmpeg process is still running
        if ffmpeg_process.poll() is not None:
            restart_rtmp_streaming()
            return

        # Resize frame to streaming resolution
        stream_frame = cv2.resize(frame, (stream_width, stream_height))
        frame_bytes = stream_frame.tobytes()

        # Write frame to ffmpeg stdin
        ffmpeg_process.stdin.write(frame_bytes)
        ffmpeg_process.stdin.flush()
        frames_streamed += 1

    except (BrokenPipeError, OSError) as e:
        print(f"⚠️ Streaming pipe error, attempting restart...")
        restart_rtmp_streaming()
    except Exception as e:
        # Only print errors periodically to avoid spam
        if frames_streamed % 100 == 0:
            print(f"❌ Streaming error: {e}")


def restart_rtmp_streaming():
    """Restart RTMP streaming if it fails"""
    global restart_attempts, ffmpeg_process, streaming_enabled, ffmpeg_cmd
    restart_attempts += 1
    if restart_attempts > max_restart_attempts:
        print(f"❌ Max restart attempts ({max_restart_attempts}) reached. Disabling RTMP streaming.")
        streaming_enabled = False
        return

    try:
        print(f"🔄 Restarting RTMP streaming (attempt {restart_attempts}/{max_restart_attempts})")

        # Terminate existing process
        if ffmpeg_process:
            ffmpeg_process.terminate()
            try:
                ffmpeg_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                ffmpeg_process.kill()

        # Wait before restart
        time.sleep(2)

        # Start new process
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{stream_width}x{stream_height}",
            "-r", str(stream_fps), "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-tune", "zerolatency", "-profile:v", "baseline",
            "-level", "3.0", "-b:v", "400k", "-maxrate", "400k", "-bufsize", "800k",
            "-pix_fmt", "yuv420p", "-g", "30", "-keyint_min", "15",
            "-sc_threshold", "0", "-x264-params", "nal-hrd=cbr:force-cfr=1",
            "-f", "flv", rtmp_url
        ]

        ffmpeg_process = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0
        )

        print(f"✅ RTMP streaming restarted successfully")

    except Exception as e:
        print(f"❌ Failed to restart RTMP streaming: {e}")
        if restart_attempts >= max_restart_attempts:
            streaming_enabled = False


def cleanup_rtmp_streaming():
    """Clean up RTMP streaming"""
    if ffmpeg_process:
        try:
            ffmpeg_process.stdin.close()
            ffmpeg_process.terminate()
            ffmpeg_process.wait(timeout=5)
            print("🔌 RTMP streaming stopped")
        except subprocess.TimeoutExpired:
            ffmpeg_process.kill()
            print("🔌 RTMP streaming force stopped")
        except Exception as e:
            print(f"Error stopping RTMP streaming: {e}")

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

    # Konversi ke LAB → pisahkan L, A, B. "Penerapan CLAHE pada channel
    # luminance (L dalam LAB atau V dalam HSV) lebih efektif dibandingkan RGB".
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
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    # Ekstraksi channel L (luminance/intensitas cahaya).
    luminance_channel = lab[:, :, 0]           # channel luminance (0–255)
    # Hitung rata-rata luminance untuk menentukan gelap/terang.
    mean_luminance = float(np.mean(luminance_channel))

    # Hitung rasio R/B untuk mendeteksi golden hours (cahaya kemerahan saat matahari terbit/terbenam).
    # dengan "karakteristik pencahayaan kemerahan" pada golden hours.
    b, g, r = cv2.split(image_bgr.astype(np.float32))
    mean_r, mean_b = float(np.mean(r)), float(np.mean(b))
    rb_ratio = mean_r / (mean_b + 1e-6)  # golden hours: merah dominan

    if mean_luminance < LOW_LIGHT_THRESHOLD:
        return preprocess_low_light(image_bgr), "low_light"
    elif mean_luminance < GOLDEN_HOUR_THRESHOLD and rb_ratio > 1.15:
        return preprocess_golden_hours(image_bgr), "golden_hours"
    else:
        return preprocess_normal(image_bgr), "normal"

def create_camera_matrix(frame_shape):
    width, height = frame_shape[:2]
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
    def __init__(self, frame_shape, alpha, dist_coeffs=None):
        if dist_coeffs is None:
            dist_coeffs = [-0.644281113, 0.372875800, -0.002035462, -0.000529546, -0.07368451]
        self.dist_coeffs = np.array([dist_coeffs])
        self.frame_shape = frame_shape
        self.alpha = alpha
        self.camera_matrix = create_camera_matrix(frame_shape)
        self.roi = None
        self.map1 = None
        self.map2 = None
        self.init_undistort()

    def init_undistort(self):
        width, height = self.frame_shape[:2]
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

def get_accurate_measurement(frame: np.ndarray, yolo_bbox: tuple) -> tuple:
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

class SizeCalibration:
    def __init__(self, resolution, camera_distance):
        self.scale_factor = round_half_up((camera_distance * constanta_size_calibration(resolution)), 2)

    def pixel_to_cm(self, pixel_length):
        return pixel_length * self.scale_factor

    def classify_size(self, bbox_width_px, bbox_height_px):
        max_size = self.pixel_to_cm(max(bbox_width_px, bbox_height_px))

        if 0.5 <= max_size <= 2.5:
            return "meso", (255, 255, 0)    # cyan color bbox meso
        elif 2.5 < max_size <= 100.0:
            return "makro", (0, 255, 255)   # red color bbox meso
        else:
            return "lain", (128, 128, 128)  # grey color bbox meso

class SnapshotManager:
    def __init__(self, interval_sec: float):
        self.interval    = interval_sec
        self.last_time   = time.time()  # Waktu snapshot terakhir

    def is_snapshot_time(self, current_time):
        return (current_time - self.last_time) >= self.interval
    def reset_timer(self, current_time):
        self.last_time = current_time

# initialize MQTT and RTMP
setup_mqtt()
if streaming_enabled:
    setup_rtmp_streaming()

# dump system setup data from system-setup.json
with open('system-setup-1.json', 'r') as f:
    config = json.load(f)

# extract system setup data for detection
model_path = config.get('model_path')
detection_threshold = config.get('detection_treshold', 0.5)
camera_source = config.get('camera_source', 0)
dist_coeffs = config.get('dist_coeffs', None)
camera_distance = config.get('camera_distance')
snapshot_interval = config.get('snapshot_interval', 3)

# capture frame and read frame data
def open_video_source(source, max_attempts=5, delay=2):
    """
    Try to open video source multiple times before giving up.
    Returns cv2.VideoCapture object or None.
    """
    for attempt in range(max_attempts):
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            print(f"✅ Video source opened: {source}")
            return cap
        print(f"⚠️  Failed to open source (attempt {attempt+1}/{max_attempts})")
        time.sleep(delay)
    return None
print(f"📷 Attempting to open video source: {camera_source}")
cap = open_video_source(camera_source, max_attempts=3, delay=2)
if cap is None:
    print("❌ Video setup failed after multiple attempts!")
    print("\nPossible solutions:")
    print("1. Check if video file exists or camera is connected")
    print("2. Check video file format (MP4, AVI, MOV supported)")
    print("3. Check file permissions or camera driver")
    print("4. Try different video codec or source index")
    cleanup_mqtt()
    cleanup_rtmp_streaming()
    sys.exit(1)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
camera_fps = cap.get(cv2.CAP_PROP_FPS)
print(f"📐 Resolution: {frame_width}x{frame_height}, FPS: {camera_fps:.2f}")

# initialize camera calibration (if there are dist_coeffs in system-setup), size calibration, snapshot manager, and model
isCalibrate = False
cam_calib = None
if dist_coeffs is not None:
    cam_calib = CameraCalibration(
        dist_coeffs=dist_coeffs,
        frame_shape=(frame_width, frame_height),
        alpha=1.0
    )
    isCalibrate = True
    print("✅ Camera calibration enabled (distortion correction will be applied).")
else:
    print("ℹ️  No distortion coefficients provided – skipping camera calibration.")
size_calib = SizeCalibration(
    resolution=frame_height,
    camera_distance=camera_distance,
)
print(f"📏 Size calibration: {size_calib.scale_factor:.4f} cm/pixel (at {camera_distance} cm)")
snap_manager = SnapshotManager(
    interval_sec=snapshot_interval
)
print(f"✅ Snapshot with interval: {snapshot_interval}")
model = YOLO(model_path)
print(f"🧠 YOLO model loaded from: {model_path}")

# reconect when stream from cctv or camera is suddenly stop
MAX_RECONNECT_ATTEMPTS = 20
RECONNECT_DELAY = 3
BACKOFF_MULTIPLIER = 1.5
MAX_DELAY = 60
attempts = 0
delay = RECONNECT_DELAY

# frame interfal for frame rate limiter when loop is too fast for logic in if (snapshot)
frame_interval = 1.0 / max(camera_fps, 30.0)
# test snap count and save snapshots image with bbox
test_count = 0


def save_snapshot_image(frame, detections, count, output_dir="snapshots/bbox"):
    """
    detections: list of tuples (x1,y1,x2,y2, label, conf, size_cm, color)
    """
    os.makedirs(output_dir, exist_ok=True)
    img = frame.copy()

    for (x1, y1, x2, y2, label, size_cm, color) in detections:
        # Gambar bounding box dengan warna spesifik kategori
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        # Teks: nama kelas + ukuran dalam cm
        text = f"{size_cm:.2f} cm"
        cv2.putText(img, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


    # Nama file unik berdasarkan timestamp (detik + milidetik)
    # sec = int(timestamp)
    # msec = int((timestamp - sec) * 1000)
    # filename = f"snapshot_{sec}_{msec:03d}.jpg"
    filename = f"snapshot_{count}.jpg"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, img)

# initilize data to send with MQTT
data = {
    "plastic_makro": 0,
    "plastic_meso": 0,
    "nonplastic_makro": 0,
    "nonplastic_meso": 0
}

# process stream from camera
print("🚀 Monitoring started. Press Ctrl+C to stop.")
try:
    while attempts < MAX_RECONNECT_ATTEMPTS:
        # start iteration time
        loop_start = time.time()

        # check if capture is open and valid; if in video mode will loop, but if in stream cctv or camera will check if working properly
        if cap is None or not cap.isOpened():
            print(f"⚠️  Video capture is closed or not opened. Reconnecting... (attempt {attempts+1})")
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(camera_source)
            if not cap.isOpened():
                print(f"❌ Reconnect failed. Waiting {delay:.1f}s before retry.")
                attempts += 1
                time.sleep(delay)
                # adding delay time when reconeect again
                delay = min(delay * BACKOFF_MULTIPLIER, MAX_DELAY)
                continue
            else:
                print("✅ Video source reconnected successfully.")
                # reset attempts and delay on success
                attempts = 0
                delay = RECONNECT_DELAY
                # reset timer on snapshot manager, so when we do reconnect we not immidiatly do snapshoot
                # snap_manager.reset_timer(time.time())

        # check if frame is readable
        ret, frame = cap.read()
        if not ret:
            print("⚠️  Frame read failed – stream may have ended. Releasing capture.")
            # cap.release()
            # cap = None
            # continue
            break

        # get current time for interval snapshot logic
        now = time.time()

        # do camera calibrate for frame when dist_coeffs data in system-setup available
        if isCalibrate:
            frame = cam_calib.undistort(frame)

        if snap_manager.is_snapshot_time(now):
            detections_to_save = []  # <-- list untuk menyimpan deteksi yang akan disimpan
            # preprocessing image
            prep_frame, condition = detect_lighting_condition(frame)
            # detection with model
            result_detection = model.predict(
                prep_frame,
                conf=detection_threshold
            )
            if result_detection and len(result_detection) > 0 and result_detection[0].boxes is not None:
                for bbox in result_detection[0].boxes:
                    # pick bounding box coordinate, confidence, class id and class name
                    x1, y1, x2, y2 = map(int, bbox.xyxy[0].tolist())
                    conf = float(bbox.conf[0])
                    cls_id = int(bbox.cls[0])
                    cls_name = model.names[cls_id]

                    if conf < detection_threshold:
                        continue

                    # using countour and some filter to check to make bounding box result more accurate
                    acc_x1, acc_y1, acc_x2, acc_y2, acc_width, acc_height = get_accurate_measurement(prep_frame, (x1, y1, x2, y2))

                    # size calibration (pixel → cm)
                    size_cm = size_calib.pixel_to_cm(max(acc_width, acc_height))
                    size_category, color_bbox = size_calib.classify_size(acc_width, acc_height)

                    # use key for counter, ex: "plastic_meso", "nonplastic_makro" or "plastic_lain"
                    key =f"{cls_name}_{size_category}"
                    # update data when in category meso or macro
                    if size_category in ['meso', 'makro']:
                        data[key] += 1
                        # Kumpulkan deteksi untuk disimpan (gunakan koordinat akurat)
                        # Warna untuk masing-masing kategori (BGR)
                        # CATEGORY_COLORS = {
                        #     "plastic_makro": (0, 255, 0),  # hijau
                        #     "plastic_meso": (0, 255, 255),  # kuning
                        #     "nonplastic_makro": (0, 0, 255),  # merah
                        #     "nonplastic_meso": (255, 0, 255)  # magenta
                        # }
                        # color = CATEGORY_COLORS.get(key, (128, 128, 128))  # default abu-abu kategori selain 2 ini
                        # detections_to_save.append((acc_x1, acc_y1, acc_x2, acc_y2, f"{cls_name}_{size_category}", size_cm, color))

                # testing count total
                test_count += 1
                print(f"snapshot ke-{test_count}")
                # if detections_to_save:
                #     filename = f"snapshot_{test_count}.jpg"
                #     filepath = os.path.join("snapshots/no-bbox", filename)
                #     cv2.imwrite(filepath, prep_frame.copy())
                #     save_snapshot_image(prep_frame, detections_to_save, test_count)

                # Publish data with MQTT
                publish_mqtt_data(data)

            # reset snapshot timer
            snap_manager.reset_timer(now)

        # Stream the clean frame to RTMP without bounding box or anything
        if streaming_enabled:
            stream_frame(frame.copy())

        # frame rate limiter for video, because loop is to fast compare to logic snapshot, so there is EOF glitch
        # EOF glitch will not affect at stream
        elapsed = time.time() - loop_start
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

except KeyboardInterrupt:
    print("\n⏹️  Program stopped by user")
except Exception as e:
    print(f"❌ Unexpected error: {e}")
finally:
    # cleanup resource
    if cap is not None:
        cap.release()
        print("🔌 Video capture released.")
    cleanup_mqtt()
    cleanup_rtmp_streaming()
    print("🛑 System shut down.")