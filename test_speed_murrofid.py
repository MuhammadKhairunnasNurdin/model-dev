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
import csv
import psutil

# ===================== KONFIGURASI AWAL =====================
load_dotenv()
mqtt_broker = os.getenv('MQTT_BROKER', '127.0.0.1')
mqtt_port = int(os.getenv('MQTT_PORT', '1883'))
mqtt_topic = os.getenv('MQTT_TOPIC', 'waste/detections')
mqtt_username = os.getenv('MQTT_USERNAME', None)
mqtt_password = os.getenv('MQTT_PASSWORD', None)
mqtt_client = None
mqtt_connected = False
last_mqtt_publish = 0
mqtt_publish_interval = 1.0

print(f"MQTT Config:")
print(f"   - Broker: {mqtt_broker}")
print(f"   - Port: {mqtt_port}")
print(f"   - Topic: {mqtt_topic}")

def setup_mqtt():
    global mqtt_client, mqtt_connected
    try:
        mqtt_client = mqtt.Client()
        mqtt_client.on_connect = on_mqtt_connect
        mqtt_client.on_disconnect = on_mqtt_disconnect
        mqtt_client.on_publish = on_mqtt_publish
        if mqtt_username and mqtt_password:
            mqtt_client.username_pw_set(mqtt_username, mqtt_password)
            print(f"🔑 Using MQTT authentication with username '{mqtt_username}'")
        else:
            print("⚠️ No MQTT username/password provided, connecting without authentication")
        print(f"🔗 Connecting to MQTT broker: {mqtt_broker}:{mqtt_port}")
        mqtt_client.connect(mqtt_broker, mqtt_port, 60)
        mqtt_client.loop_start()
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
    global mqtt_connected
    if rc == 0:
        mqtt_connected = True
        print(f"✅ Connected to MQTT broker successfully!")
        print(f"📡 Publishing to topic: {mqtt_topic}")
    else:
        mqtt_connected = False
        print(f"❌ Failed to connect to MQTT broker. Code: {rc}")

def on_mqtt_disconnect(client, userdata, rc):
    global mqtt_connected
    mqtt_connected = False
    print(f"⚠️  Disconnected from MQTT broker. Code: {rc}")

def on_mqtt_publish(client, userdata, mid):
    pass

def publish_mqtt_data(data_counter):
    global last_mqtt_publish, mqtt_connected
    if not mqtt_client or not mqtt_connected:
        return
    current_time = time.time()
    if current_time - last_mqtt_publish < mqtt_publish_interval:
        return
    try:
        json_data = json.dumps(data_counter)
        result = mqtt_client.publish(mqtt_topic, json_data)
        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            last_mqtt_publish = current_time
        else:
            print(f"❌ Failed to publish MQTT data. Error code: {result.rc}")
    except Exception as e:
        print(f"❌ Error publishing MQTT data: {e}")
        mqtt_connected = False

def cleanup_mqtt():
    if mqtt_client:
        try:
            mqtt_client.loop_stop()
            mqtt_client.disconnect()
            print("🔌 MQTT connection closed")
        except Exception as e:
            print(f"Error closing MQTT connection: {e}")

# ===================== RTMP STREAMING =====================
rtmp_url = os.getenv('RTMP_URL', 'rtmp://127.0.0.1:1935/hls/test')
ffmpeg_process = None
ffmpeg_cmd = None
streaming_enabled = True
stream_width = 854
stream_height = 480
stream_fps = 30
frames_streamed = 0
restart_attempts = 0
max_restart_attempts = 3

print(f"RTMP Configuration:")
print(f"   - URL: {rtmp_url}")
print(f"   - Resolution: {stream_width}x{stream_height}")
print(f"   - FPS: {stream_fps}")

def setup_rtmp_streaming():
    global ffmpeg_process, streaming_enabled, ffmpeg_cmd
    try:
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
    global ffmpeg_process, frames_streamed
    if not streaming_enabled or not ffmpeg_process:
        return
    try:
        if ffmpeg_process.poll() is not None:
            restart_rtmp_streaming()
            return
        stream_frame = cv2.resize(frame, (stream_width, stream_height))
        frame_bytes = stream_frame.tobytes()
        ffmpeg_process.stdin.write(frame_bytes)
        ffmpeg_process.stdin.flush()
        frames_streamed += 1
    except (BrokenPipeError, OSError) as e:
        print(f"⚠️ Streaming pipe error, attempting restart...")
        restart_rtmp_streaming()
    except Exception as e:
        if frames_streamed % 100 == 0:
            print(f"❌ Streaming error: {e}")

def restart_rtmp_streaming():
    global restart_attempts, ffmpeg_process, streaming_enabled, ffmpeg_cmd
    restart_attempts += 1
    if restart_attempts > max_restart_attempts:
        print(f"❌ Max restart attempts ({max_restart_attempts}) reached. Disabling RTMP streaming.")
        streaming_enabled = False
        return
    try:
        print(f"🔄 Restarting RTMP streaming (attempt {restart_attempts}/{max_restart_attempts})")
        if ffmpeg_process:
            ffmpeg_process.terminate()
            try:
                ffmpeg_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                ffmpeg_process.kill()
        time.sleep(2)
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

# ===================== PREPROCESSING & KALIBRASI =====================
def preprocess_normal(image_bgr: np.ndarray) -> np.ndarray:
    return image_bgr.copy()

def white_balance_gray_world(image_bgr: np.ndarray) -> np.ndarray:
    img_float = image_bgr.astype(np.float32)
    b_mean = np.mean(img_float[:, :, 0])
    g_mean = np.mean(img_float[:, :, 1])
    r_mean = np.mean(img_float[:, :, 2])
    gray_mean = (b_mean + g_mean + r_mean) / 3.0
    b_scale = gray_mean / (b_mean + 1e-6)
    g_scale = gray_mean / (g_mean + 1e-6)
    r_scale = gray_mean / (r_mean + 1e-6)
    corrected = img_float.copy()
    corrected[:, :, 0] = np.clip(img_float[:, :, 0] * b_scale, 0, 255)
    corrected[:, :, 1] = np.clip(img_float[:, :, 1] * g_scale, 0, 255)
    corrected[:, :, 2] = np.clip(img_float[:, :, 2] * r_scale, 0, 255)
    return corrected.astype(np.uint8)

def adaptive_gamma_correction(image_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32) / 255.0
    mean_L = float(np.mean(L))
    gamma = math.log(0.5) / (math.log(mean_L) if mean_L > 0 else math.log(1e-4))
    gamma = float(np.clip(gamma, 0.4, 2.5))
    lut = np.array([min(255, int(((i / 255.0) ** gamma) * 255)) for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image_bgr, lut)

def preprocess_golden_hours(image_bgr: np.ndarray) -> np.ndarray:
    balanced = white_balance_gray_world(image_bgr)
    enhanced = adaptive_gamma_correction(balanced)
    return enhanced

CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILE_GRID = (8, 8)

def preprocess_low_light(image_bgr: np.ndarray):
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    L_eq = clahe.apply(L)
    lab_eq = cv2.merge([L_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

LOW_LIGHT_THRESHOLD = 85
GOLDEN_HOUR_THRESHOLD = 145

def detect_lighting_condition(image_bgr: np.ndarray):
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    luminance_channel = lab[:, :, 0]
    mean_luminance = float(np.mean(luminance_channel))
    b, g, r = cv2.split(image_bgr.astype(np.float32))
    mean_r, mean_b = float(np.mean(r)), float(np.mean(b))
    rb_ratio = mean_r / (mean_b + 1e-6)
    if mean_luminance < LOW_LIGHT_THRESHOLD:
        return preprocess_low_light(image_bgr), "low_light"
    elif mean_luminance < GOLDEN_HOUR_THRESHOLD and rb_ratio > 1.15:
        return preprocess_golden_hours(image_bgr), "golden_hours"
    else:
        return preprocess_normal(image_bgr), "normal"

def create_camera_matrix(frame_shape):
    width, height = frame_shape[:2]
    fx = fy = max(width, height)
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
    factor = Decimal('0.1') ** decimals
    return float(Decimal(str(value)).quantize(factor, rounding=ROUND_HALF_UP))

def constanta_size_calibration(resolution):
    base_res = 1080
    base_k = 0.0011
    constanta = (base_k * base_res) / resolution
    return round_half_up(constanta, decimals=4)

def get_accurate_measurement(frame: np.ndarray, yolo_bbox: tuple, size_calib) -> dict:
    """
    Adaptive accurate measurement untuk deteksi sampah.
    Mengembalikan dictionary: bbox, width_cm, height_cm, size_label, color
    """
    x1, y1, x2, y2 = yolo_bbox
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(frame.shape[1], x2); y2 = min(frame.shape[0], y2)

    if x2 <= x1 or y2 <= y1:
        w = x2 - x1
        h = y2 - y1
        width_cm = size_calib.pixel_to_cm(w)
        height_cm = size_calib.pixel_to_cm(h)
        size_label, color = size_calib.classify_size(w, h)
        return {
            "bbox": (x1, y1, x2, y2),
            "width_cm": width_cm,
            "height_cm": height_cm,
            "size": size_label,
            "color": color
        }

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        w = x2 - x1
        h = y2 - y1
        width_cm = size_calib.pixel_to_cm(w)
        height_cm = size_calib.pixel_to_cm(h)
        size_label, color = size_calib.classify_size(w, h)
        return {
            "bbox": (x1, y1, x2, y2),
            "width_cm": width_cm,
            "height_cm": height_cm,
            "size": size_label,
            "color": color
        }

    roi_h, roi_w = roi.shape[:2]
    roi_area = roi_h * roi_w
    roi_cx, roi_cy = roi_w / 2.0, roi_h / 2.0

    IS_SMALL_THRESHOLD = 40 * 40
    is_small = roi_area < IS_SMALL_THRESHOLD

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    if is_small:
        gray_proc = cv2.GaussianBlur(gray, (3, 3), 0)
        morph_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        min_area = max(30, int(roi_area * 0.01))
    else:
        gray_proc = cv2.GaussianBlur(gray, (5, 5), 0)
        morph_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        min_area = max(100, int(roi_area * 0.02))

    max_area = roi_area * 0.92

    methods = [
        cv2.adaptiveThreshold(gray_proc, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2),
        cv2.threshold(gray_proc, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1],
        cv2.threshold(gray_proc, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1],
    ]

    best_contour = None
    best_score = -1.0

    for thresh in methods:
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, morph_k)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area or area > max_area:
                continue
            cx_c, cy_c, cw, ch = cv2.boundingRect(contour)
            if cw <= 0 or ch <= 0:
                continue
            cont_cx = cx_c + cw / 2.0
            cont_cy = cy_c + ch / 2.0
            area_score = area / max_area
            dist = np.sqrt((cont_cx - roi_cx) ** 2 + (cont_cy - roi_cy) ** 2)
            max_dist = np.sqrt(roi_cx ** 2 + roi_cy ** 2)
            centrality_score = 1.0 - (dist / max_dist) if max_dist > 0 else 1.0
            aspect = max(cw, ch) / max(min(cw, ch), 1)
            aspect_score = 1.0 / (1.0 + max(0.0, aspect - 5.0) * 0.25)
            score = (0.55 * area_score + 0.30 * centrality_score + 0.15 * aspect_score)
            if score > best_score:
                best_score = score
                best_contour = contour

    if best_contour is not None:
        cx, cy, cw, ch = cv2.boundingRect(best_contour)
        bbox = (x1 + cx, y1 + cy, x1 + cx + cw, y1 + cy + ch)
        width_cm = size_calib.pixel_to_cm(cw)
        height_cm = size_calib.pixel_to_cm(ch)
        size_label, color = size_calib.classify_size(cw, ch)
        return {
            "bbox": bbox,
            "width_cm": width_cm,
            "height_cm": height_cm,
            "size": size_label,
            "color": color
        }

    # Fallback: gunakan bbox YOLO asli
    w = x2 - x1
    h = y2 - y1
    width_cm = size_calib.pixel_to_cm(w)
    height_cm = size_calib.pixel_to_cm(h)
    size_label, color = size_calib.classify_size(w, h)
    return {
        "bbox": (x1, y1, x2, y2),
        "width_cm": width_cm,
        "height_cm": height_cm,
        "size": size_label,
        "color": color
    }

class SizeCalibration:
    def __init__(self, resolution, camera_distance):
        self.scale_factor = round_half_up((camera_distance * constanta_size_calibration(resolution)), 2)

    def pixel_to_cm(self, pixel_length):
        return pixel_length * self.scale_factor

    def classify_size(self, bbox_width_px, bbox_height_px):
        max_size = self.pixel_to_cm(max(bbox_width_px, bbox_height_px))
        if 0.5 <= max_size <= 2.5:
            return "meso", (255, 255, 0)
        elif 2.5 < max_size <= 100.0:
            return "makro", (0, 255, 255)
        else:
            return "lain", (128, 128, 128)

class SnapshotManager:
    def __init__(self, interval_sec: float):
        self.interval = interval_sec
        self.last_time = time.time()

    def is_snapshot_time(self, current_time):
        return (current_time - self.last_time) >= self.interval

    def reset_timer(self, current_time):
        self.last_time = current_time

# ===================== INISIALISASI =====================
setup_mqtt()
if streaming_enabled:
    setup_rtmp_streaming()

with open('system-setup-1.json', 'r') as f:
    config = json.load(f)

model_path = config.get('model_path')
detection_threshold = config.get('detection_treshold', 0.5)
camera_source = config.get('camera_source', 0)
dist_coeffs = config.get('dist_coeffs', None)
camera_distance = config.get('camera_distance')
snapshot_interval = config.get('snapshot_interval', 3)

def open_video_source(source, max_attempts=5, delay=2):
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
    cleanup_mqtt()
    cleanup_rtmp_streaming()
    sys.exit(1)

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
camera_fps = cap.get(cv2.CAP_PROP_FPS)
print(f"📐 Resolution: {frame_width}x{frame_height}, FPS: {camera_fps:.2f}")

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

snap_manager = SnapshotManager(interval_sec=snapshot_interval)
print(f"✅ Snapshot with interval: {snapshot_interval}")

model = YOLO(model_path)
print(f"🧠 YOLO model loaded from: {model_path}")

MAX_RECONNECT_ATTEMPTS = 20
RECONNECT_DELAY = 3
BACKOFF_MULTIPLIER = 1.5
MAX_DELAY = 60
attempts = 0
delay = RECONNECT_DELAY

frame_interval = 1.0 / max(camera_fps, 30.0)
test_count = 0

def save_snapshot_image(frame, detections, count, output_dir="snapshots/bbox"):
    os.makedirs(output_dir, exist_ok=True)
    img = frame.copy()
    for (x1, y1, x2, y2, label, size_cm, color) in detections:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = f"{size_cm:.2f} cm"
        cv2.putText(img, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    filename = f"snapshot_{count}.jpg"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, img)

data = {
    "plastic_makro": 0,
    "plastic_meso": 0,
    "nonplastic_makro": 0,
    "nonplastic_meso": 0
}

# ===================== PERFORMANCE LOG (format seragam) =====================
csv_file = "performance_log_murrofid.csv"
if not os.path.exists(csv_file):
    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame", "fps", "cpu_percent", "ram_percent",
            "calib_ms", "prep_ms", "inf_ms", "meas_ms", "count_ms", "mqtt_ms", "total_ms"
        ])

print("🚀 Monitoring started (Murrofid version). Press Ctrl+C to stop.")
try:
    track_history = {}
    counted_objects = set()
    prev_time = time.perf_counter()
    frame_count = 0

    while cap.isOpened():
        pipeline_start = time.perf_counter()

        # --- Baca frame ---
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Frame kosong.")
            break

        # --- Kalibrasi kamera ---
        t_calib = time.perf_counter()
        if isCalibrate:
            frame = cam_calib.undistort(frame)
        calib_ms = (time.perf_counter() - t_calib) * 1000

        # --- Preprocessing ---
        t_prep = time.perf_counter()
        # processed_frame, lighting_condition = detect_lighting_condition(frame)
        processed_frame = frame.copy()
        prep_ms = (time.perf_counter() - t_prep) * 1000


        # --- YOLO tracking ---
        t_inf = time.perf_counter()
        results = model.track(
            processed_frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=detection_threshold,
            verbose=False
        )
        inf_ms = (time.perf_counter() - t_inf) * 1000

        # --- Proses deteksi & pengukuran ---
        meas_ms = 0.0
        count_ms = 0.0
        current_detection = {
            "plastic_makro": 0,
            "plastic_meso": 0,
            "nonplastic_makro": 0,
            "nonplastic_meso": 0
        }
        detections_to_draw = []

        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None:
                for box in result.boxes:
                    if box.id is None:
                        continue
                    track_id = int(box.id.item())
                    cls = int(box.cls.item())
                    class_name = model.names[cls]
                    conf = float(box.conf.item())
                    if conf < detection_threshold:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    # Pengukuran
                    t_meas = time.perf_counter()
                    measurement = get_accurate_measurement(processed_frame, (x1, y1, x2, y2), size_calib)
                    meas_ms += (time.perf_counter() - t_meas) * 1000

                    x1c, y1c, x2c, y2c = measurement["bbox"]
                    width_cm = measurement["width_cm"]
                    height_cm = measurement["height_cm"]
                    size_label = measurement["size"]
                    color = measurement["color"]

                    center_x = (x1c + x2c) // 2
                    center_y = (y1c + y2c) // 2

                    # Tracking & counting
                    t_count = time.perf_counter()
                    line_y = int(processed_frame.shape[0] * 0.7)
                    if track_id in track_history:
                        previous_y = track_history[track_id]
                        crossed = (previous_y < line_y and center_y >= line_y)
                        if crossed and track_id not in counted_objects:
                            counted_objects.add(track_id)
                            key = f"{class_name}_{size_label.lower()}"
                            if key in current_detection:
                                current_detection[key] += 1
                            print(f"COUNT : {track_id} {class_name} {size_label}")
                    track_history[track_id] = center_y
                    count_ms += (time.perf_counter() - t_count) * 1000

                    # Gambar bounding box
                    cv2.rectangle(processed_frame, (x1c, y1c), (x2c, y2c), color, 2)
                    cv2.circle(processed_frame, (center_x, center_y), 5, (255, 0, 255), -1)
                    cv2.putText(processed_frame, f"{class_name} #{track_id}", (x1c, y1c - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    cv2.putText(processed_frame, f"{width_cm:.1f}x{height_cm:.1f} cm", (x1c, y2c + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    detections_to_draw.append((x1c, y1c, x2c, y2c, class_name, max(width_cm, height_cm), color))

        # Update data
        data = current_detection.copy()

        # --- MQTT publish ---
        t_mqtt = time.perf_counter()
        publish_mqtt_data(data)
        mqtt_ms = (time.perf_counter() - t_mqtt) * 1000

        # --- Streaming ---
        if streaming_enabled:
            stream_frame(processed_frame)

        # --- Performance log (format seragam) ---
        total_ms = (time.perf_counter() - pipeline_start) * 1000
        now = time.perf_counter()
        fps = 1.0 / (now - prev_time) if (now - prev_time) > 0 else 0
        prev_time = now
        cpu = psutil.cpu_percent()
        ram = psutil.virtual_memory().percent

        with open(csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                frame_count,
                f"{fps:.2f}",
                f"{cpu:.1f}",
                f"{ram:.1f}",
                f"{calib_ms:.2f}",
                f"{prep_ms:.2f}",
                f"{inf_ms:.2f}",
                f"{meas_ms:.2f}",
                f"{count_ms:.2f}",
                f"{mqtt_ms:.2f}",
                f"{total_ms:.2f}"
            ])

        frame_count += 1

        # Frame rate limiter (opsional)
        elapsed = time.perf_counter() - pipeline_start
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

except KeyboardInterrupt:
    print("\n⏹️  Program stopped by user")
except Exception as e:
    print(f"❌ Unexpected error: {e}")
finally:
    if cap is not None:
        cap.release()
        print("🔌 Video capture released.")
    cleanup_mqtt()
    cleanup_rtmp_streaming()
    print("🛑 System shut down.")