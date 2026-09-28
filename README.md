# River Waste Monitoring: Meso & Macro Waste Detection with YOLO

Undergraduate thesis project (D-IV Informatics Engineering, Politeknik Negeri Malang, 2022-2026).

A real-time computer vision pipeline that detects waste in river environments, estimates each object's physical size in centimetres, classifies it as **meso** or **macro** waste, and publishes running counts over **MQTT**. The video feed can also be streamed to an **RTMP** server.


## Highlights

- Detection model trained with **YOLO26s** and **STAL** 
- **93.81%+ precision** and about **29 FPS at 20% CPU utilization** in the evaluated configuration
- **Lighting-adaptive preprocessing** for low-light and golden-hour footage
- **Contour-based bounding-box refinement** for more accurate size measurement
- **Camera undistortion** and **pixel-to-centimetre calibration** for physical sizes
- Automatic **reconnect with exponential backoff** for unstable camera or CCTV streams

## How it works

```
Video file / camera / CCTV stream
            |
            v
Lens undistortion (optional, from distortion coefficients)
            |
            v
Lighting detection
   |-- low light     -> CLAHE on the LAB L-channel
   |-- golden hour   -> gray-world white balance + adaptive gamma
   '-- normal        -> unchanged
            |
            v
YOLO inference (Ultralytics, confidence >= threshold)
            |
            v
Bounding-box refinement (adaptive / Otsu thresholding + contour scoring)
            |
            v
Pixel -> cm conversion -> meso / macro classification
            |
            v
Counts per class -> MQTT (JSON)        Video -> RTMP (FFmpeg, H.264)
```

Inference runs once every `snapshot_interval` seconds, while the video keeps streaming continuously.

### Lighting conditions

| Condition | Rule (mean LAB luminance, R/B ratio) | Preprocessing |
|---|---|---|
| Low light | luminance < 85 | CLAHE (clip limit 3.0, 8x8 tiles) on the L-channel |
| Golden hour | luminance < 145 and R/B > 1.15 | Gray-world white balance, then adaptive gamma correction |
| Normal | otherwise | none |

The thresholds were chosen for the field data used in this thesis and may need recalibration for other sites.

### Size classes

| Class | Size (longest side) |
|---|---|
| Meso | 0.5 - 2.5 cm |
| Macro | 2.5 - 100 cm |

Sizes come from the refined bounding box multiplied by a scale factor derived from the camera distance and frame height. Objects outside these ranges are ignored in the counts.

### Output classes

The model separates plastic from non-plastic waste. Running counters are published as:

```json
{
  "plastic_makro": 0,
  "plastic_meso": 0,
  "nonplastic_makro": 0,
  "nonplastic_meso": 0
}
```

## Repository structure

| Path | Purpose |
|---|---|
| `main.py` | Main monitoring pipeline (detection, size estimation, MQTT, RTMP) |
| `system-setup-1.json` | Runtime configuration |
| `training_model/` | Model training and trained weights |
| `calibration/` | Camera calibration |
| `data_augmentation/`, `data_modification/` | Dataset augmentation and modification |
| `splitted_data/`, `testing_dataset/`, `prep_img_test/` | Dataset splits and test images |
| `golden-hour_data/`, `low-light_data/`, `grogol_data/`, `data-murrofid/` | Field data grouped by condition or source |
| `test_speed_me.py`, `test_speed_murrofid.py`, `performance_log*.csv` | Speed benchmarks and their logs |
| `stream_local_with_bbox.py` | Local stream with bounding boxes drawn |
| `main.ipynb` | Development notebook |


## Getting started

### Requirements

- Python 3.10+ 
- FFmpeg (only needed for RTMP streaming)
- An MQTT broker, for example [Mosquitto](https://mosquitto.org/). The script exits if it cannot connect at startup.

```bash
pip install ultralytics opencv-python numpy "paho-mqtt<2" python-dotenv
```

`paho-mqtt<2` is required because the code uses the 1.x client API.

### Configuration

Edit `system-setup-1.json`:

```json
{
  "model_path": "training_model/model/<run-name>/weights/best.pt",
  "detection_treshold": 0.5,
  "camera_source": "video/sample.mp4",
  "dist_coeffs": [-0.644281113, 0.372875800, -0.002035462, -0.000529546, -0.07368451],
  "camera_distance": 170,
  "snapshot_interval": 5
}
```

| Key | Meaning |
|---|---|
| `model_path` | Path to the trained YOLO weights (`best.pt`) |
| `detection_treshold` | Minimum confidence (the key is spelled this way in the code) |
| `camera_source` | Video file path, camera index, or stream URL |
| `dist_coeffs` | Lens distortion coefficients. Remove the key to skip undistortion |
| `camera_distance` | Distance from the camera to the water surface, in cm, used for the scale factor |
| `snapshot_interval` | Seconds between detection runs |

Create a `.env` file for the outputs:

```
MQTT_BROKER=127.0.0.1
MQTT_PORT=1883
MQTT_TOPIC=waste/detections
MQTT_USERNAME=
MQTT_PASSWORD=
RTMP_URL=rtmp://127.0.0.1:1935/hls/test
```

### Run

```bash
python main.py
```

Press `Ctrl+C` to stop. The script releases the camera and closes the MQTT and RTMP connections on exit.

## Model and dataset

- Classes: plastic, non-plastic
- Dataset: source, number of images, annotation tool, train/val/test split
- Training: image size, epochs, hardware
- Weights: link to a release or download location (large files are not stored in the repository)

## Limitations

- Size estimation assumes a fixed camera distance and a roughly perpendicular view of the water surface.
- Lighting thresholds are tuned on the thesis field data.
- Counters accumulate over the run and are not reset between snapshots.
