from ultralytics import YOLO

model = YOLO(
    "../training_model/model/Train-RiverWaste_yolo26s-dataset-v3/weights/best.pt"
)

metrics = model.val(
    data="test-low/data.yaml",
    split="test",
    batch=16,
    imgsz=1280,
    conf=0.5,
    iou=0.6,
    verbose=True,
    save=False,
)

# ------------------------------------------------------------------
# 3. Print summary metrics
# ------------------------------------------------------------------
print("\n" + "=" * 50)
print("EVALUATION RESULTS ON TEST SET")
print("=" * 50)
print(f"mAP@0.5:          {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95:     {metrics.box.map:.4f}")
print(f"Precision (mean): {metrics.box.mp:.4f}")
print(f"Recall (mean):    {metrics.box.mr:.4f}")
print("=" * 50)