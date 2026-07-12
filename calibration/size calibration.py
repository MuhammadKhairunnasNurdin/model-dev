import cv2

img_path = "2m_1080-30fps_undistorted.jpg"

image = cv2.imread(img_path)
bbox = cv2.selectROI("Pilih area buku", image, False)
cv2.destroyWindow("Pilih area buku")

x, y, w, h = bbox
cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

cv2.imshow("Hasil", image)
print(f"Koordinat bounding box: x={x}, y={y}, width={w}, height={h}")
cv2.waitKey(0)