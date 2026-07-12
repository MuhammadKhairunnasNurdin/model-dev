import numpy as np
import cv2
import sys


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

def main():
    video_source = "../video/cam_calib_vid/checkerboard.mp4"

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print("Error: Tidak dapat membuka video atau webcam.")
        sys.exit(1)

    # Baca frame pertama untuk mendapatkan ukuran frame
    ret, first_frame = cap.read()
    if not ret:
        print("Error: Gagal membaca frame dari sumber video.")
        cap.release()
        sys.exit(1)

    # Inisialisasi kalibrasi dengan alpha=1.0 agar area penuh (dengan cropping)
    alpha = 1.0
    frame_shape = first_frame.shape[:2][::-1]  # (width, height)
    calib = CameraCalibration(frame_shape, alpha)

    # Simpan frame pertama sebelum kalibrasi
    cv2.imwrite("before_calibration.jpg", first_frame)
    print("Frame sebelum kalibrasi disimpan sebagai 'before_calibration.jpg'")

    # Proses frame pertama untuk kalibrasi dan simpan
    undistorted_first = calib.undistort(first_frame)
    cv2.imwrite("after_calibration.jpg", undistorted_first)
    print("Frame setelah kalibrasi disimpan sebagai 'after_calibration.jpg'")

    # Kembalikan pointer ke frame pertama (optional, kita akan proses dari awal)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print("Tekan 'q' untuk keluar dari tampilan video.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Video selesai atau gagal membaca frame.")
            break

        # Lakukan undistort
        undistorted = calib.undistort(frame)

        # Gabungkan frame asli dan hasil kalibrasi secara horizontal untuk tampilan
        # Sesuaikan ukuran jika perlu (misal jika hasil crop, ukurannya berbeda)
        if alpha == 1.0:
            # Jika crop, resize hasil ke ukuran asli agar bisa digabung
            h_orig, w_orig = frame.shape[:2]
            h_undist, w_undist = undistorted.shape[:2]
            if (h_undist != h_orig) or (w_undist != w_orig):
                undistorted = cv2.resize(undistorted, (w_orig, h_orig))

        # Buat tampilan side-by-side
        display = np.hstack((frame, undistorted))
        cv2.imshow("Original (kiri) vs Undistorted (kanan)", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()