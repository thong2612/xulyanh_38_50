# ĐỀ 49: Phân tích vùng rò rỉ nhiệt từ ảnh hồng ngoại

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Câu 1 (2 điểm): Đọc ảnh nhiệt thermal.jpg, chuyển sang bảng màu
# Pseudo-color (Jet Map).
# Mức xám biểu diễn cường độ tương đối của ảnh đầu vào.
gray = cv2.imread("input.jpg", cv2.IMREAD_GRAYSCALE)
if gray is None:
    raise SystemExit("Không đọc được input.jpg.")
panels = [("Ảnh gốc", gray)]
jet = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
panels.append(("C1 Jet Map", jet))

# Câu 2 (2 điểm): Lọc mượt ảnh bằng bộ lọc Thông thấp Butterworth.
# Điều chỉnh bán kính cắt theo tần số Nyquist và bậc lọc.
cutoff, order = 0.15, 2
h, w = gray.shape
fy = np.fft.fftfreq(h)[:, None]
fx = np.fft.fftfreq(w)[None, :]
low = 1 / (1 + ((fx**2 + fy**2)/(0.5*cutoff)**2)**order)
spectrum = np.fft.fft2(gray)
f = np.fft.ifft2(spectrum * low).real
smooth = np.rint(np.clip(f, 0, 255)).astype(np.uint8)
jet_smooth = cv2.applyColorMap(smooth, cv2.COLORMAP_JET)
panels.append(("C2 Butterworth và Jet", jet_smooth))

# Câu 3 (2 điểm): Tách biên vùng quá nhiệt bằng Sobel.
gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
mag = cv2.magnitude(gx, gy)

# Câu 4 (2 điểm): Phân vùng vùng nhiệt độ cao dựa trên ngưỡng màu.
hsv = cv2.cvtColor(jet_smooth, cv2.COLOR_BGR2HSV)
# Chỉnh Hue tối đa để chọn phần cam–đỏ của Jet.
mask = cv2.inRange(hsv, (0, 160, 100), (25, 255, 255))
near = cv2.dilate(mask, np.ones((5, 5), np.uint8))
edge = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
panels.append(("C3 Sobel quanh vùng nóng", cv2.bitwise_and(edge, near)))
panels.append(("C4–5 Mặt nạ vùng nóng", mask))

# Câu 5 (2 điểm): Tính diện tích bề mặt vùng bị rò rỉ nhiệt.
area = cv2.countNonZero(mask)
print(f"Diện tích vùng nóng tương đối trong ảnh: {area} pixel vuông")

nrows = (len(panels) + 2) // 3
fig, axes = plt.subplots(nrows, 3, figsize=(11, 3.2*nrows),
                         constrained_layout=True)
fig.suptitle("Đề 49")
for ax in axes.flat:
    ax.axis("off")
for ax, (title, frame) in zip(axes.flat, panels):
    ax.set_title(title)
    if frame.ndim == 2:
        ax.imshow(frame, cmap="gray", vmin=0, vmax=255)
    else:
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax.set_aspect("equal")
plt.show()
