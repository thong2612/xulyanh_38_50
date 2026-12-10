# ĐỀ 44: Kiểm tra và đếm chân linh kiện PCB

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Câu 1 (2 điểm): Đọc ảnh bo mạch PCB.jpg, phóng to 1.5 lần bằng
# nội suy Bilinear.
img = cv2.imread("input.jpg")
if img is None:
    raise SystemExit("Không đọc được input.jpg.")
panels = [("Ảnh gốc", img)]
up = cv2.resize(img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
panels.append(("C1 Bilinear 1.5×", up))

# Câu 2 (2 điểm): Giảm nhiễu bằng bộ lọc Lọc trung vị 3 × 3.
smooth = cv2.medianBlur(up, 3)
panels.append(("C2 Trung vị 3×3", smooth))

# Câu 3 (2 điểm): Tách biên các chân linh kiện bằng toán tử Sobel.
gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
mag = cv2.magnitude(gx, gy)
edge = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
panels.append(("C3 Sobel", edge))

# Câu 4 (2 điểm): Phân vùng chân linh kiện bằng phân ngưỡng thích nghi.
# Chỉnh cửa sổ lẻ, độ lệch dương và cực tính theo ảnh bo mạch.
bright, win, delta = True, 31, 5
kind = cv2.THRESH_BINARY if bright else cv2.THRESH_BINARY_INV
mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                             kind, win, -delta if bright else delta)
panels.append(("C4 Ngưỡng thích nghi", mask))

# Câu 5 (2 điểm): Đếm số lượng chân linh kiện hàn trên bo mạch.
# Chỉnh diện tích (pixel vuông trên ảnh phóng) và độ đặc hộp của chân.
min_area, max_area, min_fill = 18, 1200, 0.35
n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
out = up.copy()
count = 0
for x, y, w, h, area in stats[1:n]:
    if min_area <= area <= max_area and area / (int(w)*h) >= min_fill:
        count += 1
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 1)
print(f"Số chân linh kiện: {count}")
panels.append(("C5 Chân được đếm", out))

nrows = (len(panels) + 2) // 3
fig, axes = plt.subplots(nrows, 3, figsize=(11, 3.2*nrows),
                         constrained_layout=True)
fig.suptitle("Đề 44")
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
