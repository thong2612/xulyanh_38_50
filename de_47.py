# ĐỀ 47: Trích xuất mắt gỗ trên bề mặt gỗ công nghiệp

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Câu 1 (2 điểm): Đọc ảnh wood.jpg và chuyển sang mức xám.
img = cv2.imread("input.jpg")
if img is None:
    raise SystemExit("Không đọc được input.jpg.")
panels = [("Ảnh gốc", img)]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
panels.append(("C1 Ảnh xám", gray))

# Câu 2 (2 điểm): Cân bằng Histogram tăng độ rõ đường vân.
eq = cv2.equalizeHist(gray)
panels.append(("C2 Cân bằng histogram", eq))

# Câu 3 (2 điểm): Tách biên vân gỗ bằng toán tử Kirsch Compass.
# Vành 8 vị trí theo chiều kim đồng hồ, bắt đầu từ góc trên trái.
ring = np.array([0, 1, 2, 5, 8, 7, 6, 3])
edge = np.zeros(gray.shape, np.float32)
for i in range(8):
    k = np.full(9, -3, np.float32)
    k[4] = 0
    k[ring[(i + np.arange(3)) % 8]] = 5
    response = cv2.filter2D(eq, cv2.CV_32F, k.reshape(3, 3))
    np.maximum(edge, response, out=edge)
edge = cv2.normalize(edge, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
panels.append(("C3 Kirsch 8 hướng", edge))

# Câu 4 (2 điểm): Phân vùng mắt gỗ bằng phân ngưỡng thích nghi.
# Giả sử mắt gỗ tối. Chỉnh cửa sổ lẻ, độ lệch và kích thước Closing.
win, delta = 61, 12
mask = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV, win, delta)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
panels.append(("C4 Ngưỡng thích nghi", mask))

# Câu 5 (2 điểm): Trích xuất Bounding Box ôm trọn các mắt gỗ.
# Điều chỉnh diện tích tối thiểu và tỷ số cạnh để bỏ vân dài.
min_area, max_aspect = 120, 4
n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
out = img.copy()
count = 0
for x, y, w, h, area in stats[1:n]:
    if area >= min_area and max(w, h)/min(w, h) <= max_aspect:
        count += 1
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)
        print(f"Mắt gỗ {count}, hộp (x, y, rộng, cao): "
              f"({x}, {y}, {w}, {h}) pixel")
print(f"Số mắt gỗ: {count}")
panels.append(("C5 Hộp bao mắt gỗ", out))

nrows = (len(panels) + 2) // 3
fig, axes = plt.subplots(nrows, 3, figsize=(11, 3.2*nrows),
                         constrained_layout=True)
fig.suptitle("Đề 47")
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
