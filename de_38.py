# ĐỀ 38: Tách bóng người đi bộ trong hệ thống giám sát

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Câu 1 (2 điểm): Lật ảnh pedestrian.jpg theo chiều ngang.
img = cv2.imread("input.jpg")
if img is None:
    raise SystemExit("Không đọc được input.jpg.")
panels = [("Ảnh gốc", img)]
flipped = cv2.flip(img, 1)
panels.append(("C1 Lật ngang", flipped))

# Câu 2 (2 điểm): Lọc mượt ảnh bằng bộ lọc Trung bình 3 × 3.
smooth = cv2.blur(flipped, (3, 3))
panels.append(("C2 Trung bình 3×3", smooth))

# Câu 3 (2 điểm): Tách biên người đi bộ bằng Canny Edge Detector.
gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
# Điều chỉnh hai ngưỡng Canny theo ảnh.
panels.append(("C3 Canny", cv2.Canny(gray, 50, 150)))

# Câu 4 (2 điểm): Phân vùng bóng người bằng K-Means (K = 2).
# Đổi False nếu người sáng hơn nền. Điều chỉnh diện tích tối thiểu.
dark, min_area = True, 40
mask = np.zeros_like(gray)
if gray.min() < gray.max():
    data = gray.reshape(-1, 1).astype(np.float32)
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)
    _, labels, centers = cv2.kmeans(
        data, 2, None, stop, 5, cv2.KMEANS_PP_CENTERS)
    fg = centers.argmin() if dark else centers.argmax()
    mask[labels.reshape(gray.shape) == fg] = 255
panels.append(("C4 K-means", mask))

# Câu 5 (2 điểm): Trích xuất Bounding Box cho từng người.
n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
out = flipped.copy()
count = 0
for x, y, w, h, area in stats[1:n]:
    if area >= min_area:
        count += 1
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)
        print(f"Người {count}, hộp (x, y, rộng, cao): "
              f"({x}, {y}, {w}, {h}) pixel")
print(f"Số người: {count}")
panels.append(("C5 Hộp bao", out))

nrows = (len(panels) + 2) // 3
fig, axes = plt.subplots(nrows, 3, figsize=(11, 3.2*nrows),
                         constrained_layout=True)
fig.suptitle("Đề 38")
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
