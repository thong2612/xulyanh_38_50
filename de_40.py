# ĐỀ 40: Đo đạc diện tích vết bẩn công nghiệp

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Câu 1 (2 điểm): Đổi stain.jpg sang xám và tính giá trị trung vị độ xám.
img = cv2.imread("input.jpg")
if img is None:
    raise SystemExit("Không đọc được input.jpg.")
panels = [("Ảnh gốc", img)]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print(f"Trung vị độ xám [0, 255]: {np.median(gray):g}")
panels.append(("C1 Ảnh xám", gray))

# Câu 2 (2 điểm): Tăng độ nét bằng phép lọc High-boost.
# Điều chỉnh hệ số khuếch đại k và sigma làm mờ.
k = 1.5
f = gray.astype(np.float32)
blur = cv2.GaussianBlur(f, (0, 0), 1.2)
sharp = np.clip(f + k * (f - blur), 0, 255).astype(np.uint8)
panels.append(("C2 High-boost", sharp))

# Câu 3 (2 điểm): Tách biên vết bẩn bằng toán tử Laplacian.
lap = cv2.Laplacian(sharp, cv2.CV_32F, ksize=3)
edge = cv2.normalize(
    np.abs(lap), None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
panels.append(("C3 Laplacian", edge))

# Câu 4 (2 điểm): Phân vùng vết bẩn bằng giải thuật Watershed.
# Đổi sang THRESH_BINARY nếu vết sáng. Điều chỉnh tỷ lệ lõi và dải đệm.
mask = np.zeros_like(gray)
if gray.min() < gray.max():
    _, rough = cv2.threshold(gray, 0, 255,
                             cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    rough = np.pad(rough, 2)
    dist = cv2.distanceTransform(rough, cv2.DIST_L2, 5)
    n, ids = cv2.connectedComponents(rough)
    peak = np.zeros(n, np.float32)
    np.maximum.at(peak, ids, dist)
    core = (ids > 0) & (dist >= 0.45 * peak[ids])
    wide = cv2.dilate(rough, np.ones((3, 3), np.uint8))
    markers = (wide == 0).astype(np.int32)
    markers[core] = ids[core] + 1
    padded = cv2.copyMakeBorder(img, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
    cv2.watershed(padded, markers)
    mask[markers[2:-2, 2:-2] > 1] = 255
panels.append(("C4–5 Watershed và mặt nạ đo", mask))

# Câu 5 (2 điểm): Tính diện tích vết bẩn và tỷ lệ phần trăm so với toàn ảnh.
area = cv2.countNonZero(mask)
print(f"Diện tích vết bẩn: {area} pixel vuông")
print(f"Tỷ lệ vết bẩn: {100 * area / mask.size:.2f}%")

nrows = (len(panels) + 2) // 3
fig, axes = plt.subplots(nrows, 3, figsize=(11, 3.2*nrows),
                         constrained_layout=True)
fig.suptitle("Đề 40")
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
