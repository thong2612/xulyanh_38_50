# ĐỀ 48: Phân vùng vi khuẩn hình que dưới kính hiển vi

import cv2
import matplotlib.pyplot as plt
import numpy as np


def skeletonize(mask):
    # Làm mảnh Zhang–Suen theo hai lượt xóa luân phiên.
    p = np.pad(mask > 0, 1).astype(np.uint8)
    s = p[1:-1, 1:-1]
    ring = (p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:],
            p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2])
    n, _, e, _, d, _, w, _ = ring
    while True:
        changed = False
        for t in (0, 1):
            a, b = ((n * e * d, e * d * w) if t == 0
                    else (n * e * w, n * d * w))
            count = sum(ring)
            turns = sum((u == 0) & (v == 1)
                        for u, v in zip(ring, ring[1:] + ring[:1]))
            delete = (s == 1) & (count >= 2) & (count <= 6) & (turns == 1)
            delete &= (a == 0) & (b == 0)
            changed |= bool(delete.any())
            s[delete] = 0
        if not changed:
            return s.astype(bool)


# Câu 1 (2 điểm): Đọc ảnh vi khuẩn bacteria.jpg dưới kính hiển vi.
gray = cv2.imread("input.jpg", cv2.IMREAD_GRAYSCALE)
if gray is None:
    raise SystemExit("Không đọc được input.jpg.")
panels = [("C1 Ảnh vi khuẩn", gray)]

# Câu 2 (2 điểm): Lọc giảm nhiễu bằng bộ lọc Trung vị.
# Điều chỉnh kích thước cửa sổ lẻ theo ảnh.
smooth = cv2.medianBlur(gray, 3)
panels.append(("C2 Trung vị", smooth))

# Câu 3 (2 điểm): Phát hiện biên vi khuẩn bằng toán tử Roberts.
kx = np.float32([[1, 0], [0, -1]])
ky = np.float32([[0, 1], [-1, 0]])
gx = cv2.filter2D(smooth, cv2.CV_32F, kx, anchor=(0, 0))
gy = cv2.filter2D(smooth, cv2.CV_32F, ky, anchor=(0, 0))
mag = cv2.magnitude(gx, gy)
edge = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
panels.append(("C3 Roberts", edge))

# Câu 4 (2 điểm): Phân vùng tách vi khuẩn dính nhau bằng Watershed.
labels = np.zeros(gray.shape, np.int32)
if smooth.min() < smooth.max():
    # Đổi sang THRESH_BINARY nếu vi khuẩn sáng hơn nền.
    _, rough = cv2.threshold(smooth, 0, 255,
                             cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    rough = np.pad(rough, 2)
    dist = cv2.distanceTransform(rough, cv2.DIST_L2, 5)
    # Chỉnh kích thước lân cận cực đại theo bề rộng thân vi khuẩn.
    peak = cv2.dilate(dist, np.ones((9, 9), np.uint8))
    seeds = ((dist > 0) & (dist == peak)).astype(np.uint8)
    # Giữ ít nhất một lõi cho vùng nhỏ nằm sát vùng lớn hơn.
    n_parts, ids = cv2.connectedComponents(rough)
    has_seed = np.bincount(ids[seeds > 0], minlength=n_parts) > 0
    heights = np.zeros(n_parts, np.float32)
    np.maximum.at(heights, ids, dist)
    seeds[(ids > 0) & ~has_seed[ids] & (dist == heights[ids])] = 1
    _, markers = cv2.connectedComponents(seeds)
    markers[seeds != 0] += 1
    markers[rough == 0] = 1
    pad = cv2.copyMakeBorder(smooth, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
    cv2.watershed(cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR), markers)
    labels = markers[2:-2, 2:-2]
    labels[labels <= 1] = 0
n = int(labels.max())
rng = np.random.default_rng(0)
colors = rng.integers(60, 256, size=(n+1, 3)).astype(np.uint8)
colors[0] = 0
panels.append(("C4 Nhãn Watershed", colors[labels]))

# Câu 5 (2 điểm): Trích xuất xương nhị phân (Skeleton) của vi khuẩn hình que.
mask = (labels > 1).astype(np.uint8) * 255
s = skeletonize(mask)
panels.append(("C5 Xương vi khuẩn", s.astype(np.uint8) * 255))

nrows = (len(panels) + 2) // 3
fig, axes = plt.subplots(nrows, 3, figsize=(11, 3.2*nrows),
                         constrained_layout=True)
fig.suptitle("Đề 48")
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
