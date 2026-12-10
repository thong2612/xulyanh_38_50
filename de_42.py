# ĐỀ 42: Xác định tâm và diện tích đồng tử mắt

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Câu 1 (2 điểm): Cắt vùng ROI chứa mống mắt từ eye.jpg.
img = cv2.imread("input.jpg")
if img is None:
    raise SystemExit("Không đọc được input.jpg.")
panels = [("Ảnh gốc", img)]
h, w = img.shape[:2]
# Chỉnh tỷ lệ mép trái, trên, phải, dưới để ROI ôm sát mống mắt.
left, top, right, bottom = 0.2, 0.15, 0.8, 0.85
x0, y0 = int(left*w), int(top*h)
x1, y1 = max(x0 + 1, int(right*w)), max(y0 + 1, int(bottom*h))
roi = img[y0:y1, x0:x1]
panels.append(("C1 ROI mống mắt", roi))

# Câu 2 (2 điểm): Lọc mịn ảnh mống mắt bằng bộ lọc Gauss.
# Điều chỉnh cửa sổ lẻ theo mức nhiễu.
gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
smooth = cv2.GaussianBlur(gray, (5, 5), 0)
panels.append(("C2 Gaussian", smooth))

# Câu 3 (2 điểm): Tìm đường tròn đồng tử bằng Hough Circles.
rh, rw = gray.shape
size = min(rh, rw)
circles = None
guide = roi.copy()
# Chỉnh bán kính 7–25% cạnh ngắn ROI để loại viền mống mắt và chỉnh param2.
r_min, r_max = max(2, round(0.07*size)), max(3, round(0.25*size))
if size >= 8 and smooth.min() < smooth.max():
    circles = cv2.HoughCircles(
        smooth, cv2.HOUGH_GRADIENT, 1, max(1, size//4),
        param1=100, param2=16, minRadius=r_min, maxRadius=r_max)
if circles is not None:
    cx, cy, r = np.rint(circles[0, 0]).astype(int)
    cv2.circle(guide, (cx, cy), r, (0, 255, 0), 1)
else:
    print("Hough không thấy đồng tử. Otsu sẽ dùng toàn ROI.")
panels.append(("C3 Hough Circles", guide))

# Câu 4 (2 điểm): Phân vùng con ngươi bằng Otsu Thresholding.
mask = np.zeros_like(gray)
lx, ly, rx, ry = 0, 0, rw, rh
if circles is not None:
    # Chừa viền mống mắt quanh đồng tử để Otsu có cả hai lớp.
    pad = max(r + 2, round(1.25*r))
    lx, ly = max(0, cx-pad), max(0, cy-pad)
    rx, ry = min(rw, cx+pad+1), min(rh, cy+pad+1)
patch = smooth[ly:ry, lx:rx]
if patch.min() < patch.max():
    _, dark = cv2.threshold(patch, 0, 255,
                            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if circles is not None:
        limit = np.zeros_like(dark)
        cv2.circle(limit, (cx-lx, cy-ly), max(r+1, round(1.1*r)), 255, -1)
        dark &= limit
    n, ids, stats, _ = cv2.connectedComponentsWithStats(dark)
    if n > 1:
        i = ids[cy-ly, cx-lx] if circles is not None else 0
        if i == 0:
            i = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        mask[ly:ry, lx:rx] = (ids == i).astype(np.uint8) * 255
panels.append(("C4 Otsu", mask))

# Câu 5 (2 điểm): Tính diện tích con ngươi và xác định tâm điểm của nó.
m = cv2.moments(mask, binaryImage=True)
print(f"Diện tích đồng tử: {int(m['m00'])} pixel vuông")
if m["m00"] > 0:
    x, y = m["m10"]/m["m00"] + x0, m["m01"]/m["m00"] + y0
    print(f"Tâm trên ảnh gốc (x, y): ({x:.2f}, {y:.2f}) pixel")
    out = img.copy()
    cv2.drawMarker(out, (round(x), round(y)), (0, 255, 0))
    panels.append(("C5 Tâm đồng tử", out))
else:
    print("Không xác định được tâm vì mặt nạ rỗng.")

nrows = (len(panels) + 2) // 3
fig, axes = plt.subplots(nrows, 3, figsize=(11, 3.2*nrows),
                         constrained_layout=True)
fig.suptitle("Đề 42")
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
