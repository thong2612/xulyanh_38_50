# ĐỀ 46: Đo chu vi và diện tích hạt phấn hoa

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Câu 1 (2 điểm): Chuyển đổi không gian màu RGB sang HSV cho pollen.jpg.
img = cv2.imread("input.jpg")
if img is None:
    raise SystemExit("Không đọc được input.jpg.")
panels = [("Ảnh gốc", img)]
# imread trả BGR, nên dùng mã BGR2HSV. H trong OpenCV nằm trong [0, 179].
h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
panels.append(("C1 Kênh H", h))
panels.append(("C1 Kênh S", s))
panels.append(("C1 Kênh V", v))

# Câu 2 (2 điểm): Lọc mượt ảnh bằng bộ lọc Gauss 5 × 5.
# Lọc trong BGR để không lấy trung bình trực tiếp góc Hue.
smooth = cv2.GaussianBlur(img, (5, 5), 0)
panels.append(("C2 Gaussian 5×5", smooth))

# Câu 3 (2 điểm): Tách biên hạt phấn hoa bằng toán tử Scharr.
gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
mag = cv2.magnitude(gx, gy)
edge = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
panels.append(("C3 Scharr", edge))

# Câu 4 (2 điểm): Phân vùng hạt phấn hoa bằng K-Means Clustering (K = 3).
mask = np.zeros_like(gray)
h, s, v = cv2.split(cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV))
# Biểu diễn Hue bằng hai thành phần tuần hoàn có trọng số bão hòa.
a = h.astype(np.float32) * (np.pi/90)
feat = np.stack((s*np.cos(a), s*np.sin(a), v), axis=-1)
data = feat.reshape(-1, 3)
if len(data) >= 3 and np.any(data != data[0]):
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)
    _, labels, _ = cv2.kmeans(data, 3, None, stop, 5, cv2.KMEANS_PP_CENTERS)
    ids = labels.reshape(gray.shape)
    rim = np.r_[ids[0, :], ids[-1, :], ids[1:-1, 0], ids[1:-1, -1]]
    border = np.bincount(rim, minlength=3) / rim.size
    whole = np.bincount(labels.ravel(), minlength=3) / ids.size
    # Giả sử viền chủ yếu là nền. Chỉnh ngưỡng dư tỉ trọng theo ảnh.
    keep = (whole - border) > 0.01
    keep[border.argmax()] = False
    mask[keep[ids]] = 255
panels.append(("C4 K-means", mask))

# Câu 5 (2 điểm): Tính chu vi và diện tích từng hạt phấn hoa.
# Điều chỉnh diện tích tối thiểu để loại nhiễu.
min_area = 20
n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
count = 0
out = img.copy()
for i in range(1, n):
    x, y, w, h, area = stats[i]
    if area < min_area:
        continue
    part = (ids[y:y+h, x:x+w] == i).astype(np.uint8)
    contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE, offset=(x, y))
    perim = sum(cv2.arcLength(c, True) for c in contours)
    count += 1
    cv2.drawContours(out, contours, -1, (0, 255, 0), 1)
    print(f"Hạt {count}: chu vi {perim:.2f} pixel, "
          f"diện tích {area} pixel vuông")
print(f"Số hạt phấn: {count}")
panels.append(("C5 Đường bao từng hạt", out))

nrows = (len(panels) + 2) // 3
fig, axes = plt.subplots(nrows, 3, figsize=(11, 3.2*nrows),
                         constrained_layout=True)
fig.suptitle("Đề 46")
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
