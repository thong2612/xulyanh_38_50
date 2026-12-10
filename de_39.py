 # ĐỀ 39: Phát hiện vết nứt trên tấm pin mặt trời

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


# Câu 1 (2 điểm): Tăng độ tương phản solar.jpg bằng phép Gamma (γ = 0.6).
gray = cv2.imread("input.jpg", cv2.IMREAD_GRAYSCALE)
if gray is None:
    raise SystemExit("Không đọc được input.jpg.")
panels = [("Ảnh gốc", gray)]
gamma = np.rint(255 * (gray / 255.0) ** 0.6).astype(np.uint8)
panels.append(("C1 Gamma 0.6", gamma))

# Câu 2 (2 điểm): Lọc nhiễu bằng bộ lọc Song biến (Bilateral).
# Điều chỉnh đường kính và hai sigma theo mức nhiễu.
smooth = cv2.bilateralFilter(gamma, 7, 35, 35)
panels.append(("C2 Bilateral", smooth))

# Câu 3 (2 điểm): Trích xuất đường nứt bằng toán tử Sobel.
gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
mag = cv2.magnitude(gx, gy)
edge = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
panels.append(("C3 Sobel", edge))

# Câu 4 (2 điểm): Phân vùng vết nứt bằng ngưỡng thích nghi Sauvola.
# Giả sử vết nứt tối. Điều chỉnh cửa sổ lẻ và k, R ứng với ảnh 8 bit.
win, k, R = 31, 0.20, 128
f = smooth.astype(np.float32)
mean = cv2.boxFilter(f, -1, (win, win), borderType=cv2.BORDER_REPLICATE)
mean2 = cv2.boxFilter(f*f, -1, (win, win), borderType=cv2.BORDER_REPLICATE)
std = np.sqrt(np.maximum(mean2 - mean**2, 0))
threshold = mean * (1 + k * (std / R - 1))
mask = (f < threshold).astype(np.uint8) * 255
panels.append(("C4 Sauvola", mask))

# Câu 5 (2 điểm): Tính tổng độ dài vết nứt trên tấm pin.
# Tắt nếu ảnh không có thanh dẫn ngang. Chỉnh tỷ lệ theo chiều dài thanh.
remove_busbars, min_span = True, 0.60
cracks = mask
if remove_busbars and mask.shape[1] >= 12:
    kernel = np.ones((1, round(min_span * mask.shape[1])), np.uint8)
    bars = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel,
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
    rows = np.pad(np.any(bars, axis=1), (1, 0))
    # Chỉ loại khi có ít nhất hai dải ngang dài, tách nhau theo chiều dọc.
    if np.count_nonzero(rows[1:] & ~rows[:-1]) >= 2:
        cracks = cv2.bitwise_and(mask, cv2.bitwise_not(bars))
s = skeletonize(cracks)
h = np.count_nonzero(s[:, :-1] & s[:, 1:])
v = np.count_nonzero(s[:-1, :] & s[1:, :])
# Bỏ cạnh chéo nếu hai đầu đã nối qua cùng một pixel ngang/dọc.
a, b, c, d = s[:-1, :-1], s[:-1, 1:], s[1:, :-1], s[1:, 1:]
diag = np.count_nonzero(a & d & ~b & ~c)
diag += np.count_nonzero(b & c & ~a & ~d)
print(f"Tổng chiều dài xấp xỉ: {h + v + np.sqrt(2)*diag:.2f} pixel")
panels.append(("C5 Xương vết nứt", s.astype(np.uint8) * 255))

nrows = (len(panels) + 2) // 3
fig, axes = plt.subplots(nrows, 3, figsize=(11, 3.2*nrows),
                         constrained_layout=True)
fig.suptitle("Đề 39")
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
