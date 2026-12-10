# ĐỀ 50: Đánh giá độ che phủ mây từ ảnh vệ tinh

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Câu 1 (2 điểm): Chuyển ảnh mây vệ tinh cloud.jpg sang không gian LAB.
img = cv2.imread("input.jpg")
if img is None:
    raise SystemExit("Không đọc được input.jpg.")
panels = [("Ảnh gốc", img)]
L, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
panels.append(("C1 Kênh L", L))
panels.append(("C1 Kênh a", a))
panels.append(("C1 Kênh b", b))

# Câu 2 (2 điểm): Tăng độ tương phản mây bằng CLAHE.
# Điều chỉnh giới hạn tương phản và số ô theo ảnh.
eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(L)
out = cv2.cvtColor(cv2.merge((eq, a, b)), cv2.COLOR_LAB2BGR)
panels.append(("C2 CLAHE", out))

# Câu 3 (2 điểm): Tách biên khối mây bằng toán tử Canny.
# Điều chỉnh hai ngưỡng Canny theo ảnh.
panels.append(("C3 Canny", cv2.Canny(eq, 50, 150)))

# Câu 4 (2 điểm): Phân vùng độ phủ của mây bằng thuật toán Otsu.
# Giả sử mây sáng. Dùng L gốc để giữ mức sáng so sánh trên toàn ảnh.
mask = np.zeros_like(L)
if L.min() < L.max():
    _, mask = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
panels.append(("C4–5 Mặt nạ mây Otsu", mask))

# Câu 5 (2 điểm): Tính tỷ lệ phần trăm độ che phủ mây trên toàn bộ khung hình.
area = cv2.countNonZero(mask)
print(f"Độ che phủ mây: {100 * area / mask.size:.2f}%")

nrows = (len(panels) + 2) // 3
fig, axes = plt.subplots(nrows, 3, figsize=(11, 3.2*nrows),
                         constrained_layout=True)
fig.suptitle("Đề 50")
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
