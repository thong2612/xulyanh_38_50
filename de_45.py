# ĐỀ 45: Phát hiện khuyết tật mối hàn kim loại

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Câu 1 (2 điểm): Đọc ảnh mối hàn weld.jpg, trích xuất kênh xám.
img = cv2.imread("input.jpg")
if img is None:
    raise SystemExit("Không đọc được input.jpg.")
panels = [("Ảnh gốc", img)]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
panels.append(("C1 Ảnh xám", gray))

# Câu 2 (2 điểm): Tăng độ tương phản mối hàn bằng biến đổi giãn khoảng
# giá trị xám.
lo, hi = int(gray.min()), int(gray.max())
stretched = gray.copy()
if hi > lo:
    f = gray.astype(np.float32)
    stretched = np.rint((f - lo) * 255 / (hi - lo)).astype(np.uint8)
panels.append(("C2 Giãn Min–Max", stretched))

# Câu 3 (2 điểm): Tìm biên khuyết tật mối hàn bằng Canny.
# Điều chỉnh hai ngưỡng Canny theo ảnh.
panels.append(("C3 Canny", cv2.Canny(stretched, 50, 150)))

# Câu 4 (2 điểm): Phân vùng bọt khí/vết nứt bằng Otsu.
# Giả sử vùng rỗng tối. Đổi sang THRESH_BINARY nếu khuyết tật sáng.
mask = np.zeros_like(gray)
if hi > lo:
    _, mask = cv2.threshold(stretched, 0, 255,
                            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
panels.append(("C4–5 Otsu và mặt nạ đo", mask))

# Câu 5 (2 điểm): Tính diện tích vùng rỗng khuyết tật mối hàn.
print(f"Diện tích vùng rỗng: {cv2.countNonZero(mask)} pixel vuông")

nrows = (len(panels) + 2) // 3
fig, axes = plt.subplots(nrows, 3, figsize=(11, 3.2*nrows),
                         constrained_layout=True)
fig.suptitle("Đề 45")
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
