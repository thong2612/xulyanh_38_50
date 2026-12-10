# ĐỀ 41: Khử bóng râm và phân vùng vật thể

import cv2
import matplotlib.pyplot as plt

# Câu 1 (2 điểm): Phân tách thành phần độ sáng và màu sắc trong YCrCb
# cho shadow.jpg.
img = cv2.imread("input.jpg")
if img is None:
    raise SystemExit("Không đọc được input.jpg.")
panels = [("Ảnh gốc", img)]
y, cr, cb = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb))
panels.append(("C1 Kênh Y", y))
panels.append(("C1 Kênh Cr", cr))
panels.append(("C1 Kênh Cb", cb))

# Câu 2 (2 điểm): Khử bóng râm bằng phương pháp cân bằng Histogram cục bộ.
# Điều chỉnh giới hạn tương phản và số ô CLAHE theo ảnh.
eq = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(y)
out = cv2.cvtColor(cv2.merge((eq, cr, cb)), cv2.COLOR_YCrCb2BGR)
panels.append(("C2 CLAHE", out))

# Câu 3 (2 điểm): Trích xuất biên đối tượng trong vùng bóng râm bằng Canny.
# Điều chỉnh các ngưỡng Canny và ngưỡng bóng theo ánh sáng của ảnh.
edge = cv2.Canny(eq, 50, 150)
shadow_level = 80

# Câu 4 (2 điểm): Phân vùng bóng râm bằng ngưỡng tĩnh.
_, mask = cv2.threshold(y, shadow_level, 255, cv2.THRESH_BINARY_INV)
panels.append(("C3 Canny trong bóng", cv2.bitwise_and(edge, mask)))
panels.append(("C4 Ngưỡng tĩnh", mask))

# Câu 5 (2 điểm): Áp dụng phép Closing để lấp khoảng trống vùng bóng râm.
# Điều chỉnh kích thước phần tử cấu trúc theo khoảng trống.
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
panels.append(("C5 Closing", closed))

nrows = (len(panels) + 2) // 3
fig, axes = plt.subplots(nrows, 3, figsize=(11, 3.2*nrows),
                         constrained_layout=True)
fig.suptitle("Đề 41")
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
