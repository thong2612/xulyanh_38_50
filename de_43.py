# ĐỀ 43: Tách tàu biển và tính chỉ số Eccentricity

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Câu 1 (2 điểm): Biến đổi Logarit làm rõ bề mặt mặt nước trong ship.jpg.
img = cv2.imread("input.jpg")
if img is None:
    raise SystemExit("Không đọc được input.jpg.")
panels = [("Ảnh gốc", img)]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
log = (255 / np.log1p(255)) * np.log1p(gray.astype(np.float32))
panels.append(("C1 Logarit", np.rint(log).astype(np.uint8)))

# Câu 2 (2 điểm): Tăng độ sắc nét con tàu bằng bộ lọc Laplacian.
# Điều chỉnh hệ số làm nét.
f = gray.astype(np.float32)
lap = cv2.Laplacian(f, cv2.CV_32F)
sharp = np.clip(f - 0.7*lap, 0, 255).astype(np.uint8)
panels.append(("C2 Làm nét Laplacian", sharp))

# Câu 3 (2 điểm): Tách biên tàu biển bằng toán tử Prewitt.
kx = np.float32([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
gx = cv2.filter2D(sharp, cv2.CV_32F, kx)
gy = cv2.filter2D(sharp, cv2.CV_32F, kx.T)
mag = cv2.magnitude(gx, gy)
edge = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
panels.append(("C3 Prewitt", edge))

# Câu 4 (2 điểm): Phân vùng tàu biển bằng GrabCut.
h, w = gray.shape
# Chỉnh tỷ lệ hộp để chứa toàn bộ tàu và chừa vùng nền bên ngoài.
left, top, right, bottom = 0.1, 0.15, 0.9, 0.85
x, y = max(1, int(left*w)), max(1, int(top*h))
rw, rh = int(right*w) - x, int(bottom*h) - y
mask = np.zeros_like(gray)
if rw > 0 and rh > 0 and min(rw*rh, w*h-rw*rh) >= 5:
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, (x, y, rw, rh), bg, fg, 5,
                cv2.GC_INIT_WITH_RECT)
mask = (mask % 2).astype(np.uint8) * 255
n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
if n > 1:
    main = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    mask = (ids == main).astype(np.uint8) * 255
panels.append(("C4 Mặt nạ GrabCut", mask))
panels.append(("C4–5 Tàu tách nền", cv2.bitwise_and(img, img, mask=mask)))

# Câu 5 (2 điểm): Tính độ tròn và độ kéo dài (Eccentricity) của con tàu.
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
if contours:
    c = max(contours, key=cv2.contourArea)
    area, perim = cv2.contourArea(c), cv2.arcLength(c, True)
    if area > 0 and perim > 0:
        print(f"Độ tròn: {4*np.pi*area/perim**2:.4f}")
    else:
        print("Đường bao suy biến. Không xác định được độ tròn.")
    if len(c) >= 5 and area > 0:
        _, axes, _ = cv2.fitEllipse(c)
        b, a = sorted(axes)
        if a > 0 and b > 0:
            print(f"Eccentricity: {np.sqrt(1 - (b/a)**2):.4f}")
        else:
            print("Ellipse suy biến. Không xác định được Eccentricity.")
    else:
        print("Không đủ điểm đường bao hợp lệ để khớp ellipse.")
else:
    print("Mặt nạ rỗng. Không tính được độ tròn và Eccentricity.")

nrows = (len(panels) + 2) // 3
fig, axes = plt.subplots(nrows, 3, figsize=(11, 3.2*nrows),
                         constrained_layout=True)
fig.suptitle("Đề 43")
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
