# Kiểm tra Phase 1 — Đáp án xử lý ảnh đề 38–50

## Chốt bản đáp án — rà soát tĩnh

Đã đối chiếu tĩnh 65/65 câu của 13 đề với trang 4–7 của PDF ngân hàng đề.
Mỗi file đọc `input.jpg` theo đường dẫn tương đối và giữ chế độ đọc phù
hợp. `input.jpg` ở thư mục gốc là bản sao của `images/42_eye.jpg`.
Ảnh mẫu này minh họa tên đầu vào chung. Khi dùng một đề khác, thay bản
sao bằng ảnh phù hợp trong `images/` hoặc ảnh được cung cấp lúc thi.

Mỗi file hoạt động độc lập với OpenCV, NumPy (ở các đề cần tính toán)
và Matplotlib. Cửa sổ kết quả dùng ba cột, với hai hàng khi có sáu ảnh.
Ảnh màu được đổi BGR → RGB, ảnh xám hoặc nhị phân dùng thang xám cố định
0–255. Nội dung hình giữ tỷ lệ và được gắn nhãn theo câu. Các đại lượng
định lượng vẫn in ở terminal. Bản đáp án không còn xuất `summary.jpg`
hay dùng module hiển thị kiểm thử.

### Đối chiếu nội dung bản chốt

| Đề | Câu 1 | Câu 2 | Câu 3 | Câu 4 | Câu 5 |
| --- | --- | --- | --- | --- | --- |
| 38 | Lật ngang | Trung bình 3 × 3 | Canny | K-means K=2, chọn cụm theo tâm | Hộp bao từng thành phần bóng người |
| 39 | Gamma 0,6 | Bilateral | Sobel hai hướng | Ngưỡng Sauvola trên ảnh đã lọc | Xương và tổng cạnh ngang, dọc, chéo; có tùy chọn bỏ thanh dẫn |
| 40 | Xám và trung vị | High-boost | Laplacian | Watershed có marker nền và lõi vết | Đếm pixel mặt nạ và chia tổng số pixel |
| 41 | Tách Y, Cr, Cb | Cân bằng cục bộ trên Y bằng CLAHE | Canny trong vùng bóng | Ngưỡng tĩnh trên Y gốc | Closing mặt nạ bóng |
| 42 | ROI theo tỷ lệ ảnh | Gaussian | Hough Circles | Otsu và thành phần đồng tử | Diện tích pixel, tâm theo ảnh gốc |
| 43 | Logarit | Làm nét Laplacian | Prewitt hai hướng | GrabCut với hộp | Độ tròn từ đường bao và Eccentricity từ ellipse |
| 44 | Bilinear 1,5× | Trung vị 3 × 3 | Sobel | Phân ngưỡng thích nghi | Đếm thành phần sau lọc kích thước và độ đặc |
| 45 | Ảnh xám | Giãn Min–Max | Canny | Otsu | Đếm pixel vùng khuyết tật |
| 46 | HSV theo OpenCV | Gaussian 5 × 5 | Scharr | K-means K=3, đối chiếu nhãn ở viền | Chu vi và diện tích từng thành phần |
| 47 | Ảnh xám | Cân bằng histogram | Đủ tám hướng Kirsch | Ngưỡng thích nghi | Hộp bao từ mặt nạ mắt gỗ |
| 48 | Ảnh vi khuẩn dạng xám | Trung vị | Hai mặt nạ Roberts 2 × 2 | Watershed với cực đại khoảng cách và marker bù | Làm mảnh Zhang–Suen trên mặt nạ nhị phân |
| 49 | Jet | Butterworth thông thấp bằng FFT/IFFT | Sobel quanh vùng nóng | Ngưỡng màu cam–đỏ của Jet | Diện tích vùng nóng tương đối theo pixel |
| 50 | LAB | CLAHE trên L | Canny | Otsu trên L gốc | Số pixel mây chia tổng số pixel |

Ở đề 39, Câu 4 vẫn hiển thị mặt nạ Sauvola. Trước bước đo ở Câu 5,
phép mở ngang xác định các đoạn tối dài, và chỉ trừ chúng khi phát hiện
ít nhất hai dải tách nhau theo chiều dọc. Có thể tắt `remove_busbars`
hoặc chỉnh `min_span`. Phép này giả định thanh dẫn nằm ngang. Phần
vết nứt bị khuất tại giao điểm không được nội suy. Hai vết nứt ngang dài
cũng có thể bị nhận nhầm nếu bật tùy chọn này.

Ở đề 48, cực đại cục bộ của biến đổi khoảng cách tạo các marker riêng.
Vùng ứng viên nhỏ bị cực đại lân cận lấn có marker bù theo đỉnh riêng.
Kích thước lân cận và cực tính Otsu cần phù hợp ảnh. Cụm chồng dày có thể
cho quá ít hoặc quá nhiều marker trên ảnh thật.

**Trạng thái bản chốt:** chỉ rà soát tĩnh. Chưa chạy Python, chưa kiểm
tra cú pháp bằng trình thông dịch, chưa mở cửa sổ Matplotlib và chưa chạy
13 ảnh thật qua bản này. Độ chính xác phân vùng, số đếm và phép đo trên
ảnh thực tế vẫn chưa được xác minh.

## Hồ sơ kiểm thử của bản trước

Các kết quả chạy trên ảnh tổng hợp dưới đây ghi lại bản OpenCV trước
khi chuẩn hóa `input.jpg` và trước khi đổi sang Matplotlib. Chúng không
phải kết quả thực thi của bản chốt.

## Kết quả

- Đã đối chiếu đủ 13 tiêu đề và 65/65 yêu cầu từng câu với trang 4–7
  của PDF trong workspace. Tên JPG và tham số bắt buộc khớp đề.
- **Cú pháp 13/13 đạt** qua `python -m py_compile` trên Python 3.12.5.
- **Thực thi 13/13 đạt** với 13 ảnh JPG tổng hợp có hình dạng biết trước.
  Mỗi file cũng được chạy với ảnh đen đều, ảnh xám đều, ảnh 1 × 1
  và trường hợp thiếu ảnh. Đề 42 được chạy thêm khi Hough trả về rỗng.
- Môi trường kiểm thử dùng OpenCV 4.14.0 và NumPy 2.5.4.
  Kiểm thử thu mảng gửi tới `imshow` để kiểm tra ảnh và chạy luồng
  chương trình trong môi trường headless. Việc mở và bố trí cửa sổ
  trên desktop còn chưa được xác minh.
- Mỗi file đọc ảnh một lần, gọi `waitKey` và `destroyAllWindows`
  một lần. Mã có 35–86 dòng mỗi file, dài tối đa 78 ký tự mỗi dòng.
  Tất cả 65 câu có mã nguồn thực thi.

## Đối chiếu từng câu

Tất cả ô Câu 1–5 dưới đây đạt khi rà soát theo PDF và chạy trên ảnh
tổng hợp. Các số liệu trong bảng là kết quả của bộ ảnh kiểm thử.

| File | Ảnh đầu vào | Câu 1 | Câu 2 | Câu 3 | Câu 4 | Câu 5 |
| --- | --- | --- | --- | --- | --- | --- |
| `de_38.py` | `pedestrian.jpg` | Lật đúng chiều ngang | Trung bình 3 × 3 | Canny trên xám đã lọc | K = 2, chọn cụm tối theo tâm cụm | 2 hộp riêng trên ảnh lật |
| `de_39.py` | `solar.jpg` | Gamma 0,6 | Bilateral | Sobel hai hướng, giữ dấu | Sauvola theo trung bình và độ lệch chuẩn cục bộ | Xương cho 80 bước ngang, 60 bước dọc và 36 bước chéo, tổng 190,91 pixel |
| `de_40.py` | `stain.jpg` | Xám, trung vị 198 | High-boost cộng thành phần chi tiết vào ảnh | Laplacian có dấu trước khi lấy trị tuyệt đối | Watershed có marker nền và lõi riêng của hai vết | 2.414 pixel vuông, 5,59% từ mặt nạ |
| `de_41.py` | `shadow.jpg` | Tách đúng Y, Cr, Cb | CLAHE cục bộ trên Y | Canny chỉ giữ biên trong mặt nạ bóng | Ngưỡng tĩnh trên Y gốc | Closing lấp lỗ 3 × 3 trong vùng bóng |
| `de_42.py` | `eye.jpg` | Cắt ROI bằng tỷ lệ mép | Gaussian 5 × 5 | Hough phát hiện vòng đồng tử phía trong | Otsu vùng tối quanh vòng, giữ thành phần đồng tử | 1.724 pixel vuông, tâm (123,49, 87,51) pixel theo ảnh gốc |
| `de_43.py` | `ship.jpg` | Logarit có hệ số chuẩn hóa | Làm nét bằng cách trừ Laplacian | Prewitt hai hướng | GrabCut dùng ảnh màu và hộp khởi tạo | Độ tròn 0,6092, Eccentricity 0,9382 trên ellipse mẫu |
| `de_44.py` | `PCB.jpg` | Bilinear 1,5× | Trung vị 3 × 3 | Sobel hai hướng | Ngưỡng thích nghi cho chân sáng | Đếm đúng 5 thành phần |
| `de_45.py` | `weld.jpg` | Chuyển BGR sang xám | Min–Max đạt 0–255, bảo vệ ảnh đều | Canny trên ảnh giãn xám | Otsu giữ các vùng rỗng tối | 906 pixel vuông, khớp diện tích mẫu |
| `de_46.py` | `pollen.jpg` | HSV theo quy ước OpenCV | Gaussian 5 × 5 trước khi mã hóa Hue | Scharr hai hướng | K = 3, chọn nhãn dựa trên tỷ lệ xuất hiện ở viền và toàn ảnh | Tách 2 hạt, mỗi hạt có chu vi và diện tích riêng |
| `de_47.py` | `wood.jpg` | Chuyển mức xám | Cân bằng Histogram toàn cục | Đủ 8 mặt nạ Kirsch | Ngưỡng thích nghi và Closing trên vùng tối | 2 hộp từ hai vùng mắt gỗ |
| `de_48.py` | `bacteria.jpg` | Đọc ảnh hiển vi dạng xám | Trung vị | Đủ hai mặt nạ Roberts 2 × 2 | Hai que dính nhau nhận hai nhãn Watershed | Xương mảnh nằm trong mặt nạ vi khuẩn |
| `de_49.py` | `thermal.jpg` | Jet Map | FFT, mặt nạ Butterworth và IFFT, giữ thành phần DC | Sobel quanh vùng màu nóng | Giữ cam–đỏ, bỏ vùng cường độ thấp hơn | 2.545 pixel vuông vùng nóng tương đối |
| `de_50.py` | `cloud.jpg` | Tách đúng L, a, b | CLAHE trên L | Canny trên L đã tăng tương phản | Otsu giữ vùng sáng trên L gốc | 10.800/43.200 pixel, đúng 25,00% |

## Tham số và giả định theo ảnh đề thi

| Đề | Tham số có thể chỉnh | Giả định và giới hạn |
| --- | --- | --- |
| 38 | Ngưỡng Canny, cực tính `dark`, `min_area` | Hai cụm có độ sáng tách biệt. Mỗi bóng người là một thành phần riêng. Người chạm hoặc che nhau có thể chung hộp. Tọa độ tính trên ảnh lật. |
| 39 | Đường kính và hai sigma Bilateral, `win`, `k` của Sauvola | Vết nứt tối hơn nền cục bộ. Khe giữa các ô pin có thể bị nhận cùng vết nứt. Độ dài là tổng cạnh trên xương, bỏ cạnh chéo đã có đường nối ngang–dọc và bỏ pixel cô lập. |
| 40 | Hệ số High-boost, sigma, cực tính Otsu, tỷ lệ lõi, bề rộng dải đệm | Otsu khởi tạo vết bẩn tối. Diện tích đếm pixel nhãn vết bẩn sau Watershed, bỏ đường biên Watershed. Vết chạm nhau có thể chung vùng. |
| 41 | `shadow_level`, ngưỡng Canny, số ô và giới hạn CLAHE, kernel Closing | Ngưỡng tĩnh giả định có thể phân biệt bóng râm bằng Y gốc. Vật vốn tối có thể được gán vào bóng. CLAHE cải thiện tương phản cục bộ. |
| 42 | Bốn mép ROI, cửa sổ Gaussian, `r_min`, `r_max`, `param1`, `param2` | Đồng tử tối, gần tròn. Khi Hough không có vòng, Otsu dùng toàn ROI và lấy thành phần tối lớn nhất. Lông mi, phản sáng hoặc ROI lệch ảnh hưởng kết quả. |
| 43 | Hệ số Laplacian và bốn mép hộp GrabCut | Hộp cần chứa hết tàu và chừa nền. Chọn thành phần GrabCut lớn nhất, tính độ tròn từ đường bao ngoài. Mẫu JPEG có chênh lệch sắc độ lớn cho thấy biên GrabCut có thể ăn sang quầng màu, làm lệch ellipse khớp. |
| 44 | Cực tính, cửa sổ và độ lệch ngưỡng thích nghi, khoảng diện tích, độ đặc hộp | Mặc định chân sáng và rời nhau trên ảnh phóng. Điểm hàn sáng khác có kích cỡ tương tự có thể bị đếm. |
| 45 | Cực tính Otsu, ngưỡng Canny | Khuyết tật tối hơn phần còn lại. Đầu vào nên tập trung vào mối hàn để vùng nền tối không lọt vào mặt nạ. |
| 46 | Mức chênh 0,01 giữa tỷ trọng toàn ảnh và ở viền, `min_area` | Viền chủ yếu là nền và các hạt được tách nhau. Diện tích đếm pixel của từng thành phần, chu vi đo theo đường bao ngoài. |
| 47 | Cửa sổ, độ lệch ngưỡng thích nghi, kernel Closing, diện tích và tỷ số cạnh | Mắt gỗ tối và tương đối gọn. Vân đậm hoặc mắt gỗ dính vân có thể ảnh hưởng hộp. |
| 48 | Cửa sổ trung vị, cực tính Otsu, lân cận tìm cực đại khoảng cách | Hai que dính cần có lõi tách được. Cực đại thừa có thể tách một que thành nhiều phần. |
| 49 | `cutoff`, `order`, khoảng màu HSV và dải lân cận vùng nóng | Cường độ đầu vào cao được coi là nóng tương đối. Nếu ảnh nguồn đã được giả màu, cần ảnh cường độ hoặc bảng màu gốc để suy ngược. Đề không cung cấp dữ liệu nhiệt và tỷ lệ đo vật lý. |
| 50 | Giới hạn và số ô CLAHE, ngưỡng Canny | Mây sáng hơn nền trên L gốc. Tuyết, vùng mặt đất sáng hoặc phản quang có thể bị tính vào mây. Ảnh L đồng nhất được trả về mặt nạ rỗng vì Otsu không có hai lớp để tách. |

Thư mục `images/` hiện có 13 ảnh thực tế để thử thủ công. Độ chính xác
phân vùng trên các ảnh đó vẫn chưa được xác minh với bản chốt.
Các phép đo giữ đơn vị pixel, pixel vuông hoặc phần trăm tùy đại lượng.

## Cài đặt và chạy

Cần Python 3, NumPy, OpenCV và Matplotlib có backend đồ họa để mở cửa sổ.
Sauvola và Zhang–Suen được cài trực tiếp bằng OpenCV và NumPy.

```powershell
python -m pip install opencv-python numpy matplotlib
python de_42.py
```

Chạy từ thư mục gốc chứa `input.jpg`. Đóng cửa sổ Matplotlib để kết thúc.
