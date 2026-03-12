# Kế hoạch Đồ án: Nhận diện Tiếp xúc Vật lý Đáng ngờ (Suspicious Physical Contact Detection)

## 1. Tổng quan dự án
Dự án nhằm mục đích thiết lập một hệ thống AI pipeline đơn giản để phát hiện các hành vi tiếp xúc vật lý đáng ngờ trong video giám sát (cụ thể: **bàn tay chạm vào vùng ngực/thân trên của người khác**). Do hạn chế thời gian chỉ trong **1 ngày**, dự án sẽ không train model mới mà sử dụng **Pre-trained Models** kết hợp logic tính toán **Rule-based**.

**Ưu điểm của hướng tiếp cận này:**
- Dễ dàng triển khai và hoàn thành trong thời gian ngắn (1 ngày).
- Không cần tốn thời gian train các mô hình AI phức tạp.
- Có thể chạy thực tế (real-time) với webcam hoặc file video.

---

## 2. Kiến trúc hệ thống (System Pipeline)
Luồng xử lý từ lúc đưa vào ảnh/video đến lúc đưa ra cảnh báo đi qua các bước sau:

`Camera / Video` 
➜ `Person Detection (YOLOv8)` : Bắt vùng (Bounding Box) chứa người.
➜ `Pose Estimation (MediaPipe Pose)` : Ước lượng điểm khớp (Keypoints) trên cơ thể.
➜ `Rule-based Detection` : Tính toán khoảng cách giữa Tay (người A) ↔ Ngực (người B).

---

## 3. Công nghệ và Logic sử dụng

### 3.1. Các thư viện cốt lõi
- **YOLOv8 (`ultralytics`)**: Phát hiện người trong khung hình và tạo các Bounding Boxes.
- **MediaPipe Pose (`mediapipe`)**: Trích xuất các keypoints của những người nằm trong Bounding Box (vai trái/phải, cùi chỏ trái/phải, cổ tay trái/phải).
- **OpenCV (`opencv-python`)**: Xử lý đọc hình ảnh, vẽ khung cảnh báo (Draw Bounding Box, Text).

### 3.2. Logic phát hiện chạm đáng ngờ
1. **Ước tính vùng ngực (Chest Area):** Tọa độ ngực được nội suy từ điểm giữa của 2 vai.
   - `chest_x = (left_shoulder_x + right_shoulder_x) / 2`
   - `chest_y = (left_shoulder_y + right_shoulder_y) / 2`
2. **Kiểm tra khoảng cách:** Đo khoảng cách giữa **Tay của người A** và **Ngực của người B**.
3. **Cảnh báo (Thresholding):** Nếu khoảng cách `dist < ngưỡng threshold` (VD: 40 pixels), hệ thống flag là **"Suspicious touch detected"**.

---

## 4. Kế hoạch chạy nước rút (3 Tiếng Buổi tối)

Vì bạn chỉ có vỏn vẹn **3 tiếng buổi tối**, chiến lược ở đây là lược bỏ tối đa các bước rườm rà. Code thẳng 1 file `main.py` chạy trực tiếp qua live webcam, không cần tự quay bộ dataset cồng kềnh. Dưới đây là timeline thời gian chi tiết:

### Giai đoạn 1: Chuẩn bị & Nhận diện khung bộ phận (45 Phút)
- **19:00 - 19:15 (Cài đặt):** Cài nhanh các thư viện vào môi trường.
  ```bash
  pip install ultralytics mediapipe opencv-python
  ```
- **19:15 - 19:45 (Webcam & Models):**
  - Viết hàm OpenCV đọc khung hình từ Webcam.
  - Khởi tạo nhanh model YOLOv8n (lấy người) và MediaPipe Pose (cắm tọa độ lên khung hình). Chạy lên thấy hình người có vẽ chấm xương khớp là đạt 50% chặng đường.

### Giai đoạn 2: Lắp ghép Logic Toán học (1 Tiếng 15 Phút)
- **19:45 - 20:30 (Core Math Logic):**
  - Tính tọa độ `Chest_Center = (Vai_Trái + Vai_Phải) / 2`.
  - Viết vòng lặp quét qua tất cả mọi người trên màn hình. Tính khoảng cách Euclidean từ **Cổ tay (Wrist) người A** đến **Phần ngực (Chest_Center) người B**.
- **20:30 - 21:00 (Hiển thị Cảnh báo):**
  - Đặt điều kiện `if khoảng_cách < 40 pixels`.
  - Nếu thỏa mãn, dùng lệnh `cv2.putText` in chữ "DANGER: SUSPICIOUS TOUCH!" màu đỏ bự chảng lên màn hình ngay tại vị trí chạm.

### Giai đoạn 3: Test Thực tế & Chốt sổ (1 Tiếng)
- **21:00 - 21:30 (Live Testing):**
  - Nhờ 1 người bạn (hoặc gấu bông) ngồi cạnh. Thử đưa tay tiếp cận xem hệ thống có bắt được chữ đỏ không.
  - Chỉnh nhẹ lại cái "40 pixels" nếu camera nhà bạn nét hơn hoặc xa hơn (có thể nâng lên 60-80).
- **21:30 - 22:00 (Quay Video Demo nộp bài):**
  - Bật phần mềm quay màn hình máy tính (OBS / Windows + G/ Zalo).
  - Mở code chạy trực tiếp, thao tác giả vờ chạm tay trong 15-30 giây để chứng minh Tool chạy ngon lành.
  - Lưu video demo dưới dạng MP4 nộp thẳng kèm code Python (khoảng 1 file script `main.py` duy nhất).

---

## 5. Cấu trúc Code dự kiến (Demo Implementation)

```python
import cv2
import math

def calculate_distance(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def detect_suspicious_touch(hand_point, chest_point, threshold=40):
    dist = calculate_distance(hand_point, chest_point)
    if dist < threshold:
        return True
    return False

# Pseudo Code Loop:
# 1. camera.read() -> frame
# 2. people_boxes = YOLOv8.detect(frame, class="person")
# 3. for each person in people_boxes:
#      keypoints = MediaPipe.get_pose(person)
#      chest = midpoint(keypoints.left_shoulder, keypoints.right_shoulder)
#
# 4. for person_A in people, for person_B in people:
#      if detect_suspicious_touch(person_A.hand, person_B.chest):
#           print("Cảnh báo: Phát hiện tiếp xúc đáng ngờ!")
#           cv2.putText(frame, "Suspicious Touch!", ...)
```

---
*Phần chuẩn bị cho kiến trúc này cực kỳ dễ triển khai và đặc biệt phù hợp để thuyết trình cho giảng viên về tính ứng dụng của các model AI Pre-trained vào thực tế.*
