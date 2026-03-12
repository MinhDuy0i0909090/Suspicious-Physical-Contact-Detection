"""
=============================================================
  Suspicious Physical Contact Detection  (v3 - Enhanced)
  Nhận diện Tiếp xúc Vật lý Đáng ngờ (Tay chạm vùng Ngực người khác)
  
  Pipeline: YOLOv8 (Person Detection)
           → MediaPipe Pose (Keypoint Estimation)
           → Rule-based Zone Check (Hand inside Chest Zone)
  
  Cải tiến v3:
  - IoU check: loại bỏ false positive khi YOLO detect cùng 1 người 2 lần
  - Thêm landmark ngón tay (index finger, pinky) ngoài wrist
  - Sticky alert: giữ trạng thái cảnh báo liên tục, không bị ngắt quãng
=============================================================
"""

import cv2
import math
import time
import os
import numpy as np
from datetime import datetime

from ultralytics import YOLO
import mediapipe as mp

# ──────────────────────────────────────────────
#  CẤU HÌNH (Config) - Chỉnh ở đây nếu cần
# ──────────────────────────────────────────────
VIDEO_SOURCE = 0                    # 0 = Webcam mặc định, hoặc đường dẫn file video VD: "test_video.mp4"
YOLO_MODEL = "yolov8n.pt"          # Model nhẹ nhất, chạy nhanh
YOLO_CONFIDENCE = 0.45             # Ngưỡng confidence cho YOLO detect person
MIN_POSE_CONFIDENCE = 0.3          # Hạ xuống 0.3 để detect landmark dù bị che nhẹ
CHEST_ZONE_EXPAND = 0.2            # Mở rộng vùng ngực thêm 20% mỗi bên (vừa phải)
CHEST_ZONE_DEPTH_RATIO = 0.45      # Vùng ngực từ vai xuống = 45% khoảng cách vai-hông (trên bụng)
CHEST_ZONE_UP_RATIO = 0.15         # Lên trên vai 15% (dưới cằm)
MARGIN_PIXELS = 30                 # Margin 30px xung quanh chest zone
SAME_PERSON_IOU = 0.3              # Nếu 2 box trùng nhau > 30% IoU → coi là cùng 1 người, bỏ qua
ALERT_STICKY_FRAMES = 20           # Giữ cảnh báo liên tục 20 frames (~0.7 giây ở 30fps)
SAVE_ALERT_FRAMES = True           # Lưu ảnh khi phát hiện cảnh báo
ALERT_COOLDOWN = 3                 # Giây giữa các lần lưu ảnh (tránh lưu quá nhiều)
OUTPUT_DIR = "alerts"              # Thư mục lưu ảnh cảnh báo

# ──────────────────────────────────────────────
#  KHỞI TẠO MODELS
# ──────────────────────────────────────────────
print("[*] Đang khởi tạo YOLOv8...")
yolo_model = YOLO(YOLO_MODEL)

print("[*] Đang khởi tạo MediaPipe Pose...")
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Tạo thư mục lưu ảnh cảnh báo
if SAVE_ALERT_FRAMES and not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# ──────────────────────────────────────────────
#  HÀM TIỆN ÍCH
# ──────────────────────────────────────────────

def calculate_distance(p1, p2):
    """Tính khoảng cách Euclidean giữa 2 điểm (x, y)."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def point_in_rect(point, rect, margin=0):
    """
    Kiểm tra 1 điểm có nằm trong (hoặc gần) hình chữ nhật không.
    rect = (x_min, y_min, x_max, y_max)
    margin = pixel mở rộng thêm mỗi bên cho phép "gần"
    """
    px, py = point
    x_min, y_min, x_max, y_max = rect
    return (x_min - margin <= px <= x_max + margin and 
            y_min - margin <= py <= y_max + margin)


def point_to_rect_distance(point, rect):
    """
    Tính khoảng cách từ 1 điểm tới hình chữ nhật gần nhất.
    Trả về 0 nếu điểm nằm bên trong rect.
    """
    px, py = point
    x_min, y_min, x_max, y_max = rect
    
    # Clamp điểm vào vùng rect
    closest_x = max(x_min, min(px, x_max))
    closest_y = max(y_min, min(py, y_max))
    
    return calculate_distance((px, py), (closest_x, closest_y))


def calculate_iou(box1, box2):
    """
    Tính IoU (Intersection over Union) giữa 2 bounding boxes.
    Dùng để xác định 2 box có phải cùng 1 người không.
    box = (x1, y1, x2, y2)
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    if union <= 0:
        return 0.0
    return intersection / union


def get_keypoints_for_person(frame, bbox, pose_estimator):
    """
    Crop vùng người từ frame gốc, chạy MediaPipe Pose,
    rồi chuyển đổi tọa độ normalized → tọa độ trên frame gốc.
    
    Trả về dict chứa:
    - Các keypoints quan trọng (vai, tay, hông)
    - chest_zone: (x_min, y_min, x_max, y_max) vùng ngực
    - chest_center: điểm trung tâm ngực
    - shoulder_width: khoảng cách 2 vai
    """
    x1, y1, x2, y2 = bbox
    
    # Đảm bảo bbox nằm trong frame
    h_frame, w_frame = frame.shape[:2]
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(w_frame, int(x2))
    y2 = min(h_frame, int(y2))
    
    crop_w = x2 - x1
    crop_h = y2 - y1
    
    if crop_w <= 0 or crop_h <= 0:
        return None
    
    # Crop vùng người
    person_crop = frame[y1:y2, x1:x2]
    
    # MediaPipe yêu cầu ảnh RGB
    person_rgb = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
    
    # Chạy pose estimation
    results = pose_estimator.process(person_rgb)
    
    if not results.pose_landmarks:
        return None
    
    landmarks = results.pose_landmarks.landmark
    
    # Các landmark quan trọng (theo index của MediaPipe Pose):
    # 11 = LEFT_SHOULDER,  12 = RIGHT_SHOULDER
    # 13 = LEFT_ELBOW,     14 = RIGHT_ELBOW
    # 15 = LEFT_WRIST,     16 = RIGHT_WRIST
    # 17 = LEFT_PINKY,     18 = RIGHT_PINKY
    # 19 = LEFT_INDEX,     20 = RIGHT_INDEX
    # 23 = LEFT_HIP,       24 = RIGHT_HIP
    keypoint_indices = {
        "left_shoulder":  11,
        "right_shoulder": 12,
        "left_elbow":     13,
        "right_elbow":    14,
        "left_wrist":     15,
        "right_wrist":    16,
        "left_pinky":     17,
        "right_pinky":    18,
        "left_index":     19,
        "right_index":    20,
        "left_hip":       23,
        "right_hip":      24,
    }
    
    keypoints = {}
    for name, idx in keypoint_indices.items():
        lm = landmarks[idx]
        if lm.visibility < MIN_POSE_CONFIDENCE:
            keypoints[name] = None
        else:
            # Chuyển đổi: normalized (0-1) trên crop → pixel trên frame gốc
            abs_x = int(lm.x * crop_w) + x1
            abs_y = int(lm.y * crop_h) + y1
            keypoints[name] = (abs_x, abs_y)
    
    # ── Tính CHEST ZONE (vùng ngực) ──
    ls = keypoints.get("left_shoulder")
    rs = keypoints.get("right_shoulder")
    lh = keypoints.get("left_hip")
    rh = keypoints.get("right_hip")
    
    if ls and rs:
        shoulder_width = calculate_distance(ls, rs)
        keypoints["shoulder_width"] = shoulder_width
        keypoints["chest_center"] = ((ls[0] + rs[0]) // 2, (ls[1] + rs[1]) // 2)
        
        # Xác định vùng ngực dựa trên vai + hông
        expand = int(shoulder_width * CHEST_ZONE_EXPAND)
        
        # X boundary: từ vai trái tới vai phải (+ mở rộng)
        zone_x_min = min(ls[0], rs[0]) - expand
        zone_x_max = max(ls[0], rs[0]) + expand
        
        # Y boundary: từ vai xuống
        shoulder_y = min(ls[1], rs[1])
        
        if lh and rh:
            # Có hông → tính chính xác
            hip_y = max(lh[1], rh[1])
            torso_height = hip_y - shoulder_y
            zone_y_min = shoulder_y - int(torso_height * CHEST_ZONE_UP_RATIO)  # Lên trên vai (vùng cổ)
            zone_y_max = shoulder_y + int(torso_height * CHEST_ZONE_DEPTH_RATIO)  # Xuống 65% thân
        else:
            # Không có hông → ước lượng dựa trên shoulder_width
            zone_y_min = shoulder_y - int(shoulder_width * 0.25)  # Lên trên vai
            zone_y_max = shoulder_y + int(shoulder_width * 1.5)   # Xuống sâu hơn
        
        # Clamp vào frame
        zone_x_min = max(0, zone_x_min)
        zone_y_min = max(0, zone_y_min)
        zone_x_max = min(w_frame, zone_x_max)
        zone_y_max = min(h_frame, zone_y_max)
        
        keypoints["chest_zone"] = (zone_x_min, zone_y_min, zone_x_max, zone_y_max)
    else:
        keypoints["shoulder_width"] = None
        keypoints["chest_center"] = None
        keypoints["chest_zone"] = None
    
    return keypoints


def check_suspicious_touch(person_a_kps, person_b_kps):
    """
    Kiểm tra xem TAY của person_A có chạm vào VÙNG NGỰC của person_B không.
    
    Dùng nhiều điểm trên tay: wrist, index finger tip, pinky
    → Chỉ cần 1 trong các điểm nằm trong chest zone là đủ cảnh báo.
    
    Returns:
        list of tuples: [(hand_point, chest_center, distance, info_text), ...]
    """
    alerts = []
    
    chest_zone = person_b_kps.get("chest_zone")
    chest_center = person_b_kps.get("chest_center")
    
    if chest_zone is None and chest_center is None:
        return alerts
    
    # Danh sách các điểm tay cần kiểm tra (wrist + ngón trỏ + ngón út)
    hand_groups = [
        ("left_wrist", "left_index", "left_pinky"),    # Tay trái
        ("right_wrist", "right_index", "right_pinky"),  # Tay phải
    ]
    
    for hand_landmarks in hand_groups:
        # Lấy tất cả các điểm có thể của tay này
        hand_points = []
        for lm_name in hand_landmarks:
            pt = person_a_kps.get(lm_name)
            if pt is not None:
                hand_points.append((lm_name, pt))
        
        if not hand_points:
            continue
        
        # Chỉ cần 1 điểm nằm trong zone là đủ cảnh báo
        best_match = None  # (point, distance, landmark_name)
        
        if chest_zone is not None:
            for lm_name, pt in hand_points:
                dist_to_zone = point_to_rect_distance(pt, chest_zone)
                if dist_to_zone <= MARGIN_PIXELS:
                    if best_match is None or dist_to_zone < best_match[1]:
                        best_match = (pt, dist_to_zone, lm_name)
        
        if best_match:
            pt, dist, lm_name = best_match
            short_name = lm_name.replace("left_", "L.").replace("right_", "R.")
            info = f"{short_name} IN ZONE (d={dist:.0f}px)"
            target_point = chest_center if chest_center else (
                (chest_zone[0] + chest_zone[2]) // 2,
                (chest_zone[1] + chest_zone[3]) // 2
            )
            alerts.append((pt, target_point, dist, info))
        
        elif chest_center is not None:
            # Fallback: check khoảng cách tới chest center bằng điểm gần nhất
            shoulder_w = person_b_kps.get("shoulder_width")
            threshold = shoulder_w * 0.6 if (shoulder_w and shoulder_w > 0) else 50
            
            for lm_name, pt in hand_points:
                dist = calculate_distance(pt, chest_center)
                if dist < threshold:
                    short_name = lm_name.replace("left_", "L.").replace("right_", "R.")
                    info = f"{short_name} NEAR ({dist:.0f}px)"
                    alerts.append((pt, chest_center, dist, info))
                    break  # 1 điểm match là đủ
    
    return alerts


def draw_person_info(frame, bbox, person_id, keypoints, color):
    """Vẽ bounding box, keypoints VÀ vùng ngực lên frame."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    
    # Vẽ bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, f"Person {person_id}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    if keypoints is None:
        return
    
    # ── Vẽ CHEST ZONE (vùng ngực bán trong suốt) ──
    chest_zone = keypoints.get("chest_zone")
    if chest_zone:
        zx1, zy1, zx2, zy2 = [int(v) for v in chest_zone]
        
        # Tạo overlay bán trong suốt
        overlay = frame.copy()
        cv2.rectangle(overlay, (zx1, zy1), (zx2, zy2), (0, 200, 200), -1)  # Fill vàng
        cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)                  # Opacity 20%
        
        # Viền vùng ngực
        cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (0, 200, 200), 2)
        cv2.putText(frame, "Chest Zone", (zx1, zy1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 200), 1)
    
    # Vẽ các keypoints
    for name, point in keypoints.items():
        if point is None or name in ("shoulder_width", "chest_zone"):
            continue
        if name == "chest_center":
            cv2.circle(frame, point, 6, (0, 255, 255), -1)   # Vàng - tâm ngực
        elif "wrist" in name:
            cv2.circle(frame, point, 7, (255, 0, 255), -1)   # Tím - cổ tay
            label = "L" if "left" in name else "R"
            cv2.putText(frame, label, (point[0] + 8, point[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1)
        elif "index" in name or "pinky" in name:
            cv2.circle(frame, point, 4, (255, 100, 255), -1)  # Hồng nhạt - ngón tay
        elif "shoulder" in name:
            cv2.circle(frame, point, 5, (0, 255, 0), -1)     # Xanh lá - vai
        elif "hip" in name:
            cv2.circle(frame, point, 5, (255, 165, 0), -1)   # Cam - hông
        elif "elbow" in name:
            cv2.circle(frame, point, 4, (255, 255, 0), -1)   # Cyan - khuỷu tay
    
    # Vẽ đường nối vai-hông (skeleton thân trên)
    ls = keypoints.get("left_shoulder")
    rs = keypoints.get("right_shoulder")
    lh = keypoints.get("left_hip")
    rh = keypoints.get("right_hip")
    
    skeleton_color = (100, 100, 100)  # Xám nhạt
    if ls and rs:
        cv2.line(frame, ls, rs, skeleton_color, 1)   # Nối 2 vai
    if lh and rh:
        cv2.line(frame, lh, rh, skeleton_color, 1)   # Nối 2 hông
    if ls and lh:
        cv2.line(frame, ls, lh, skeleton_color, 1)   # Vai trái - hông trái
    if rs and rh:
        cv2.line(frame, rs, rh, skeleton_color, 1)   # Vai phải - hông phải
    
    # Vẽ đường tay (vai → khuỷu → cổ tay)
    le = keypoints.get("left_elbow")
    re = keypoints.get("right_elbow")
    lw = keypoints.get("left_wrist")
    rw = keypoints.get("right_wrist")
    
    arm_color = (150, 150, 150)
    if ls and le:
        cv2.line(frame, ls, le, arm_color, 1)
    if le and lw:
        cv2.line(frame, le, lw, arm_color, 1)
    if rs and re:
        cv2.line(frame, rs, re, arm_color, 1)
    if re and rw:
        cv2.line(frame, re, rw, arm_color, 1)
    
    # Vẽ đường tay → ngón tay
    li = keypoints.get("left_index")
    ri = keypoints.get("right_index")
    lp = keypoints.get("left_pinky")
    rp = keypoints.get("right_pinky")
    finger_color = (180, 180, 180)
    if lw and li:
        cv2.line(frame, lw, li, finger_color, 1)
    if lw and lp:
        cv2.line(frame, lw, lp, finger_color, 1)
    if rw and ri:
        cv2.line(frame, rw, ri, finger_color, 1)
    if rw and rp:
        cv2.line(frame, rw, rp, finger_color, 1)


def draw_alert(frame, hand_point, chest_point, dist, info_text):
    """Vẽ cảnh báo tiếp xúc đáng ngờ lên frame."""
    # Vẽ đường nối đỏ từ tay → ngực
    cv2.line(frame, hand_point, chest_point, (0, 0, 255), 3)
    
    # Vẽ vòng tròn đỏ tại vị trí tay
    cv2.circle(frame, hand_point, 12, (0, 0, 255), 3)
    
    # Điểm giữa để đặt text
    mid_x = (hand_point[0] + chest_point[0]) // 2
    mid_y = (hand_point[1] + chest_point[1]) // 2
    
    # Background cho text dễ đọc
    text = f"SUSPICIOUS TOUCH!"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (mid_x - 5, mid_y - th - 10), (mid_x + tw + 5, mid_y + 5), (0, 0, 180), -1)
    cv2.putText(frame, text, (mid_x, mid_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Info nhỏ bên dưới
    cv2.putText(frame, info_text, (mid_x, mid_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 180, 255), 1)


def draw_fps(frame, fps):
    """Vẽ FPS counter góc trên bên trái."""
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


def draw_status_bar(frame, num_persons, has_alert):
    """Vẽ thanh trạng thái phía dưới."""
    h, w = frame.shape[:2]
    bar_color = (0, 0, 200) if has_alert else (50, 50, 50)
    cv2.rectangle(frame, (0, h - 40), (w, h), bar_color, -1)
    
    status_text = f"Persons: {num_persons}"
    if has_alert:
        status_text += "  |  ALERT: Suspicious contact detected!"
    else:
        status_text += "  |  Normal"
    
    cv2.putText(frame, status_text, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


# ──────────────────────────────────────────────
#  MAIN LOOP
# ──────────────────────────────────────────────

def main():
    print(f"[*] Mo nguon video: {VIDEO_SOURCE}")
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    
    if not cap.isOpened():
        print("[!] LOI: Khong the mo camera/video. Kiem tra lai VIDEO_SOURCE.")
        return
    
    # Tạo 1 instance MediaPipe Pose
    pose = mp_pose.Pose(
        static_image_mode=False,       # False = tối ưu cho video liên tục
        model_complexity=1,            # 0=lite, 1=full, 2=heavy
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    
    # Biến theo dõi FPS
    prev_time = time.time()
    fps = 0.0
    
    # Cooldown lưu ảnh
    last_alert_save_time = 0
    
    # Log file
    log_file = open(os.path.join(OUTPUT_DIR, "alert_log.txt"), "a", encoding="utf-8") if SAVE_ALERT_FRAMES else None
    
    print("[*] Bat dau xu ly... Nhan 'Q' hoac 'Esc' de thoat.")
    print("=" * 60)
    
    frame_count = 0
    
    # ── Sticky alert tracking ──
    # Key = (person_i, person_j), Value = số frame còn lại giữ alert
    sticky_alerts = {}
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[*] Het video hoac mat ket noi camera.")
            break
        
        frame_count += 1
        current_time = time.time()
        
        # ── Bước 1: Phát hiện người bằng YOLOv8 ──
        yolo_results = yolo_model(frame, verbose=False, conf=YOLO_CONFIDENCE)
        
        person_boxes = []
        for result in yolo_results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id == 0:  # class 0 = "person" trong COCO
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    person_boxes.append((x1, y1, x2, y2, conf))
        
        # ── Bước 2: Trích xuất Pose cho từng người ──
        all_persons = []  # List of (bbox, keypoints)
        
        colors = [
            (255, 128, 0),   # Cam
            (0, 200, 255),   # Vàng nhạt
            (255, 0, 128),   # Hồng
            (128, 255, 0),   # Xanh lá nhạt
            (0, 128, 255),   # Cam đậm
            (255, 255, 0),   # Cyan
        ]
        
        for i, (x1, y1, x2, y2, conf) in enumerate(person_boxes):
            keypoints = get_keypoints_for_person(frame, (x1, y1, x2, y2), pose)
            all_persons.append(((x1, y1, x2, y2), keypoints))
            
            # Vẽ thông tin từng người
            color = colors[i % len(colors)]
            draw_person_info(frame, (x1, y1, x2, y2), i + 1, keypoints, color)
        
        # ── Bước 3: Kiểm tra tiếp xúc đáng ngờ (cross-person) ──
        has_alert = False
        current_frame_alerts = set()  # Track cặp nào đang alert frame này
        
        for i in range(len(all_persons)):
            for j in range(len(all_persons)):
                if i == j:
                    continue  # Không check tự chạm
                
                bbox_a, kps_a = all_persons[i]
                bbox_b, kps_b = all_persons[j]
                
                # ── IoU CHECK: Nếu 2 box trùng nhiều → cùng 1 người → bỏ qua ──
                iou = calculate_iou(bbox_a, bbox_b)
                if iou > SAME_PERSON_IOU:
                    continue  # Cùng 1 người, skip
                
                if kps_a is None or kps_b is None:
                    continue
                
                alerts = check_suspicious_touch(kps_a, kps_b)
                
                for hand_pt, chest_pt, dist, info_text in alerts:
                    has_alert = True
                    current_frame_alerts.add((i, j))
                    sticky_alerts[(i, j)] = ALERT_STICKY_FRAMES  # Reset sticky counter
                    draw_alert(frame, hand_pt, chest_pt, dist, info_text)
                    
                    # Log ra console
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    print(f"  [{timestamp}] CANH BAO: Person {i+1} -> Person {j+1} | {info_text}")
        
        # ── Sticky alerts: giữ cảnh báo liên tục dù tay tạm rời zone ──
        keys_to_remove = []
        for pair_key, remaining in sticky_alerts.items():
            if pair_key not in current_frame_alerts:
                # Cặp này không detect frame hiện tại, nhưng vẫn còn sticky
                if remaining > 0:
                    has_alert = True  # Vẫn giữ trạng thái alert
                    sticky_alerts[pair_key] = remaining - 1
                else:
                    keys_to_remove.append(pair_key)
        for k in keys_to_remove:
            del sticky_alerts[k]
        
        # ── Lưu ảnh cảnh báo ──
        if has_alert and SAVE_ALERT_FRAMES:
            if current_time - last_alert_save_time > ALERT_COOLDOWN:
                timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                alert_path = os.path.join(OUTPUT_DIR, f"alert_{timestamp_str}.jpg")
                cv2.imwrite(alert_path, frame)
                
                if log_file:
                    log_file.write(f"[{timestamp_str}] Alert detected - Frame {frame_count}\n")
                    log_file.flush()
                
                last_alert_save_time = current_time
                print(f"  Da luu anh canh bao: {alert_path}")
        
        # ── Tính FPS ──
        fps = 1.0 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
        prev_time = current_time
        
        # ── Vẽ UI overlays ──
        draw_fps(frame, fps)
        draw_status_bar(frame, len(person_boxes), has_alert)
        
        # ── Hiển thị ──
        cv2.imshow("Suspicious Physical Contact Detection", frame)
        
        # Nhấn Q hoặc Esc để thoát
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n[*] Nguoi dung thoat chuong trinh.")
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    pose.close()
    if log_file:
        log_file.close()
    
    print("[*] Da dong tat ca tai nguyen. Chuong trinh ket thuc.")


if __name__ == "__main__":
    print("=" * 60)
    print("  SUSPICIOUS PHYSICAL CONTACT DETECTION (v3)")
    print("  Pipeline: YOLOv8 -> MediaPipe Pose -> Chest Zone + IoU")
    print("=" * 60)
    main()
