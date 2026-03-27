"""
demo_camera.py — Demo so sánh khuôn mặt thời gian thực.
Đã thêm bước phát hiện và cắt mặt (Face Detection) cho ảnh mẫu.
"""
import cv2
import torch
import numpy as np
from pathlib import Path
from PIL import Image

import config as cfg
from inference import FaceInference

# --- CẤU HÌNH ---
CHECKPOINT_PATH = Path(__file__).parent.parent / "best.pt"
ANCHOR_IMAGE_PATH = Path("face_img\\CQ_1.jpg") # Ảnh mẫu 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def get_cropped_face_from_image(image_path, face_cascade):
    """
    Đọc ảnh từ đĩa, phát hiện mặt và trả về ảnh PIL chứa duy nhất khuôn mặt.
    """
    # Đọc ảnh bằng OpenCV
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Không thể đọc file ảnh: {image_path}")
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Phát hiện khuôn mặt
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    
    if len(faces) == 0:
        print(f"[Warning] Không tìm thấy khuôn mặt nào trong ảnh mẫu: {image_path}")
        return None
    
    # Nếu có nhiều mặt, lấy mặt lớn nhất (thường là mặt chính)
    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    
    # Cắt mặt (Crop)
    face_roi = img[y:y+h, x:x+w]
    
    # Chuyển BGR (OpenCV) -> RGB -> PIL Image
    face_pil = Image.fromarray(cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB))
    
    # (Tùy chọn) Hiển thị ảnh mẫu đã cắt để debug
    # face_pil.show() 
    
    return face_pil

def main():
    # 1. Kiểm tra file
    if not CHECKPOINT_PATH.exists():
        print(f"[Error] Không tìm thấy checkpoint: {CHECKPOINT_PATH}")
        return
    if not ANCHOR_IMAGE_PATH.exists():
        print(f"[Error] Không tìm thấy ảnh mẫu: {ANCHOR_IMAGE_PATH}")
        return

    # 2. Khởi tạo Face Detector (Dùng chung cho cả Anchor và Camera)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    # 3. Tải Model
    print(f"[Info] Đang tải model trên thiết bị {DEVICE}...")
    try:
        engine = FaceInference(checkpoint_path=CHECKPOINT_PATH, device=DEVICE)
    except Exception as e:
        print(f"[Error] Không thể tải model: {e}")
        return

    # 4. Xử lý Ảnh mẫu (Anchor) - ĐÃ SỬA
    print("[Info] Đang phát hiện và xử lý khuôn mặt mẫu...")
    try:
        # Bước này sẽ cắt mặt ra khỏi ảnh mẫu
        anchor_face_pil = get_cropped_face_from_image(ANCHOR_IMAGE_PATH, face_cascade)
        
        if anchor_face_pil is None:
            print("[Error] Ảnh mẫu không hợp lệ hoặc không chứa khuôn mặt. Hãy đổi ảnh khác.")
            return

        # Tính embedding từ khuôn mặt đã cắt
        anchor_embedding = engine.get_embedding(anchor_face_pil)
        print("[Info] Đã sẵn sàng! Mở camera...")
        
    except Exception as e:
        print(f"[Error] Lỗi xử lý ảnh mẫu: {e}")
        return

    # 5. Bắt đầu Camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[Error] Không thể mở Camera.")
        return

    print("[Info] Demo đang chạy. Nhấn 'q' để thoát.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

        for (x, y, w, h) in faces:
            # Cắt mặt từ camera
            face_img_bgr = frame[y:y+h, x:x+w]
            
            try:
                # Chuyển sang PIL Image
                pil_image = Image.fromarray(cv2.cvtColor(face_img_bgr, cv2.COLOR_BGR2RGB))
                
                # Lấy embedding
                current_embedding = engine.get_embedding(pil_image)
                
                # So sánh
                dist = torch.cdist(anchor_embedding, current_embedding).item()
                is_match = dist < cfg.EVAL_THRESHOLD
                
                # Vẽ kết quả
                if is_match:
                    color = (0, 255, 0) # Xanh lá
                    label = f"Match ({dist:.2f})"
                else:
                    color = (0, 0, 255) # Đỏ
                    label = f"Unknown ({dist:.2f})"

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label, (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            except Exception:
                continue

        cv2.putText(frame, f"Threshold: {cfg.EVAL_THRESHOLD}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Face Verification Demo", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()