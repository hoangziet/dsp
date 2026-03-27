from tabnanny import check

import streamlit as st
import torch
import torch.nn.functional as F
import av
import time
import cv2
import numpy as np
import json
import os
import random
from datetime import datetime
from pathlib import Path
from PIL import Image
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode


# from model_v1_260304 import FaceInference
from model_v2_260327 import FaceInference

checkpoint_path = "./model_v2_260327/checkpoints/best.pt"

st.set_page_config(page_title="Realtime Exam Verification", layout="wide")
st.title("Hệ Thống Giám Thị Thi Tự Động")

STATE_MONITORING = "MONITORING"
STATE_WARNING = "WARNING"
STATE_LOCKDOWN = "LOCKDOWN"

RESULT_FILE = "verification_result.json"
STATE_FILE = "system_state.json"
LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "verification_log.json")

os.makedirs(LOG_DIR, exist_ok=True)


def save_state(state_data):
    with open(STATE_FILE, "w") as f:
        json.dump(state_data, f, default=str)


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except:
            pass
    return {"state": STATE_MONITORING}


def save_result(result):
    with open(RESULT_FILE, "w") as f:
        json.dump(result, f)


def load_result():
    if os.path.exists(RESULT_FILE):
        try:
            with open(RESULT_FILE, "r") as f:
                return json.load(f)
        except:
            pass
    return None


def save_log(entry):
    logs = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r") as f:
                logs = json.load(f)
        except:
            pass
    logs.append(entry)
    with open(LOG_FILE, "w") as f:
        json.dump(logs, f, default=str)


def load_logs(limit=10):
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r") as f:
                logs = json.load(f)
                return logs[-limit:] if len(logs) > limit else logs
        except:
            pass
    return []


def capture_image(img_array, prefix="capture"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{timestamp}.jpg"
    filepath = os.path.join(LOG_DIR, filename)
    cv2.imwrite(filepath, cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
    return filename


def init_session_state():
    current_state = load_state()
    defaults = {
        "system_state": current_state.get("state", STATE_MONITORING),
        "registered_embedding": None,
        "monitoring_interval": random.randint(30, 60),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource
def load_model():
    ckpt_path = "best_v2.pt"
    if not Path(ckpt_path).exists():
        st.error("Không tìm thấy file best.pt")
        st.stop()
    return FaceInference(ckpt_path)


engine = FaceInference(checkpoint_path)
init_session_state()


def reset_to_monitoring():
    st.session_state["system_state"] = STATE_MONITORING
    st.session_state["monitoring_interval"] = random.randint(30, 60)
    save_state({"state": STATE_MONITORING})


with st.sidebar:
    st.header("📁 Ảnh Đăng Ký")
    reg_file = st.file_uploader("Tải ảnh thẻ lên", type=["jpg", "png", "jpeg"])

    if reg_file:
        st.image(reg_file, caption="Ảnh Đăng Ký", width=200)

        if st.button("Xác nhận ảnh đăng ký"):
            try:
                img_reg = Image.open(reg_file).convert("RGB")
                face_crop = engine.detect_and_crop_face(img_reg)
                if face_crop is None:
                    st.error("❌ Không phát hiện khuôn mặt trong ảnh đăng ký!")
                else:
                    emb = engine.get_embedding(face_crop)
                    st.session_state["registered_embedding"] = emb
                    reset_to_monitoring()
                    st.success("✅ Đã tải và mã hóa khuôn mặt đăng ký!")
            except Exception as e:
                st.error(f"Lỗi xử lý ảnh đăng ký: {e}")

    if st.button("🔓 Mở khóa hệ thống"):
        reset_to_monitoring()
        st.success("Đã mở khóa!")
        st.rerun()

    st.divider()
    st.markdown("""
    ### 💡 Quy trình:
    1. Tải ảnh thẻ lên
    2. Bấm 'Xác nhận'  
    3. Bật camera
    4. Hệ thống tự động giám sát
    
    ### 🎯 Trạng thái:
    - **MONITORING**: Bình thường
    - **WARNING**: Cảnh báo (kiểm tra lại)
    - **LOCKDOWN**: Gian lận (khóa)
    """)


class FaceVerificationProcessor(VideoProcessorBase):
    def __init__(self, registered_embedding, engine, debug_mode=False):
        self.registered_embedding = registered_embedding
        self.engine = engine
        self.debug_mode = debug_mode
        self.last_process_time = 0
        self.results = {}
        self.frame_count = 0
        self.voting_buffer = []
        self.state = STATE_MONITORING
        self.check_interval = 5 if debug_mode else random.randint(30, 60)
        self.in_warning_mode = False
        self.warning_start_time = None
        self.warning_timeout = 30
        self.lockdown_triggered = False

        saved_state = load_state()
        self.state = saved_state.get("state", STATE_MONITORING)
        if self.state == STATE_WARNING:
            self.in_warning_mode = True

    def recv(self, frame):
        self.frame_count += 1
        img = frame.to_ndarray(format="rgb24")
        current_time = time.time()

        face_crop = None
        bbox = None

        try:
            bbox = self.engine.detect_and_crop_face(img, return_bbox=True)
            if bbox is not None:
                face_crop = self.engine.detect_and_crop_face(img)
        except Exception as e:
            pass

        if self.state == STATE_LOCKDOWN:
            pass
        elif face_crop is not None:
            reg_emb = self.registered_embedding
            if reg_emb is not None:
                do_check = False

                if self.state == STATE_MONITORING:
                    if current_time - self.last_process_time >= self.check_interval:
                        do_check = True
                        if self.debug_mode:
                            self.check_interval = 5
                        else:
                            self.check_interval = random.randint(30, 60)
                        print(
                            f"[DEBUG] MONITORING: Will check now. Interval: {self.check_interval}s"
                        )
                elif self.state == STATE_WARNING:
                    if self.warning_start_time is None:
                        self.warning_start_time = current_time

                    if current_time - self.warning_start_time > self.warning_timeout:
                        self.state = STATE_MONITORING
                        self.in_warning_mode = False
                        self.warning_start_time = None
                        self.check_interval = (
                            5 if self.debug_mode else random.randint(30, 60)
                        )
                        self.voting_buffer = []
                        save_state({"state": STATE_MONITORING})
                        print(f"[DEBUG] WARNING timeout: Reset to MONITORING")
                    else:
                        do_check = True
                        print(
                            f"[DEBUG] WARNING: Checking frame {len(self.voting_buffer) + 1}/5"
                        )

                if do_check:
                    print(f"[DEBUG] Doing verification check...")
                    try:
                        
                        live_emb = self.engine.get_embedding(face_crop)
                        result = self.engine.compare_embeddings(reg_emb, live_emb)
                        is_same = result["is_same"]
                        face_found = True

                        print(
                            f"[DEBUG] Dist: {result['distance']:.4f}, Threshold: {result['threshold']}, is_same: {is_same}"
                        )

                        self.results = {
                            "dist": result['distance'],
                            "is_same": is_same,
                            "face_found": face_found,
                            "time": time.strftime("%H:%M:%S"),
                            "datetime": datetime.now().isoformat(),
                        }

                        log_entry = {
                            "time": self.results["time"],
                            "datetime": self.results["datetime"],
                            "dist": round(result['distance'], 4),
                            "is_same": is_same,
                            "state": self.state,
                        }

                        if self.state == STATE_MONITORING:
                            if not is_same:
                                img_filename = capture_image(img, "warning")
                                log_entry["image"] = img_filename
                                log_entry["note"] = (
                                    "Phát hiện không khớp - Chuyển sang WARNING"
                                )

                                self.state = STATE_WARNING
                                self.in_warning_mode = True
                                self.voting_buffer = []
                                self.warning_start_time = current_time
                                save_state({"state": STATE_WARNING})
                        elif self.state == STATE_WARNING:
                            self.voting_buffer.append(is_same)

                            if len(self.voting_buffer) >= 5:
                                false_count = sum(
                                    1 for v in self.voting_buffer if not v
                                )
                                true_count = sum(1 for v in self.voting_buffer if v)

                                print(
                                    f"[DEBUG] Voting result: {false_count} False, {true_count} True"
                                )

                                if false_count >= 3:
                                    img_filename = capture_image(img, "lockdown")
                                    log_entry["image"] = img_filename
                                    log_entry["note"] = "Gian lận - Reset về MONITORING"

                                    self.warning_start_time = current_time
                                    self.voting_buffer = []
                                    print(
                                        f"[DEBUG] LOCKDOWN detected (>=3 False) but will reset for continued monitoring"
                                    )
                                elif true_count >= 3:
                                    log_entry["note"] = (
                                        "Xác nhận đúng - Quay về MONITORING"
                                    )

                                    self.state = STATE_MONITORING
                                    self.in_warning_mode = False
                                    self.warning_start_time = None
                                    self.check_interval = (
                                        5 if self.debug_mode else random.randint(30, 60)
                                    )
                                    save_state({"state": STATE_MONITORING})
                                    print(
                                        f"[DEBUG] Voting passed (>=3 True) - Back to MONITORING"
                                    )

                                self.voting_buffer = []

                        save_log(log_entry)
                        save_result(self.results)
                        self.last_process_time = current_time
                    except Exception as e:
                        print(f"Embedding error: {e}")

        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        state_colors = {
            STATE_MONITORING: (0, 255, 0),
            STATE_WARNING: (0, 165, 255),
            STATE_LOCKDOWN: (0, 0, 255),
        }

        if bbox is not None:
            x, y, w, h = bbox
            color = state_colors.get(self.state, (0, 255, 0))
            cv2.rectangle(img_bgr, (x, y), (x + w, y + h), color, 3)

        if self.state == STATE_WARNING:
            cv2.putText(
                img_bgr,
                "CANH BAO: Vui long nhin thang vao camera!",
                (50, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 165, 255),
                2,
            )

            if self.warning_start_time:
                elapsed = int(current_time - self.warning_start_time)
                remaining = max(0, self.warning_timeout - elapsed)
                cv2.putText(
                    img_bgr,
                    f"Tu dong reset sau: {remaining}s",
                    (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 165, 255),
                    2,
                )

        elif self.state == STATE_LOCKDOWN:
            cv2.putText(
                img_bgr,
                "⚠️ GIAN LAN - HE THONG BI KHOA!",
                (50, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
            cv2.putText(
                img_bgr,
                "Nhan 'Mo khoa' trong sidebar de reset",
                (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        state_labels = {
            STATE_MONITORING: "MONITORING",
            STATE_WARNING: "WARNING",
            STATE_LOCKDOWN: "LOCKDOWN",
        }
        cv2.putText(
            img_bgr,
            f"State: {state_labels.get(self.state, 'UNKNOWN')}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            state_colors.get(self.state, (255, 255, 255)),
            2,
        )

        if self.results.get("dist") is not None:
            cv2.putText(
                img_bgr,
                f"Dist: {self.results.get('dist', 0):.3f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
            )

        return av.VideoFrame.from_ndarray(img_bgr, format="bgr24")


col1, col2 = st.columns([2, 1])

with col1:
    st.header("📹 Camera Giám Thị")

    if st.session_state["registered_embedding"] is None:
        st.warning("⚠️ Vui lòng tải và xác nhận ảnh đăng ký trước.")
        st.info("⏳ Đang chờ đăng ký ảnh...")
    else:
        reg_emb = st.session_state.get("registered_embedding")

        debug_mode = True

        ctx = webrtc_streamer(
            key="exam-proctoring",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: (
                FaceVerificationProcessor(reg_emb, engine, debug_mode)
                if reg_emb is not None
                else None
            ),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

        if ctx is not None and ctx.state.playing:
            time.sleep(2)
            st.rerun()

with col2:
    st.header("📊 Trạng Thái Hệ Thống")

    current_state = load_state().get("state", STATE_MONITORING)

    if current_state == STATE_MONITORING:
        st.success("🟢 MONITORING - Bình thường")
        st.info("Hệ thống đang giám sát ngầm")
        interval = st.session_state.get("monitoring_interval", 30)
        st.write(f"⏱️ Lần kiểm tra tiếp theo: ~{interval}s")
    elif current_state == STATE_WARNING:
        st.warning("🟠 WARNING - Cảnh báo")
        st.warning("Vui lòng nhìn thẳng vào camera!")
        st.write("Hệ thống đang kiểm tra lại (5 frames)...")
        st.write("⏱️ Tự động reset sau 30s nếu không có kết quả")
    elif current_state == STATE_LOCKDOWN:
        st.error("🔴 LOCKDOWN - Gian lận!")
        st.error("⚠️ HỆ THỐNG BỊ KHÓA!")
        st.write("Nhấn 'Mở khóa' trong sidebar để reset")

    st.divider()
    st.header("📋 Lịch Sử")

    logs = load_logs(10)

    if logs:
        st.write(f"**Tổng số lần kiểm tra:** {len(logs)}")

        for log in reversed(logs):
            with st.expander(
                f"🕐 {log.get('time', '--:--:--')} - {log.get('state', 'UNKNOWN')}"
            ):
                col_info1, col_info2 = st.columns(2)
                with col_info1:
                    st.write(f"**Thời gian:** {log.get('time', '--:--:--')}")
                    st.write(f"**Khoảng cách:** {log.get('dist', 0):.4f}")
                with col_info2:
                    status = "✅ Đúng" if log.get("is_same") else "❌ Sai"
                    st.write(f"**Kết quả:** {status}")
                    st.write(f"**Ghi chú:** {log.get('note', 'Không có')}")

                if log.get("image"):
                    img_path = os.path.join(LOG_DIR, log["image"])
                    if os.path.exists(img_path):
                        st.image(img_path, caption="Ảnh lúc phát hiện", width=150)
    else:
        st.info("Chưa có dữ liệu kiểm tra")

    st.divider()

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("📥 Tải log"):
            if os.path.exists(LOG_FILE):
                with open(LOG_FILE, "rb") as f:
                    st.download_button(
                        label="Tải file log",
                        data=f,
                        file_name="verification_log.json",
                        mime="application/json",
                    )
            else:
                st.warning("Chưa có log để tải")

    with col_btn2:
        if st.button("🗑️ Xóa log"):
            if os.path.exists(LOG_FILE):
                os.remove(LOG_FILE)
            for f in os.listdir(LOG_DIR):
                if f.endswith(".jpg"):
                    os.remove(os.path.join(LOG_DIR, f))
            st.success("Đã xóa log!")
            st.rerun()
