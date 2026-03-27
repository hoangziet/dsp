import streamlit as st
import torch
from PIL import Image
import os
from pathlib import Path

from model_v1_260304 import FaceInference
# from model_v2_260327 import FaceInference

checkpoint_path = "./model_v1_260304/checkpoints/best.pt"

engine = FaceInference(checkpoint_path)
st.success("✅ Model đã sẵn sàng!")

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Ảnh Đăng Ký (Hồ Sơ)")
    st.write("Ảnh chuẩn dùng để đối chiếu (Ví dụ: ảnh thẻ, ảnh CMND).")
    
    # Chọn nguồn: Upload hoặc chọn từ folder có sẵn
    source_reg = st.radio("Nguồn ảnh đăng ký:", ("Tải lên", "Thư mục demo"), key="reg_src", horizontal=True)
    
    img_registered = None
    path_reg_str = None # Dùng để hiển thị debug nếu cần
    
    if source_reg == "Tải lên":
        file_reg = st.file_uploader("Tải ảnh đăng ký lên", type=['jpg', 'png', 'jpeg'], key="up_reg")
        if file_reg:
            img_registered = Image.open(file_reg).convert("RGB")
    else:
        # Giả lập database: Liệt kê file trong folder database (nếu có)
        db_folder = Path("database")
        if db_folder.exists():
            files = [f for f in os.listdir(db_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if files:
                selected = st.selectbox("Chọn ảnh mẫu", files)
                path_reg_str = db_folder / selected
                img_registered = Image.open(path_reg_str).convert("RGB")
            else:
                st.warning("Folder 'database' trống.")
        else:
            st.warning("Chưa có folder 'database'.")

    if img_registered:
        st.image(img_registered, caption="Ảnh Đăng Ký", width=250)

with col2:
    st.subheader("2. Ảnh Thực Tế (Webcam)")
    st.write("Ảnh chụp tại thời điểm hiện tại.")
    
    enable_cam = st.checkbox("Bật Camera")
    img_capture = None
    
    if enable_cam:
        # Streamlit camera input
        pic = st.camera_input("Chụp ảnh khuôn mặt")
        if pic:
            img_capture = Image.open(pic).convert("RGB")
    else:
        file_cap = st.file_uploader("Hoặc tải ảnh test lên", type=['jpg', 'png', 'jpeg'], key="up_cap")
        if file_cap:
            img_capture = Image.open(file_cap).convert("RGB")

    if img_capture:
        st.image(img_capture, caption="Ảnh Thực Tế", width=250)

# --- XỬ LÝ LOGIC ---

st.divider()

if st.button("🔍 Xác Minh Danh Tính", type="primary"):
    if img_registered is None or img_capture is None:
        st.warning("⚠️ Vui lòng cung cấp đủ 2 ảnh (Ảnh đăng ký và Ảnh thực tế).")
    else:
        with st.spinner("⏳ Đang xử lý..."):
            try:
                # GỌI HÀM COMPARE TỪ INFERENCE.PY CỦA BẠN
                # Hàm compare của bạn hỗ trợ truyền vào PIL Image object nhờ đoạn code:
                # `else: img = image_path` trong hàm get_embedding
                result = engine.compare(img_registered, img_capture)
                
                # Lấy kết quả
                distance = result['distance']
                similarity = result['similarity']
                is_same = result['is_same']
                threshold = result['threshold']
                
                # HIỂN THỊ KẾT QUẢ
                res_col1, res_col2, res_col3 = st.columns(3)
                
                with res_col1:
                    st.metric("Khoảng cách (L2)", f"{distance:.4f}")
                    st.caption(f"Ngưỡng hiện tại: {threshold}")
                
                with res_col2:
                    st.metric("Độ tương đồng (Cosine)", f"{similarity:.4f}")
                
                with res_col3:
                    if is_same:
                        st.success("✅ KẾT LUẬN: CÙNG MỘT NGƯỜI")
                        st.balloons()
                    else:
                        st.error("❌ KẾT LUẬN: KHÁC NGƯỜI")
                
            except Exception as e:
                st.error(f"Đã xảy ra lỗi trong quá trình xử lý: {e}")
                st.error("Hãy kiểm tra lại input hoặc cấu hình model.")