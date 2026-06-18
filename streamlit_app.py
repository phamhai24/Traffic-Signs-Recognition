# streamlit_app.py
import os
import requests
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

# Load biến môi trường từ .env (không bắt buộc phải tồn tại)
load_dotenv()

# ===================== CONFIG =====================
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
PREDICT_ENDPOINT = f"{API_URL}/predict"
HEALTH_ENDPOINT = f"{API_URL}/health"
ALLOWED_TYPES = ["png", "jpg", "jpeg"]

# ===================== PAGE =====================
st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="centered"
)

# ===================== CUSTOM CSS =====================
st.markdown(
    """
    <style>
    .main-title {
        text-align: center;
        color: #1f4e79;
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        text-align: center;
        color: #555;
        margin-bottom: 2rem;
    }
    .stButton>button {
        background-color: #27ae60;
        color: white;
        font-size: 1.1rem;
        font-weight: 600;
        padding: 0.5rem 2rem;
        border-radius: 8px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #219150;
    }
    .result-card {
        padding: 1.2rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #e3f2fd, #ffffff);
        border: 1px solid #bbdefb;
        margin-top: 1rem;
    }
    .metric-label {
        color: #555;
        font-size: 0.9rem;
    }
    .metric-value {
        color: #1f4e79;
        font-size: 1.3rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ===================== HEADER =====================
st.markdown('<p class="main-title">🚦 Traffic Sign Recognition</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Upload ảnh biển báo giao thông để nhận diện (GTSRB - 43 lớp)</p>',
    unsafe_allow_html=True
)


# ===================== HEALTH CHECK =====================
def check_api_health():
    try:
        r = requests.get(HEALTH_ENDPOINT, timeout=3)
        if r.status_code == 200:
            return r.json()
    except Exception:
        return None
    return None


health = check_api_health()
if health is None:
    st.error(
        "❌ Không kết nối được tới FastAPI backend.\n\n"
        f"Hãy chắc chắn backend đang chạy tại: `{API_URL}`\n\n"
        "Chạy lệnh: `uvicorn fastapi_app:app --reload --port 8000`"
    )
else:
    st.success(
        f"✅ Backend kết nối thành công · Device: `{health.get('device')}` · "
        f"Model: `{health.get('num_classes')} classes`"
    )

st.divider()

# ===================== UPLOAD =====================
col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("📤 Upload ảnh")
    uploaded = st.file_uploader(
        "Chọn ảnh biển báo (PNG/JPG/JPEG)",
        type=ALLOWED_TYPES,
        accept_multiple_files=False
    )

with col_right:
    st.subheader("🖼️ Preview")
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption=uploaded.name, use_container_width=True)
    else:
        st.info("Chưa có ảnh. Hãy upload một ảnh biển báo ở panel bên trái.")

# ===================== PREDICT =====================
st.divider()
predict_btn = st.button(
    "🔍 Dự đoán",
    disabled=(uploaded is None),
    use_container_width=True
)

if predict_btn and uploaded is not None:
    # Reset con trỏ file để đảm bảo gửi đúng dữ liệu
    uploaded.seek(0)
    files = {"image": (uploaded.name, uploaded.getvalue(), uploaded.type)}

    with st.spinner("Đang dự đoán..."):
        try:
            response = requests.post(PREDICT_ENDPOINT, files=files, timeout=30)
        except requests.exceptions.RequestException as e:
            st.error(f"Lỗi kết nối tới API: {e}")
            st.stop()

    if response.status_code != 200:
        st.error(f"API trả về lỗi {response.status_code}: {response.text}")
    else:
        result = response.json()
        class_id = result["class_id"]
        sign_name = result["sign_name"]
        confidence = result["confidence"]
        inference_time = result["inference_time_ms"]

        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.subheader("✅ Kết quả dự đoán")
        m1, m2, m3 = st.columns(3)
        m1.markdown(
            f'<p class="metric-label">Class ID</p><p class="metric-value">{class_id}</p>',
            unsafe_allow_html=True
        )
        m2.markdown(
            f'<p class="metric-label">Độ tin cậy</p><p class="metric-value">{confidence}%</p>',
            unsafe_allow_html=True
        )
        m3.markdown(
            f'<p class="metric-label">Thời gian</p><p class="metric-value">{inference_time} ms</p>',
            unsafe_allow_html=True
        )
        st.markdown("---")
        st.markdown("**🚸 Tên biển báo:**")
        st.markdown(f"### {sign_name}")
        st.progress(min(max(confidence / 100, 0.0), 1.0))
        st.markdown('</div>', unsafe_allow_html=True)


# ===================== FOOTER =====================
st.divider()
st.caption(
    "Backend: FastAPI · Frontend: Streamlit · Model: PyTorch CNN (GTSRB - 43 classes) · "
    "Image size: 50x50"
)
