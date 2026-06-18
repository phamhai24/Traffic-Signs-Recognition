# Germany-Traffic-Sign-Recognition

Nhận diện biển báo giao thông GTSRB (43 lớp) sử dụng **PyTorch CNN**, expose qua **FastAPI** backend và giao diện web bằng **Streamlit**.

## Cấu trúc dự án

```
.
├── fastapi_app.py        # Backend FastAPI - nhận ảnh và trả về dự đoán
├── streamlit_app.py      # Frontend Streamlit - UI upload & hiển thị kết quả
├── .env.example          # Mẫu biến môi trường (commit được)
├── .env                  # Biến môi trường local (git-ignored, copy từ .env.example)
├── models/
│   └── best_model.pth    # Trọng số model đã train
├── data/                 # Dataset (không commit)
├── notebook/             # Jupyter notebook training
├── scr/                  # Script phụ trợ
├── output/               # Kết quả training
├── static/               # Tài nguyên tĩnh
└── requirements.txt
```

## Cài đặt

```bash
# Tạo môi trường ảo
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux/macOS

# Cài đặt dependencies
pip install -r requirements.txt

# Tạo file .env từ mẫu
copy .env.example .env           # Windows
# cp .env.example .env           # Linux/macOS
```

Các biến trong `.env` (xem `.env.example`):

| Biến        | Mặc định                    | Mô tả                                       |
|-------------|-----------------------------|---------------------------------------------|
| MODEL_PATH  | `models/best_model.pth`     | Đường dẫn tới file trọng số model           |
| IMG_SIZE    | `50`                        | Kích thước ảnh input                        |
| NUM_CLASSES | `43`                        | Số lớp biển báo                             |
| API_HOST    | `0.0.0.0`                   | Host FastAPI                                |
| API_PORT    | `8000`                      | Port FastAPI                                |
| API_URL     | `http://127.0.0.1:8000`     | URL Streamlit dùng để gọi backend          |

Đảm bảo file model `models/best_model.pth` đã có sẵn (file `.pth` đã bị ignore trong git).

## Chạy ứng dụng

Cần mở **2 terminal**:

### Terminal 1 - Chạy FastAPI backend

```bash
uvicorn fastapi_app:app --reload --host 0.0.0.0 --port 8000
```

- API docs (Swagger UI): http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

### Terminal 2 - Chạy Streamlit frontend

```bash
streamlit run streamlit_app.py
```

- Giao diện web: http://localhost:8501

## API Endpoints

| Method | Endpoint   | Mô tả                                          |
|--------|------------|------------------------------------------------|
| GET    | `/`        | Health check + thông tin device/model           |
| GET    | `/health`  | Health check (tương tự `/`)                    |
| POST   | `/predict` | Upload ảnh (multipart) → trả về JSON dự đoán   |

### Ví dụ gọi API trực tiếp

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "accept: application/json" \
  -F "image=@path/to/traffic_sign.jpg"
```

Response:

```json
{
  "class_id": 1,
  "sign_name": "Giới hạn tốc độ (30km/h)",
  "confidence": 98.42,
  "inference_time_ms": 7.85
}
```

## Model

- **Input**: ảnh RGB 50x50
- **Output**: 43 lớp biển báo (GTSRB)
- **Device**: tự động chọn GPU nếu có, ngược lại CPU
