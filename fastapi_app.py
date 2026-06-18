# fastapi_app.py
import io
import os
import time
import torch
import torch.nn as nn
from dotenv import load_dotenv
from torchvision import transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Load biến môi trường từ .env (không bắt buộc phải tồn tại)
load_dotenv()

# ===================== CLASS NAMES =====================
classes = {
    0: 'Giới hạn tốc độ (20km/h)',
    1: 'Giới hạn tốc độ (30km/h)',
    2: 'Giới hạn tốc độ (50km/h)',
    3: 'Giới hạn tốc độ (60km/h)',
    4: 'Giới hạn tốc độ (70km/h)',
    5: 'Giới hạn tốc độ (80km/h)',
    6: 'Hết giới hạn tốc độ (80km/h)',
    7: 'Giới hạn tốc độ (100km/h)',
    8: 'Giới hạn tốc độ (120km/h)',
    9: 'Cấm vượt',
    10: 'Cấm vượt đối với xe trên 3.5 tấn',
    11: 'Được quyền đi trước tại ngã tư',
    12: 'Đường ưu tiên',
    13: 'Nhường đường',
    14: 'Dừng lại',
    15: 'Cấm xe cộ',
    16: 'Cấm xe trên 3.5 tấn',
    17: 'Cấm vào',
    18: 'Cảnh báo chung',
    19: 'Đoạn đường cong nguy hiểm bên trái',
    20: 'Đoạn đường cong nguy hiểm bên phải',
    21: 'Đoạn đường cong đôi',
    22: 'Đoạn đường gập ghềnh',
    23: 'Đoạn đường trơn trượt',
    24: 'Đoạn đường hẹp bên phải',
    25: 'Công trình thi công',
    26: 'Đèn tín hiệu giao thông',
    27: 'Người đi bộ',
    28: 'Trẻ em băng qua đường',
    29: 'Xe đạp băng qua đường',
    30: 'Cảnh báo băng tuyết',
    31: 'Động vật hoang dã băng qua đường',
    32: 'Hết giới hạn tốc độ và cấm vượt',
    33: 'Rẽ phải phía trước',
    34: 'Rẽ trái phía trước',
    35: 'Chỉ đi thẳng',
    36: 'Đi thẳng hoặc rẽ phải',
    37: 'Đi thẳng hoặc rẽ trái',
    38: 'Giữ bên phải',
    39: 'Giữ bên trái',
    40: 'Bắt buộc đi vòng xuyến',
    41: 'Hết cấm vượt',
    42: 'Hết cấm vượt đối với xe trên 3.5 tấn'
}

# ===================== MODEL CLASS =====================
class GTSRB_MODEL(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(GTSRB_MODEL, self).__init__()
        self.flatten = nn.Flatten()
        self.dropout2 = nn.Dropout(0.2)
        self.dropout3 = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(2)

        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.batchnorm1 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.batchnorm2 = nn.BatchNorm2d(256)

        self.conv5 = nn.Conv2d(256, 512, 3)
        self.conv6 = nn.Conv2d(512, 1024, 3)
        self.batchnorm3 = nn.BatchNorm2d(1024)

        self.l1 = nn.Linear(1024 * 4 * 4, 512)
        self.l2 = nn.Linear(512, 128)
        self.batchnorm4 = nn.LayerNorm(128)
        self.l3 = nn.Linear(128, output_dim)

    def forward(self, x):
        x = self.maxpool(self.relu(self.batchnorm1(self.conv2(self.conv1(x)))))
        x = self.maxpool(self.relu(self.batchnorm2(self.conv4(self.conv3(x)))))
        x = self.maxpool(self.relu(self.batchnorm3(self.conv6(self.conv5(x)))))
        x = self.flatten(x)
        x = self.dropout3(self.l1(x))
        x = self.dropout2(self.batchnorm4(self.l2(x)))
        return self.l3(x)

# ===================== CONFIG =====================
IMG_SIZE = int(os.getenv("IMG_SIZE", "50"))
NUM_CLASSES = int(os.getenv("NUM_CLASSES", "43"))
MODEL_PATH = os.getenv("MODEL_PATH", "models/best_model.pth")
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===================== LOAD MODEL =====================
model = GTSRB_MODEL(3, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# ===================== TRANSFORM =====================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

# ===================== FASTAPI APP =====================
app = FastAPI(
    title="Traffic Sign Recognition API",
    description="API nhận diện biển báo giao thông (GTSRB) sử dụng PyTorch + FastAPI",
    version="1.0.0"
)

# Cho phép Streamlit gọi từ domain khác
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ===================== SCHEMAS =====================
class PredictionResponse(BaseModel):
    class_id: int
    sign_name: str
    confidence: float
    inference_time_ms: float


class HealthResponse(BaseModel):
    status: str
    device: str
    model_loaded: bool
    num_classes: int


# ===================== ROUTES =====================
@app.get("/", response_model=HealthResponse)
def root():
    return {
        "status": "ok",
        "device": str(device),
        "model_loaded": True,
        "num_classes": NUM_CLASSES
    }


@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status": "ok",
        "device": str(device),
        "model_loaded": True,
        "num_classes": NUM_CLASSES
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(image: UploadFile = File(...)):
    # Kiểm tra định dạng file
    if image.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng không hỗ trợ: {image.content_type}. Hãy dùng JPEG/PNG."
        )

    try:
        contents = await image.read()
        pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Không đọc được ảnh: {e}")

    image_tensor = transform(pil_image).unsqueeze(0).to(device)

    start_time = time.time()
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred_class = torch.max(probs, dim=1)
    inference_time = round((time.time() - start_time) * 1000, 2)

    class_id = int(pred_class.item())
    sign_name = classes.get(class_id, "Không xác định")

    return {
        "class_id": class_id,
        "sign_name": sign_name,
        "confidence": round(confidence.item() * 100, 2),
        "inference_time_ms": inference_time
    }


# ===================== RUN =====================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("fastapi_app:app", host=API_HOST, port=API_PORT, reload=True)
