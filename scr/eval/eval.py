# eval.py
import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
import matplotlib.pyplot as plt
from multiprocessing import freeze_support
import numpy as np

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

# ===================== DATASET =====================
class TrafficSignDataset(Dataset):
    def __init__(self, df, data_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        label = int(row["ClassId"])
        img_path = os.path.join(self.data_dir, row["Path"])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

# ===================== MAIN =====================
def main():
    # ---------- CONFIG ----------
    csv_file = "data/test.csv"
    data_dir = "data"
    model_path = "./models/best_model.pth"
    output_dir = "output"
    batch_size = 32
    img_size = 50
    num_workers = min(8, os.cpu_count())
    pin_memory = torch.cuda.is_available()

    os.makedirs(output_dir, exist_ok=True)

    # ---------- TRANSFORM ----------
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    # ---------- DATA ----------
    df_test = pd.read_csv(csv_file)
    num_classes = df_test["ClassId"].nunique()

    test_loader = DataLoader(
        TrafficSignDataset(df_test, data_dir, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    # ---------- MODEL ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GTSRB_MODEL(3, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # ---------- EVAL ----------
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            all_preds.append(preds.cpu())
            all_labels.append(labels)

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    # ---------- METRICS ----------
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="macro")
    recall = recall_score(all_labels, all_preds, average="macro")
    f1 = f1_score(all_labels, all_preds, average="macro")

    print(f"Accuracy : {acc*100:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}\n")

    print("Classification Report:")
    print(classification_report(all_labels, all_preds))

    # ---------- CONFUSION MATRIX (WITH VALUES) ----------
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(9, 7))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.colorbar()

    # Ghi số vào từng ô
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, cm[i, j],
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8
            )

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
    plt.close()

    print(f"\nSaved confusion matrix to folder: {output_dir}/")

# ===================== ENTRY POINT =====================
if __name__ == "__main__":
    freeze_support()
    main()
