import os
import pandas as pd
from PIL import Image
from collections import Counter
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split

# ===================== CONFIG =====================
csv_file = "data/train.csv"
data_dir = "data"
batch_size = 32
img_size = 50
rare_threshold = 500
val_ratio = 0.2

num_workers = min(8, os.cpu_count())
pin_memory = True

# ===================== READ CSV =====================
df = pd.read_csv(csv_file)
class_counts = Counter(df["ClassId"])
num_classes = len(class_counts)

# ===================== TRANSFORMS (OPTIMIZED) =====================
train_weak_transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])

train_strong_transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
])

# ===================== DATASET =====================
class TrafficSignDataset(Dataset):
    def __init__(self, df, data_dir, train=True):
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        label = int(row["ClassId"])
        img_path = os.path.join(self.data_dir, row["Path"])

        image = Image.open(img_path).convert("RGB")

        if self.train:
            if class_counts[label] < rare_threshold:
                image = train_strong_transform(image)
            else:
                image = train_weak_transform(image)
        else:
            image = val_transform(image)

        return image, label

# ===================== TRAIN / VAL SPLIT =====================
train_df, val_df = train_test_split(
    df,
    test_size=val_ratio,
    stratify=df["ClassId"],
    random_state=42
)

train_dataset = TrafficSignDataset(train_df, data_dir, train=True)
val_dataset   = TrafficSignDataset(val_df, data_dir, train=False)

# ===================== WEIGHTED SAMPLER =====================
train_class_counts = Counter(train_df["ClassId"])
class_weights = {c: 1.0 / n for c, n in train_class_counts.items()}

sample_weights = torch.DoubleTensor(
    train_df["ClassId"].map(class_weights).values
)

train_sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

# ===================== DATALOADERS =====================
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    sampler=train_sampler,
    num_workers=num_workers,
    pin_memory=pin_memory,
    persistent_workers=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=pin_memory,
    persistent_workers=True
)