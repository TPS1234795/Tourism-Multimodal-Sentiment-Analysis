
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

# -------------------------------
# 1. Project paths
# -------------------------------

ROOT = Path(__file__).resolve().parents[2]

PHOTO_FILE = ROOT / "dataset" / "processed" / "tourism_photos.csv"

OUTPUT_DIR = ROOT / "dataset" / "processed" / "image_features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_FILE = OUTPUT_DIR / "resnet50_features.npz"
METADATA_FILE = OUTPUT_DIR / "resnet50_feature_metadata.csv"

# -------------------------------
# 2. Device configuration
# -------------------------------

device = torch.device("cpu")

torch.set_num_threads(4)

print("Using device:", device)

# -------------------------------
# 3. Image transformations
# -------------------------------

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------------------------
# 4. Custom dataset
# -------------------------------

class TourismImageDataset(Dataset):

    def __init__(self, dataframe):
        self.dataframe = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = Path(row["image_path"])

        try:
            image = Image.open(image_path).convert("RGB")
            image = transform(image)

        except (OSError, UnidentifiedImageError):
            return None

        return image, index


def collate_fn(batch):

    batch = [item for item in batch if item is not None]

    if not batch:
        return None

    images = torch.stack([item[0] for item in batch])
    indices = [item[1] for item in batch]

    return images, indices


# -------------------------------
# 5. Load available image records
# -------------------------------

print("\nLoading tourism photo records...")

photos = pd.read_csv(PHOTO_FILE)

photos = photos[
    photos["image_exists"].astype(str).str.lower() == "true"
].copy()

photos = photos.dropna(
    subset=["photo_id", "business_id", "image_path"]
)

photos = photos[
    photos["image_path"].apply(
        lambda path: Path(path).is_file()
    )
].reset_index(drop=True)

print("Images available:", len(photos))

if photos.empty:
    raise RuntimeError("No available images found.")

# -------------------------------
# 6. Load pretrained ResNet50
# -------------------------------

print("\nLoading pretrained ResNet50...")

weights = models.ResNet50_Weights.DEFAULT

model = models.resnet50(weights=weights)

# Remove final classification layer
model.fc = nn.Identity()

model = model.to(device)
model.eval()

print("ResNet50 loaded successfully.")

# -------------------------------
# 7. Prepare DataLoader
# -------------------------------

dataset = TourismImageDataset(photos)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn
)

# -------------------------------
# 8. Extract features
# -------------------------------

all_features = np.zeros(
    (len(photos), 2048),
    dtype=np.float32
)

successful_indices = []

print("\nStarting feature extraction...")

with torch.inference_mode():

    for batch_number, batch in enumerate(loader, start=1):

        if batch is None:
            continue

        images, indices = batch

        images = images.to(device)

        features = model(images)

        features = features.cpu().numpy()

        all_features[indices] = features

        successful_indices.extend(indices)

        print(
            f"Processed batch {batch_number} | "
            f"Images: {len(successful_indices)}/{len(photos)}"
        )

# -------------------------------
# 9. Save successful features
# -------------------------------

successful_indices = sorted(successful_indices)

final_features = all_features[successful_indices]

final_metadata = photos.iloc[
    successful_indices
].reset_index(drop=True)

np.savez_compressed(
    FEATURE_FILE,
    features=final_features
)

final_metadata.to_csv(
    METADATA_FILE,
    index=False
)

# -------------------------------
# 10. Final summary
# -------------------------------

print("\n========== EXTRACTION RESULTS ==========")

print("Total available images:", len(photos))
print("Successfully processed:", len(final_features))
print("Feature dimensions:", final_features.shape)

print("\nSaved feature file:", FEATURE_FILE)
print("Saved metadata file:", METADATA_FILE)

print("\nResNet50 feature extraction completed!")
