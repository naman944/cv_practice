from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transforms():
    return A.Compose([
        A.RandomResizedCrop(size=(224, 224), scale=(0.6, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms():
    return A.Compose([
        A.SmallestMaxSize(max_size=232),
        A.CenterCrop(height=224, width=224),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

class PetDataset(Dataset):
    def __init__(self, csv_path, img_dir, split, transform=None):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        filename = str(row["filename"])
        if not Path(filename).suffix:
            filename = f"{filename}.jpg"
        img_path = self.img_dir / filename
        img = Image.open(img_path).convert("RGB")
        img = np.array(img)  # (H, W, 3), uint8

        if self.transform is not None:
            img = self.transform(image=img)["image"]

        return img, int(row["label"])


def main():
    # Example usage of the PetDataset class
    dataset = PetDataset(
        csv_path="week_3/splits/split.csv",
        img_dir="oxford_pet_data/oxford-iiit-pet/images",
        split="train",
        transform=get_train_transforms(),
    )
    print(f"Number of samples in train split: {len(dataset)}")
    img, label = dataset[0]
    img = np.array(img)  # Convert tensor to numpy array for inspection
    print(f"Image shape: {img.shape}, Label: {label}")
    print(img.dtype)

if __name__ == "__main__":
    main()
