import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import OxfordIIITPet

from data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PetDataset,
    get_train_transforms,
    get_val_transforms,
)


def denormalize(tensor):
    """Undo ImageNet normalization and convert (C, H, W) tensor -> (H, W, C) numpy array in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor.cpu() * std + mean
    return img.clamp(0, 1).permute(1, 2, 0).numpy()


def print_batch_stats(images, name="Train"):
    print(f"\n--- {name} Batch Stats ---")
    print(f"Shape: {images.shape} | Dtype: {images.dtype}")
    for c, ch_name in enumerate(["R", "G", "B"]):
        ch = images[:, c, :, :]
        print(
            f"  {ch_name}: min={ch.min():.3f}, max={ch.max():.3f}, "
            f"mean={ch.mean():.3f}, std={ch.std():.3f}"
        )


def plot_grid(images, labels, breed_names, title, rows=4, cols=4):
    fig, axes = plt.subplots(rows, cols, figsize=(12, 12))
    for ax, img, label in zip(axes.flat, images, labels):
        ax.imshow(denormalize(img))
        ax.set_title(f"{breed_names[label.item()]} ({label.item()})", fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()


def main():
    breed_names = OxfordIIITPet(root="oxford_pet_data", download=False).classes

    # 1. Train Dataset & Loader (augmented, shuffled)
    train_ds = PetDataset(
        csv_path="week_3/splits/split.csv",
        img_dir="oxford_pet_data/oxford-iiit-pet/images",
        split="train",
        transform=get_train_transforms(),
    )
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    train_imgs, train_labels = next(iter(train_loader))

    # 2. Val Dataset & Loader (deterministic, not shuffled)
    val_ds = PetDataset(
        csv_path="week_3/splits/split.csv",
        img_dir="oxford_pet_data/oxford-iiit-pet/images",
        split="val",
        transform=get_val_transforms(),
    )
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    val_imgs, val_labels = next(iter(val_loader))

    # Print stats to compare against predictions
    print_batch_stats(train_imgs, name="Train")
    print_batch_stats(val_imgs, name="Val")

    # (a) 4x4 Train Grid
    plot_grid(
        train_imgs,
        train_labels,
        breed_names,
        title="Train Batch (4x4) — Augmented & Denormalized",
    )

    # (b) 1 Image Augmented 8 Ways
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    sample_idx = 0
    for i, ax in enumerate(axes.flat):
        aug_img, label = train_ds[sample_idx]
        ax.imshow(denormalize(aug_img))
        ax.set_title(f"Aug #{i + 1}", fontsize=9)
        ax.axis("off")
    fig.suptitle(
        f"Same Image Augmented 8 Ways — {breed_names[label]} ({label})",
        fontsize=14,
    )
    plt.tight_layout()
    plt.show()

    # (c) 4x4 Val Grid
    plot_grid(
        val_imgs,
        val_labels,
        breed_names,
        title="Val Batch (4x4) — Deterministic CenterCrop & Denormalized",
    )


if __name__ == "__main__":
    main()
