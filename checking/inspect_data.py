
from pathlib import Path
from collections import Counter
from PIL import Image
import matplotlib.pyplot as plt

root = Path(__file__).parent.parent

image_dir = root / "oxford_pet_data" / "oxford-iiit-pet" / "images"
annotation_dir = root / "oxford_pet_data" / "oxford-iiit-pet" / "annotations"


# 1. Read annotation files

def inspect_data(data_dir):
    row = []

    with open(data_dir, 'r') as f:
        for line in f:

            line = line.strip()

            if line.startswith("#") or not line:
                continue

            name, class_id, species, breed_id = line.split()

            row.append((name, int(class_id)-1))

    return row


def main():
    trainval = annotation_dir / "trainval.txt"
    test = annotation_dir / "test.txt"

    trainval = inspect_data(trainval)
    test = inspect_data(test)


    # 2. Count training and test samples

    print(f"Number of training and validation samples: {len(trainval)}")
    print(f"Number of test samples: {len(test)}")


    # 3. Class distribution

    traincounter = Counter([class_id for _, class_id in trainval])
    testcounter = Counter([class_id for _, class_id in test])

    print(
        f"Min class id in trainval: {min(traincounter.keys())} "
        f"and max class id in trainval: {max(traincounter.keys())}"
    )

    print(
        f"Min class id in test: {min(testcounter.keys())} "
        f"and max class id in test: {max(testcounter.keys())}"
    )


    # 4. Inspect image dimensions and modes

    widths = []
    heights = []
    modes = Counter()

    notrgb = []
    for name, class_id in trainval + test:

        image_path = image_dir / f"{name}.jpg"

        with Image.open(image_path) as img:

            width, height = img.size

            widths.append(width)
            heights.append(height)

            modes[img.mode] += 1
            if img.mode != "RGB":
                notrgb.append(name)


    print("\nImage information:")
    print(f"Image modes: {dict(modes)}")

    print(f"Minimum width: {min(widths)}")
    print(f"Maximum width: {max(widths)}")
    print(f"Average width: {sum(widths)/len(widths):.2f}")

    print(f"Minimum height: {min(heights)}")
    print(f"Maximum height: {max(heights)}")
    print(f"Average height: {sum(heights)/len(heights):.2f}")

    print(f"Images not in RGB mode: {notrgb}, count = {len(notrgb)}")


    # 5. Plot image width and height distributions

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].hist(widths, bins=30)
    axes[0].set_title("Image Widths")
    axes[0].set_xlabel("Width")
    axes[0].set_ylabel("Number of Images")

    axes[1].hist(heights, bins=30)
    axes[1].set_title("Image Heights")
    axes[1].set_xlabel("Height")
    axes[1].set_ylabel("Number of Images")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
