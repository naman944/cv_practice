from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


root = Path(__file__).parent.parent
image_dir = root / "oxford_pet_data" / "oxford-iiit-pet" / "images"
annotation_dir = root / "oxford_pet_data" / "oxford-iiit-pet" / "annotations"

trainval = annotation_dir / "trainval.txt"
test = annotation_dir / "test.txt"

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

row = inspect_data(trainval)
labels = [class_id for _, class_id in row]


train_data, val_data = train_test_split(row, test_size = 0.2, random_state = 42, stratify=labels)


print(f"Number of training samples: {len(train_data)}")
print(f"Number of validation samples: {len(val_data)}")
print(train_data[:5])

split_dir = root / "week_3" / "splits"
split_dir.mkdir(parents=True, exist_ok=True)

#  csv data

rows = []

for filename, label in train_data:
    rows.append((filename, label, "train"))

for filename, label in val_data:
    rows.append((filename, label, "val"))

test_data = inspect_data(test)

for filename, label in test_data:
    rows.append((filename, label, "test"))

df = pd.DataFrame(rows, columns=['filename', 'label', 'split'])


# check A : no filename overlap in split

train_files = set(df[df['split']=='train']['filename'])
val_files = set(df[df['split']=='val']['filename'])
test_files = set(df[df['split']=='test']['filename'])

assert train_files.isdisjoint(val_files), "Train and Val sets have overlapping filenames!"
assert train_files.isdisjoint(test_files), "Train and Test sets have overlapping filenames!"
assert val_files.isdisjoint(test_files), "Val and Test sets have overlapping filenames!"

# check B : val contain all 37 classes
val_label = set(df[df['split']=='val']['label'])
assert len(val_label)== 37

csv_path = split_dir / "split.csv"
df.to_csv(csv_path, index=False)
print(f"CSV saved at: {csv_path}")
print(df.head())
print(df["split"].value_counts())


