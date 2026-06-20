import os
import shutil
import random

# 📁 तुझा मूळ dataset path
source_dir = r"D:\Akshata\BE_Project\skin cancer dataset_augmented"
# 📁 Split झालेला dataset इथे save होईल
base_dir = r"D:\Akshata\BE_Project\Augmented_Dataset_Split"

# train, val, test folders तयार कर
for folder in ['train', 'val', 'test']:
    os.makedirs(os.path.join(base_dir, folder, 'benign'), exist_ok=True)
    os.makedirs(os.path.join(base_dir, folder, 'malignant'), exist_ok=True)

# Split ratios
train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

# प्रत्येक class साठी विभाजन
for category in ['benign', 'malignant']:
    files = os.listdir(os.path.join(source_dir, category))
    random.shuffle(files)

    total = len(files)
    train_split = int(total * train_ratio)
    val_split = int(total * (train_ratio + val_ratio))

    train_files = files[:train_split]
    val_files = files[train_split:val_split]
    test_files = files[val_split:]

    for f in train_files:
        shutil.copy(os.path.join(source_dir, category, f),
                    os.path.join(base_dir, 'train', category, f))
    for f in val_files:
        shutil.copy(os.path.join(source_dir, category, f),
                    os.path.join(base_dir, 'val', category, f))
    for f in test_files:
        shutil.copy(os.path.join(source_dir, category, f),
                    os.path.join(base_dir, 'test', category, f))

print("\n✅ Dataset successfully split into train, val, and test folders!")
