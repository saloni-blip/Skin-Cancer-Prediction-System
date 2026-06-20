import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img, save_img

# Paths
input_base = r"D:\Akshata\BE_Project\skin cancer dataset\train_cancer"
output_base = r"D:\Akshata\BE_Project\skin cancer dataset_augmented"

# Augmentation setup
datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# किती images हव्यात
target_per_class = 10000  

# Process each class folder
for cls in ["benign", "malignant"]:
    input_dir = os.path.join(input_base, cls)
    output_dir = os.path.join(output_base, cls)
    os.makedirs(output_dir, exist_ok=True)

    original_images = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"[{cls}] original images = {len(original_images)}, target per class = {target_per_class}")

    n_to_generate = target_per_class - len(original_images)
    augment_per_image = n_to_generate // len(original_images) + 1

    img_count = 0
    for img_name in original_images:
        img_path = os.path.join(input_dir, img_name)
        img = load_img(img_path)
        x = img_to_array(img)
        x = np.expand_dims(x, axis=0)

        i = 0
        for batch in datagen.flow(x, batch_size=1,
                                  save_to_dir=output_dir,
                                  save_prefix="aug",
                                  save_format="jpg"):
            i += 1
            img_count += 1
            if i >= augment_per_image or img_count >= n_to_generate:
                break

        # Save original image as well
        save_img(os.path.join(output_dir, img_name), x[0])

    print(f"  -> finished {cls}, total images generated = {len(os.listdir(output_dir))}")

# ✅ Verify section: count images per class
print("\n=== Verification ===")
for cls in ["benign", "malignant"]:
    folder = os.path.join(output_base, cls)
    count = len([f for f in os.listdir(folder) if f.lower().endswith(('.jpg','.png','.jpeg'))])
    print(f"{cls}: {count} images")
   