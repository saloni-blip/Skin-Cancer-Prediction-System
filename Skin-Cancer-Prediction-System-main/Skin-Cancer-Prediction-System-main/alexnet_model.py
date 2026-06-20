import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import os

# ======================
# 🔹 PATHS
# ======================
base_dir = r"D:\Akshata\BE_Project\Augmented_Dataset_Split"
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")
test_dir = os.path.join(base_dir, "test")

# ======================
# 🔹 DATA GENERATORS
# ======================
train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(227, 227),
    batch_size=32,
    class_mode='binary'
)

val_data = val_datagen.flow_from_directory(
    val_dir,
    target_size=(227, 227),
    batch_size=32,
    class_mode='binary'
)

test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(227, 227),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

# ======================
# 🔹 ALEXNET MODEL
# ======================
model = models.Sequential([
    layers.Conv2D(96, (11, 11), strides=4, activation='relu', input_shape=(227, 227, 3)),
    layers.MaxPooling2D(3, 2),
    layers.Conv2D(256, (5, 5), padding='same', activation='relu'),
    layers.MaxPooling2D(3, 2),
    layers.Conv2D(384, (3, 3), padding='same', activation='relu'),
    layers.Conv2D(384, (3, 3), padding='same', activation='relu'),
    layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D(3, 2),
    layers.Flatten(),
    layers.Dense(4096, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(4096, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

# ======================
# 🔹 COMPILE MODEL
# ======================
model.compile(optimizer=optimizers.Adam(learning_rate=0.0001),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# ======================
# 🔹 TRAIN MODEL
# ======================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# ======================
# 🔹 PLOT GRAPHS (4)
# ======================
plt.figure(figsize=(10, 8))

# 1️⃣ Training vs Validation Accuracy
plt.subplot(2, 2, 1)
plt.plot(history.history['accuracy'], 'b-', label='Training Accuracy')
plt.plot(history.history['val_accuracy'], 'r-', label='Validation Accuracy')
plt.title('Training vs Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# 2️⃣ Training vs Validation Loss
plt.subplot(2, 2, 2)
plt.plot(history.history['loss'], 'b-', label='Training Loss')
plt.plot(history.history['val_loss'], 'r-', label='Validation Loss')
plt.title('Training vs Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# 3️⃣ Training Accuracy vs Training Loss
plt.subplot(2, 2, 3)
plt.plot(history.history['accuracy'], history.history['loss'], 'm-o', label='Training Accuracy vs Training Loss')
plt.xlabel('Training Accuracy')
plt.ylabel('Training Loss')
plt.legend()

# 4️⃣ Validation Accuracy vs Training Loss
plt.subplot(2, 2, 4)
plt.plot(history.history['val_accuracy'], history.history['loss'], 'g-o', label='Validation Accuracy vs Training Loss')
plt.xlabel('Validation Accuracy')
plt.ylabel('Training Loss')
plt.legend()

plt.tight_layout()
plt.show()

# ======================
# 🔹 CONFUSION MATRIX
# ======================
y_pred = model.predict(test_data)
y_pred_classes = np.where(y_pred > 0.5, 1, 0)
y_true = test_data.classes

cm = confusion_matrix(y_true, y_pred_classes)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - AlexNet")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.show()
