from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

# ==========================
# 🔹 PATHS
# ==========================
base_dir = r"D:\Akshata\BE_Project\Augmented_Dataset_Split"
test_dir = os.path.join(base_dir, "test")

# ==========================
# 🔹 LOAD TEST DATA
# ==========================
test_datagen = ImageDataGenerator(rescale=1.0/255)
test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

# ==========================
# 🔹 LOAD TRAINED MODEL
# ==========================
model = load_model("skin_cancer_mobilenetv2_model.h5")

# ==========================
# 🔹 PREDICT & EVALUATE
# ==========================
y_pred = model.predict(test_data)
y_pred_classes = np.where(y_pred > 0.5, 1, 0)
y_true = test_data.classes

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.show()

# Classification Report
print("\n📊 Classification Report:\n")
print(classification_report(y_true, y_pred_classes, target_names=['Benign', 'Malignant']))
