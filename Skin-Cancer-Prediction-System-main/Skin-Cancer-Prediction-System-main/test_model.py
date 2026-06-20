import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# ==========================
# Paths
# ==========================
model_path = r"D:\Akshata\BE_Project\final_skin_cancer_model_10epochs.h5"
test_dir = r"D:\Akshata\BE_Project\skin cancer dataset_test"

# ==========================
# Load Model
# ==========================
model = tf.keras.models.load_model(model_path)
print("✅ Model loaded successfully!")

# ==========================
# Data Generator for Test Data
# ==========================
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# ==========================
# Evaluate Model
# ==========================
loss, acc = model.evaluate(test_generator)
print(f"\n✅ Test Accuracy: {acc * 100:.2f}%")

# ==========================
# Predictions
# ==========================
predictions = model.predict(test_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = test_generator.classes
class_labels = list(test_generator.class_indices.keys())

# ==========================
# Confusion Matrix
# ==========================
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels, yticklabels=class_labels)
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# ==========================
# Classification Report
# ==========================
print("\n📊 Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_labels))
