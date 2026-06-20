# ==============================
# ✅ IMPORTS
# ==============================
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os, random

# ==============================
# ✅ PATHS
# ==============================
base_dir = r"D:\Akshata\BE_Project\Augmented_Dataset_Split"
test_dir = os.path.join(base_dir, "test")

# ==============================
# ✅ LOAD TRAINED MODEL
# ==============================
model = tf.keras.models.load_model("skin_cancer_mobilenetv2_model.h5")
print("✅ Model Loaded Successfully!")

# ==============================
# ✅ TEST DATA GENERATOR
# ==============================
test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0/255)

test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

# ==============================
# ✅ MODEL PREDICTIONS
# ==============================
print("\n🔹 Making Predictions on Test Data...")
y_pred = model.predict(test_data)
y_pred_classes = np.where(y_pred > 0.5, 1, 0)
y_true = test_data.classes
print("✅ Predictions Completed!")

# ==============================
# ✅ CONFUSION MATRIX
# ==============================
cm = confusion_matrix(y_true, y_pred_classes)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.show()
print("✅ Confusion Matrix Displayed!")

# ==============================
# ✅ CLASSIFICATION REPORT
# ==============================
print("\n📊 Classification Report:\n")
print(classification_report(
    y_true,
    y_pred_classes,
    target_names=list(test_data.class_indices.keys())
))
print("✅ Classification Report Displayed!")

# ==============================
# ✅ RANDOM IMAGE TESTING (Visual Check)
# ==============================
print("\n🎯 Random Image Testing Results:\n")
class_labels = list(test_data.class_indices.keys())

for i in range(5):
    img_path = test_data.filepaths[random.randint(0, len(test_data.filepaths)-1)]
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(224,224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)/255.0
    pred = model.predict(np.expand_dims(img_array, axis=0))[0][0]
    label = "Malignant" if pred > 0.5 else "Benign"

    plt.imshow(img)
    plt.title(f"Predicted: {label} ({pred:.2f})")
    plt.axis("off")
    plt.show()

print("✅ Random Image Testing Completed!")
