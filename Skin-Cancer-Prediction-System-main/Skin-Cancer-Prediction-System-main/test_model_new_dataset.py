from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# ✅ 1. Load your trained model
model = tf.keras.models.load_model("skin_cancer_mobilenetv2_model.h5")

# ✅ 2. Define your test folder path
test_dir = r"D:\Akshata\BE_Project\skin cancer dataset_test"

# ✅ 3. Create test data generator
test_gen = ImageDataGenerator(rescale=1./255)

test_data = test_gen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

# ✅ 4. Make predictions
y_pred = model.predict(test_data)
y_pred_classes = np.where(y_pred > 0.5, 1, 0)
y_true = test_data.classes

# ✅ 5. Plot Confusion Matrix
cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - New Test Dataset")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.show()

# ✅ 6. Print Classification Report
print("\n📊 Classification Report:\n")
print(classification_report(y_true, y_pred_classes, target_names=['Benign', 'Malignant']))
