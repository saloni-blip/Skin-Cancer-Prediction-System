import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ======================
# 🔹 Page Config
# ======================
st.set_page_config(page_title="Skin Cancer Detection", page_icon="🩺", layout="centered")

st.title("🧬 Skin Cancer Detection")
st.write("Upload a **skin image** to check whether it is *Benign* or *Malignant*.")

# ======================
# 🔹 Load Model
# ======================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("skin_cancer_mobilenetv2_model.h5")

model = load_model()

# ======================
# 🔹 Upload Options
# ======================
option = st.radio("Choose Input Method", ["Upload Image", "Use Camera"])

uploaded_files = None

if option == "Upload Image":
    uploaded_files = st.file_uploader("📤 Upload Image(s)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
else:
    camera_image = st.camera_input("📷 Take a photo")
    if camera_image:
        uploaded_files = [camera_image]

# ======================
# 🔹 Prediction Function
# ======================
def predict_image(image):
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    benign_prob = (1 - prediction) * 100
    malignant_prob = prediction * 100

    if prediction < 0.5:
        label = "🟢 Benign (Non-Cancer)"
        confidence = benign_prob
    else:
        label = "🔴 Malignant (Cancer)"
        confidence = malignant_prob

    return label, confidence, benign_prob, malignant_prob

# ======================
# 🔹 Process Images
# ======================
if uploaded_files:
    for file in uploaded_files:
        image = Image.open(file).convert('RGB')

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        with col2:
            with st.spinner("🔍 Analyzing..."):
                label, confidence, benign_prob, malignant_prob = predict_image(image)

            st.subheader("Result")
            st.markdown(f"### {label}")
            st.progress(float(confidence) / 100)

            # Probability Breakdown
            st.write(f"🟢 Benign: {benign_prob:.2f}%")
            st.write(f"🔴 Malignant: {malignant_prob:.2f}%")

            # Bar Chart
            st.bar_chart({
                "Probability": [benign_prob, malignant_prob]
            })

            # Warning / Suggestion
            if "Malignant" in label:
                st.warning("⚠️ High risk detected. Please consult a doctor.")
            else:
                st.success("✅ Low risk. Still monitor regularly.")

            # Download Report
            report = f"""
            Skin Cancer Detection Report
            ----------------------------
            Result: {label}
            Confidence: {confidence:.2f}%

            Benign Probability: {benign_prob:.2f}%
            Malignant Probability: {malignant_prob:.2f}%
            """
            st.download_button("📄 Download Report", report)

# ======================
# 🔹 Sidebar
# ======================
st.sidebar.title("ℹ️ About")
st.sidebar.write("This app uses MobileNetV2 model for skin cancer detection.")
st.sidebar.write("Model Accuracy: 99% (approx)")

st.sidebar.warning("⚠️ This is not a medical diagnosis.")