import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# --------------------------
# Load Saved Model
# --------------------------
MODEL_PATH = "solar_microcrack_mobilenetv2.h5"
model = load_model(MODEL_PATH)

IMG_SIZE = 224
class_names = ["functional", "defective"]

# --------------------------
# Grad-CAM Function
# --------------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name="Conv_1"):
    # Model that gives us: conv layer output + final predictions
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_array)  # conv_output: (1,H,W,C), predictions: (1,num_classes)
        # Use the maximum predicted logit as the scalar loss
        loss = tf.reduce_max(predictions)

    # Gradients of loss w.r.t. last conv layer output
    grads = tape.gradient(loss, conv_output)

    # Global average pooling on height & width
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # shape: (C,)

    # Remove batch dimension and convert to numpy
    conv_output = conv_output[0].numpy()        # (H, W, C)
    pooled_grads = pooled_grads.numpy()         # (C,)

    # Weight each channel by its importance
    for i in range(pooled_grads.shape[0]):
        conv_output[:, :, i] *= pooled_grads[i]

    # Average over channels to obtain heatmap
    heatmap = np.mean(conv_output, axis=-1)

    # ReLU + normalize
    heatmap = np.maximum(heatmap, 0)
    heatmap /= (heatmap.max() + 1e-8)

    return heatmap



# --------------------------
# Image Preprocessing
# --------------------------
def preprocess_image(image):
    # Convert to grayscale since EL images are grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Resize and convert to 3-channel
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    img_3ch = np.stack([resized] * 3, axis=-1)

    # Normalize
    img_norm = img_3ch.astype("float32") / 255.0

    # Add batch dimension
    batch = np.expand_dims(img_norm, axis=0)
    return batch, img_3ch

# --------------------------
# Streamlit User Interface
# --------------------------
st.title("🔍 Solar Panel Micro-Crack Detection")
st.write("Upload an Electroluminescence (EL) image to classify it as **Functional** or **Defective**.")
st.write("This demo uses a **MobileNetV2 CNN model** and **Grad-CAM** for crack localization.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    # Read uploaded image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img_batch, img_vis = preprocess_image(img)

    # Predict
    preds = model.predict(img_batch)[0]
    pred_idx = np.argmax(preds)
    pred_class = class_names[pred_idx]
    confidence = preds[pred_idx]

    st.subheader(f"Prediction: **{pred_class.upper()}**")
    st.write(f"Confidence: `{confidence:.2f}`")

    # Grad-CAM Heatmap
    heatmap = make_gradcam_heatmap(img_batch, model)


    # Resize heatmap to match image
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img_vis.astype("uint8"), 0.6, heatmap_color, 0.4, 0)

    st.subheader("🔬 Grad-CAM Heatmap (Crack Localization)")
    st.image(overlay, caption="Heatmap Overlay", use_column_width=True)
