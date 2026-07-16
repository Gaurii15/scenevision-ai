import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from PIL import UnidentifiedImageError

st.set_page_config(
    page_title="SceneVision AI",
    page_icon="🌍",
    layout="wide"
)

# Load the trained CNN model

MODEL_PATH = "../models/best_model.keras"

model = tf.keras.models.load_model(MODEL_PATH)


# Grad-CAM function


def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):

    with tf.GradientTape() as tape:

        x = img_array
        conv_outputs = None

        for layer in model.layers:

            x = layer(x)

            if layer.name == last_conv_layer_name:
                conv_outputs = x

        predictions = x

        if pred_index is None:
            pred_index = tf.argmax(predictions[0])

        class_channel = predictions[:, pred_index]

    grads = tape.gradient(
        class_channel,
        conv_outputs
    )

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / tf.math.reduce_max(heatmap)

    return heatmap

# Last convolutional layer used for Grad-CAM

LAST_CONV_LAYER_NAME = "conv2d_7"


print("Model loaded successfully!")

# Define class names

CLASS_NAMES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

# Streamlit page configuration

st.set_page_config(
    page_title="SceneVision AI",
    page_icon="🌍",
    layout="centered"
)

st.title("🌍 SceneVision AI")
st.markdown(
    "### CNN-powered image classification with Grad-CAM explainability"
)
st.write("Upload an image to classify it into one of six scene categories.")

# Image upload section

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

# Display uploaded image

if uploaded_file is not None and uploaded_file.size <= 5 * 1024 * 1024:

    try:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image")

    except UnidentifiedImageError:
        st.error("Invalid image file. Please upload a valid JPG, JPEG, or PNG image.")
   
    # Preprocess image for model prediction

    image = image.resize((150, 150))

    image_array = np.array(image)

    image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

        # Prediction button

    if st.button("Predict Image"):

        predictions = model.predict(image_array)

        # Generate Grad-CAM heatmap for uploaded image

        heatmap = make_gradcam_heatmap(
            image_array,
            model,
            LAST_CONV_LAYER_NAME
        )

        # Display Grad-CAM visualization

       # Create colored Grad-CAM overlay

        import cv2

        heatmap_uint8 = np.uint8(255 * heatmap.numpy())

        heatmap_color = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET
        )

        heatmap_color = cv2.cvtColor(
            heatmap_color,
            cv2.COLOR_BGR2RGB
        )

        original_image = np.array(image)

        heatmap_color = cv2.resize(
            heatmap_color,
            (original_image.shape[1], original_image.shape[0])
        )

        overlay = cv2.addWeighted(
            original_image,
            0.6,
            heatmap_color,
            0.4,
            0
        )

        st.subheader("Grad-CAM Visualization")

        st.image(
            overlay,
            caption="Grad-CAM: Areas Influencing the Prediction",
            use_container_width=True
        )


        predicted_class = CLASS_NAMES[np.argmax(predictions)]

        confidence = np.max(predictions) * 100

        top_3_indices = np.argsort(predictions[0])[-3:][::-1]

        top_3_predictions = [
        (CLASS_NAMES[i], predictions[0][i] * 100)
        for i in top_3_indices
      ]
        
        st.subheader("Top 3 Predictions")

        for class_name, probability in top_3_predictions:
            st.write(f"**{class_name.title()}**: {probability:.2f}%")

        st.success(f"Predicted Class: {predicted_class}")

        st.info(f"Confidence: {confidence:.2f}%")

        # Display prediction probabilities

        probability_data = {
            "Class": CLASS_NAMES,
            "Probability": predictions[0] * 100
        }

        st.subheader("Prediction Probabilities (%)")

        st.bar_chart(
            probability_data,
            x="Class",
            y="Probability"
        )

else:
    st.error("Please upload an image smaller than 5 MB.")
 

   