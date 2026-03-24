import streamlit as st
from PIL import Image
import tensorflow as tf
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt

st.set_page_config(page_title="Fashion MNIST Classifier", layout="wide")

st.title("Веб-застосунок для класифікації зображень")
st.write("Оберіть модель та завантажте зображення для класифікації.")

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


@st.cache_resource
def load_model(model_path):
    return tf.keras.models.load_model(model_path)


def load_history(history_path):
    with open(history_path, "r") as f:
        return json.load(f)


def preprocess_image(image, model_name):
    if model_name == "CNN":
        image = image.convert("L")
        image = image.resize((28, 28))
        image_array = np.array(image).astype("float32") / 255.0
        image_array = np.expand_dims(image_array, axis=-1)
    else:  # VGG16
        image = image.convert("RGB")
        image = image.resize((32, 32))
        image_array = np.array(image).astype("float32") / 255.0

    image_array = np.expand_dims(image_array, axis=0)
    return image_array


def predict_image(model, processed_image):
    predictions = model.predict(processed_image)
    probabilities = predictions[0]
    predicted_index = np.argmax(probabilities)
    predicted_class = CLASS_NAMES[predicted_index]
    return probabilities, predicted_index, predicted_class


def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    if "loss" in history:
        axes[0].plot(history["loss"], label="train_loss")
    if "val_loss" in history:
        axes[0].plot(history["val_loss"], label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # Accuracy
    acc_key = "accuracy" if "accuracy" in history else "acc"
    val_acc_key = "val_accuracy" if "val_accuracy" in history else "val_acc"

    if acc_key in history:
        axes[1].plot(history[acc_key], label="train_accuracy")
    if val_acc_key in history:
        axes[1].plot(history[val_acc_key], label="val_accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    return fig


MODEL_PATHS = {
    "CNN": "models/cnn_model.keras",
    "VGG16": "models/vgg16_model.keras"
}

HISTORY_PATHS = {
    "CNN": "history/cnn_history.json",
    "VGG16": "history/vgg16_history.json"
}

model_name = st.selectbox(
    "Оберіть модель",
    ["CNN", "VGG16"]
)

model = load_model(MODEL_PATHS[model_name])
history = load_history(HISTORY_PATHS[model_name])

st.write("Форма входу моделі:", model.input_shape)

uploaded_file = st.file_uploader(
    "Завантажте зображення",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Зображення та результат")

        st.image(image, caption="Завантажене зображення", use_container_width=True)

        processed_image = preprocess_image(image, model_name)

        st.write("Форма:", processed_image.shape)

        with st.spinner("Модель аналізує зображення..."):
            probabilities, predicted_index, predicted_class = predict_image(model, processed_image)

        confidence = probabilities[predicted_index] * 100

        st.success(f"Передбачений клас: {predicted_class}")
        st.write(f"Впевненість: {confidence:.2f}%")

        # TOP-3
        top3_idx = np.argsort(probabilities)[-3:][::-1]
        st.subheader("Топ-3 варіанти")

        for i in top3_idx:
            st.write(f"{CLASS_NAMES[i]} — {probabilities[i]*100:.2f}%")

        probs_df = pd.DataFrame({
            "Клас": CLASS_NAMES,
            "Ймовірність": probabilities
        }).sort_values(by="Ймовірність", ascending=False)

        st.subheader("Ймовірності")
        st.bar_chart(probs_df.set_index("Клас"))

    with col2:
        st.subheader("Аналіз моделі")

        st.write(f"Обрана модель: {model_name}")
        st.write("Input shape:", model.input_shape)

        st.subheader("Графіки навчання")

        fig = plot_history(history)
        st.pyplot(fig)