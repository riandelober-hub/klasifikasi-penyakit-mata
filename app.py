import json

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

st.set_page_config(page_title="Klasifikasi Citra Penyakit Mata", page_icon="👁️")
st.title("Klasifikasi Citra Penyakit Mata")
st.caption("CNN MobileNetV2 + Explainable AI (Grad-CAM)")
st.warning("Untuk edukasi/penelitian saja. Hasil bukan diagnosis medis dan tidak menggantikan pemeriksaan dokter mata.")

IMG_SIZE = (224, 224)
MAX_FILE_MB = 10
preprocess = tf.keras.applications.mobilenet_v2.preprocess_input


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("eye_disease_mobilenetv2.keras", compile=False)
    with open("class_names.json", "r", encoding="utf-8") as f:
        classes = json.load(f)
    if model.output_shape[-1] != len(classes):
        raise ValueError(
            f"Jumlah kelas model ({model.output_shape[-1]}) tidak sama dengan class_names.json ({len(classes)})."
        )
    # Feature extractor Grad-CAM dibuat sekali saja, bukan setiap unggahan.
    base = model.get_layer("mobilenetv2_1.00_224")
    feature_extractor = tf.keras.Model(
        inputs=base.input,
        outputs=[base.get_layer("out_relu").output, base.output],
    )
    return model, classes, feature_extractor


try:
    model, class_names, feature_extractor = load_artifacts()
except Exception as exc:
    st.error(f"Model atau label kelas gagal dimuat: {exc}")
    st.stop()


def gradcam(image_array, class_index):
    pooling_layer = model.get_layer("global_average_pooling")
    dropout_layer = model.get_layer("dropout")
    prediction_layer = model.get_layer("predictions")
    with tf.GradientTape() as tape:
        conv_outputs, backbone_output = feature_extractor(image_array, training=False)
        x = pooling_layer(backbone_output)
        x = dropout_layer(x, training=False)
        predictions = prediction_layer(x)
        score = predictions[:, class_index]
    grads = tape.gradient(score, conv_outputs)
    if grads is None:
        raise ValueError("Gradien Grad-CAM tidak ditemukan; periksa arsitektur model.")
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + tf.keras.backend.epsilon())
    return heatmap.numpy()


uploaded = st.file_uploader(
    "Unggah gambar fundus mata",
    type=["jpg", "jpeg", "png"],
    help="Gunakan citra fundus retina yang sesuai dengan domain dataset.",
)
if uploaded is not None:
    if uploaded.size > MAX_FILE_MB * 1024 * 1024:
        st.error(f"Ukuran file melebihi batas {MAX_FILE_MB} MB.")
        st.stop()
    try:
        pil_img = Image.open(uploaded).convert("RGB").resize(IMG_SIZE)
    except (UnidentifiedImageError, OSError, ValueError):
        st.error(f"File '{uploaded.name}' tidak dapat dibaca sebagai gambar. Pastikan file JPG/PNG tidak rusak.")
        st.stop()

    raw = np.asarray(pil_img).astype("float32")
    x = preprocess(raw.copy())[None, ...]
    probs = model.predict(x, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    st.image(pil_img, caption="Gambar yang diunggah", width="stretch")
    st.subheader("Hasil prediksi model")
    st.write("**Kelas prediksi:**", class_names[pred_idx])
    st.write("**Confidence model:**", f"{probs[pred_idx] * 100:.2f}%")
    st.write("Probabilitas setiap kelas (raw softmax; tanpa Temperature Scaling):")
    st.bar_chart({class_names[i]: float(probs[i]) for i in range(len(class_names))})

    try:
        heatmap = gradcam(x, pred_idx)
        heatmap = cv2.resize(heatmap, IMG_SIZE)
        heatmap = np.uint8(255 * heatmap)
        colored_bgr = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(np.uint8(raw), 0.60, colored_rgb, 0.40, 0)
        st.subheader("Visualisasi Grad-CAM")
        st.image(overlay, caption=f"Overlay Grad-CAM untuk kelas '{class_names[pred_idx]}'", width="stretch")
    except Exception as exc:
        st.warning(f"Grad-CAM tidak dapat dibuat untuk gambar ini: {exc}")

st.caption("Probabilitas yang ditampilkan adalah keluaran raw model. Temperature Scaling tidak diterapkan pada aplikasi karena pada test set tidak memperbaiki Log Loss, Brier Score, maupun ECE.")
st.caption("Peringatan: model ini bukan perangkat diagnosis. Konsultasikan hasil pemeriksaan kepada dokter mata.")
