from pathlib import Path
import json
import time

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

st.set_page_config(
    page_title="CloudVision",
    page_icon="☁️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def cargar_modelo():
    return tf.keras.models.load_model(
        BASE_DIR / "modelo.keras",
        compile=False
    )

with open(BASE_DIR / "categorias.json", encoding="utf-8") as f:
    config = json.load(f)

CLASES = config["clases"]
NOMBRES = config["nombres_clases"]
IMG_SIZE = tuple(config["dimensiones"])

modelo = cargar_modelo()

assert modelo.input_shape[1:] == (*IMG_SIZE, 3)
assert modelo.output_shape[-1] == len(CLASES)

st.title("☁️ CloudVision")
st.subheader("Sistema de clasificación de imágenes de nubes")

st.markdown("""
**Estudiante:** Víctor Sepúlveda Moraga  
**Institución:** INACAP  
**Proyecto:** Machine Learning - Evaluación 4  
**Modelo:** EfficientNetV2-B0  
**Técnica:** Transfer Learning + Fine Tuning
""")

st.divider()

with st.sidebar:
    st.header("Información técnica")
    st.write("Dataset: CCSN")
    st.write("Categorías: 11")
    st.write("Entrada: 224 x 224 x 3")
    st.write("Activación: Softmax")
    st.write("Framework: TensorFlow / Keras")
    st.write("Despliegue: Streamlit")

    st.success("Modelo cargado correctamente")

col1, col2 = st.columns(2)

with col1:
    st.header("1. Imagen de entrada")

    archivo = st.file_uploader(
        "Cargar fotografía del cielo",
        type=["jpg", "jpeg", "png", "webp"]
    )

    imagen = None

    if archivo is not None:
        imagen = ImageOps.exif_transpose(
            Image.open(archivo)
        ).convert("RGB")

        st.image(imagen, caption="Fotografía ingresada")

    clasificar = st.button(
        "Clasificar imagen",
        type="primary",
        disabled=imagen is None
    )

with col2:
    st.header("2. Resultado de clasificación")

    if clasificar and imagen is not None:

        with st.spinner("Procesando imagen..."):

            inicio = time.perf_counter()

            tensor = np.asarray(imagen, dtype=np.float32)
            tensor = tf.image.resize(tensor, IMG_SIZE)
            tensor = tf.expand_dims(tensor, axis=0)

            # EfficientNetV2 incorpora la normalización.
            # No dividir nuevamente por 255.

            probabilidades = modelo.predict(
                tensor, verbose=0
            )[0]

            indice = int(np.argmax(probabilidades))
            codigo = CLASES[indice]
            categoria = NOMBRES[codigo]

            confianza = float(probabilidades[indice]) * 100
            tiempo = time.perf_counter() - inicio

        st.success(f"Categoría predicha: {categoria} ({codigo})")

        m1, m2 = st.columns(2)

        m1.metric("Confianza", f"{confianza:.2f}%")
        m2.metric("Tiempo", f"{tiempo:.3f} s")

        st.subheader("Probabilidades por categoría")

        for i in np.argsort(probabilidades)[::-1]:

            clase = CLASES[i]
            p = float(probabilidades[i])

            st.progress(
                p,
                text=f"{NOMBRES[clase]} ({clase}): {p*100:.2f}%"
            )

    else:
        st.info("Carga una fotografía y ejecuta la clasificación.")

st.divider()

st.caption(
    "CloudVision | Machine Learning | INACAP 2026"
)

st.caption(
    "La confianza del modelo no garantiza que la clasificación sea correcta."
)
