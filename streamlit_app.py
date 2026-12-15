from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "champion" / "best.pt"

st.set_page_config(
    page_title="Deteksi Rambu Lalu Lintas",
    page_icon="🚦",
    layout="wide",
)


@st.cache_resource
def load_model():
    """Load model once and reuse it for each Streamlit interaction."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))


st.title("Deteksi Rambu Lalu Lintas Indonesia")
st.caption("Model champion YOLOv8s dari tahap K7 · bobot: models/champion/best.pt")

uploaded_file = st.file_uploader(
    "Unggah gambar rambu lalu lintas",
    type=["jpg", "jpeg", "png", "webp"],
    help="Pilih satu gambar untuk dideteksi.",
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns(2)
    with left:
        st.subheader("Gambar input")
        st.image(image, use_container_width=True)

    confidence_threshold = st.slider(
        "Ambang confidence",
        min_value=0.0,
        max_value=1.0,
        value=0.25,
        step=0.05,
    )

    if st.button("Deteksi rambu", type="primary"):
        try:
            with st.spinner("Model sedang menganalisis gambar…"):
                model = load_model()
                result = model.predict(
                    source=image,
                    conf=confidence_threshold,
                    verbose=False,
                )[0]

            # Ultralytics returns an annotated BGR array; convert it for Streamlit.
            annotated_image = Image.fromarray(result.plot()[..., ::-1])
            detections = []
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                detections.append(
                    {
                        "ID kelas": class_id,
                        "Nama kelas": result.names[class_id],
                        "Confidence": round(float(box.conf[0].item()), 4),
                        "x_min": round(float(box.xyxy[0][0].item()), 2),
                        "y_min": round(float(box.xyxy[0][1].item()), 2),
                        "x_max": round(float(box.xyxy[0][2].item()), 2),
                        "y_max": round(float(box.xyxy[0][3].item()), 2),
                    }
                )

            with right:
                st.subheader("Hasil deteksi")
                st.image(annotated_image, use_container_width=True)
                st.metric("Jumlah rambu terdeteksi", len(detections))

            if detections:
                st.subheader("Detail prediksi")
                st.dataframe(detections, use_container_width=True, hide_index=True)
            else:
                st.info("Tidak ada rambu terdeteksi pada ambang confidence ini.")

        except Exception as error:
            st.error(f"Prediksi gagal: {error}")
else:
    st.info("Unggah gambar terlebih dahulu untuk memulai prediksi.")
