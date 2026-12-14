"""YOLO26 Vehicle Detection Web Application for Bad Weather Conditions."""

from collections import Counter
import io
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
MAX_UPLOAD_MB = 5
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

st.set_page_config(
    page_title="Vehicle Detection in Bad Weather",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def get_model_class_names(names_source) -> dict[int, str]:
    """Normalize model class names into an integer-keyed dictionary."""
    if isinstance(names_source, dict):
        return {int(k): str(v) for k, v in names_source.items()}
    if isinstance(names_source, (list, tuple)):
        return {idx: str(name) for idx, name in enumerate(names_source)}
    return {}


@st.cache_resource(show_spinner="Loading YOLO26 model...")
def load_model() -> YOLO:
    """Load the YOLO26 model once and cache it across Streamlit reruns."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model weights not found at '{MODEL_PATH}'. "
            "Ensure 'best.pt' is placed in the application root directory."
        )
    return YOLO(str(MODEL_PATH))


def encode_image_to_jpeg(image_rgb: np.ndarray) -> bytes:
    """Encode an RGB NumPy image into JPEG bytes for download."""
    buffer = io.BytesIO()
    Image.fromarray(image_rgb).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def render_total_detections_card(total_detections: str = "-") -> str:
    """Render a compact Total Detections KPI card without leading indentation."""
    return (
        '<div class="kpi-card">'
        '<div class="kpi-label">Total Detections</div>'
        f'<div class="kpi-value">{total_detections}</div>'
        "</div>"
    )


def run_inference(model: YOLO, rgb_image: Image.Image, confidence: float) -> dict:
    """Run YOLO26 prediction and collect visual and analytical outputs."""
    start_time = time.perf_counter()
    results = model.predict(
        source=rgb_image,
        conf=float(confidence),
        verbose=False,
    )
    inference_ms = (time.perf_counter() - start_time) * 1000.0

    if not results:
        return {"error": "Model returned no results for this image."}

    result = results[0]
    names_map = get_model_class_names(getattr(result, "names", None)) or get_model_class_names(
        getattr(model, "names", {})
    )

    # Ultralytics result.plot() returns a BGR NumPy array; convert to RGB for Streamlit and PIL.
    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    download_bytes = encode_image_to_jpeg(annotated_rgb)

    boxes = result.boxes
    details_rows = []
    class_counts: Counter[str] = Counter()
    confidences: list[float] = []

    if boxes is not None and len(boxes) > 0:
        cls_ids = boxes.cls.tolist()
        conf_scores = boxes.conf.tolist()
        xyxy_coords = boxes.xyxy.tolist()

        for idx, (cls_id, conf_score, coords) in enumerate(
            zip(cls_ids, conf_scores, xyxy_coords), start=1
        ):
            class_name = names_map.get(int(cls_id), f"Class {int(cls_id)}")
            x1, y1, x2, y2 = (int(round(coord)) for coord in coords)

            class_counts[class_name] += 1
            confidences.append(float(conf_score))
            details_rows.append(
                {
                    "No.": idx,
                    "Class": class_name,
                    "Confidence": f"{conf_score * 100:.1f}%",
                    "Bounding Box": f"{x1}, {y1}, {x2}, {y2}",
                }
            )

    total_detections = len(details_rows)
    unique_classes = len(class_counts)
    avg_conf_str = (
        f"{(sum(confidences) / total_detections) * 100:.1f}%"
        if total_detections > 0
        else "N/A"
    )

    chart_df = (
        pd.DataFrame(
            [{"Class": cls_name, "Count": count} for cls_name, count in class_counts.items()]
        )
        .sort_values(by="Count", ascending=False)
        .reset_index(drop=True)
        if total_detections > 0
        else pd.DataFrame(columns=["Class", "Count"])
    )

    details_df = (
        pd.DataFrame(details_rows)
        if total_detections > 0
        else pd.DataFrame(columns=["No.", "Class", "Confidence", "Bounding Box"])
    )

    return {
        "original_image": rgb_image,
        "annotated_image": annotated_rgb,
        "download_bytes": download_bytes,
        "total_detections": total_detections,
        "avg_confidence": avg_conf_str,
        "threshold": f"{confidence:.2f}",
        "unique_classes": unique_classes,
        "inference_ms": inference_ms,
        "chart_df": chart_df,
        "details_df": details_df,
    }


CUSTOM_CSS = """
<style>
.stApp {
    background-color: #0b0f19;
    color: #f3f4f6;
}

.block-container {
    max-width: 1280px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.app-header {
    background: #111827;
    border: 1px solid #273244;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
}

.app-title {
    margin: 0;
    font-size: 1.6rem;
    font-weight: 700;
    color: #f9fafb;
    letter-spacing: -0.02em;
}

.app-subtitle {
    margin: 4px 0 0 0;
    font-size: 0.95rem;
    color: #9ca3af;
}

.app-credits {
    margin: 6px 0 0 0;
    font-size: 0.85rem;
    color: #cbd5e1;
}

.tech-badge {
    background: #1e293b;
    border: 1px solid #334155;
    color: #cbd5e1;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}

.kpi-card {
    display: inline-block;
    min-width: 180px;
    background: #111827;
    border: 1px solid #273244;
    border-radius: 10px;
    padding: 10px 16px;
    margin: 4px 0 14px 0;
}

.kpi-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #9ca3af;
    margin-bottom: 4px;
}

.kpi-value {
    font-size: 1.2rem;
    font-weight: 700;
    color: #f9fafb;
}
</style>
"""


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="app-header">
            <div>
                <h1 class="app-title">Vehicle Detection in Bad Weather</h1>
                <p class="app-subtitle">YOLO26-powered vehicle detection under challenging weather conditions.</p>
                <p class="app-credits">Made by Radit (24.K1.0042) - Vincent (24.K1.0065) - Fico (24.K3.0014)</p>
            </div>
            <div class="tech-badge">YOLO26 | Streamlit</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        model = load_model()
    except Exception as exc:
        st.error(f"Failed to load YOLO26 model: {exc}")
        st.stop()

    model_classes = get_model_class_names(getattr(model, "names", {}))

    if "last_file_key" not in st.session_state:
        st.session_state["last_file_key"] = None
    if "detection_result" not in st.session_state:
        st.session_state["detection_result"] = None

    workspace_col, visual_col = st.columns([1, 2], gap="large")

    uploaded_rgb: Image.Image | None = None
    upload_error: str | None = None

    with workspace_col:
        st.subheader("Detection Workspace")
        uploaded_file = st.file_uploader(
            f"Upload Image (JPG, JPEG, PNG — Max {MAX_UPLOAD_MB} MB)",
            type=["jpg", "jpeg", "png"],
            help=f"Drag and drop or browse a vehicle image (maximum {MAX_UPLOAD_MB} MB).",
        )

        current_file_key = (
            (uploaded_file.name, uploaded_file.size) if uploaded_file is not None else None
        )
        if current_file_key != st.session_state["last_file_key"]:
            st.session_state["last_file_key"] = current_file_key
            st.session_state["detection_result"] = None

        if uploaded_file is not None:
            if uploaded_file.size > MAX_UPLOAD_BYTES:
                size_mb = uploaded_file.size / (1024 * 1024)
                upload_error = (
                    f"Image size ({size_mb:.2f} MB) exceeds the {MAX_UPLOAD_MB} MB limit. "
                    f"Please upload an image under {MAX_UPLOAD_MB} MB."
                )
            else:
                try:
                    pil_img = Image.open(uploaded_file)
                    if pil_img.width <= 0 or pil_img.height <= 0:
                        upload_error = "Uploaded image has invalid dimensions."
                    else:
                        uploaded_rgb = pil_img.convert("RGB")
                except (UnidentifiedImageError, Exception) as exc:
                    upload_error = f"Invalid or unsupported image file: {exc}"

        confidence = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Higher values filter out lower-confidence predictions.",
        )

        detect_clicked = st.button("Detect Vehicles", type="primary", use_container_width=True)

        if model_classes:
            st.markdown(f"**Model Classes:** {', '.join(model_classes.values())}")

    if detect_clicked:
        if uploaded_file is None:
            st.session_state["detection_result"] = {
                "warning": "No image uploaded. Please upload a JPG, JPEG, or PNG image to run detection."
            }
        elif upload_error is not None:
            st.session_state["detection_result"] = {"error": upload_error}
        elif uploaded_rgb is not None:
            with st.spinner("Running YOLO26 inference..."):
                try:
                    st.session_state["detection_result"] = run_inference(
                        model=model,
                        rgb_image=uploaded_rgb,
                        confidence=confidence,
                    )
                except Exception as exc:
                    st.session_state["detection_result"] = {"error": f"Inference failed: {exc}"}

    det = st.session_state["detection_result"]

    with visual_col:
        st.subheader("Visual Results")
        img_col_left, img_col_right = st.columns(2, gap="medium")

        with img_col_left:
            if det and "original_image" in det:
                st.image(det["original_image"], caption="Original Image", use_container_width=True)
            elif uploaded_rgb is not None:
                st.image(uploaded_rgb, caption="Original Image (Preview)", use_container_width=True)
            else:
                st.info("Original image will appear here after upload.")

        with img_col_right:
            if det and "annotated_image" in det:
                st.image(det["annotated_image"], caption="Detection Result", use_container_width=True)
            else:
                st.info("Detection result will appear here after inference.")

        if det is None:
            if upload_error:
                st.error(upload_error)
            elif uploaded_rgb is not None:
                st.info("Image ready. Adjust the confidence threshold and click **Detect Vehicles**.")
            else:
                st.info("Upload an image and click **Detect Vehicles** to start inference.")
        elif "warning" in det:
            st.warning(det["warning"])
        elif "error" in det:
            st.error(det["error"])
        else:
            if det["total_detections"] > 0:
                st.success(
                    f"Detection complete: {det['total_detections']} vehicle(s) detected across "
                    f"{det['unique_classes']} class(es) in {det['inference_ms']:.1f} ms."
                )
            else:
                st.warning(
                    f"No vehicles detected at confidence threshold {det['threshold']}. "
                    "Try lowering the threshold to inspect lower-confidence detections."
                )

            st.download_button(
                label="Download Annotated Image",
                data=det["download_bytes"],
                file_name="vehicle_detection_result.jpg",
                mime="image/jpeg",
            )

    st.subheader("Analytics Dashboard")
    if det and "total_detections" in det:
        st.markdown(
            render_total_detections_card(total_detections=str(det["total_detections"])),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(render_total_detections_card(), unsafe_allow_html=True)

    chart_col, table_col = st.columns(2, gap="large")

    with chart_col:
        st.subheader("Vehicle Class Distribution")
        if det and "chart_df" in det and not det["chart_df"].empty:
            st.bar_chart(det["chart_df"].set_index("Class")["Count"])
        elif det and "total_detections" in det and det["total_detections"] == 0:
            st.info("No vehicles detected to display in the class distribution chart.")
        else:
            st.info("Class distribution chart will appear after detection.")

    with table_col:
        st.subheader("Detection Details")
        if det and "details_df" in det and not det["details_df"].empty:
            st.dataframe(det["details_df"], use_container_width=True, hide_index=True)
        elif det and "total_detections" in det and det["total_detections"] == 0:
            st.info("No detection rows to display.")
        else:
            st.info("Detection details table will appear after detection.")


if __name__ == "__main__":
    main()
