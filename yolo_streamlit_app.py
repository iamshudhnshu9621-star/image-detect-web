import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import tempfile
import os
import time
import io
import pandas as pd
import plotly.express as px
from collections import Counter

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Detect — YOLOv8",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS: warm off-white light theme, editorial feel ─────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
}

/* Page background — warm off-white */
.stApp { background-color: #F5F2ED; }
[data-testid="stSidebar"] { background-color: #EDEAE4 !important; border-right: 1px solid #D8D3CB; }

/* Hide Streamlit chrome */
.block-container { padding-top: 2rem !important; padding-bottom: 3rem !important; }

/* ── Typography ── */
h1 { font-size: 2rem !important; font-weight: 600 !important; color: #1A1714 !important; letter-spacing: -0.5px; }
h2 { font-size: 1.1rem !important; font-weight: 500 !important; color: #3A3530 !important; }
h3 { font-size: 1rem !important; font-weight: 500 !important; color: #3A3530 !important; }
p, label, .stMarkdown { color: #4A4540 !important; }

/* ── Sidebar labels ── */
[data-testid="stSidebar"] label { color: #3A3530 !important; font-size: 13px !important; font-weight: 500 !important; }
[data-testid="stSidebar"] .stMarkdown p { color: #6A6560 !important; font-size: 12px !important; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DDD9D2;
    border-radius: 10px;
    padding: 1rem 1.2rem !important;
}
[data-testid="stMetricLabel"] { color: #7A7570 !important; font-size: 12px !important; font-weight: 500 !important; text-transform: uppercase; letter-spacing: 0.5px; }
[data-testid="stMetricValue"] { color: #1A1714 !important; font-size: 1.8rem !important; font-weight: 600 !important; font-family: 'DM Mono', monospace !important; }

/* ── Buttons ── */
.stButton > button {
    background: #1A1714 !important;
    color: #F5F2ED !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    padding: 0.5rem 1.4rem !important;
    transition: opacity 0.15s ease;
}
.stButton > button:hover { opacity: 0.82 !important; }

/* ── Download buttons ── */
.stDownloadButton > button {
    background: #FFFFFF !important;
    color: #1A1714 !important;
    border: 1.5px solid #C8C3BC !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 13px !important;
}
.stDownloadButton > button:hover { border-color: #1A1714 !important; }

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 2px dashed #C8C3BC;
    border-radius: 12px;
    padding: 1rem;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover { border-color: #A09890; }

/* ── Sliders ── */
.stSlider [data-baseweb="slider"] { padding-top: 0.25rem; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { background: transparent; border-bottom: 1.5px solid #D8D3CB; gap: 0; }
.stTabs [data-baseweb="tab"] {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    color: #8A8580 !important;
    border-bottom: 2px solid transparent !important;
    padding: 0.5rem 1rem !important;
    background: transparent !important;
}
.stTabs [aria-selected="true"] { color: #1A1714 !important; border-bottom-color: #1A1714 !important; }

/* ── Selectbox / Radio ── */
[data-baseweb="select"] { border-radius: 8px !important; }
.stRadio [data-testid="stMarkdownContainer"] p { font-size: 14px !important; }

/* ── Progress bar ── */
.stProgress > div > div { background-color: #1A1714 !important; border-radius: 4px; }

/* ── Alerts ── */
.stAlert { border-radius: 10px !important; border-left-width: 3px !important; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; border: 1px solid #DDD9D2; }

/* ── Divider ── */
hr { border-color: #DDD9D2 !important; }

/* ── Expander ── */
[data-testid="stExpander"] { border: 1px solid #DDD9D2 !important; border-radius: 10px !important; background: #FFFFFF; }

/* ── Section header chip ── */
.section-chip {
    display: inline-block;
    background: #1A1714;
    color: #F5F2ED;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 20px;
    margin-bottom: 12px;
}

/* ── Camera input ── */
[data-testid="stCameraInput"] { border-radius: 12px; overflow: hidden; }
[data-testid="stCameraInput"] > div { border-radius: 12px !important; border: 1.5px solid #DDD9D2 !important; }
</style>
""", unsafe_allow_html=True)


# ─── Model Cache ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(model_name: str):
    return YOLO(model_name)


# ─── Inference Helper ─────────────────────────────────────────────────────────
def run_inference(model, image_array, conf_threshold, iou_threshold, selected_classes):
    results = model.predict(
        source=image_array,
        conf=conf_threshold,
        iou=iou_threshold,
        classes=selected_classes if selected_classes else None,
        verbose=False,
    )[0]

    annotated = results.plot()
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    detections = []
    if results.boxes is not None:
        for box in results.boxes:
            cls_id = int(box.cls.item())
            detections.append({
                "Class": model.names[cls_id],
                "Confidence": round(float(box.conf.item()), 3),
                "X1": int(box.xyxy[0][0].item()),
                "Y1": int(box.xyxy[0][1].item()),
                "X2": int(box.xyxy[0][2].item()),
                "Y2": int(box.xyxy[0][3].item()),
            })

    return annotated_rgb, detections, results


def show_results(model, image_np, image_pil, conf_threshold, iou_threshold, selected_class_ids):
    """Shared result display used by both image upload and webcam modes."""
    with st.spinner("Analysing…"):
        t0 = time.perf_counter()
        annotated_img, detections, results = run_inference(
            model, image_np, conf_threshold, iou_threshold, selected_class_ids
        )
        inference_ms = (time.perf_counter() - t0) * 1000

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown('<p class="section-chip">Original</p>', unsafe_allow_html=True)
        st.image(image_pil, use_container_width=True)
    with col2:
        st.markdown('<p class="section-chip">Detections</p>', unsafe_allow_html=True)
        st.image(annotated_img, use_container_width=True)

    st.divider()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Objects found", len(detections))
    m2.metric("Unique classes", len(set(d["Class"] for d in detections)))
    m3.metric("Inference time", f"{inference_ms:.0f} ms")
    m4.metric("Resolution", f"{image_pil.width}×{image_pil.height}")

    if detections:
        st.divider()
        tab1, tab2, tab3 = st.tabs(["Results table", "Class chart", "Export"])

        with tab1:
            df = pd.DataFrame(detections)
            st.dataframe(df.style.format({"Confidence": "{:.3f}"}),
                         use_container_width=True, hide_index=True)

        with tab2:
            counts = Counter(d["Class"] for d in detections)
            chart_df = pd.DataFrame(
                {"Class": list(counts.keys()), "Count": list(counts.values())}
            ).sort_values("Count", ascending=False)
            fig = px.bar(chart_df, x="Class", y="Count", color="Class",
                         color_discrete_sequence=["#1A1714","#4A4540","#7A7570",
                                                   "#A09890","#C8C3BC","#DDD9D2"],
                         template="simple_white")
            fig.update_layout(
                showlegend=False, height=280,
                margin=dict(t=20, b=10, l=0, r=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_family="DM Sans",
                xaxis=dict(tickfont=dict(size=12), title=None),
                yaxis=dict(tickfont=dict(size=12), title="Count", gridcolor="#EDE9E3"),
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab3:
            dl1, dl2 = st.columns(2)
            with dl1:
                result_pil = Image.fromarray(annotated_img)
                buf = io.BytesIO()
                result_pil.save(buf, format="PNG")
                st.download_button("Download annotated image",
                                   data=buf.getvalue(),
                                   file_name="detection_result.png",
                                   mime="image/png",
                                   use_container_width=True)
            with dl2:
                csv_data = df.to_csv(index=False)
                st.download_button("Download detections CSV",
                                   data=csv_data,
                                   file_name="detections.csv",
                                   mime="text/csv",
                                   use_container_width=True)
    else:
        st.info("No objects detected at the current threshold. Try lowering the confidence slider.")


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Detect")
    st.markdown("YOLOv8 object detection")
    st.divider()

    st.markdown("**Model**")
    model_options = {
        "Nano  — fastest, lightest": "yolov8n.pt",
        "Small — good balance": "yolov8s.pt",
        "Medium": "yolov8m.pt",
        "Large": "yolov8l.pt",
        "XLarge — most accurate": "yolov8x.pt",
    }
    selected_model_label = st.selectbox("", list(model_options.keys()), label_visibility="collapsed")
    model_path = model_options[selected_model_label]

    st.divider()
    st.markdown("**Thresholds**")
    conf_threshold = st.slider("Confidence", 0.01, 1.0, 0.25, 0.01,
                                help="Detections below this score are hidden")
    iou_threshold  = st.slider("IoU (NMS)", 0.01, 1.0, 0.45, 0.01,
                                help="Higher = fewer overlapping boxes kept")

    st.divider()
    model_for_names = load_model(model_path)
    all_class_names = list(model_for_names.names.values())
    st.markdown("**Filter classes**")
    filter_classes = st.multiselect("", options=all_class_names, default=[],
                                     placeholder="All 80 classes",
                                     label_visibility="collapsed")
    selected_class_ids = (
        [k for k, v in model_for_names.names.items() if v in filter_classes]
        if filter_classes else []
    )

    st.divider()
    st.markdown("**Input source**")
    input_mode = st.radio("", ["Image upload", "Video upload", "Webcam snapshot"],
                           label_visibility="collapsed")

    st.divider()
    st.caption("YOLOv8 · Ultralytics · Streamlit")


# ─── Main ─────────────────────────────────────────────────────────────────────
model = load_model(model_path)

model_short = model_path.replace(".pt","").upper()
st.markdown(f"# Detect")
st.markdown(
    f"<p style='color:#7A7570;font-size:14px;margin-top:-12px;margin-bottom:24px'>"
    f"Model <strong style='color:#1A1714'>{model_short}</strong> &nbsp;·&nbsp; "
    f"Confidence <strong style='color:#1A1714'>{conf_threshold}</strong> &nbsp;·&nbsp; "
    f"IoU <strong style='color:#1A1714'>{iou_threshold}</strong>"
    f"</p>",
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# MODE 1 — Image upload
# ══════════════════════════════════════════════════════════════════════════════
if input_mode == "Image upload":
    uploaded_file = st.file_uploader(
        "Drop an image here, or click to browse",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        image_np = np.array(image)
        show_results(model, image_np, image, conf_threshold, iou_threshold, selected_class_ids)

# ══════════════════════════════════════════════════════════════════════════════
# MODE 2 — Video upload
# ══════════════════════════════════════════════════════════════════════════════
elif input_mode == "Video upload":
    uploaded_video = st.file_uploader(
        "Drop a video here, or click to browse",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if uploaded_video:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_in:
            tmp_in.write(uploaded_video.read())
            tmp_path = tmp_in.name

        output_path = tmp_path.replace(".mp4", "_out.mp4")

        cap = cv2.VideoCapture(tmp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        st.markdown('<p class="section-chip">Processing</p>', unsafe_allow_html=True)
        progress_bar = st.progress(0)
        status_text  = st.empty()
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            annotated, _, _ = run_inference(model, frame_rgb, conf_threshold,
                                             iou_threshold, selected_class_ids)
            out_writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
            frame_idx += 1
            progress_bar.progress(min(frame_idx / max(total_frames, 1), 1.0))
            status_text.markdown(f"Frame **{frame_idx}** of **{total_frames}**")

        cap.release()
        out_writer.release()
        os.unlink(tmp_path)
        progress_bar.empty()
        status_text.empty()

        st.success(f"Done — {frame_idx} frames processed.")
        st.video(output_path)

        with open(output_path, "rb") as f:
            st.download_button("Download processed video", data=f.read(),
                               file_name="detection_video.mp4", mime="video/mp4")
        os.unlink(output_path)

# ══════════════════════════════════════════════════════════════════════════════
# MODE 3 — Webcam snapshot  (uses st.camera_input — works in ANY browser)
# ══════════════════════════════════════════════════════════════════════════════
elif input_mode == "Webcam snapshot":
    st.markdown(
        "<p style='color:#6A6560;font-size:14px;margin-bottom:16px'>"
        "Your browser will ask for camera permission. "
        "Take a photo and detection runs instantly.</p>",
        unsafe_allow_html=True,
    )

    camera_image = st.camera_input("Take a photo")   # ← built-in, no cv2 webcam needed

    if camera_image is not None:
        image = Image.open(camera_image).convert("RGB")
        image_np = np.array(image)
        st.divider()
        show_results(model, image_np, image, conf_threshold, iou_threshold, selected_class_ids)

# ─── Footer ───────────────────────────────────────────────────────────────────
st.divider()
with st.expander("About this app"):
    st.markdown("""
**Detect** is a lightweight object detection interface built on
[YOLOv8](https://github.com/ultralytics/ultralytics) by Ultralytics.

It recognises 80 object categories from the COCO dataset — people, vehicles,
animals, everyday items and more.  To detect your own custom objects, fine-tune
the model on a labelled dataset and load the resulting `best.pt` weights.

**Stack** — Ultralytics YOLOv8, Streamlit, OpenCV, Plotly, Pillow
    """)