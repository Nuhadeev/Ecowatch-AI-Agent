import tempfile
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from detector import EcoDetector
from database import init_db, log_event, fetch_events

st.set_page_config(page_title="EcoWatch AI Agent", page_icon="🌿", layout="wide")
init_db()

st.title("EcoWatch AI Agent — Environmental Litter & Marine/Shoreline Debris Monitor")
st.caption("Powered by Ultralytics YOLO26n | Detects litter, plastic waste, and shoreline/environmental hazards in real time.")

with st.sidebar:
    st.header("Agent Configuration")
    conf_threshold = st.slider("Confidence Threshold", min_value=0.15, max_value=0.90, value=0.35, step=0.05)
    alert_limit = st.number_input("Alert Trigger Threshold (Detected Items)", min_value=1, max_value=50, value=3)
    location_label = st.text_input("Monitoring Zone", value="Coastal Sector A")
    st.info("Place custom-trained weights at `models/best.pt`. If absent, the agent automatically downloads and runs `yolo26n.pt` (with `yolov8n.pt` fallback).")


@st.cache_resource
def load_agent():
    return EcoDetector()


def render_image_analysis(image_rgb: np.ndarray, source_label: str, zone_name: str, conf: float, limit: int):
    frame_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    annotated_bgr, detections, alert_triggered = detector.analyze_frame(
        frame_bgr, conf=conf, alert_threshold=limit
    )
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Frame")
        st.image(image_rgb, use_container_width=True)
    with col2:
        st.subheader("Agent Analysis")
        st.image(annotated_rgb, use_container_width=True)

    if alert_triggered:
        st.error(f"ENVIRONMENTAL ALERT ({zone_name}): {len(detections)} target item(s) detected — cleanup dispatch recommended.")
    elif detections:
        st.warning(f"Monitoring Notice ({zone_name}): {len(detections)} item(s) logged below alert threshold.")
    else:
        st.success(f"Zone Clear ({zone_name}): No environmental debris or target objects flagged.")

    if detections:
        st.dataframe(detections, use_container_width=True)

    log_event(
        zone=zone_name,
        source_type=source_label,
        item_count=len(detections),
        alert_status="ALERT" if alert_triggered else "CLEAR",
        details=", ".join(sorted({d["label"] for d in detections})) or "none",
    )


detector = load_agent()

if "live_cam_running" not in st.session_state:
    st.session_state.live_cam_running = False

tab_inspect, tab_logs = st.tabs(["Live Inspection", "Environmental Incident Logs"])

with tab_inspect:
    source_mode = st.radio(
        "Input Source",
        ["Upload Image", "Upload Video", "Snapshot Camera", "Live Camera"],
        horizontal=True,
    )

    if source_mode == "Upload Image":
        uploaded_img = st.file_uploader("Upload an environmental, beach, park, or street image", type=["jpg", "jpeg", "png", "webp"])
        if uploaded_img is not None:
            image = np.array(Image.open(uploaded_img).convert("RGB"))
            render_image_analysis(image, "image", location_label, conf_threshold, alert_limit)

    elif source_mode == "Upload Video":
        uploaded_vid = st.file_uploader("Upload an environmental patrol video", type=["mp4", "mov", "avi"])
        if uploaded_vid is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(uploaded_vid.read())
                video_path = tmp.name

            cap = cv2.VideoCapture(video_path)
            frame_placeholder = st.empty()
            status_placeholder = st.empty()
            max_detections = 0
            peak_labels = set()
            frame_idx = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1
                if frame_idx % 5 != 0:
                    continue

                annotated_bgr, detections, alert_triggered = detector.analyze_frame(
                    frame, conf=conf_threshold, alert_threshold=alert_limit
                )
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(annotated_rgb, use_container_width=True)

                if len(detections) > max_detections:
                    max_detections = len(detections)
                for d in detections:
                    peak_labels.add(d["label"])

                if alert_triggered:
                    status_placeholder.error(f"ALERT in {location_label}: {len(detections)} items detected on frame {frame_idx}.")
                else:
                    status_placeholder.info(f"Scanning {location_label} — frame {frame_idx}: {len(detections)} item(s).")

            cap.release()
            Path(video_path).unlink(missing_ok=True)

            alert_state = "ALERT" if max_detections >= alert_limit else "CLEAR"
            log_event(
                zone=location_label,
                source_type="video",
                item_count=max_detections,
                alert_status=alert_state,
                details=", ".join(sorted(peak_labels)) or "none",
            )
            st.success(f"Video scan complete. Peak detections: {max_detections}.")

    elif source_mode == "Snapshot Camera":
        snap_file = st.camera_input("Capture a snapshot")
        if snap_file is not None:
            image = np.array(Image.open(snap_file).convert("RGB"))
            render_image_analysis(image, "snapshot", location_label, conf_threshold, alert_limit)

    else:
        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
        with col_btn1:
            if st.button("Start Live Camera", type="primary"):
                st.session_state.live_cam_running = True
        with col_btn2:
            if st.button("Stop Live Camera"):
                st.session_state.live_cam_running = False
        with col_btn3:
            take_snap = st.button("Save Snapshot & Log")

        live_frame_slot = st.empty()
        live_status_slot = st.empty()

        if st.session_state.live_cam_running:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.session_state.live_cam_running = False
                st.warning("Unable to access local camera device (index 0). Use Snapshot Camera or run locally with a connected webcam.")
            else:
                ret, frame = cap.read()
                cap.release()
                if ret:
                    annotated_bgr, detections, alert_triggered = detector.analyze_frame(
                        frame, conf=conf_threshold, alert_threshold=alert_limit
                    )
                    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                    live_frame_slot.image(annotated_rgb, use_container_width=True)

                    if alert_triggered:
                        live_status_slot.error(f"ENVIRONMENTAL ALERT ({location_label}): {len(detections)} item(s) detected.")
                    else:
                        live_status_slot.info(f"Live monitoring ({location_label}): {len(detections)} item(s) detected.")

                    if take_snap:
                        raw_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        render_image_analysis(raw_rgb, "live_snapshot", location_label, conf_threshold, alert_limit)
                        st.session_state.live_cam_running = False
                    else:
                        st.rerun()

with tab_logs:
    st.subheader("Logged Environmental Inspections")
    rows = fetch_events()
    if rows:
        st.dataframe(rows, use_container_width=True)
    else:
        st.info("No inspections logged yet.")
