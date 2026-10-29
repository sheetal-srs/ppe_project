import os
import tempfile
import time
import pandas as pd
import streamlit as st

from pipeline import Pipeline, DEFAULT_DISPLAY

st.set_page_config(page_title="PPE Face Recognition", layout="wide")


@st.cache_resource
def get_pipeline():
    return Pipeline()          # models load once on the GPU


pipe = get_pipeline()

if "run" not in st.session_state:
    st.session_state.run = False

# ---------------- review helpers ----------------
VIOLATION_PREFIXES = ("no-", "no_", "no ")
NON_WEARABLE = ("person", "worker", "cone", "machine", "vehicle", "truck", "car", "excavator")


def is_violation_class(name):
    return name.lower().startswith(VIOLATION_PREFIXES)


def is_wearable(name):
    n = name.lower()
    return not any(k in n for k in NON_WEARABLE)


def review_for(r, selected):
    """What is missing / violated for one person, based on the classes selected for display."""
    detected = r.get("classes")
    if detected is None:
        return "Waiting for PPE data"
    detected = set(detected)

    missing, violated = [], []
    for c in selected:
        if is_violation_class(c):
            if c in detected:
                violated.append(c)
        elif is_wearable(c):
            if c not in detected:
                missing.append(c)

    parts = []
    if missing:
        parts.append("Missing: " + ", ".join(missing))
    if violated:
        parts.append("Violation: " + ", ".join(violated))
    return " | ".join(parts) if parts else "—"


def save_upload(up):
    """Write the uploaded file to disk once and reuse the path across reruns."""
    key = (up.name, up.size)
    if st.session_state.get("_up_key") != key:
        suffix = os.path.splitext(up.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(up.getbuffer())
        st.session_state._up_key = key
        st.session_state._up_path = f.name
    return st.session_state._up_path


# ---------------- sidebar ----------------
st.sidebar.title("Controls")

mode = st.sidebar.radio("Source", ["Camera", "Upload image", "Upload video"])
uploaded = None
if mode == "Upload image":
    uploaded = st.sidebar.file_uploader("Image", type=["jpg", "jpeg", "png", "bmp", "webp"])
elif mode == "Upload video":
    uploaded = st.sidebar.file_uploader("Video", type=["mp4", "avi", "mov", "mkv", "webm"])

cam = st.sidebar.number_input("Camera index", min_value=0, max_value=10, value=0, step=1)
thr = st.sidebar.slider("Face match threshold", 0.20, 0.80, 0.35, 0.01)
conf = st.sidebar.slider("PPE confidence", 0.10, 0.90, 0.40, 0.05)

all_classes = pipe.ppe.class_names
default_sel = [c for c in DEFAULT_DISPLAY if c in all_classes]
selected = st.sidebar.multiselect(
    "Classes to display on camera",
    options=all_classes,
    default=default_sel,
    help="Only affects what is drawn on the video and the Review column. "
         "The database always records Hard_hat and Vest only.",
)

b1, b2 = st.sidebar.columns(2)
if b1.button("▶ Start", use_container_width=True):
    st.session_state.run = True
if b2.button("■ Stop", use_container_width=True):
    st.session_state.run = False
if st.sidebar.button("🔄 Reload enrolled faces", use_container_width=True):
    pipe.reload_gallery()
    st.sidebar.success("Gallery reloaded")

st.sidebar.caption(pipe.device_info())
fps_box = st.sidebar.empty()

# apply live settings
pipe.face.threshold = thr
pipe.ppe.conf = conf
pipe.set_display_classes(selected)

# ---------------- main layout ----------------
st.title("PPE Detection + Face Recognition")
left, right = st.columns([3, 2])
video = left.empty()
with left:
    st.subheader("In view now")
    live_box = st.empty()

# ---------------- pick the source ----------------
source = int(cam)
if mode != "Camera":
    if uploaded is None:
        source = None
        if st.session_state.run:
            st.warning("Upload a file in the sidebar first, then press ▶ Start.")
            st.session_state.run = False
    else:
        source = save_upload(uploaded)

# ---------------- live loop ----------------
if st.session_state.run and source is not None:
    pipe.start(source)
    last_slow = 0.0
    while st.session_state.run:
        if pipe.error:
            st.error(pipe.error)
            st.session_state.run = False
            break

        frame = pipe.render()               # None if no new frame yet
        if frame is not None:
            video.image(frame, channels="BGR", output_format="JPEG",
                        use_container_width=True)
        else:
            time.sleep(0.003)

        now = time.time()
        if now - last_slow > 1.0:           # slower widgets refresh ~1/s
            last_slow = now
            res = pipe.get_results()
            live_df = pd.DataFrame([{
                "ID": r.get("pid"),
                "Name": r["name"],
                "Match": round(r["score"], 2),
                "Helmet": "✅" if r["helmet"] else "❌",
                "Vest": "✅" if r["vest"] else "❌",
                "Review": review_for(r, selected),
            } for r in res])
            if live_df.empty:
                live_box.caption("No face in view")
            else:
                live_box.dataframe(live_df, use_container_width=True, hide_index=True)
            f = pipe.fps
            fps_box.caption(f"Camera {f['cam']:.0f} fps · Faces {f['face']:.1f}/s · PPE {f['ppe']:.1f}/s")
else:
    pipe.stop()
    video.info("Stopped. Choose a source in the sidebar and press ▶ Start.")