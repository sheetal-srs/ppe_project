# import time
# import pandas as pd
# import streamlit as st

# from db import conn
# from pipeline import Pipeline

# st.set_page_config(page_title="PPE Attendance", layout="wide")


# @st.cache_resource
# def get_pipeline():
#     return Pipeline()          # models load once, not on every rerun


# pipe = get_pipeline()

# if "run" not in st.session_state:
#     st.session_state.run = False


# def today_table():
#     with conn() as c:
#         rows = c.execute("""
#             SELECT a.person_id, p.name, a.first_seen, a.last_seen, a.helmet, a.vest
#             FROM attendance a LEFT JOIN persons p ON p.person_id = a.person_id
#             WHERE a.day = date('now','localtime')
#             ORDER BY a.last_seen DESC
#         """).fetchall()
#     df = pd.DataFrame(rows, columns=["ID", "Name", "First seen", "Last seen", "Helmet", "Vest"])
#     df["Helmet"] = df["Helmet"].map({1: "✅", 0: "❌"})
#     df["Vest"] = df["Vest"].map({1: "✅", 0: "❌"})
#     return df


# # ---------------- sidebar ----------------
# st.sidebar.title("Controls")
# cam = st.sidebar.number_input("Camera index", min_value=0, max_value=10, value=0, step=1)
# thr = st.sidebar.slider("Face match threshold", 0.20, 0.80, 0.45, 0.01)
# conf = st.sidebar.slider("PPE confidence", 0.10, 0.90, 0.40, 0.05)
# show_ppe = st.sidebar.checkbox("Show PPE boxes", value=True)

# b1, b2 = st.sidebar.columns(2)
# if b1.button("▶ Start", use_container_width=True):
#     st.session_state.run = True
# if b2.button("■ Stop", use_container_width=True):
#     st.session_state.run = False
# if st.sidebar.button("🔄 Reload enrolled faces", use_container_width=True):
#     pipe.reload_gallery()
#     st.sidebar.success("Gallery reloaded")

# fps_box = st.sidebar.empty()

# # apply live settings
# pipe.face.threshold = thr
# pipe.ppe.conf = conf
# pipe.show_ppe = show_ppe

# # ---------------- main layout ----------------
# st.title("PPE Detection + Face Attendance")
# left, right = st.columns([3, 2])
# video = left.empty()
# with right:
#     st.subheader("In view now")
#     live_box = st.empty()
#     st.subheader("Today's attendance")
#     table_box = st.empty()

# table_box.dataframe(today_table(), use_container_width=True, hide_index=True)

# # ---------------- live loop ----------------
# if st.session_state.run:
#     pipe.start(int(cam))
#     last_slow = 0.0
#     while st.session_state.run:
#         if pipe.error:
#             st.error(pipe.error)
#             st.session_state.run = False
#             break

#         frame = pipe.render()
#         if frame is not None:
#             video.image(frame, channels="BGR", output_format="JPEG",
#                         use_container_width=True)

#         now = time.time()
#         if now - last_slow > 1.0:                      # slower widgets refresh ~1/s
#             last_slow = now
#             res = pipe.get_results()
#             live_df = pd.DataFrame([{
#                 "Name": r["name"],
#                 "Match": round(r["score"], 2),
#                 "Helmet": "✅" if r["helmet"] else "❌",
#                 "Vest": "✅" if r["vest"] else "❌",
#             } for r in res])
#             if live_df.empty:
#                 live_box.caption("No face in view")
#             else:
#                 live_box.dataframe(live_df, use_container_width=True, hide_index=True)
#             table_box.dataframe(today_table(), use_container_width=True, hide_index=True)
#             f = pipe.fps
#             fps_box.caption(f"Camera {f['cam']:.0f} fps · Faces {f['face']:.1f}/s · PPE {f['ppe']:.1f}/s")

#         time.sleep(0.02)
# else:
#     pipe.stop()
#     video.info("Camera is stopped. Press ▶ Start in the sidebar.")

import time
import pandas as pd
import streamlit as st

from db import conn
from pipeline import Pipeline, DEFAULT_DISPLAY

st.set_page_config(page_title="PPE Attendance", layout="wide")


@st.cache_resource
def get_pipeline():
    return Pipeline()          # models load once on the GPU


pipe = get_pipeline()

if "run" not in st.session_state:
    st.session_state.run = False


def today_table():
    with conn() as c:
        rows = c.execute("""
            SELECT a.person_id, p.name, a.first_seen, a.last_seen, a.helmet, a.vest
            FROM attendance a LEFT JOIN persons p ON p.person_id = a.person_id
            WHERE a.day = date('now','localtime')
            ORDER BY a.last_seen DESC
        """).fetchall()
    df = pd.DataFrame(rows, columns=["ID", "Name", "First seen", "Last seen", "Helmet", "Vest"])
    df["Helmet"] = df["Helmet"].map({1: "✅", 0: "❌"})
    df["Vest"] = df["Vest"].map({1: "✅", 0: "❌"})
    return df


# ---------------- sidebar ----------------
st.sidebar.title("Controls")
cam = st.sidebar.number_input("Camera index", min_value=0, max_value=10, value=0, step=1)
thr = st.sidebar.slider("Face match threshold", 0.20, 0.80, 0.35, 0.01)
conf = st.sidebar.slider("PPE confidence", 0.10, 0.90, 0.40, 0.05)

all_classes = pipe.ppe.class_names
default_sel = [c for c in DEFAULT_DISPLAY if c in all_classes]
selected = st.sidebar.multiselect(
    "Classes to display on camera",
    options=all_classes,
    default=default_sel,
    help="Only affects what is drawn on the video. "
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
st.title("PPE Detection + Face Attendance")
left, right = st.columns([3, 2])
video = left.empty()
with right:
    st.subheader("In view now")
    live_box = st.empty()
    st.subheader("Today's attendance")
    table_box = st.empty()

table_box.dataframe(today_table(), use_container_width=True, hide_index=True)

# ---------------- live loop ----------------
if st.session_state.run:
    pipe.start(int(cam))
    last_slow = 0.0
    while st.session_state.run:
        if pipe.error:
            st.error(pipe.error)
            st.session_state.run = False
            break

        frame = pipe.render()               # None if no new camera frame yet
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
                "Name": r["name"],
                "Match": round(r["score"], 2),
                "Helmet": "✅" if r["helmet"] else "❌",
                "Vest": "✅" if r["vest"] else "❌",
            } for r in res])
            if live_df.empty:
                live_box.caption("No face in view")
            else:
                live_box.dataframe(live_df, use_container_width=True, hide_index=True)
            table_box.dataframe(today_table(), use_container_width=True, hide_index=True)
            f = pipe.fps
            fps_box.caption(f"Camera {f['cam']:.0f} fps · Faces {f['face']:.1f}/s · PPE {f['ppe']:.1f}/s")
else:
    pipe.stop()
    video.info("Camera is stopped. Press ▶ Start in the sidebar.")