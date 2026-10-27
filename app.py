# import os
# import time
# import streamlit as st
# from PIL import Image
# from ultralytics import YOLO
# import pandas as pd

# # Page Configuration
# st.set_page_config(
#     page_title="PPE Detection & Model Comparison",
#     page_icon="👷‍♂️",
#     layout="wide"
# )

# # Define models path mapping based on your directory screenshot
# MODEL_DIR = "models"
# MODEL_FILES = {
#     "Baskarmother PPE": "baskarmother_ppe.pt",
#     "Hansung PPE": "hansung_ppe.pt",
#     "Killuminati1 PPE": "killuminati1_ppe.pt",
#     "Mancalazure PPE": "mancalazure_ppe.pt",
#     "Melihuzunoglu PPE": "melihuzunoglu_ppe.pt",
#     "YOLOv8n Hardhat Public": "yolov8n_hardhat_public.pt"
# }

# st.title("👷‍♂️ PPE Safety Detection & Model Comparison Dashboard")
# st.markdown("Upload a construction site image to detect Personal Protective Equipment (PPE) and benchmark your local models.")

# # --- SIDEBAR CONFIGURATION ---
# st.sidebar.header("⚙️ Model Settings")

# # Option to select all models or a single model
# selection_mode = st.sidebar.radio(
#     "Choose Execution Mode:",
#     ["Single Model Selection", "Compare All Models (Tabular Summary)"]
# )

# selected_model_name = None
# if selection_mode == "Single Model Selection":
#     selected_model_name = st.sidebar.selectbox(
#         "Select Model:",
#         list(MODEL_FILES.keys())
#     )

# conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 0.9, 0.3, 0.05)

# # --- MAIN CONTENT AREA ---
# uploaded_file = st.file_uploader("Upload Construction Image (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])

# if uploaded_file is not None:
#     image = Image.open(uploaded_file)
    
#     # Layout columns
#     col1, col2 = st.columns(2)
    
#     with col1:
#         st.subheader("📷 Original Image")
#         st.image(image, use_container_width=True)

#     # Function to run model inference
#     def run_inference(model_filename, img, conf):
#         model_path = os.path.join(MODEL_DIR, model_filename)
#         if not os.path.exists(model_path):
#             return None, 0, 0, f"Model file not found at {model_path}"
        
#         try:
#             model = YOLO(model_path)
#             start_time = time.time()
#             results = model.predict(img, conf=conf, verbose=False)
#             inference_time = time.time() - start_time
            
#             res_plotted = results[0].plot() # BGR numpy array
#             boxes = results[0].boxes
#             object_count = len(boxes)
            
#             # Extract detected classes and confidence scores
#             class_names = model.names
#             detected_classes = [class_names[int(cls)] for cls in boxes.cls] if object_count > 0 else []
#             confidences = boxes.conf.tolist() if object_count > 0 else []
#             avg_conf = sum(confidences) / len(confidences) if object_count > 0 else 0.0
            
#             return res_plotted, inference_time, object_count, {
#                 "classes": detected_classes,
#                 "avg_confidence": avg_conf
#             }
#         except Exception as e:
#             return None, 0, 0, str(e)

#     # --- EXECUTION MODE 1: SINGLE MODEL ---
#     if selection_mode == "Single Model Selection":
#         with col2:
#             st.subheader(f"🔍 Output ({selected_model_name})")
#             with st.spinner(f"Running {selected_model_name}..."):
#                 filename = MODEL_FILES[selected_model_name]
#                 res_img, inf_time, obj_count, metrics = run_inference(filename, image, conf_threshold)
                
#                 if res_img is not None:
#                     # Convert BGR (OpenCV) to RGB (Streamlit)
#                     import cv2
#                     res_img_rgb = cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB)
#                     st.image(res_img_rgb, use_container_width=True)
                    
#                     # Evaluation Metrics Section Below
#                     st.markdown("---")
#                     st.subheader("📊 Model Evaluation Metrics")
#                     m_col1, m_col2, m_col3 = st.columns(3)
#                     m_col1.metric("Inference Time", f"{inf_time:.3f} sec")
#                     m_col2.metric("Objects Detected", obj_count)
#                     m_col3.metric("Avg Confidence", f"{metrics['avg_confidence']*100:.1f}%" if obj_count > 0 else "0%")
                    
#                     if obj_count > 0:
#                         st.write("**Detected Classes Breakdown:**", pd.Series(metrics['classes']).value_counts().to_dict())
#                 else:
#                     st.error(f"Error running model: {metrics}")

#     # --- EXECUTION MODE 2: COMPARE ALL MODELS (TABULAR FORMAT) ---
#     else:
#         st.markdown("---")
#         st.subheader("🔄 Sequential Execution & Comparative Evaluation of All Models")
        
#         if st.button("Run All Models"):
#             comparison_data = []
            
#             progress_bar = st.progress(0)
#             total_models = len(MODEL_FILES)
            
#             for idx, (m_name, m_file) in enumerate(MODEL_FILES.items()):
#                 with st.spinner(f"Benchmarking [{m_name}]..."):
#                     res_img, inf_time, obj_count, metrics = run_inference(m_file, image, conf_threshold)
                    
#                     if res_img is not None:
#                         comparison_data.append({
#                             "Model Name": m_name,
#                             "Inference Time (s)": round(inf_time, 3),
#                             "Objects Detected": obj_count,
#                             "Avg Confidence (%)": round(metrics['avg_confidence'] * 100, 2) if obj_count > 0 else 0.0,
#                             "Detected Items": ",. ".join(set(metrics['classes'])) if obj_count > 0 else "None"
#                         })
#                     else:
#                         comparison_data.append({
#                             "Model Name": m_name,
#                             "Inference Time (s)": "Failed",
#                             "Objects Detected": 0,
#                             "Avg Confidence (%)": 0.0,
#                             "Detected Items": "Error"
#                         })
#                 progress_bar.progress((idx + 1) / total_models)
                
#             # Display results in a clean tabular format
#             df_results = pd.DataFrame(comparison_data)
#             st.success("All models benchmarked successfully!")
#             st.dataframe(df_results, use_container_width=True)
# else:
#     st.info("👈 Please upload an image in the center area to get started.")

import os
import time
import cv2
import tempfile
import streamlit as st
from PIL import Image
from ultralytics import YOLO
import pandas as pd

# Page Configuration
st.set_page_config(
    page_title="PPE Detection & Model Comparison",
    page_icon="👷‍♂️",
    layout="wide"
)

# Define models path mapping based on your directory screenshot
MODEL_DIR = "models"
MODEL_FILES = {
    "Baskarmother PPE": "baskarmother_ppe.pt",
    "Hansung PPE": "hansung_ppe.pt",
    "Killuminati1 PPE": "killuminati1_ppe.pt",
    "Mancalazure PPE": "mancalazure_ppe.pt",
    "Melihuzunoglu PPE": "melihuzunoglu_ppe.pt",
    "YOLOv8n Hardhat Public": "yolov8n_hardhat_public.pt"
}

st.title("👷‍♂️ PPE Safety Detection & Model Comparison Dashboard")
st.markdown("Monitor construction safety compliance using Images, Videos, or Live Webcam feeds.")

# --- SIDEBAR CONFIGURATION ---
st.sidebar.header("⚙️ Configuration")

# Input Source Type
input_source = st.sidebar.selectbox(
    "Select Input Source:",
    ["Image Upload", "Video Upload", "Live Webcam"]
)

selection_mode = "Single Model Selection"
if input_source == "Image Upload":
    selection_mode = st.sidebar.radio(
        "Execution Mode:",
        ["Single Model Selection", "Compare All Models (Tabular Summary)"]
    )

selected_model_name = st.sidebar.selectbox(
    "Select Model:",
    list(MODEL_FILES.keys())
)

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 0.9, 0.3, 0.05)

# Helper function to run model inference on a single image frame
def run_inference(model_filename, img, conf):
    model_path = os.path.join(MODEL_DIR, model_filename)
    if not os.path.exists(model_path):
        return None, 0, 0, f"Model file not found at {model_path}"
    
    try:
        model = YOLO(model_path)
        start_time = time.time()
        results = model.predict(img, conf=conf, verbose=False)
        inference_time = time.time() - start_time
        
        res_plotted = results[0].plot() # BGR numpy array
        boxes = results[0].boxes
        object_count = len(boxes)
        
        class_names = model.names
        detected_classes = [class_names[int(cls)] for cls in boxes.cls] if object_count > 0 else []
        confidences = boxes.conf.tolist() if object_count > 0 else []
        avg_conf = sum(confidences) / len(confidences) if object_count > 0 else 0.0
        
        return res_plotted, inference_time, object_count, {
            "classes": detected_classes,
            "avg_confidence": avg_conf
        }
    except Exception as e:
        return None, 0, 0, str(e)


# ==========================================
# 1. IMAGE UPLOAD MODE
# ==========================================
if input_source == "Image Upload":
    uploaded_file = st.file_uploader("Upload Construction Image (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📷 Original Image")
            st.image(image, use_container_width=True)

        if selection_mode == "Single Model Selection":
            with col2:
                st.subheader(f"🔍 Output ({selected_model_name})")
                with st.spinner(f"Running {selected_model_name}..."):
                    filename = MODEL_FILES[selected_model_name]
                    res_img, inf_time, obj_count, metrics = run_inference(filename, image, conf_threshold)
                    
                    if res_img is not None:
                        res_img_rgb = cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB)
                        st.image(res_img_rgb, use_container_width=True)
                        
                        st.markdown("---")
                        st.subheader("📊 Model Evaluation Metrics")
                        m_col1, m_col2, m_col3 = st.columns(3)
                        m_col1.metric("Inference Time", f"{inf_time:.3f} sec")
                        m_col2.metric("Objects Detected", obj_count)
                        m_col3.metric("Avg Confidence", f"{metrics['avg_confidence']*100:.1f}%" if obj_count > 0 else "0%")
                        
                        if obj_count > 0:
                            st.write("**Detected Classes Breakdown:**", pd.Series(metrics['classes']).value_counts().to_dict())
                    else:
                        st.error(f"Error running model: {metrics}")
        else:
            st.markdown("---")
            st.subheader("🔄 Sequential Execution & Comparative Evaluation of All Models")
            
            if st.button("Run All Models"):
                comparison_data = []
                progress_bar = st.progress(0)
                total_models = len(MODEL_FILES)
                
                for idx, (m_name, m_file) in enumerate(MODEL_FILES.items()):
                    with st.spinner(f"Benchmarking [{m_name}]..."):
                        res_img, inf_time, obj_count, metrics = run_inference(m_file, image, conf_threshold)
                        
                        if res_img is not None:
                            comparison_data.append({
                                "Model Name": m_name,
                                "Inference Time (s)": round(inf_time, 3),
                                "Objects Detected": obj_count,
                                "Avg Confidence (%)": round(metrics['avg_confidence'] * 100, 2) if obj_count > 0 else 0.0,
                                "Detected Items": ", ".join(set(metrics['classes'])) if obj_count > 0 else "None"
                            })
                        else:
                            comparison_data.append({
                                "Model Name": m_name,
                                "Inference Time (s)": "Failed",
                                "Objects Detected": 0,
                                "Avg Confidence (%)": 0.0,
                                "Detected Items": "Error"
                            })
                    progress_bar.progress((idx + 1) / total_models)
                    
                df_results = pd.DataFrame(comparison_data)
                st.success("All models benchmarked successfully!")
                st.dataframe(df_results, use_container_width=True)
    else:
        st.info("👈 Please upload an image to get started.")


# ==========================================
# 2. VIDEO UPLOAD MODE
# ==========================================
elif input_source == "Video Upload":
    uploaded_video = st.file_uploader("Upload Construction Video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
    
    if uploaded_video is not None:
        # Save uploaded video to a temporary file path
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_video.read())
        video_path = tfile.name
        
        st.video(video_path)
        
        if st.button("Process & Run Detection on Video"):
            st.info("Processing video frames... Please wait.")
            model_path = os.path.join(MODEL_DIR, MODEL_FILES[selected_model_name])
            model = YOLO(model_path)
            
            vid_cap = cv2.VideoCapture(video_path)
            width = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(vid_cap.get(cv2.CAP_PROP_FPS)) or 30
            
            output_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            output_path = output_file.name
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            st_frame = st.empty()
            progress_bar = st.progress(0)
            total_frames = int(vid_cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            
            curr_frame = 0
            while vid_cap.isOpened():
                ret, frame = vid_cap.read()
                if not ret:
                    break
                
                results = model.predict(frame, conf=conf_threshold, verbose=False)
                res_plotted = results[0].plot()
                out.write(res_plotted)
                
                # Update UI preview periodically
                if curr_frame % 5 == 0:
                    st_frame.image(cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                
                curr_frame += 1
                progress_bar.progress(min(curr_frame / total_frames, 1.0))
                
            vid_cap.release()
            out.release()
            st.success("Video processing complete!")
            st.video(output_path)


# ==========================================
# 3. LIVE WEBCAM MODE
# ==========================================
elif input_source == "Live Webcam":
    st.subheader("🔴 Live Webcam Feed")
    st.markdown("Click **Start Webcam** below to stream live detection frames. *(Make sure no other application is locking your camera).*")
    
    run_cam = st.checkbox("Start Webcam Stream")
    
    model_path = os.path.join(MODEL_DIR, MODEL_FILES[selected_model_name])
    model = YOLO(model_path)
    
    camera_window = st.empty()
    metric_window = st.empty()
    
    if run_cam:
        cap = cv2.VideoCapture(0)
        while run_cam and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to access local webcam.")
                break
                
            start_t = time.time()
            results = model.predict(frame, conf=conf_threshold, verbose=False)
            inf_time = time.time() - start_t
            
            res_plotted = results[0].plot()
            obj_count = len(results[0].boxes)
            
            # Display frame
            camera_window.image(cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
            metric_window.text(f"Live Status -> Inference Latency: {inf_time*1000:.1f} ms | Active Detections: {obj_count}")
            
            # Allow clean stop loop from Streamlit checkbox if needed
            if not st.session_state.get("run_cam", True):
                break
        cap.release()
    else:
        st.info("Webcam stream is currently paused. Check the box above to start.")