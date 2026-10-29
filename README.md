# PPE Detection and Face Attendance

This project contains two separate Streamlit applications for construction-site
safety monitoring:

1. `app.py` is a PPE-only dashboard for comparing several object-detection
   models on an image, or running one selected model on an image, video, or
   webcam.
2. `streamlit_app.py` is the integrated live application. It combines face
   recognition, PPE detection, and daily attendance records in SQLite.

The two applications have different purposes and should be launched separately.

## Technology

- Python
- Streamlit for the web interfaces
- Ultralytics YOLO for PPE object detection
- InsightFace `buffalo_l` for face detection and face embeddings
- OpenCV for image/video processing and camera capture
- ONNX Runtime GPU for InsightFace inference when its CUDA provider is available
- PyTorch for YOLO inference and CUDA availability
- NumPy and pandas for data processing and tables
- SQLite for enrolled people and attendance

The integrated app uses CUDA when available and otherwise can run inference on
the CPU. The Streamlit sidebar reports the detected PPE and face devices.

## PPE models

All model files must be in the `models/` directory. The current model comparison
dashboard in `app.py` offers:

| Dashboard name | Required file |
| --- | --- |
| Baskarmother PPE | `baskarmother_ppe.pt` |
| Hansung PPE | `hansung_ppe.pt` |
| Killuminati1 PPE | `killuminati1_ppe.pt` |
| Mancalazure PPE | `mancalazure_ppe.pt` |
| Melihuzunoglu PPE | `melihuzunoglu_ppe.pt` |
| YOLOv8n Hardhat Public | `yolov8n_hardhat_public.pt` |

The integrated app (`streamlit_app.py`) uses the Killuminati1 weights through
`ppe_engine.py`:

```text
models/killuminati1_ppe.pt
```

`download_models.py` downloads the Baskarmother, Hansung, Killuminati1,
Mancalazure, and Melihuzunoglu weights, as well as a Qualcomm ONNX model. The
Qualcomm model is not selected by either current dashboard. The downloader does
not download `yolov8n_hardhat_public.pt`; provide that file separately if you
want to use that comparison option. Check the original model publishers'
licenses and terms before redistributing or using their weights.

## Setup (Windows PowerShell)

Run commands from the project root so the relative paths to `models/`,
`faces_db/`, and `attendance.db` resolve correctly.

1. Create and activate a virtual environment:

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. Install the project dependencies:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   The integrated app also uses PyTorch. Ultralytics normally installs it as a
   dependency. For NVIDIA GPU inference, install a PyTorch build compatible with
   your Windows, Python, and CUDA setup using the official PyTorch installation
   selector. `onnxruntime-gpu` must also be installed in this same virtual
   environment for InsightFace CUDA inference. A CUDA-capable GPU alone does not
   guarantee that both inference runtimes are configured to use it.

3. Ensure the required PPE weights are present in `models/`. If you need to
   download the weights listed in `download_models.py`, install its helper and
   run the script:

   ```powershell
   python -m pip install huggingface-hub
   python download_models.py
   ```

   The script skips files that already exist. The public YOLOv8n hardhat model
   listed above must be obtained separately.

4. Create the SQLite database:

   ```powershell
   python db.py
   ```

   This creates `attendance.db` in the current working directory with `persons`
   and `attendance` tables. The enrollment and integrated-app code also calls
   database initialization automatically if the tables do not exist.

## Enroll people for face recognition

1. Create one subfolder per person under `faces_db/`. Folder names must use
   `PERSON_ID_Name` format. For example:

   ```text
   faces_db/
   ├── E001_John/
   │   ├── front.jpg
   │   └── side.png
   └── E002_KC/
       └── photo.jpg
   ```

2. Put one or more clear `.jpg`, `.jpeg`, or `.png` photos in each folder. Each
   photo must load successfully and have exactly one detectable face. Photos
   with zero or multiple detected faces are skipped. A folder with no usable
   photos is not enrolled.

3. From the project root, run:

   ```powershell
   python enroll.py
   ```

   The script detects faces with InsightFace, averages the usable face
   embeddings for each person, normalizes the average, and saves the person's
   ID, name, and embedding in the `persons` table in `attendance.db`. Running
   enrollment again for an already-enrolled ID replaces that person's stored
   embedding if the folder contains usable photos.

4. If `streamlit_app.py` is already open, click **Reload enrolled faces** in its
   sidebar to load new enrollments without restarting the app.

## Application 1: PPE model comparison (`app.py`)

Run:

```powershell
streamlit run app.py
```

Choose an input source in the sidebar:

- **Image Upload**: run one selected model, or select **Compare All Models
  (Tabular Summary)** and click **Run All Models**. The comparison runs the six
  models sequentially on the same uploaded image and reports inference time,
  number of detected objects, average detection confidence, and detected class
  names.
- **Video Upload**: select one model and process the uploaded video frame by
  frame. The app displays and returns an annotated video.
- **Live Webcam**: run one selected model on the local webcam. This app opens
  camera index `0`.

The confidence slider filters detections. The image comparison values are
inference/detection summaries, not accuracy metrics: the app does not compare
against labeled ground-truth data, and a single-image timing is not a
repeatable, controlled benchmark.

This dashboard performs **PPE detection only**. It does not recognize enrolled
faces or write attendance records.

## Application 2: face recognition and PPE attendance (`streamlit_app.py`)

Run:

```powershell
streamlit run streamlit_app.py
```

The integrated application uses:

- InsightFace `buffalo_l` for face detection and 512-dimensional face
  embeddings, using its detection and recognition modules.
- The Killuminati1 YOLO PPE model (`models/killuminati1_ppe.pt`) for PPE
  detections.
- OpenCV to read the webcam, whose camera index defaults to `0`. Change the
  **Camera index** sidebar value if another camera is needed.
- `attendance.db` to load enrolled people and store attendance.

Use the sidebar to select a face-match threshold, PPE confidence threshold,
visible PPE classes, and camera index. Press **Start** to begin the live
pipeline and **Stop** to stop it. **Reload enrolled faces** refreshes the
recognition gallery. The interface shows live face matches and PPE status,
today's attendance, and approximate camera/face/PPE processing rates.

The displayed PPE classes only control which detections are drawn. Attendance
decisions use the `Hard_hat`, `No-Helmet`, `Vest`, and `No-Vest` classes in
`ppe_engine.py`, regardless of the visible-class selection. A helmet or vest
is considered present when its positive-class confidence in the corresponding
region around a detected face is greater than zero and greater than the
negative-class confidence.

Attendance is only written for a face matched to an enrolled person. The
pipeline requires five consistent helmet/vest results before it writes and
applies a 30-second per-person write cooldown. SQLite stores one attendance row
per person per day: first seen, last seen, and the most recently written helmet
and vest states. Unknown faces are shown as unknown and are not enrolled or
recorded automatically.

## Database and attendance utilities

- `python db.py` initializes `attendance.db`.
- `python enroll.py` adds or updates enrolled identities from `faces_db/`.
- `python view_attendance.py` prints the saved attendance records in the
  terminal.

The database path is relative (`attendance.db`). Always launch these commands
and both Streamlit apps from the project root to use the same database.

## Troubleshooting

- **Model file not found**: check the exact filename and that it is under
  `models/`.
- **Person not enrolled / photo skipped**: use a readable JPG, JPEG, or PNG
  containing exactly one clear face, then rerun `python enroll.py`.
- **Cannot open camera**: close other applications using the webcam and try
  another camera index. Index `0` is the default, not a guarantee that the
  desired camera is available.
- **GPU not being used**: check PyTorch with
  `python -c "import torch; print(torch.cuda.is_available())"` and ONNX Runtime
  with
  `python -c "import onnxruntime as ort; print(ort.get_available_providers())"`.
  The face GPU provider is `CUDAExecutionProvider`; PyTorch's CUDA availability
  is checked separately for the PPE model.
- **ONNX Runtime DLL message about PyTorch being imported**: this can be
  informational when PyTorch has already loaded CUDA/cuDNN DLLs. Confirm that
  `CUDAExecutionProvider` appears in the available providers list.

## Main project files

| File/folder | Purpose |
| --- | --- |
| `app.py` | PPE-only model comparison and image/video/webcam dashboard |
| `streamlit_app.py` | Integrated face recognition, PPE, and attendance dashboard |
| `pipeline.py` | Camera, face/PPE processing, display results, and attendance logic |
| `face_engine.py` | InsightFace initialization, embedding matching, and thresholds |
| `ppe_engine.py` | YOLO PPE model and helmet/vest decision logic |
| `db.py` | SQLite schema and database access |
| `enroll.py` | Create/update enrolled identities from face photos |
| `download_models.py` | Download PPE model weights from Hugging Face |
| `view_attendance.py` | Print attendance records |
| `faces_db/` | Face enrollment photos, grouped by `ID_Name` folders |
| `models/` | PPE model weights |
| `attendance.db` | SQLite people and daily attendance database |


