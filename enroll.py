import os
import glob
import cv2
import numpy as np
from db import init_db, add_person
from face_engine import FaceEngine

FACES_DIR = "faces_db"

init_db()
engine = FaceEngine()

for folder in sorted(os.listdir(FACES_DIR)):
    path = os.path.join(FACES_DIR, folder)
    if not os.path.isdir(path) or "_" not in folder:
        continue

    pid, name = folder.split("_", 1)          # "E001_John" -> E001, John
    embs = []
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        files += glob.glob(os.path.join(path, ext))

    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        faces = engine.detect(img)
        if len(faces) != 1:
            print(f"  skipped {f}: found {len(faces)} faces")
            continue
        embs.append(faces[0].normed_embedding)

    if not embs:
        print(f"[!] {folder}: no usable photos, not enrolled")
        continue

    mean = np.mean(embs, axis=0)
    mean = mean / np.linalg.norm(mean)        # re-normalize the average
    add_person(pid, name, mean)
    print(f"[OK] Enrolled {pid} ({name}) from {len(embs)} photos")