import os
import time
import itertools
import threading
from collections import defaultdict, deque

import cv2
import numpy as np

from db import init_db, load_persons, mark_attendance
from face_engine import FaceEngine
from ppe_engine import PPEEngine, check_ppe

FACE_INTERVAL = 0.0
PPE_INTERVAL = 0.0
PPE_TTL = 1.0          # PPE boxes older than this are not trusted for DB writes
RESULT_TTL = 2.0
STABLE_FRAMES = 5      # identical helmet/vest results needed before a DB write
COOLDOWN = 30          # seconds between DB writes per person
IDLE_STOP = 5

TRACK_TTL = 1.0        # keep a face box this long after the last detection
IOU_MATCH = 0.25       # overlap needed to treat a detection as the same face
BOX_SMOOTH = 0.6       # weight of the new box (1.0 = no smoothing)
UNKNOWN_AFTER = 6      # consecutive "Unknown" frames before a known name is dropped

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
PERSON_CLASSES = ("worker", "person")
MAX_WIDTH = 1280       # uploaded videos/images are downscaled to this width

DEFAULT_DISPLAY = ["Hard_hat", "No-Helmet", "Vest", "No-Vest"]


def color_for(name):
    n = name.lower()
    if n.startswith("no-"):
        return (0, 0, 255)
    if n == "worker":
        return (255, 160, 0)
    if n in ("hard_hat", "vest"):
        return (0, 200, 0)
    return (0, 190, 255)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def person_classes(face_bbox, dets):
    """All PPE class names that belong to the person whose face is face_bbox.

    Uses the smallest Worker/Person box containing the face centre; if there is none,
    falls back to a body-sized region around/below the face.
    """
    fx1, fy1, fx2, fy2 = face_bbox
    cx, cy = (fx1 + fx2) / 2, (fy1 + fy2) / 2

    region, best_area = None, None
    for name, (x1, y1, x2, y2), _ in dets:
        if name.lower() in PERSON_CLASSES and x1 <= cx <= x2 and y1 <= cy <= y2:
            area = (x2 - x1) * (y2 - y1)
            if best_area is None or area < best_area:
                region, best_area = (x1, y1, x2, y2), area

    if region is None:
        fw, fh = fx2 - fx1, fy2 - fy1
        region = (fx1 - fw, fy1 - fh, fx2 + fw, fy2 + fh * 6)

    rx1, ry1, rx2, ry2 = region
    found = set()
    for name, (x1, y1, x2, y2), _ in dets:
        if name.lower() in PERSON_CLASSES:
            continue
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        if rx1 <= mx <= rx2 and ry1 <= my <= ry2:
            found.add(name)
    return sorted(found)


class Pipeline:
    def __init__(self):
        init_db()
        self.face = FaceEngine(det_size=(640, 640))
        self.ppe = PPEEngine(imgsz=640)
        self.reload_gallery()

        dummy = np.zeros((480, 640, 3), np.uint8)   # warm-up (CUDA init)
        self.face.detect(dummy)
        self.ppe.detect(dummy)

        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self._rendered_id = -1
        self.ppe_dets = []
        self.ppe_ts = 0.0
        self.results = []
        self.results_ts = 0.0

        self.tracks = []                       # only touched by the face thread
        self._track_ids = itertools.count(1)

        self.display_classes = set(DEFAULT_DISPLAY)
        self.cam_index = 0                     # int = camera, str = file path
        self.running = False
        self.error = None
        self.threads = []
        self.last_view = time.time()
        self.fps = {"cam": 0.0, "face": 0.0, "ppe": 0.0}

        self._history = defaultdict(lambda: deque(maxlen=STABLE_FRAMES))
        self._last_written = {}

    # ---------- info ----------
    def device_info(self):
        ppe_dev = "GPU" if self.ppe.gpu else "CPU"
        try:
            prov = [m.session.get_providers()[0] for m in self.face.app.models.values()]
            face_dev = "GPU" if all(p == "CUDAExecutionProvider" for p in prov) else "CPU"
        except Exception:
            face_dev = "?"
        return f"PPE: {ppe_dev} · Face: {face_dev}"

    # ---------- control ----------
    def reload_gallery(self):
        self.face.set_gallery(*load_persons())

    def set_display_classes(self, names):
        self.display_classes = set(names)

    def start(self, source=0):
        """source: camera index (int) or path to an image / video file (str)."""
        if self.running and source != self.cam_index:
            self.stop()
        if self.running:
            return
        for t in self.threads:
            t.join(timeout=2)
        self.cam_index = source
        self.error = None
        self.running = True
        self.last_view = time.time()
        self.threads = [
            threading.Thread(target=self._safe, args=(self._camera_loop,), daemon=True),
            threading.Thread(target=self._safe, args=(self._face_loop,), daemon=True),
            threading.Thread(target=self._safe, args=(self._ppe_loop,), daemon=True),
        ]
        for t in self.threads:
            t.start()

    def stop(self):
        self.running = False
        for t in self.threads:
            t.join(timeout=2)
        self.threads = []
        self.tracks = []
        with self.lock:
            self.results, self.ppe_dets = [], []
            self._rendered_id = -1

    def _safe(self, fn):
        try:
            fn()
        except Exception as e:
            self.error = f"{fn.__name__}: {e}"
            self.running = False

    def _mark(self, key, t_prev):
        now = time.time()
        dt = now - t_prev
        if dt > 0:
            self.fps[key] = 0.8 * self.fps[key] + 0.2 * (1.0 / dt)
        return now

    # ---------- threads ----------
    def _open_camera(self):
        idx = self.cam_index
        if isinstance(idx, str):               # video file
            return cv2.VideoCapture(idx)
        if os.name == "nt":
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    @staticmethod
    def _limit_size(f):
        h, w = f.shape[:2]
        if w > MAX_WIDTH:
            s = MAX_WIDTH / w
            f = cv2.resize(f, (MAX_WIDTH, int(h * s)))
        return f

    def _image_loop(self, path):
        img = cv2.imread(path)
        if img is None:
            self.error = f"Cannot read image {os.path.basename(path)}"
            self.running = False
            return
        img = self._limit_size(img)
        t = time.time()
        while self.running:
            with self.lock:                    # republish the same frame so results stay alive
                self.frame = img
                self.frame_id += 1
            t = self._mark("cam", t)
            time.sleep(0.1)
            if time.time() - self.last_view > IDLE_STOP:
                self.running = False
        with self.lock:
            self.frame = None

    def _camera_loop(self):
        src = self.cam_index
        if isinstance(src, str) and src.lower().endswith(IMAGE_EXT):
            self._image_loop(src)
            return

        is_file = isinstance(src, str)
        cap = self._open_camera()
        if not cap.isOpened():
            self.error = "Cannot open video file" if is_file else f"Cannot open camera {src}"
            self.running = False
            return

        delay = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0) if is_file else 0.0
        t = time.time()
        fails = 0
        while self.running:
            t_frame = time.time()
            ok, f = cap.read()
            if not ok:
                if is_file:                    # end of video: loop from the start
                    fails += 1
                    if fails > 2:
                        self.error = "Cannot read frames from the video"
                        self.running = False
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                else:
                    time.sleep(0.01)
                continue
            fails = 0
            if is_file:
                f = self._limit_size(f)
            with self.lock:
                self.frame = f
                self.frame_id += 1
            t = self._mark("cam", t)
            if is_file:                        # play at the video's own speed
                wait = delay - (time.time() - t_frame)
                if wait > 0:
                    time.sleep(wait)
            if time.time() - self.last_view > IDLE_STOP:
                self.running = False
        cap.release()
        with self.lock:
            self.frame = None

    def _update_tracks(self, detections, now, ppe_fresh):
        """Match this frame's faces to existing tracks; keep unmatched tracks alive briefly."""
        free = list(self.tracks)
        for d in detections:
            best, best_iou = None, IOU_MATCH
            for tr in free:
                v = iou(tr["bbox"], d["bbox"])
                if v > best_iou:
                    best, best_iou = tr, v

            if best is None:                                  # new face
                tr = {"id": next(self._track_ids), "bbox": d["bbox"],
                      "pid": d["pid"], "name": d["name"], "score": d["score"],
                      "helmet": d["helmet"], "vest": d["vest"],
                      "classes": d["classes"],
                      "unk": 0, "seen": now}
                self.tracks.append(tr)
            else:                                             # same face as before
                free.remove(best)
                tr = best
                a = BOX_SMOOTH
                tr["bbox"] = [a * n + (1 - a) * o for n, o in zip(d["bbox"], tr["bbox"])]
                tr["helmet"], tr["vest"] = d["helmet"], d["vest"]
                tr["classes"] = d["classes"]
                tr["seen"] = now
                if d["pid"]:
                    tr["pid"], tr["name"], tr["score"], tr["unk"] = d["pid"], d["name"], d["score"], 0
                else:
                    tr["unk"] += 1
                    tr["score"] = d["score"]
                    if tr["unk"] >= UNKNOWN_AFTER:
                        tr["pid"], tr["name"] = None, "Unknown"

            if tr["pid"] and ppe_fresh:                       # only on real detections
                self._maybe_write(tr["pid"], tr["name"], tr["helmet"], tr["vest"])

        self.tracks = [t for t in self.tracks if now - t["seen"] < TRACK_TTL]

    def _face_loop(self):
        last_id, t = -1, time.time()
        while self.running:
            with self.lock:
                f, fid = self.frame, self.frame_id
            if f is None or fid == last_id:
                time.sleep(0.003)
                continue
            last_id = fid
            t0 = time.time()

            with self.lock:
                dets = list(self.ppe_dets)
                ppe_fresh = (time.time() - self.ppe_ts) < PPE_TTL

            detections = []
            for face in self.face.detect(f):
                pid, name, score = self.face.identify(face.normed_embedding)
                bbox = face.bbox.tolist()
                helmet, vest = check_ppe(bbox, dets) if ppe_fresh else (False, False)
                classes = person_classes(bbox, dets) if ppe_fresh else None
                detections.append({"bbox": bbox, "pid": pid, "name": name,
                                   "score": score, "helmet": helmet, "vest": vest,
                                   "classes": classes})

            now = time.time()
            self._update_tracks(detections, now, ppe_fresh)

            snapshot = [{k: t[k] for k in ("bbox", "pid", "name", "score", "helmet", "vest", "classes")}
                        for t in self.tracks]
            with self.lock:
                self.results = snapshot
                self.results_ts = now

            wait = FACE_INTERVAL - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)
            t = self._mark("face", t)

    def _ppe_loop(self):
        last_id, t = -1, time.time()
        while self.running:
            with self.lock:
                f, fid = self.frame, self.frame_id
            if f is None or fid == last_id:
                time.sleep(0.003)
                continue
            last_id = fid
            t0 = time.time()

            dets = self.ppe.detect(f)
            with self.lock:
                self.ppe_dets = dets
                self.ppe_ts = time.time()

            wait = PPE_INTERVAL - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)
            t = self._mark("ppe", t)

    def _maybe_write(self, pid, name, helmet, vest):
        h = self._history[pid]
        h.append((helmet, vest))
        if len(h) == STABLE_FRAMES and len(set(h)) == 1:
            state = h[-1]
            prev = self._last_written.get(pid)
            changed = prev is not None and prev[1:] != state
            expired = prev is None or time.time() - prev[0] > COOLDOWN
            if changed or expired:
                mark_attendance(pid, *state)
                self._last_written[pid] = (time.time(), *state)
                print(f"[DB] {pid} {name}: helmet={state[0]} vest={state[1]}")

    # ---------- for the UI ----------
    def get_results(self):
        with self.lock:
            if time.time() - self.results_ts > RESULT_TTL:
                return []
            return list(self.results)

    def render(self):
        self.last_view = time.time()
        with self.lock:
            if self.frame is None or self.frame_id == self._rendered_id:
                return None
            f = self.frame.copy()
            self._rendered_id = self.frame_id
            dets = list(self.ppe_dets)
            results = [] if time.time() - self.results_ts > RESULT_TTL else list(self.results)

        show = self.display_classes
        for name, (x1, y1, x2, y2), conf in dets:
            if name not in show:
                continue
            c = color_for(name)
            cv2.rectangle(f, (int(x1), int(y1)), (int(x2), int(y2)), c, 1)
            cv2.putText(f, f"{name} {conf:.2f}", (int(x1), max(int(y1) - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)

        for r in results:
            x1, y1, x2, y2 = map(int, r["bbox"])
            color = (0, 255, 0) if (r["helmet"] and r["vest"]) else (0, 0, 255)
            cv2.rectangle(f, (x1, y1), (x2, y2), color, 2)
            cv2.putText(f, f"{r['name']} {r['score']:.2f} H:{int(r['helmet'])} V:{int(r['vest'])}",
                        (x1, max(y1 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return f