# # # import os
# # # import time
# # # import threading
# # # from collections import defaultdict, deque

# # # import cv2
# # # import numpy as np

# # # from db import init_db, load_persons, mark_attendance
# # # from face_engine import FaceEngine
# # # from ppe_engine import PPEEngine, check_ppe

# # # FACE_INTERVAL = 0.0    # GPU: no artificial throttling
# # # PPE_INTERVAL = 0.0
# # # PPE_TTL = 1.0          # PPE boxes older than this are not trusted for DB writes
# # # RESULT_TTL = 1.5       # keep showing last face results this long
# # # STABLE_FRAMES = 5      # identical helmet/vest results needed before a DB write
# # # COOLDOWN = 30          # seconds between DB writes per person
# # # IDLE_STOP = 5          # auto-stop camera if the UI stops asking for frames

# # # DEFAULT_DISPLAY = ["Hard_hat", "No-Helmet", "Vest", "No-Vest"]


# # # def color_for(name):
# # #     n = name.lower()
# # #     if n.startswith("no-"):
# # #         return (0, 0, 255)        # red
# # #     if n == "worker":
# # #         return (255, 160, 0)      # blue-ish
# # #     if n in ("hard_hat", "vest"):
# # #         return (0, 200, 0)        # green
# # #     return (0, 190, 255)          # amber for everything else


# # # class Pipeline:
# # #     def __init__(self):
# # #         init_db()
# # #         self.face = FaceEngine(det_size=(640, 640))
# # #         self.ppe = PPEEngine(imgsz=640)
# # #         self.reload_gallery()

# # #         dummy = np.zeros((480, 640, 3), np.uint8)   # warm-up (CUDA init)
# # #         self.face.detect(dummy)
# # #         self.ppe.detect(dummy)

# # #         self.lock = threading.Lock()
# # #         self.frame = None
# # #         self.frame_id = 0
# # #         self._rendered_id = -1
# # #         self.ppe_dets = []
# # #         self.ppe_ts = 0.0
# # #         self.results = []
# # #         self.results_ts = 0.0

# # #         self.display_classes = set(DEFAULT_DISPLAY)   # what is DRAWN only
# # #         self.cam_index = 0
# # #         self.running = False
# # #         self.error = None
# # #         self.threads = []
# # #         self.last_view = time.time()
# # #         self.fps = {"cam": 0.0, "face": 0.0, "ppe": 0.0}

# # #         self._history = defaultdict(lambda: deque(maxlen=STABLE_FRAMES))
# # #         self._last_written = {}

# # #     # ---------- info ----------
# # #     def device_info(self):
# # #         ppe_dev = "GPU" if self.ppe.gpu else "CPU"
# # #         try:
# # #             prov = [m.session.get_providers()[0] for m in self.face.app.models.values()]
# # #             face_dev = "GPU" if all(p == "CUDAExecutionProvider" for p in prov) else "CPU"
# # #         except Exception:
# # #             face_dev = "?"
# # #         return f"PPE: {ppe_dev} · Face: {face_dev}"

# # #     # ---------- control ----------
# # #     def reload_gallery(self):
# # #         self.face.set_gallery(*load_persons())

# # #     def set_display_classes(self, names):
# # #         self.display_classes = set(names)

# # #     def start(self, cam_index=0):
# # #         if self.running and cam_index != self.cam_index:
# # #             self.stop()
# # #         if self.running:
# # #             return
# # #         for t in self.threads:
# # #             t.join(timeout=2)
# # #         self.cam_index = cam_index
# # #         self.error = None
# # #         self.running = True
# # #         self.last_view = time.time()
# # #         self.threads = [
# # #             threading.Thread(target=self._safe, args=(self._camera_loop,), daemon=True),
# # #             threading.Thread(target=self._safe, args=(self._face_loop,), daemon=True),
# # #             threading.Thread(target=self._safe, args=(self._ppe_loop,), daemon=True),
# # #         ]
# # #         for t in self.threads:
# # #             t.start()

# # #     def stop(self):
# # #         self.running = False
# # #         for t in self.threads:
# # #             t.join(timeout=2)
# # #         self.threads = []
# # #         with self.lock:
# # #             self.results, self.ppe_dets = [], []
# # #             self._rendered_id = -1

# # #     def _safe(self, fn):
# # #         try:
# # #             fn()
# # #         except Exception as e:
# # #             self.error = f"{fn.__name__}: {e}"
# # #             self.running = False

# # #     def _mark(self, key, t_prev):
# # #         now = time.time()
# # #         dt = now - t_prev
# # #         if dt > 0:
# # #             self.fps[key] = 0.8 * self.fps[key] + 0.2 * (1.0 / dt)
# # #         return now

# # #     # ---------- threads ----------
# # #     def _open_camera(self):
# # #         idx = self.cam_index
# # #         if os.name == "nt" and isinstance(idx, int):
# # #             cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
# # #         else:
# # #             cap = cv2.VideoCapture(idx)
# # #         cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
# # #         cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
# # #         cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
# # #         cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # no queued frames = low latency
# # #         return cap

# # #     def _camera_loop(self):
# # #         cap = self._open_camera()
# # #         if not cap.isOpened():
# # #             self.error = f"Cannot open camera {self.cam_index}"
# # #             self.running = False
# # #             return
# # #         t = time.time()
# # #         while self.running:
# # #             ok, f = cap.read()
# # #             if not ok:
# # #                 time.sleep(0.01)
# # #                 continue
# # #             with self.lock:
# # #                 self.frame = f
# # #                 self.frame_id += 1
# # #             t = self._mark("cam", t)
# # #             if time.time() - self.last_view > IDLE_STOP:
# # #                 self.running = False
# # #         cap.release()
# # #         with self.lock:
# # #             self.frame = None

# # #     def _face_loop(self):
# # #         """Detect + identify + helmet/vest check + DB write."""
# # #         last_id, t = -1, time.time()
# # #         while self.running:
# # #             with self.lock:
# # #                 f, fid = self.frame, self.frame_id
# # #             if f is None or fid == last_id:
# # #                 time.sleep(0.003)
# # #                 continue
# # #             last_id = fid
# # #             t0 = time.time()

# # #             with self.lock:
# # #                 dets = list(self.ppe_dets)
# # #                 ppe_fresh = (time.time() - self.ppe_ts) < PPE_TTL

# # #             out = []
# # #             for face in self.face.detect(f):
# # #                 pid, name, score = self.face.identify(face.normed_embedding)
# # #                 bbox = face.bbox.tolist()
# # #                 helmet, vest = check_ppe(bbox, dets) if ppe_fresh else (False, False)
# # #                 out.append({"bbox": bbox, "pid": pid, "name": name, "score": score,
# # #                             "helmet": helmet, "vest": vest})
# # #                 if pid and ppe_fresh:
# # #                     self._maybe_write(pid, name, helmet, vest)

# # #             with self.lock:
# # #                 self.results = out
# # #                 self.results_ts = time.time()

# # #             wait = FACE_INTERVAL - (time.time() - t0)
# # #             if wait > 0:
# # #                 time.sleep(wait)
# # #             t = self._mark("face", t)

# # #     def _ppe_loop(self):
# # #         last_id, t = -1, time.time()
# # #         while self.running:
# # #             with self.lock:
# # #                 f, fid = self.frame, self.frame_id
# # #             if f is None or fid == last_id:
# # #                 time.sleep(0.003)
# # #                 continue
# # #             last_id = fid
# # #             t0 = time.time()

# # #             dets = self.ppe.detect(f)      # ALL classes; filtering happens at draw time
# # #             with self.lock:
# # #                 self.ppe_dets = dets
# # #                 self.ppe_ts = time.time()

# # #             wait = PPE_INTERVAL - (time.time() - t0)
# # #             if wait > 0:
# # #                 time.sleep(wait)
# # #             t = self._mark("ppe", t)

# # #     def _maybe_write(self, pid, name, helmet, vest):
# # #         h = self._history[pid]
# # #         h.append((helmet, vest))
# # #         if len(h) == STABLE_FRAMES and len(set(h)) == 1:
# # #             state = h[-1]
# # #             prev = self._last_written.get(pid)
# # #             changed = prev is not None and prev[1:] != state
# # #             expired = prev is None or time.time() - prev[0] > COOLDOWN
# # #             if changed or expired:
# # #                 mark_attendance(pid, *state)
# # #                 self._last_written[pid] = (time.time(), *state)
# # #                 print(f"[DB] {pid} {name}: helmet={state[0]} vest={state[1]}")

# # #     # ---------- for the UI ----------
# # #     def get_results(self):
# # #         with self.lock:
# # #             if time.time() - self.results_ts > RESULT_TTL:
# # #                 return []
# # #             return list(self.results)

# # #     def render(self):
# # #         """Returns the newest annotated frame (BGR), or None if there is no
# # #         new camera frame since the last call."""
# # #         self.last_view = time.time()
# # #         with self.lock:
# # #             if self.frame is None or self.frame_id == self._rendered_id:
# # #                 return None
# # #             f = self.frame.copy()
# # #             self._rendered_id = self.frame_id
# # #             dets = list(self.ppe_dets)
# # #             results = [] if time.time() - self.results_ts > RESULT_TTL else list(self.results)

# # #         show = self.display_classes
# # #         for name, (x1, y1, x2, y2), conf in dets:
# # #             if name not in show:
# # #                 continue
# # #             c = color_for(name)
# # #             cv2.rectangle(f, (int(x1), int(y1)), (int(x2), int(y2)), c, 1)
# # #             cv2.putText(f, f"{name} {conf:.2f}", (int(x1), max(int(y1) - 4, 10)),
# # #                         cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)

# # #         for r in results:
# # #             x1, y1, x2, y2 = map(int, r["bbox"])
# # #             color = (0, 255, 0) if (r["helmet"] and r["vest"]) else (0, 0, 255)
# # #             cv2.rectangle(f, (x1, y1), (x2, y2), color, 2)
# # #             cv2.putText(f, f"{r['name']} {r['score']:.2f} H:{int(r['helmet'])} V:{int(r['vest'])}",
# # #                         (x1, max(y1 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
# # #         return f

# # import time
# # import threading
# # from collections import defaultdict, deque

# # import cv2
# # import numpy as np

# # from cameras import open_cap
# # from db import init_db, load_persons, mark_attendance
# # from face_engine import FaceEngine
# # from ppe_engine import PPEEngine, check_ppe

# # PPE_TTL = 1.0          # PPE boxes older than this are not trusted for DB writes
# # RESULT_TTL = 1.5       # keep showing the last face results this long
# # STABLE_FRAMES = 5      # identical helmet/vest results needed before a DB write
# # COOLDOWN = 30          # seconds between DB writes per person
# # IDLE_STOP = 5          # auto-stop cameras if the UI stops asking for frames

# # DEFAULT_DISPLAY = ["Hard_hat", "No-Helmet", "Vest", "No-Vest"]


# # def color_for(name):
# #     n = name.lower()
# #     if n.startswith("no-"):
# #         return (0, 0, 255)
# #     if n == "worker":
# #         return (255, 160, 0)
# #     if n in ("hard_hat", "vest"):
# #         return (0, 200, 0)
# #     return (0, 190, 255)


# # class CamStream:
# #     """One camera: capture thread, plus face and PPE threads if detect=True."""

# #     def __init__(self, pipe, index, detect):
# #         self.pipe = pipe
# #         self.index = index
# #         self.detect = detect
# #         self.lock = threading.Lock()
# #         self.frame = None
# #         self.frame_id = 0
# #         self._rendered_id = -1
# #         self.ppe_dets = []
# #         self.ppe_ts = 0.0
# #         self.results = []
# #         self.results_ts = 0.0
# #         self.running = False
# #         self.error = None
# #         self.threads = []
# #         self.fps = {"cam": 0.0, "face": 0.0, "ppe": 0.0}
# #         self.history = defaultdict(lambda: deque(maxlen=STABLE_FRAMES))

# #     # ---------- control ----------
# #     def start(self):
# #         self.running = True
# #         loops = [self._camera_loop]
# #         if self.detect:
# #             loops += [self._face_loop, self._ppe_loop]
# #         self.threads = [threading.Thread(target=self._safe, args=(fn,), daemon=True)
# #                         for fn in loops]
# #         for t in self.threads:
# #             t.start()

# #     def stop(self):
# #         self.running = False
# #         for t in self.threads:
# #             t.join(timeout=2)
# #         self.threads = []

# #     def _safe(self, fn):
# #         try:
# #             fn()
# #         except Exception as e:
# #             self.error = f"Camera {self.index} ({fn.__name__}): {e}"
# #             self.running = False

# #     def _mark(self, key, t_prev):
# #         now = time.time()
# #         dt = now - t_prev
# #         if dt > 0:
# #             self.fps[key] = 0.8 * self.fps[key] + 0.2 * (1.0 / dt)
# #         return now

# #     # ---------- threads ----------
# #     def _camera_loop(self):
# #         cap = open_cap(self.index)
# #         if not cap.isOpened():
# #             self.error = f"Cannot open camera {self.index}"
# #             self.running = False
# #             return
# #         cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
# #         cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
# #         cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
# #         cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)      # no queued frames = low latency

# #         t, fails = time.time(), 0
# #         while self.running:
# #             ok, f = cap.read()
# #             if not ok:
# #                 fails += 1
# #                 if fails > 100:
# #                     self.error = f"Camera {self.index} stopped sending frames"
# #                     self.running = False
# #                 time.sleep(0.01)
# #                 continue
# #             fails = 0
# #             with self.lock:
# #                 self.frame = f
# #                 self.frame_id += 1
# #             t = self._mark("cam", t)
# #             if time.time() - self.pipe.last_view > IDLE_STOP:
# #                 self.running = False
# #         cap.release()
# #         with self.lock:
# #             self.frame = None

# #     def _face_loop(self):
# #         last_id, t = -1, time.time()
# #         while self.running:
# #             with self.lock:
# #                 f, fid = self.frame, self.frame_id
# #             if f is None or fid == last_id:
# #                 time.sleep(0.003)
# #                 continue
# #             last_id = fid

# #             with self.lock:
# #                 dets = list(self.ppe_dets)
# #                 ppe_fresh = (time.time() - self.ppe_ts) < PPE_TTL

# #             with self.pipe.face_lock:
# #                 faces = self.pipe.face.detect(f)

# #             out = []
# #             for face in faces:
# #                 pid, name, score = self.pipe.face.identify(face.normed_embedding)
# #                 bbox = face.bbox.tolist()
# #                 helmet, vest = check_ppe(bbox, dets) if ppe_fresh else (False, False)
# #                 out.append({"bbox": bbox, "pid": pid, "name": name, "score": score,
# #                             "helmet": helmet, "vest": vest})
# #                 if pid and ppe_fresh:
# #                     self._stable_write(pid, name, helmet, vest)

# #             with self.lock:
# #                 self.results = out
# #                 self.results_ts = time.time()
# #             t = self._mark("face", t)

# #     def _ppe_loop(self):
# #         last_id, t = -1, time.time()
# #         while self.running:
# #             with self.lock:
# #                 f, fid = self.frame, self.frame_id
# #             if f is None or fid == last_id:
# #                 time.sleep(0.003)
# #                 continue
# #             last_id = fid

# #             with self.pipe.ppe_lock:
# #                 dets = self.pipe.ppe.detect(f)     # all classes; filtered at draw time
# #             with self.lock:
# #                 self.ppe_dets = dets
# #                 self.ppe_ts = time.time()
# #             t = self._mark("ppe", t)

# #     def _stable_write(self, pid, name, helmet, vest):
# #         h = self.history[pid]
# #         h.append((helmet, vest))
# #         if len(h) == STABLE_FRAMES and len(set(h)) == 1:
# #             self.pipe.write_db(pid, name, h[-1], self.index)

# #     # ---------- for the UI ----------
# #     def render(self, show):
# #         """Newest frame (annotated if detect=True), or None if nothing new."""
# #         with self.lock:
# #             if self.frame is None or self.frame_id == self._rendered_id:
# #                 return None
# #             f = self.frame.copy()
# #             self._rendered_id = self.frame_id
# #             dets = list(self.ppe_dets)
# #             results = [] if time.time() - self.results_ts > RESULT_TTL else list(self.results)
# #         if not self.detect:
# #             return f

# #         for name, (x1, y1, x2, y2), conf in dets:
# #             if name not in show:
# #                 continue
# #             c = color_for(name)
# #             cv2.rectangle(f, (int(x1), int(y1)), (int(x2), int(y2)), c, 1)
# #             cv2.putText(f, f"{name} {conf:.2f}", (int(x1), max(int(y1) - 4, 10)),
# #                         cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)

# #         for r in results:
# #             x1, y1, x2, y2 = map(int, r["bbox"])
# #             color = (0, 255, 0) if (r["helmet"] and r["vest"]) else (0, 0, 255)
# #             cv2.rectangle(f, (x1, y1), (x2, y2), color, 2)
# #             cv2.putText(f, f"{r['name']} {r['score']:.2f} H:{int(r['helmet'])} V:{int(r['vest'])}",
# #                         (x1, max(y1 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
# #         return f

# #     def current_results(self):
# #         with self.lock:
# #             if time.time() - self.results_ts > RESULT_TTL:
# #                 return []
# #             return list(self.results)


# # class Pipeline:
# #     def __init__(self):
# #         init_db()
# #         self.face = FaceEngine(det_size=(640, 640))
# #         self.ppe = PPEEngine(imgsz=640)
# #         self.reload_gallery()

# #         dummy = np.zeros((480, 640, 3), np.uint8)    # warm-up (CUDA init)
# #         self.face.detect(dummy)
# #         self.ppe.detect(dummy)

# #         # one model instance shared by all cameras, so calls are serialized
# #         self.face_lock = threading.Lock()
# #         self.ppe_lock = threading.Lock()
# #         self.db_lock = threading.Lock()

# #         self.streams = {}
# #         self.display_classes = set(DEFAULT_DISPLAY)  # what is DRAWN only
# #         self.last_view = time.time()
# #         self._last_written = {}

# #     # ---------- info ----------
# #     def device_info(self):
# #         ppe_dev = "GPU" if self.ppe.gpu else "CPU"
# #         try:
# #             prov = [m.session.get_providers()[0] for m in self.face.app.models.values()]
# #             face_dev = "GPU" if all(p == "CUDAExecutionProvider" for p in prov) else "CPU"
# #         except Exception:
# #             face_dev = "?"
# #         return f"PPE: {ppe_dev} · Face: {face_dev}"

# #     def fps_text(self):
# #         lines = []
# #         for idx, s in self.streams.items():
# #             if s.detect:
# #                 lines.append(f"Cam {idx}: {s.fps['cam']:.0f} fps · "
# #                              f"faces {s.fps['face']:.1f}/s · PPE {s.fps['ppe']:.1f}/s")
# #             else:
# #                 lines.append(f"Cam {idx}: {s.fps['cam']:.0f} fps (video only)")
# #         return lines

# #     # ---------- control ----------
# #     def reload_gallery(self):
# #         self.face.set_gallery(*load_persons())

# #     def set_display_classes(self, names):
# #         self.display_classes = set(names)

# #     def sync(self, primary, others, detect_others=True):
# #         """Make the running cameras match the selection."""
# #         wanted = {primary: True}
# #         for i in others:
# #             if i != primary:
# #                 wanted[i] = detect_others

# #         for idx in list(self.streams):
# #             s = self.streams[idx]
# #             gone = idx not in wanted
# #             changed = (not gone) and s.detect != wanted[idx]
# #             idle_stopped = (not s.running) and not s.error
# #             if gone or changed or idle_stopped:
# #                 s.stop()
# #                 del self.streams[idx]

# #         for idx, det in wanted.items():
# #             if idx not in self.streams:
# #                 s = CamStream(self, idx, det)
# #                 self.streams[idx] = s
# #                 s.start()

# #     def stop_all(self):
# #         for s in self.streams.values():
# #             s.stop()
# #         self.streams = {}

# #     def errors(self):
# #         return {i: s.error for i, s in self.streams.items() if s.error}

# #     # ---------- DB ----------
# #     def write_db(self, pid, name, state, cam):
# #         with self.db_lock:
# #             prev = self._last_written.get(pid)
# #             changed = prev is not None and prev[1:] != state
# #             expired = prev is None or time.time() - prev[0] > COOLDOWN
# #             if changed or expired:
# #                 mark_attendance(pid, *state)
# #                 self._last_written[pid] = (time.time(), *state)
# #                 print(f"[DB] cam{cam} {pid} {name}: helmet={state[0]} vest={state[1]}")

# #     # ---------- for the UI ----------
# #     def render(self, idx):
# #         self.last_view = time.time()
# #         s = self.streams.get(idx)
# #         return None if s is None else s.render(self.display_classes)

# #     def get_results(self):
# #         out = []
# #         for idx, s in self.streams.items():
# #             if s.detect:
# #                 out += [{**r, "cam": idx} for r in s.current_results()]
# #         return out

# import os
# import time
# import threading
# from collections import defaultdict, deque

# import cv2
# import numpy as np

# from db import init_db, load_persons, mark_attendance
# from face_engine import FaceEngine
# from ppe_engine import PPEEngine, check_ppe

# FACE_INTERVAL = 0.0    # GPU: no artificial throttling
# PPE_INTERVAL = 0.0
# PPE_TTL = 1.0          # PPE boxes older than this are not trusted for DB writes
# RESULT_TTL = 1.5       # keep showing last face results this long
# STABLE_FRAMES = 5      # identical helmet/vest results needed before a DB write
# COOLDOWN = 30          # seconds between DB writes per person
# IDLE_STOP = 5          # auto-stop camera if the UI stops asking for frames

# DEFAULT_DISPLAY = ["Hard_hat", "No-Helmet", "Vest", "No-Vest"]


# def color_for(name):
#     n = name.lower()
#     if n.startswith("no-"):
#         return (0, 0, 255)        # red
#     if n == "worker":
#         return (255, 160, 0)      # blue-ish
#     if n in ("hard_hat", "vest"):
#         return (0, 200, 0)        # green
#     return (0, 190, 255)          # amber for everything else


# class Pipeline:
#     def __init__(self):
#         init_db()
#         self.face = FaceEngine(det_size=(640, 640))
#         self.ppe = PPEEngine(imgsz=640)
#         self.reload_gallery()

#         dummy = np.zeros((480, 640, 3), np.uint8)   # warm-up (CUDA init)
#         self.face.detect(dummy)
#         self.ppe.detect(dummy)

#         self.lock = threading.Lock()
#         self.frame = None
#         self.frame_id = 0
#         self._rendered_id = -1
#         self.ppe_dets = []
#         self.ppe_ts = 0.0
#         self.results = []
#         self.results_ts = 0.0

#         self.display_classes = set(DEFAULT_DISPLAY)   # what is DRAWN only
#         self.cam_index = 0
#         self.running = False
#         self.error = None
#         self.threads = []
#         self.last_view = time.time()
#         self.fps = {"cam": 0.0, "face": 0.0, "ppe": 0.0}

#         self._history = defaultdict(lambda: deque(maxlen=STABLE_FRAMES))
#         self._last_written = {}

#     # ---------- info ----------
#     def device_info(self):
#         ppe_dev = "GPU" if self.ppe.gpu else "CPU"
#         try:
#             prov = [m.session.get_providers()[0] for m in self.face.app.models.values()]
#             face_dev = "GPU" if all(p == "CUDAExecutionProvider" for p in prov) else "CPU"
#         except Exception:
#             face_dev = "?"
#         return f"PPE: {ppe_dev} · Face: {face_dev}"

#     # ---------- control ----------
#     def reload_gallery(self):
#         self.face.set_gallery(*load_persons())

#     def set_display_classes(self, names):
#         self.display_classes = set(names)

#     def start(self, cam_index=0):
#         if self.running and cam_index != self.cam_index:
#             self.stop()
#         if self.running:
#             return
#         for t in self.threads:
#             t.join(timeout=2)
#         self.cam_index = cam_index
#         self.error = None
#         self.running = True
#         self.last_view = time.time()
#         self.threads = [
#             threading.Thread(target=self._safe, args=(self._camera_loop,), daemon=True),
#             threading.Thread(target=self._safe, args=(self._face_loop,), daemon=True),
#             threading.Thread(target=self._safe, args=(self._ppe_loop,), daemon=True),
#         ]
#         for t in self.threads:
#             t.start()

#     def stop(self):
#         self.running = False
#         for t in self.threads:
#             t.join(timeout=2)
#         self.threads = []
#         with self.lock:
#             self.results, self.ppe_dets = [], []
#             self._rendered_id = -1

#     def _safe(self, fn):
#         try:
#             fn()
#         except Exception as e:
#             self.error = f"{fn.__name__}: {e}"
#             self.running = False

#     def _mark(self, key, t_prev):
#         now = time.time()
#         dt = now - t_prev
#         if dt > 0:
#             self.fps[key] = 0.8 * self.fps[key] + 0.2 * (1.0 / dt)
#         return now

#     # ---------- threads ----------
#     def _open_camera(self):
#         idx = self.cam_index
#         if os.name == "nt" and isinstance(idx, int):
#             cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
#         else:
#             cap = cv2.VideoCapture(idx)
#         cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
#         cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
#         cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
#         cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # no queued frames = low latency
#         return cap

#     def _camera_loop(self):
#         cap = self._open_camera()
#         if not cap.isOpened():
#             self.error = f"Cannot open camera {self.cam_index}"
#             self.running = False
#             return
#         t = time.time()
#         while self.running:
#             ok, f = cap.read()
#             if not ok:
#                 time.sleep(0.01)
#                 continue
#             with self.lock:
#                 self.frame = f
#                 self.frame_id += 1
#             t = self._mark("cam", t)
#             if time.time() - self.last_view > IDLE_STOP:
#                 self.running = False
#         cap.release()
#         with self.lock:
#             self.frame = None

#     def _face_loop(self):
#         """Detect + identify + helmet/vest check + DB write."""
#         last_id, t = -1, time.time()
#         while self.running:
#             with self.lock:
#                 f, fid = self.frame, self.frame_id
#             if f is None or fid == last_id:
#                 time.sleep(0.003)
#                 continue
#             last_id = fid
#             t0 = time.time()

#             with self.lock:
#                 dets = list(self.ppe_dets)
#                 ppe_fresh = (time.time() - self.ppe_ts) < PPE_TTL

#             out = []
#             for face in self.face.detect(f):
#                 pid, name, score = self.face.identify(face.normed_embedding)
#                 bbox = face.bbox.tolist()
#                 helmet, vest = check_ppe(bbox, dets) if ppe_fresh else (False, False)
#                 out.append({"bbox": bbox, "pid": pid, "name": name, "score": score,
#                             "helmet": helmet, "vest": vest})
#                 if pid and ppe_fresh:
#                     self._maybe_write(pid, name, helmet, vest)

#             with self.lock:
#                 self.results = out
#                 self.results_ts = time.time()

#             wait = FACE_INTERVAL - (time.time() - t0)
#             if wait > 0:
#                 time.sleep(wait)
#             t = self._mark("face", t)

#     def _ppe_loop(self):
#         last_id, t = -1, time.time()
#         while self.running:
#             with self.lock:
#                 f, fid = self.frame, self.frame_id
#             if f is None or fid == last_id:
#                 time.sleep(0.003)
#                 continue
#             last_id = fid
#             t0 = time.time()

#             dets = self.ppe.detect(f)      # ALL classes; filtering happens at draw time
#             with self.lock:
#                 self.ppe_dets = dets
#                 self.ppe_ts = time.time()

#             wait = PPE_INTERVAL - (time.time() - t0)
#             if wait > 0:
#                 time.sleep(wait)
#             t = self._mark("ppe", t)

#     def _maybe_write(self, pid, name, helmet, vest):
#         h = self._history[pid]
#         h.append((helmet, vest))
#         if len(h) == STABLE_FRAMES and len(set(h)) == 1:
#             state = h[-1]
#             prev = self._last_written.get(pid)
#             changed = prev is not None and prev[1:] != state
#             expired = prev is None or time.time() - prev[0] > COOLDOWN
#             if changed or expired:
#                 mark_attendance(pid, *state)
#                 self._last_written[pid] = (time.time(), *state)
#                 print(f"[DB] {pid} {name}: helmet={state[0]} vest={state[1]}")

#     # ---------- for the UI ----------
#     def get_results(self):
#         with self.lock:
#             if time.time() - self.results_ts > RESULT_TTL:
#                 return []
#             return list(self.results)

#     def render(self):
#         """Returns the newest annotated frame (BGR), or None if there is no
#         new camera frame since the last call."""
#         self.last_view = time.time()
#         with self.lock:
#             if self.frame is None or self.frame_id == self._rendered_id:
#                 return None
#             f = self.frame.copy()
#             self._rendered_id = self.frame_id
#             dets = list(self.ppe_dets)
#             results = [] if time.time() - self.results_ts > RESULT_TTL else list(self.results)

#         show = self.display_classes
#         for name, (x1, y1, x2, y2), conf in dets:
#             if name not in show:
#                 continue
#             c = color_for(name)
#             cv2.rectangle(f, (int(x1), int(y1)), (int(x2), int(y2)), c, 1)
#             cv2.putText(f, f"{name} {conf:.2f}", (int(x1), max(int(y1) - 4, 10)),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)

#         for r in results:
#             x1, y1, x2, y2 = map(int, r["bbox"])
#             color = (0, 255, 0) if (r["helmet"] and r["vest"]) else (0, 0, 255)
#             cv2.rectangle(f, (x1, y1), (x2, y2), color, 2)
#             cv2.putText(f, f"{r['name']} {r['score']:.2f} H:{int(r['helmet'])} V:{int(r['vest'])}",
#                         (x1, max(y1 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
#         return f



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
        self.cam_index = 0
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

    def start(self, cam_index=0):
        if self.running and cam_index != self.cam_index:
            self.stop()
        if self.running:
            return
        for t in self.threads:
            t.join(timeout=2)
        self.cam_index = cam_index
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
        if os.name == "nt" and isinstance(idx, int):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _camera_loop(self):
        cap = self._open_camera()
        if not cap.isOpened():
            self.error = f"Cannot open camera {self.cam_index}"
            self.running = False
            return
        t = time.time()
        while self.running:
            ok, f = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = f
                self.frame_id += 1
            t = self._mark("cam", t)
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
                      "unk": 0, "seen": now}
                self.tracks.append(tr)
            else:                                             # same face as before
                free.remove(best)
                tr = best
                a = BOX_SMOOTH
                tr["bbox"] = [a * n + (1 - a) * o for n, o in zip(d["bbox"], tr["bbox"])]
                tr["helmet"], tr["vest"] = d["helmet"], d["vest"]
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
                detections.append({"bbox": bbox, "pid": pid, "name": name,
                                   "score": score, "helmet": helmet, "vest": vest})

            now = time.time()
            self._update_tracks(detections, now, ppe_fresh)

            snapshot = [{k: t[k] for k in ("bbox", "pid", "name", "score", "helmet", "vest")}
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