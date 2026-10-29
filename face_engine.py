# import numpy as np
# from insightface.app import FaceAnalysis


# class FaceEngine:
#     def __init__(self, threshold=0.45):
#         self.app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
#         self.app.prepare(ctx_id=0, det_size=(640, 640))
#         self.threshold = threshold
#         self.ids, self.names = [], []
#         self.embs = np.empty((0, 512), dtype=np.float32)

#     def set_gallery(self, ids, names, embs):
#         self.ids, self.names, self.embs = ids, names, embs

#     def detect(self, frame):
#         """Returns a list of faces; each has .bbox and .normed_embedding."""
#         return self.app.get(frame)

#     def identify(self, emb):
#         """Compare one embedding with the DB.
#         Returns (person_id, name, score), or (None, 'Unknown', score)."""
#         if len(self.embs) == 0:
#             return None, "Unknown", 0.0
#         sims = self.embs @ emb          # cosine similarity (both are normalized)
#         i = int(np.argmax(sims))
#         if sims[i] >= self.threshold:
#             return self.ids[i], self.names[i], float(sims[i])
#         return None, "Unknown", float(sims[i])


# import numpy as np
# import onnxruntime as ort
# from insightface.app import FaceAnalysis

import torch  # noqa: F401  (must come first: loads CUDA/cuDNN DLLs for onnxruntime)
import numpy as np
import onnxruntime as ort

try:
    ort.preload_dlls()   # available in newer onnxruntime-gpu versions
except Exception:
    pass

from insightface.app import FaceAnalysis


class FaceEngine:
    def __init__(self, threshold=0.45, model_name="buffalo_l", det_size=(320, 320)):
        use_gpu = "CUDAExecutionProvider" in ort.get_available_providers()
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if use_gpu else ["CPUExecutionProvider"])

        # Only load detection + recognition (skips landmarks / gender-age = faster)
        self.app = FaceAnalysis(name=model_name, providers=providers,
                                allowed_modules=["detection", "recognition"])
        self.app.prepare(ctx_id=0 if use_gpu else -1, det_size=det_size)

        self.threshold = threshold
        self.ids, self.names = [], []
        self.embs = np.empty((0, 512), dtype=np.float32)

    def set_gallery(self, ids, names, embs):
        self.ids, self.names, self.embs = ids, names, embs

    def detect(self, frame):
        return self.app.get(frame)

    def identify(self, emb):
        if len(self.embs) == 0:
            return None, "Unknown", 0.0
        sims = self.embs @ emb
        i = int(np.argmax(sims))
        if sims[i] >= self.threshold:
            return self.ids[i], self.names[i], float(sims[i])
        return None, "Unknown", float(sims[i])