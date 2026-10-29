# # # from ultralytics import YOLO
# # # model = YOLO("models/killuminati1_ppe.pt")
# # # print(model.names)   # e.g. {0:'Hardhat', 1:'Mask', 2:'NO-Hardhat', 3:'Person', 4:'Safety Vest', ...}

# # from ultralytics import YOLO

# # # Exact class names from your model, lowercased
# # HELMET_YES = "hard_hat"
# # HELMET_NO = "no-helmet"
# # VEST_YES = "vest"
# # VEST_NO = "no-vest"


# # class PPEEngine:
# #     def __init__(self, path="models/killuminati1_ppe.pt", conf=0.4):
# #         self.model = YOLO(path)
# #         self.conf = conf

# #     def detect(self, frame):
# #         """Returns a list of (class_name_lowercase, [x1, y1, x2, y2], confidence)."""
# #         r = self.model(frame, conf=self.conf, verbose=False)[0]
# #         out = []
# #         for b in r.boxes:
# #             name = self.model.names[int(b.cls)].lower()
# #             out.append((name, b.xyxy[0].tolist(), float(b.conf)))
# #         return out


# # def _center(b):
# #     return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


# # def _inside(pt, r):
# #     return r[0] <= pt[0] <= r[2] and r[1] <= pt[1] <= r[3]


# # def _best_conf(dets, cls_name, zone):
# #     """Highest confidence of a given class whose box center lies inside the zone."""
# #     confs = [c for n, b, c in dets if n == cls_name and _inside(_center(b), zone)]
# #     return max(confs) if confs else 0.0


# # def check_ppe(face_box, ppe_dets):
# #     """Decide whether the person owning this face wears a helmet and a vest.
# #     Positive class (Hard_hat / Vest) must beat the negative class
# #     (No-Helmet / No-Vest) in the same zone."""
# #     x1, y1, x2, y2 = face_box
# #     fw, fh = x2 - x1, y2 - y1

# #     head_zone = (x1 - 0.5 * fw, y1 - 1.0 * fh, x2 + 0.5 * fw, y2)
# #     torso_zone = (x1 - 1.5 * fw, y2, x2 + 1.5 * fw, y2 + 4.0 * fh)

# #     helmet_yes = _best_conf(ppe_dets, HELMET_YES, head_zone)
# #     helmet_no = _best_conf(ppe_dets, HELMET_NO, head_zone)
# #     vest_yes = _best_conf(ppe_dets, VEST_YES, torso_zone)
# #     vest_no = _best_conf(ppe_dets, VEST_NO, torso_zone)

# #     helmet = helmet_yes > 0 and helmet_yes > helmet_no
# #     vest = vest_yes > 0 and vest_yes > vest_no
# #     return helmet, vest


# import torch
# from ultralytics import YOLO

# HELMET_YES = "hard_hat"
# HELMET_NO = "no-helmet"
# VEST_YES = "vest"
# VEST_NO = "no-vest"


# class PPEEngine:
#     def __init__(self, path="models/killuminati1_ppe.pt", conf=0.4, imgsz=416):
#         self.model = YOLO(path)
#         self.conf = conf
#         self.imgsz = imgsz
#         self.gpu = torch.cuda.is_available()
#         self.device = 0 if self.gpu else "cpu"

#     def detect(self, frame):
#         """Returns a list of (class_name_lowercase, [x1, y1, x2, y2], confidence)."""
#         r = self.model(frame, imgsz=self.imgsz, conf=self.conf,
#                        device=self.device, half=self.gpu, verbose=False)[0]
#         out = []
#         for b in r.boxes:
#             name = self.model.names[int(b.cls)].lower()
#             out.append((name, b.xyxy[0].tolist(), float(b.conf)))
#         return out


# def _center(b):
#     return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


# def _inside(pt, r):
#     return r[0] <= pt[0] <= r[2] and r[1] <= pt[1] <= r[3]


# def _best_conf(dets, cls_name, zone):
#     confs = [c for n, b, c in dets if n == cls_name and _inside(_center(b), zone)]
#     return max(confs) if confs else 0.0


# def check_ppe(face_box, ppe_dets):
#     x1, y1, x2, y2 = face_box
#     fw, fh = x2 - x1, y2 - y1

#     head_zone = (x1 - 0.5 * fw, y1 - 1.0 * fh, x2 + 0.5 * fw, y2)
#     torso_zone = (x1 - 1.5 * fw, y2, x2 + 1.5 * fw, y2 + 4.0 * fh)

#     helmet_yes = _best_conf(ppe_dets, HELMET_YES, head_zone)
#     helmet_no = _best_conf(ppe_dets, HELMET_NO, head_zone)
#     vest_yes = _best_conf(ppe_dets, VEST_YES, torso_zone)
#     vest_no = _best_conf(ppe_dets, VEST_NO, torso_zone)

#     helmet = helmet_yes > 0 and helmet_yes > helmet_no
#     vest = vest_yes > 0 and vest_yes > vest_no
#     return helmet, vest

import torch
from ultralytics import YOLO

# Classes used for the DB decision (compared in lowercase)
HELMET_YES = "hard_hat"
HELMET_NO = "no-helmet"
VEST_YES = "vest"
VEST_NO = "no-vest"


class PPEEngine:
    def __init__(self, path="models/killuminati1_ppe.pt", conf=0.4, imgsz=640):
        self.model = YOLO(path)
        self.conf = conf
        self.imgsz = imgsz
        self.gpu = torch.cuda.is_available()
        self.device = 0 if self.gpu else "cpu"
        # original class names, for the UI multiselect
        self.class_names = [self.model.names[i] for i in sorted(self.model.names)]

    def detect(self, frame):
        """Returns a list of (class_name, [x1, y1, x2, y2], confidence).
        class_name is exactly as in the model, e.g. 'Hard_hat'."""
        r = self.model(frame, imgsz=self.imgsz, conf=self.conf,
                       device=self.device, half=self.gpu, verbose=False)[0]
        out = []
        for b in r.boxes:
            name = self.model.names[int(b.cls)]
            out.append((name, b.xyxy[0].tolist(), float(b.conf)))
        return out


def _center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _inside(pt, r):
    return r[0] <= pt[0] <= r[2] and r[1] <= pt[1] <= r[3]


def _best_conf(dets, cls_name, zone):
    confs = [c for n, b, c in dets
             if n.lower() == cls_name and _inside(_center(b), zone)]
    return max(confs) if confs else 0.0


def check_ppe(face_box, ppe_dets):
    """Helmet / vest decision for the person owning this face.
    Only Hard_hat, No-Helmet, Vest, No-Vest are used, regardless of what
    is displayed on screen."""
    x1, y1, x2, y2 = face_box
    fw, fh = x2 - x1, y2 - y1

    head_zone = (x1 - 0.5 * fw, y1 - 1.0 * fh, x2 + 0.5 * fw, y2)
    torso_zone = (x1 - 1.5 * fw, y2, x2 + 1.5 * fw, y2 + 4.0 * fh)

    helmet_yes = _best_conf(ppe_dets, HELMET_YES, head_zone)
    helmet_no = _best_conf(ppe_dets, HELMET_NO, head_zone)
    vest_yes = _best_conf(ppe_dets, VEST_YES, torso_zone)
    vest_no = _best_conf(ppe_dets, VEST_NO, torso_zone)

    helmet = helmet_yes > 0 and helmet_yes > helmet_no
    vest = vest_yes > 0 and vest_yes > vest_no
    return helmet, vest