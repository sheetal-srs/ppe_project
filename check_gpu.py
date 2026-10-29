import torch
import onnxruntime as ort

print("Torch CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Torch GPU:", torch.cuda.get_device_name(0))

print("ONNX providers:", ort.get_available_providers())

from face_engine import FaceEngine
fe = FaceEngine()
for name, m in fe.app.models.items():
    print(f"InsightFace {name}: {m.session.get_providers()}")