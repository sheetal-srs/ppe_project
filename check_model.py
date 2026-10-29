from ultralytics import YOLO

model = YOLO("models/killuminati1_ppe.pt")
print(model.names)