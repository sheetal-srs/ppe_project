import cv2
from db import load_persons
from face_engine import FaceEngine

engine = FaceEngine(threshold=0.45)
engine.set_gallery(*load_persons())

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break

    for f in engine.detect(frame):
        pid, name, score = engine.identify(f.normed_embedding)
        x1, y1, x2, y2 = map(int, f.bbox)
        color = (0, 255, 0) if pid else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{name} {score:.2f}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Face test (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()