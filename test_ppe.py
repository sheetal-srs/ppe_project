import cv2
from ppe_engine import PPEEngine

SHOW_ALL = False
RELEVANT = {"hard_hat", "no-helmet", "vest", "no-vest", "worker"}

engine = PPEEngine()

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break

    for name, (x1, y1, x2, y2), conf in engine.detect(frame):
        if not SHOW_ALL and name not in RELEVANT:
            continue
        bad = name.startswith("no-")
        color = (0, 0, 255) if bad else (0, 200, 0)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(frame, f"{name} {conf:.2f}", (int(x1), int(y1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("PPE test (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()