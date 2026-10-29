import os
import cv2


def open_cap(idx):
    if os.name == "nt":
        return cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    return cv2.VideoCapture(idx)


def scan_cameras(max_index=6):
    """Returns {index: 'Camera i (WxH)'} for every camera that gives a frame."""
    found = {}
    for i in range(max_index):
        cap = open_cap(i)
        if cap.isOpened():
            ok, f = cap.read()
            if ok and f is not None:
                found[i] = f"Camera {i} ({f.shape[1]}x{f.shape[0]})"
        cap.release()
    return found


if __name__ == "__main__":
    cams = scan_cameras()
    print(cams if cams else "No cameras found")