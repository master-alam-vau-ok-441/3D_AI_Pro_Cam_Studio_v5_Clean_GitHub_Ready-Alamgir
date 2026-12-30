import os
import cv2
import numpy as np

AI_MODELS = [
    "None",
    "Face Tracking Box",
    "3D Stylize AI",
    "AI Detail Enhance",
    "AI Color Sketch",
    "3D Wireframe Glow",
]


class AIStudioEngine:
    """Thread-safe, fast AI & 3D overlay engine."""

    def __init__(self, cascade_path: str = ""):
        self.cascade = None
        candidates = []
        if cascade_path:
            candidates.append(cascade_path)
        try:
            candidates.append(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        except Exception:
            pass
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cv2", "data", "haarcascade_frontalface_default.xml"))

        for p in candidates:
            if p and os.path.exists(p):
                try:
                    clf = cv2.CascadeClassifier(p)
                    if clf is not None and not clf.empty():
                        self.cascade = clf
                        break
                except Exception:
                    pass

    def process(self, frame: np.ndarray, mode: str) -> np.ndarray:
        if frame is None or frame.size == 0 or mode == "None":
            return frame
        try:
            if mode == "Face Tracking Box":
                if self.cascade is None:
                    return frame
                out = frame.copy()
                gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
                faces = self.cascade.detectMultiScale(gray, 1.2, 5, minSize=(40, 40))
                for (x, y, fw, fh) in faces:
                    cv2.rectangle(out, (x, y), (x + fw, y + fh), (34, 197, 94), 2)
                    cv2.putText(
                        out, "AI FACE LOCK", (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (34, 197, 94), 2, cv2.LINE_AA
                    )
                return out
            if mode == "3D Stylize AI":
                small = cv2.resize(frame, (320, 240))
                st = cv2.stylization(small, sigma_s=55, sigma_r=0.45)
                return cv2.resize(st, (frame.shape[1], frame.shape[0]))
            if mode == "AI Detail Enhance":
                small = cv2.resize(frame, (320, 240))
                de = cv2.detailEnhance(small, sigma_s=15, sigma_r=0.2)
                return cv2.resize(de, (frame.shape[1], frame.shape[0]))
            if mode == "AI Color Sketch":
                small = cv2.resize(frame, (320, 240))
                _, cs = cv2.pencilSketch(small, sigma_s=50, sigma_r=0.07, shade_factor=0.05)
                return cv2.resize(cs, (frame.shape[1], frame.shape[0]))
            if mode == "3D Wireframe Glow":
                edges = cv2.Canny(frame, 70, 150)
                glow = np.zeros_like(frame)
                glow[:, :, 0] = edges
                glow[:, :, 1] = edges
                return cv2.addWeighted(frame, 0.5, glow, 0.85, 0)
        except Exception:
            return frame
        return frame
