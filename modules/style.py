import time
import cv2
import numpy as np


class LivenessVerifier:
    STEPS = [
        ("Straight Still", "LOOK STRAIGHT", 2.0),
        ("Look Down", "LOOK DOWN", 2.0),
        ("Turn Left", "TURN LEFT", 2.0),
        ("Look Up", "LOOK UP", 2.0),
    ]

    def __init__(self):
        self.active = False
        self.loop = True
        self.idx = 0
        self.start_t = 0.0

    def start(self, loop: bool = True):
        self.active = True
        self.loop = loop
        self.idx = 0
        self.start_t = time.monotonic()

    def stop(self):
        self.active = False

    def render_frame(self, img: np.ndarray, out_w: int = 640, out_h: int = 480, show_hud: bool = True) -> np.ndarray:
        if img is None or img.size == 0:
            return np.zeros((out_h, out_w, 3), dtype=np.uint8)
        name, label, dur = self.STEPS[self.idx]
        elapsed = time.monotonic() - self.start_t
        p = min(1.0, elapsed / max(0.1, dur))
        if elapsed >= dur:
            if self.idx + 1 < len(self.STEPS):
                self.idx += 1
                self.start_t = time.monotonic()
            elif self.loop:
                self.idx = 0
                self.start_t = time.monotonic()
            else:
                self.active = False
                label = "VERIFIED"
        ease = 0.5 - 0.5 * np.cos(np.pi * p)
        h, w = img.shape[:2]
        scale = max(out_w / max(1, w), out_h / max(1, h)) * 1.15
        dx = w * 0.04 * ease if name == "Turn Left" else 0.0
        dy = -h * 0.035 * ease if name == "Look Down" else (h * 0.035 * ease if name == "Look Up" else 0.0)
        angle = 3.0 * ease if name == "Turn Left" else (-2.5 * ease if name == "Look Down" else 0.0)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        M[0, 2] += (out_w / 2.0 - w / 2.0) + dx
        M[1, 2] += (out_h / 2.0 - h / 2.0) + dy
        frame = cv2.warpAffine(img, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        if show_hud:
            cv2.rectangle(frame, (14, 14), (out_w - 14, 54), (15, 23, 42), -1)
            cv2.rectangle(frame, (14, 14), (out_w - 14, 54), (34, 197, 94), 2)
            cv2.putText(frame, f"AUTO LIVENESS: {label}", (24, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (134, 239, 172), 2, cv2.LINE_AA)
        return frame
