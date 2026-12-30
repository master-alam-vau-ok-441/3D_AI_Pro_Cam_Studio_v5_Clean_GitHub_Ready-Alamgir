import cv2
import numpy as np

EFFECT_LIST = [
    "Normal", "Grayscale", "Edge 3D", "Warm", "Cool",
    "Mirror", "Blur", "Sharpen", "Invert", "Sepia",
    "Cartoon", "Sketch", "Vignette", "Emboss", "HDR Enhance",
    "Night Vision",
]


def apply_effect(frame: np.ndarray, mode: str) -> np.ndarray:
    if frame is None or frame.size == 0 or mode == "Normal":
        return frame
    try:
        if mode == "Grayscale":
            return cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        if mode == "Edge 3D":
            edges = cv2.Canny(frame, 80, 180)
            return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        if mode == "Warm":
            out = frame.astype(np.float32) * np.array([0.85, 1.0, 1.18], dtype=np.float32)
            return np.clip(out, 0, 255).astype(np.uint8)
        if mode == "Cool":
            out = frame.astype(np.float32) * np.array([1.18, 1.0, 0.85], dtype=np.float32)
            return np.clip(out, 0, 255).astype(np.uint8)
        if mode == "Mirror":
            return cv2.flip(frame, 1)
        if mode == "Blur":
            return cv2.GaussianBlur(frame, (15, 15), 0)
        if mode == "Sharpen":
            k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
            return cv2.filter2D(frame, -1, k)
        if mode == "Invert":
            return cv2.bitwise_not(frame)
        if mode == "Sepia":
            k = np.array([[0.272, 0.534, 0.131], [0.349, 0.686, 0.168], [0.393, 0.769, 0.189]], dtype=np.float32)
            return np.clip(cv2.transform(frame, k), 0, 255).astype(np.uint8)
        if mode == "Cartoon":
            gray = cv2.medianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 5)
            edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
            color = cv2.bilateralFilter(frame, 7, 150, 150)
            return cv2.bitwise_and(color, color, mask=edges)
        if mode == "Sketch":
            small = cv2.resize(frame, (320, 240))
            g, _ = cv2.pencilSketch(small, sigma_s=50, sigma_r=0.07, shade_factor=0.05)
            return cv2.resize(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), (frame.shape[1], frame.shape[0]))
        if mode == "Vignette":
            h, w = frame.shape[:2]
            kx = cv2.getGaussianKernel(w, max(1.0, w / 2.2))
            ky = cv2.getGaussianKernel(h, max(1.0, h / 2.2))
            mask = ky * kx.T
            if mask.max() > 0:
                mask = mask / mask.max()
            out = frame.astype(np.float32)
            for i in range(3):
                out[:, :, i] *= mask
            return np.clip(out, 0, 255).astype(np.uint8)
        if mode == "Emboss":
            k = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)
            return np.clip(cv2.filter2D(frame, -1, k) + 128, 0, 255).astype(np.uint8)
        if mode == "HDR Enhance":
            small = cv2.resize(frame, (320, 240))
            hdr = cv2.detailEnhance(small, sigma_s=12, sigma_r=0.15)
            return cv2.resize(hdr, (frame.shape[1], frame.shape[0]))
        if mode == "Night Vision":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            out = np.zeros_like(frame)
            out[:, :, 1] = np.clip(gray.astype(np.float32) * 1.35, 0, 255).astype(np.uint8)
            return out
    except Exception:
        return frame
    return frame


def animate_image_to_frame(img: np.ndarray, motion_mode: str, phase: float, out_w: int = 640, out_h: int = 480) -> np.ndarray:
    if img is None or img.size == 0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)
    h, w = img.shape[:2]
    base_scale = max(out_w / max(1, w), out_h / max(1, h)) * 1.12
    zoom, dx, dy, angle = base_scale, 0.0, 0.0, 0.0
    s, c = np.sin(phase), np.cos(phase)

    if motion_mode == "Static Fit":
        zoom = min(out_w / max(1, w), out_h / max(1, h))
    elif motion_mode == "Rotate Left":
        angle = (phase * 25.0) % 360.0
    elif motion_mode == "Rotate Right":
        angle = -(phase * 25.0) % 360.0
    elif motion_mode == "Pan Right":
        dx = s * (w * 0.05)
    elif motion_mode == "Pan Left":
        dx = -s * (w * 0.05)
    elif motion_mode == "Pan Up":
        dy = -s * (h * 0.05)
    elif motion_mode == "Pan Down":
        dy = s * (h * 0.05)
    elif motion_mode == "Orbit 3D":
        dx = s * (w * 0.035)
        dy = c * (h * 0.025)
        angle = s * 4.5
    elif motion_mode == "Zoom Pulse":
        zoom = base_scale * (1.0 + 0.06 * s)
    elif motion_mode == "Tilt Sway":
        angle = s * 7.0
        dx = c * (w * 0.02)

    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, zoom)
    M[0, 2] += (out_w / 2.0 - center[0]) + dx
    M[1, 2] += (out_h / 2.0 - center[1]) + dy
    return cv2.warpAffine(img, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def apply_background(frame: np.ndarray, bg_img: np.ndarray | None, bg_mode: str = "None", alpha: float = 0.35) -> np.ndarray:
    if frame is None or frame.size == 0 or bg_mode == "None":
        return frame
    h, w = frame.shape[:2]
    alpha = float(np.clip(alpha, 0.0, 1.0))
    try:
        if bg_mode == "Blur Background":
            return cv2.addWeighted(frame, 1.0 - alpha, cv2.GaussianBlur(frame, (21, 21), 0), alpha, 0)
        if bg_mode == "Solid Color":
            bg = np.full_like(frame, (24, 44, 84), dtype=np.uint8)
            return cv2.addWeighted(frame, 1.0 - alpha, bg, alpha, 0)
        if bg_mode == "Chroma Green Screen" and bg_img is not None:
            bg_r = cv2.resize(bg_img, (w, h))
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array([35, 60, 60]), np.array([85, 255, 255]))
            fg = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
            bg = cv2.bitwise_and(bg_r, bg_r, mask=mask)
            return cv2.add(fg, bg)
        if bg_mode == "Image Blend" and bg_img is not None:
            return cv2.addWeighted(frame, 1.0 - alpha, cv2.resize(bg_img, (w, h)), alpha, 0)
    except Exception:
        return frame
    return frame


def draw_text_overlay(frame: np.ndarray, text: str, x: int = 18, y: int = 38) -> np.ndarray:
    if not text or frame is None or frame.size == 0:
        return frame
    out = frame.copy()
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def draw_identity_badge(frame: np.ndarray, name: str, role: str) -> np.ndarray:
    if (not name and not role) or frame is None or frame.size == 0:
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    x1, y1 = 18, max(18, h - 82)
    x2, y2 = min(w - 18, x1 + 350), y1 + 64
    overlay = out.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.82, out, 0.18, 0, out)
    cv2.rectangle(out, (x1, y1), (x1 + 6, y2), (34, 197, 94), -1)
    if name:
        cv2.putText(out, name, (x1 + 16, y1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    if role:
        cv2.putText(out, role, (x1 + 16, y1 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (148, 163, 184), 1, cv2.LINE_AA)
    return out
