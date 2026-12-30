import os
import sys
import json
import time
import logging
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from modules.ai_engine import AI_MODELS, AIStudioEngine
from modules.effects import (
    EFFECT_LIST,
    animate_image_to_frame,
    apply_background,
    apply_effect,
    draw_identity_badge,
    draw_text_overlay,
)
from modules.liveness import LivenessVerifier
from modules.style import STUDIO_V6_QSS
from modules.vcam import SafeVirtualCamera

APP_NAME = "3D_AI_Pro_Cam"
OUT_W, OUT_H, FPS = 640, 480, 24

DATA_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP_NAME
CAPTURES_DIR = DATA_DIR / "captures"
PROFILES_DIR = DATA_DIR / "profiles"
LOG_FILE = DATA_DIR / "crash.log"

for _d in (DATA_DIR, CAPTURES_DIR, PROFILES_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def install_exception_hook():
    def _hook(exc_type, exc_value, exc_tb):
        err = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.error("Unhandled exception:\n%s", err)
    sys.excepthook = _hook


def bgr_to_pixmap(frame: np.ndarray, w: int, h: int) -> QPixmap:
    if frame is None or frame.size == 0:
        return QPixmap()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    fh, fw, ch = rgb.shape
    qimg = QImage(rgb.data, fw, fh, ch * fw, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg).scaled(w, h, Qt.KeepAspectRatio, Qt.FastTransformation)


def make_standby(title: str = "3D AI PRO CAM", sub: str = "Load Photo or Load Video") -> np.ndarray:
    c = np.full((OUT_H, OUT_W, 3), (38, 44, 54), dtype=np.uint8)
    cv2.rectangle(c, (16, 16), (OUT_W - 16, OUT_H - 16), (110, 125, 145), 2)
    cv2.putText(c, title, (160, OUT_H // 2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (241, 245, 249), 2, cv2.LINE_AA)
    cv2.putText(c, sub, (170, OUT_H // 2 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (148, 163, 184), 1, cv2.LINE_AA)
    return c


class SlotCard(QFrame):
    def __init__(self, index: int, on_select, on_add):
        super().__init__()
        self.index = index
        self.on_select = on_select
        self.on_add = on_add
        self.img = None
        self.media_type = "image"
        self.label_text = f"Slot {index + 1}"
        self.setObjectName("Panel")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(3)

        self.thumb = QLabel("+")
        self.thumb.setAlignment(Qt.AlignCenter)
        self.thumb.setMinimumHeight(112)
        self.thumb.setStyleSheet("background:#cbd5e1;color:#334155;font-size:26px;font-weight:700;border-radius:4px;")
        lay.addWidget(self.thumb)

        row = QHBoxLayout()
        self.badge = QLabel("SLOT")
        self.badge.setStyleSheet("font-size:10px;font-weight:700;padding:2px 6px;border-radius:3px;background:#e2e8f0;color:#334155;")
        btn_load = QPushButton("Load")
        btn_load.setFixedHeight(22)
        btn_load.clicked.connect(lambda: self.on_add(self.index))
        row.addWidget(self.badge)
        row.addStretch()
        row.addWidget(btn_load)
        lay.addLayout(row)

    def set_image(self, img, name: str = "", media_type: str = "image"):
        self.img = img
        self.media_type = media_type
        if name:
            self.label_text = name
        if img is not None:
            self.thumb.setPixmap(bgr_to_pixmap(img, 205, 112))
        else:
            self.thumb.setPixmap(QPixmap())
            self.thumb.setText("+")

    def set_live(self, live: bool):
        if live:
            self.badge.setText("VID LIVE" if self.media_type == "video" else "LIVE")
            self.badge.setStyleSheet("font-size:10px;font-weight:700;padding:2px 6px;border-radius:3px;background:#16a34a;color:#ffffff;")
            self.setStyleSheet("QFrame#Panel { border: 2px solid #16a34a; }")
        else:
            prefix = "[V] " if self.media_type == "video" else ""
            self.badge.setText((prefix + self.label_text)[:12])
            self.badge.setStyleSheet("font-size:10px;font-weight:700;padding:2px 6px;border-radius:3px;background:#e2e8f0;color:#334155;")
            self.setStyleSheet("")

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.on_select(self.index)
        super().mousePressEvent(event)


class ProCamStudioV6(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("3D AI Pro Cam Studio v6 (Photo + Video Upload + OBS Safe)")
        self.resize(1360, 830)

        try:
            cv2.setNumThreads(2)
        except Exception:
            pass

        self.ai_engine = AIStudioEngine()
        self.liveness = LivenessVerifier()
        self.vcam = SafeVirtualCamera(OUT_W, OUT_H, FPS)

        self.cap = None
        self.use_webcam = False
        self.cam_fail_count = 0
        self.video_cap = None
        self.video_path = None
        self.video_total_frames = 0
        self.video_fps = float(FPS)
        self.video_frame_idx = 0
        self.last_video_frame = None

        self.bg_img = None
        self.current_frame = make_standby()
        self.phase = 0.0
        self.playing = True
        self.loop_playlist = True
        self.recording = False
        self.writer = None
        self._in_tick = False

        self.active_slot = 0
        self.slots = [{"type": "empty", "img": None, "path": None, "name": f"Slot {i+1}"} for i in range(6)]
        self.slot_cards = []

        self.current_effect = "Normal"
        self.current_ai = "None"
        self.current_motion = "Static Fit"
        self.bg_mode = "None"
        self.bg_alpha = 0.35

        self._build_ui()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(int(1000 / FPS))

    def _build_ui(self):
        root_w = QWidget()
        self.setCentralWidget(root_w)
        root = QVBoxLayout(root_w)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        topbar = QFrame()
        topbar.setObjectName("TopBar")
        top = QHBoxLayout(topbar)
        brand = QLabel("3D AI Pro Cam")
        brand.setObjectName("BrandBadge")
        top.addWidget(brand)

        self.nav_btns = []
        for idx, name in enumerate(["Background", "IMG To VID", "3D Models", "Gallery", "CAM Effect", "LIVE CAM", "IDENTITY HUB"]):
            b = QPushButton(name)
            b.setCheckable(True)
            b.setChecked(idx == 0)
            b.clicked.connect(lambda _=False, i=idx: self._select_top(i))
            top.addWidget(b)
            self.nav_btns.append(b)

        top.addStretch()
        self.btn_cam = QPushButton("Webcam OFF")
        self.btn_cam.setCheckable(True)
        self.btn_cam.toggled.connect(self._toggle_cam)
        top.addWidget(self.btn_cam)

        self.btn_onair = QPushButton("ON AIR")
        self.btn_onair.setObjectName("OnAirBtn")
        self.btn_onair.setCheckable(True)
        self.btn_onair.toggled.connect(self._toggle_onair)
        top.addWidget(self.btn_onair)
        root.addWidget(topbar)

        mid = QHBoxLayout()
        mid.setSpacing(6)

        p_panel = QFrame()
        p_panel.setObjectName("Panel")
        p_lay = QVBoxLayout(p_panel)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(540, 410)
        self.preview.setStyleSheet("background:#0f172a;border-radius:4px;")
        p_lay.addWidget(self.preview, 1)

        c_row = QHBoxLayout()
        for label, cb in [
            ("Load Photo", lambda: self._load_slot(self.active_slot)),
            ("Load Video", lambda: self._load_video_slot(self.active_slot)),
            ("Load BG", self._load_bg),
            ("Snapshot", self._snap),
        ]:
            btn = QPushButton(label)
            btn.clicked.connect(cb)
            c_row.addWidget(btn)
        self.btn_rec = QPushButton("REC")
        self.btn_rec.setCheckable(True)
        self.btn_rec.toggled.connect(self._toggle_rec)
        c_row.addWidget(self.btn_rec)
        p_lay.addLayout(c_row)
        mid.addWidget(p_panel, 4)

        g_panel = QFrame()
        g_panel.setObjectName("Panel")
        g_lay = QVBoxLayout(g_panel)
        g_lay.addWidget(QLabel("Scene Slots (Photo / Video - Click LIVE)"))
        grid = QGridLayout()
        for i in range(6):
            card = SlotCard(i, self._switch_slot, self._load_media_dialog)
            card.set_live(i == self.active_slot)
            self.slot_cards.append(card)
            grid.addWidget(card, i // 2, i % 2)
        g_lay.addLayout(grid)
        mid.addWidget(g_panel, 3)

        r_panel = QFrame()
        r_panel.setObjectName("Panel")
        r_lay = QVBoxLayout(r_panel)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._tab_bg(), "BG")
        self.tabs.addTab(self._tab_motion(), "Motion")
        self.tabs.addTab(self._tab_ai(), "AI 3D")
        self.tabs.addTab(self._tab_effects(), "FX")
        self.tabs.addTab(self._tab_id(), "ID Hub")
        r_lay.addWidget(self.tabs, 3)

        r_lay.addWidget(QLabel("Favorites"))
        self.favs = QListWidget()
        self.favs.setMaximumHeight(120)
        self.favs.itemClicked.connect(lambda it: setattr(self, "current_effect", it.text()))
        for f in ["Normal", "Mirror", "Sharpen", "HDR Enhance", "Cartoon"]:
            self.favs.addItem(QListWidgetItem(f))
        r_lay.addWidget(self.favs, 1)
        mid.addWidget(r_panel, 2)
        root.addLayout(mid, 1)

        b_panel = QFrame()
        b_panel.setObjectName("Panel")
        b_lay = QVBoxLayout(b_panel)
        m_row = QHBoxLayout()
        for t in ["Image", "Audio", "Playlist", "Trans", "Text", "Draw", "Time"]:
            m_row.addWidget(QPushButton(t))
        m_row.addStretch()
        self.status = QLabel("Ready (v6 Photo + Video)")
        self.status.setStyleSheet("color:#15803d;font-weight:700;")
        m_row.addWidget(self.status)
        b_lay.addLayout(m_row)

        p_row = QHBoxLayout()
        self.btn_play = QPushButton("Pause")
        self.btn_play.clicked.connect(self._toggle_play)
        b_prev = QPushButton("Prev")
        b_prev.clicked.connect(lambda: self._switch_slot((self.active_slot - 1) % 6))
        b_next = QPushButton("Next")
        b_next.clicked.connect(lambda: self._switch_slot((self.active_slot + 1) % 6))
        self.btn_loop = QPushButton("Loop: ON")
        self.btn_loop.setCheckable(True)
        self.btn_loop.setChecked(True)
        self.btn_loop.toggled.connect(lambda v: (setattr(self, "loop_playlist", v), self.btn_loop.setText(f"Loop: {'ON' if v else 'OFF'}")))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 30)
        self.slider.sliderMoved.connect(self._seek_video)
        self.lbl_time = QLabel("0:00 / 0:30")
        for w in (self.btn_play, b_prev, b_next, self.btn_loop):
            p_row.addWidget(w)
        p_row.addWidget(self.slider, 1)
        p_row.addWidget(self.lbl_time)
        b_lay.addLayout(p_row)
        root.addWidget(b_panel)

    def _select_top(self, idx: int):
        for i, b in enumerate(self.nav_btns):
            b.setChecked(i == idx)
        if idx < self.tabs.count():
            self.tabs.setCurrentIndex(idx)
        elif idx == 5:
            self.btn_onair.setChecked(True)

    def _tab_bg(self):
        w = QWidget()
        l = QVBoxLayout(w)
        cb = QComboBox()
        cb.addItems(["None", "Blur Background", "Solid Color", "Chroma Green Screen", "Image Blend"])
        cb.currentTextChanged.connect(lambda t: setattr(self, "bg_mode", t))
        l.addWidget(QLabel("Background Mode:"))
        l.addWidget(cb)
        sl = QSlider(Qt.Horizontal)
        sl.setRange(0, 100)
        sl.setValue(35)
        sl.valueChanged.connect(lambda v: setattr(self, "bg_alpha", v / 100.0))
        l.addWidget(QLabel("Blend:"))
        l.addWidget(sl)
        l.addStretch()
        return w

    def _tab_motion(self):
        w = QWidget()
        l = QVBoxLayout(w)
        cb = QComboBox()
        cb.addItems(["Static Fit", "Orbit 3D", "Pan Right", "Pan Left", "Pan Up", "Pan Down", "Zoom Pulse", "Tilt Sway", "Rotate Left", "Rotate Right"])
        cb.currentTextChanged.connect(lambda t: setattr(self, "current_motion", t))
        l.addWidget(QLabel("Motion:"))
        l.addWidget(cb)
        self.chk_live = QCheckBox("Auto Liveness HUD")
        self.chk_live.toggled.connect(lambda on: self.liveness.start(True) if on else self.liveness.stop())
        l.addWidget(self.chk_live)
        l.addStretch()
        return w

    def _tab_ai(self):
        w = QWidget()
        l = QVBoxLayout(w)
        for m in AI_MODELS:
            b = QPushButton(m)
            b.clicked.connect(lambda _=False, mode=m: setattr(self, "current_ai", mode))
            l.addWidget(b)
        l.addStretch()
        return w

    def _tab_effects(self):
        w = QWidget()
        g = QGridLayout(w)
        for i, eff in enumerate(EFFECT_LIST):
            b = QPushButton(eff)
            b.clicked.connect(lambda _=False, mode=eff: setattr(self, "current_effect", mode))
            g.addWidget(b, i // 2, i % 2)
        return w

    def _tab_id(self):
        w = QWidget()
        l = QVBoxLayout(w)
        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("Display Name")
        self.ed_role = QLineEdit()
        self.ed_role.setPlaceholderText("Role / Subtitle")
        self.ed_top = QLineEdit()
        self.ed_top.setPlaceholderText("Top Text Overlay")
        self.chk_badge = QCheckBox("Show Lower-Third Badge")
        btn = QPushButton("Save Profile")
        btn.clicked.connect(self._save_profile)
        for x in (self.ed_name, self.ed_role, self.ed_top, self.chk_badge, btn):
            l.addWidget(x)
        l.addStretch()
        return w

    def _release_video(self):
        if self.video_cap is not None:
            try:
                self.video_cap.release()
            except Exception:
                pass
            self.video_cap = None
        self.video_path = None
        self.video_total_frames = 0
        self.video_frame_idx = 0
        self.last_video_frame = None

    def _open_video_file(self, path: str) -> bool:
        self._release_video()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return False
        self.video_cap = cap
        self.video_path = path
        self.video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or FPS)
        self.video_fps = fps if fps > 0 else float(FPS)
        self.video_frame_idx = 0
        dur = max(1, int(self.video_total_frames / self.video_fps)) if self.video_total_frames > 0 else 30
        self.slider.setRange(0, dur)
        self.slider.setValue(0)
        self.lbl_time.setText(f"0:00 / {dur // 60}:{dur % 60:02d}")
        return True

    def _seek_video(self, sec: int):
        if self.video_cap is not None and self.video_total_frames > 0:
            target = int(sec * self.video_fps)
            self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(self.video_total_frames - 1, target)))
            self.video_frame_idx = target

    def _switch_slot(self, idx: int):
        self.active_slot = idx
        slot = self.slots[idx]
        if slot["type"] == "video" and slot["path"] and os.path.exists(slot["path"]):
            self._open_video_file(slot["path"])
        else:
            self._release_video()
            self.slider.setRange(0, 30)
        for i, c in enumerate(self.slot_cards):
            c.set_live(i == idx)
        self.status.setText(f"LIVE Slot {idx + 1} ({slot['type'].upper()})")

    def _toggle_play(self):
        self.playing = not self.playing
        self.btn_play.setText("Pause" if self.playing else "Play")

    def _load_media_dialog(self, idx: int):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Photo or Video",
            "",
            "Media Files (*.png *.jpg *.jpeg *.bmp *.webp *.mp4 *.avi *.mov *.mkv *.webm);;Images (*.png *.jpg *.jpeg *.bmp *.webp);;Videos (*.mp4 *.avi *.mov *.mkv *.webm)",
        )
        if not path:
            return
        ext = Path(path).suffix.lower()
        if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
            self._apply_video_to_slot(idx, path)
        else:
            self._apply_image_to_slot(idx, path)

    def _load_slot(self, idx: int):
        path, _ = QFileDialog.getOpenFileName(self, "Select Photo", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)")
        if path:
            self._apply_image_to_slot(idx, path)

    def _load_video_slot(self, idx: int):
        path, _ = QFileDialog.getOpenFileName(self, "Select Video", "", "Videos (*.mp4 *.avi *.mov *.mkv *.webm *.m4v)")
        if path:
            self._apply_video_to_slot(idx, path)

    def _apply_image_to_slot(self, idx: int, path: str):
        img = cv2.imread(path)
        if img is not None:
            name = Path(path).stem
            self.slots[idx] = {"type": "image", "img": img, "path": path, "name": name}
            self.slot_cards[idx].set_image(img, name, media_type="image")
            self._switch_slot(idx)

    def _apply_video_to_slot(self, idx: int, path: str):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            QMessageBox.warning(self, "Video Error", "ভিডিও ফাইলটি খোলা যায়নি।")
            return
        ok, thumb = cap.read()
        cap.release()
        if not ok or thumb is None:
            thumb = make_standby("VIDEO", Path(path).name[:18])
        name = Path(path).stem
        self.slots[idx] = {"type": "video", "img": thumb, "path": path, "name": name}
        self.slot_cards[idx].set_image(thumb, name, media_type="video")
        self._switch_slot(idx)

    def _load_bg(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Background", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if path:
            img = cv2.imread(path)
            if img is not None:
                self.bg_img = img
                self.status.setText("Background Loaded")

    def _toggle_cam(self, checked: bool):
        if checked:
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(0)
            if cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, OUT_W)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, OUT_H)
                    cap.set(cv2.CAP_PROP_FPS, FPS)
                except Exception:
                    pass
                self.cap = cap
                self.use_webcam = True
                self.cam_fail_count = 0
                self.btn_cam.setText("Webcam ON")
            else:
                self.btn_cam.setChecked(False)
                QMessageBox.information(self, "Webcam", "ওয়েবক্যাম পাওয়া যায়নি। Slot-এ ছবি বা ভিডিও লোড করুন।")
        else:
            self.use_webcam = False
            self.cam_fail_count = 0
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
            self.btn_cam.setText("Webcam OFF")

    def _toggle_onair(self, checked: bool):
        if checked:
            ok, msg = self.vcam.start(preferred="obs")
            if ok:
                self.btn_onair.setText("ON AIR (OBS)")
                self.status.setText(f"ON AIR: {self.vcam.backend_name}")
            else:
                self.btn_onair.blockSignals(True)
                self.btn_onair.setChecked(False)
                self.btn_onair.blockSignals(False)
                self.btn_onair.setText("ON AIR")
                QMessageBox.warning(self, "OBS Virtual Camera", msg)
        else:
            self.vcam.stop()
            self.btn_onair.setText("ON AIR")
            self.status.setText("Virtual Cam Stopped")

    def _snap(self):
        out = CAPTURES_DIR / f"snap_{int(time.time())}.png"
        cv2.imwrite(str(out), self.current_frame)
        self.status.setText(f"Saved: {out.name}")

    def _toggle_rec(self, checked: bool):
        if checked:
            out = CAPTURES_DIR / f"rec_{int(time.time())}.mp4"
            w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(FPS), (OUT_W, OUT_H))
            if w.isOpened():
                self.writer = w
                self.recording = True
                self.btn_rec.setText("STOP")
            else:
                self.btn_rec.setChecked(False)
        else:
            self.recording = False
            if self.writer is not None:
                try:
                    self.writer.release()
                except Exception:
                    pass
                self.writer = None
            self.btn_rec.setText("REC")

    def _save_profile(self):
        data = {"name": self.ed_name.text().strip(), "role": self.ed_role.text().strip(), "top": self.ed_top.text().strip()}
        (PROFILES_DIR / "profile.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.status.setText("Profile Saved")

    def _tick(self):
        if self._in_tick:
            return
        self._in_tick = True
        try:
            frame = None
            if self.use_webcam and self.cap is not None:
                ok, cf = self.cap.read()
                if ok and cf is not None:
                    self.cam_fail_count = 0
                    frame = cv2.resize(cf, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
                else:
                    self.cam_fail_count += 1
                    if self.cam_fail_count >= 15:
                        self.use_webcam = False
                        try:
                            self.cap.release()
                        except Exception:
                            pass
                        self.cap = None
                        self.btn_cam.blockSignals(True)
                        self.btn_cam.setChecked(False)
                        self.btn_cam.blockSignals(False)
                        self.btn_cam.setText("Webcam OFF")
                        self.status.setText("Webcam disconnected (auto-reset)")

            if frame is None:
                slot = self.slots[self.active_slot]
                if slot["type"] == "video" and self.video_cap is not None:
                    if self.playing:
                        ok, vf = self.video_cap.read()
                        if not ok or vf is None:
                            if self.loop_playlist:
                                self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                self.video_frame_idx = 0
                                ok, vf = self.video_cap.read()
                            else:
                                vf = self.last_video_frame
                        if ok and vf is not None:
                            self.last_video_frame = cv2.resize(vf, (OUT_W, OUT_H))
                            self.video_frame_idx += 1
                            cur_sec = int(self.video_frame_idx / max(1.0, self.video_fps))
                            tot_sec = max(1, int(self.video_total_frames / max(1.0, self.video_fps))) if self.video_total_frames > 0 else 30
                            self.slider.setValue(min(self.slider.maximum(), cur_sec))
                            self.lbl_time.setText(f"{cur_sec // 60}:{cur_sec % 60:02d} / {tot_sec // 60}:{tot_sec % 60:02d}")
                    frame = self.last_video_frame if self.last_video_frame is not None else slot["img"]
                elif slot["type"] == "image" and slot["img"] is not None:
                    if self.playing:
                        self.phase += 0.05
                        sec = int(self.phase) % 31
                        self.slider.setValue(sec)
                        self.lbl_time.setText(f"0:{sec:02d} / 0:30")
                    if self.chk_live.isChecked():
                        frame = self.liveness.render_frame(slot["img"], OUT_W, OUT_H, True)
                    else:
                        frame = animate_image_to_frame(slot["img"], self.current_motion, self.phase, OUT_W, OUT_H)
                else:
                    frame = make_standby(f"SLOT {self.active_slot + 1}", "Click Load Photo or Load Video")

            frame = apply_background(frame, self.bg_img, self.bg_mode, self.bg_alpha)
            frame = self.ai_engine.process(frame, self.current_ai)
            frame = apply_effect(frame, self.current_effect)
            if self.ed_top.text().strip():
                frame = draw_text_overlay(frame, self.ed_top.text().strip())
            if self.chk_badge.isChecked():
                frame = draw_identity_badge(frame, self.ed_name.text().strip(), self.ed_role.text().strip())

            self.current_frame = frame
            if self.vcam.active:
                self.vcam.send_bgr(frame)
            if self.recording and self.writer is not None:
                self.writer.write(frame)

            pm = bgr_to_pixmap(frame, self.preview.width(), self.preview.height())
            if not pm.isNull():
                self.preview.setPixmap(pm)
        except Exception as exc:
            logging.error("Tick error: %s", exc)
        finally:
            self._in_tick = False

    def closeEvent(self, event):
        try:
            self.timer.stop()
            self.vcam.stop()
            self._release_video()
            if self.cap is not None:
                self.cap.release()
            if self.writer is not None:
                self.writer.release()
        except Exception:
            pass
        super().closeEvent(event)


def main():
    install_exception_hook()
    app = QApplication(sys.argv)
    app.setStyleSheet(STUDIO_V6_QSS)
    win = ProCamStudioV6()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
