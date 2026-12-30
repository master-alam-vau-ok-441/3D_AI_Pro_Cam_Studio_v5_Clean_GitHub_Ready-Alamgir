# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files

cv2_cascades = [
    (src, 'cv2/data')
    for src, _ in collect_data_files('cv2', subdir='data')
    if src.lower().endswith('.xml')
]

a = Analysis(
    ['app.py'],
    pathex=[],
    binaries=[],
    datas=[('modules', 'modules')] + cv2_cascades,
    hiddenimports=[
        'cv2', 'numpy', 'PIL', 'PySide6', 'pyvirtualcam',
        'modules.ai_engine', 'modules.effects', 'modules.liveness',
        'modules.style', 'modules.vcam',
    ],
    excludes=[],
    console=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='3D_AI_Pro_Cam', console=False)
coll = COLLECT(exe, a.binaries, a.zipfiles, a.datas, name='3D_AI_Pro_Cam')
