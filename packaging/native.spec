"""Build on the target OS with packaging/build_native.py."""

import os
import runpy
import sys
from importlib.metadata import distributions
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

root = Path(SPECPATH).parent
version = runpy.run_path(str(root / "src/emg_client/__init__.py"))["__version__"]
model = Path(os.environ["EMG_BUILD_MODEL"])
sys.path.insert(0, str(root / "src"))
data = [(str(root / "config/example.json"), "config")]
binaries = []
hidden = collect_submodules("emg_client")
media_data, media_binaries, media_hidden = collect_all("mediapipe")
data += media_data
binaries += media_binaries
hidden += media_hidden
hidden += collect_submodules("keyring.backends")
if sys.platform == "win32":
    hidden += collect_submodules("cv2_enumerate_cameras")
elif sys.platform == "darwin":
    hidden += ["AVFoundation", "Foundation", "objc"]
data += copy_metadata("keyring", recursive=True)
for distribution in distributions():
    for entry in distribution.files or ():
        if Path(entry).name.lower().startswith(("license", "copying", "notice")):
            source = Path(distribution.locate_file(entry))
            if source.is_file():
                folder = Path("licenses") / distribution.metadata["Name"] / Path(entry).parent
                data.append((str(source), str(folder)))
python_license = Path(sys.base_prefix) / "LICENSE.txt"
if python_license.is_file():
    data.append((str(python_license), "licenses/Python"))

a = Analysis(
    [str(root / "packaging/native_entry.py")],
    pathex=[str(root / "src")],
    binaries=binaries,
    datas=data,
    hiddenimports=hidden,
    excludes=["PyQt5", "PyQt6", "PySide2", "tkinter", "pytest", "IPython", "tensorflow"],
    noarchive=False,
)
a.datas += [("assets/hand_landmarker.task", str(model), "DATA")]
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="EMGDesktop",
    console=False,
    debug=False,
    strip=False,
    upx=False,
    target_arch=os.environ.get("EMG_BUILD_ARCH") or None,
    codesign_identity=os.environ.get("EMG_CODESIGN_IDENTITY") or None,
)
collection = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="EMGDesktop")
if sys.platform == "darwin":
    app = BUNDLE(
        collection,
        name="EMGDesktop.app",
        bundle_identifier="com.ruansilver.emgdesktop",
        info_plist={
            "CFBundleName": "EMG Desktop",
            "CFBundleShortVersionString": version,
            "CFBundleVersion": version,
            "NSHighResolutionCapable": True,
            "NSCameraUsageDescription": "Record hand motion synchronized with wristband EMG data.",
            "NSBluetoothAlwaysUsageDescription": "Connect to your wristband to collect EMG data.",
            "NSBluetoothPeripheralUsageDescription": "Connect to your wristband to collect EMG data.",
        },
    )
