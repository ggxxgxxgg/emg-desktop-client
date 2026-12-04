"""Create an onedir Windows application or a macOS application bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("dist/native"))
    parser.add_argument("--arch", choices=("x86_64", "arm64", "universal2"))
    parser.add_argument("--codesign-identity")
    parser.add_argument("--source-commit", default="unknown")
    args = parser.parse_args()
    if sys.platform not in ("win32", "darwin"):
        parser.error("Use Windows Python to build .exe, or macOS Python to build .app")
    model = args.model.resolve()
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA256:
        parser.error("The hand_landmarker.task model checksum does not match")
    if args.arch and sys.platform != "darwin":
        parser.error("--arch selects a macOS binary architecture")
    root = Path(__file__).resolve().parent.parent
    version = runpy.run_path(str(root / "src/emg_client/__init__.py"))["__version__"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, EMG_BUILD_MODEL=str(model))
    if args.arch:
        env["EMG_BUILD_ARCH"] = args.arch
    if args.codesign_identity:
        env["EMG_CODESIGN_IDENTITY"] = args.codesign_identity
    subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
         "--distpath", str(output), "--workpath", str(root / "build/native-work"),
         str(root / "packaging/native.spec")],
        cwd=root, env=env, check=True,
    )
    name = "EMGDesktop.app" if sys.platform == "darwin" else "EMGDesktop"
    artifact = output / name
    manifest = {
        "application": "emg-desktop-client", "version": version,
        "source_commit": args.source_commit,
        "platform": sys.platform, "architecture": args.arch or platform.machine(),
        "python": sys.version, "model_sha256": MODEL_SHA256,
        "signing_identity": args.codesign_identity, "notarized": False,
        "validation": "built; target runtime validation pending",
    }
    manifest_path = output / "build-info.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    archive_platform = (
        "windows-x64" if sys.platform == "win32" else f"darwin-{manifest['architecture']}"
    )
    archive_base = output / f"emg-desktop-client-{version}-{archive_platform}"
    if sys.platform == "darwin":
        archive = Path(str(archive_base) + ".zip")
        subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent",
                        str(artifact), str(archive)], check=True)
    else:
        shutil.copy2(manifest_path, artifact / "build-info.json")
        archive = Path(shutil.make_archive(str(archive_base), "zip", output, name))
    with archive.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(
        f"{checksum}  {archive.name}\n", encoding="utf-8",
    )
    print(archive)
    print(checksum)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
